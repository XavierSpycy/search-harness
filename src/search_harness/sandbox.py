import asyncio
import math
import os
import signal
import sys
from typing import Any, Dict, Optional

from search_harness.skills import Skill

# 模块级导入：preexec_fn 在 fork 后的子进程执行，绝不在其中 import
# （主进程可能持 import 锁——fork+threads 死锁风险）
if os.name == "posix":
    import resource as _resource
else:
    _resource = None

DEFAULT_TIMEOUT = 5.0
DEFAULT_MAX_CONCURRENCY = 4
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024
DEFAULT_MAX_MEMORY_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_CPU_SECONDS = 30.0
# 管道收集超时：正常路径 EOF 立即返回，该值只是防御
# （孙进程持有管道写端时，见 _execute 的跨版本说明）
DEFAULT_DRAIN_TIMEOUT = 2.0

# 子进程环境：只精确继承 PATH/LANG/TZ 与 LC_* 前缀（locale）。
# 绝不"主动继承"宿主机密——但这不是安全边界：同 UID 下子进程仍可
# 通过 ps//proc 读取宿主环境（真隔离需要独立 UID/namespace）。
# conda/venv 需要 LD_LIBRARY_PATH 等变量时用 extra_env 显式补充。
# 注意 -I 隔离模式会忽略 PYTHON* 环境变量：无缓冲/UTF-8/禁 pycache
# 改由命令行参数 -u -X utf8 -B 提供（与 -I 兼容）。
_WHITELIST_ENV_EXACT = ("PATH", "LANG", "TZ")


def _sandbox_env(extra_env: Optional[Dict[str, str]]) -> Dict[str, str]:
    env: Dict[str, str] = {}
    for key, value in os.environ.items():
        # 精确匹配 + LC_ 前缀：startswith("LANG") 会放行 LANGCHAIN_*
        # 这类真实密钥变量
        if key in _WHITELIST_ENV_EXACT or key.startswith("LC_"):
            env[key] = value
    if extra_env:
        env.update(extra_env)
    return env


async def _read_limited(stream: asyncio.StreamReader, limit: int):
    """受限读取：最多保留 limit 字节，超出部分继续读取丢弃（防管道阻塞）。

    返回 (bytes, truncated)。truncated=True 表示实际输出超过 limit。
    """
    kept = []
    size = 0
    truncated = False
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        if truncated:
            continue  # 已超限：只读不存，让子进程持续输出直到退出
        if size + len(chunk) > limit:
            kept.append(chunk[: limit - size])
            truncated = True
        else:
            kept.append(chunk)
        size = min(size + len(chunk), limit)
    return b"".join(kept), truncated


class PythonSandbox:
    """受限 Python 子进程执行（best-effort 资源隔离、不主动继承密钥）。

    不是 OS 级安全边界（同 UID、无 namespace/seccomp）：恶意代码仍可
    读写宿主用户的文件、读取宿主环境（ps//proc）——只提供资源上限、
    进程组终止与"不主动传递"宿主机密。多线程宿主下 preexec_fn 有已知
    风险，可用 ``enable_rlimits=False`` 关闭（资源限制随之失效，仅剩
    超时与输出上限）。
    """

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        *,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        max_memory_bytes: int = DEFAULT_MAX_MEMORY_BYTES,
        max_cpu_seconds: Optional[float] = DEFAULT_MAX_CPU_SECONDS,
        drain_timeout: float = DEFAULT_DRAIN_TIMEOUT,
        extra_env: Optional[Dict[str, str]] = None,
        enable_rlimits: bool = True,
    ):
        if max_output_bytes < 0:
            raise ValueError(f"max_output_bytes 必须 >= 0：{max_output_bytes!r}")
        self._timeout = timeout
        self._max_output_bytes = max_output_bytes
        self._max_memory_bytes = max_memory_bytes
        self._max_cpu_seconds = max_cpu_seconds
        self._drain_timeout = drain_timeout
        self._extra_env = extra_env
        self._enable_rlimits = enable_rlimits
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def run(self, code: str) -> Dict[str, Any]:
        async with self._semaphore:
            return await self._execute(code)

    def _preexec(self):
        """fork 后、exec 前执行（POSIX）：设置资源上限。

        只调用 C 函数（setrlimit），不在子进程内做任何 import/IO。
        """
        resource = _resource

        def _apply():
            if resource is None:  # pragma: no cover（非 POSIX 不会走到这）
                return
            limits = [
                (resource.RLIMIT_AS, self._max_memory_bytes),
                (resource.RLIMIT_NOFILE, 64),
                (resource.RLIMIT_CORE, 0),
            ]
            if self._max_cpu_seconds is not None:
                # 向上取整且至少 1 秒：RLIMIT_CPU=0 会让子进程立即被
                # SIGXCPU 杀死
                cpu_limit = max(1, math.ceil(self._max_cpu_seconds))
                limits.append((resource.RLIMIT_CPU, cpu_limit))
            # 不设 RLIMIT_NPROC：它在 Linux 与 macOS 上都是 per-UID
            # 全局进程计数，常见开发机远超 64，沙箱内任何 fork 会
            # 直接 EAGAIN（进程数限制应由 cgroup/pids 命名空间承担）
            for res, value in limits:
                try:
                    resource.setrlimit(res, (value, value))
                except (ValueError, OSError):
                    # best-effort：某项限制不生效不阻断执行
                    continue

        return _apply

    def _kill_tree(self, process: asyncio.subprocess.Process) -> None:
        if os.name == "posix":
            try:
                # start_new_session 保证 PGID == pid：直接 killpg。
                # 不要先 getpgid(pid)——leader 被 reap 后 getpgid 抛
                # ProcessLookupError，而 killpg(pid) 仍能杀整组
                os.killpg(process.pid, signal.SIGKILL)
                return
            except (ProcessLookupError, OSError):
                return  # 进程组不存在/不可杀：无可清理
        try:
            process.kill()
        except ProcessLookupError:
            # 已退出且 transport 已关闭（asyncio Process.kill 不做
            # returncode 检查，直接抛）
            pass

    async def _execute(self, code: str) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if self._enable_rlimits and os.name == "posix":
            kwargs["preexec_fn"] = self._preexec()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",  # 隔离 user site 与 PYTHON* 环境变量
            "-B",  # 不写 __pycache__
            "-u",  # 无缓冲：超时终止也能拿到已输出的部分内容
            "-X", "utf8",  # UTF-8 模式（-I 下 PYTHONIOENCODING 无效）
            "-c",
            code,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_sandbox_env(self._extra_env),
            start_new_session=(os.name == "posix"),
            **kwargs,
        )
        stdout_task = asyncio.create_task(
            _read_limited(process.stdout, self._max_output_bytes)
        )
        stderr_task = asyncio.create_task(
            _read_limited(process.stderr, self._max_output_bytes)
        )
        try:
            return await self._run_impl(process, stdout_task, stderr_task)
        except BaseException:
            # 取消（CancelledError）或任何异常：清残留进程与读取任务
            self._kill_tree(process)
            await process.wait()
            for task in (stdout_task, stderr_task):
                task.cancel()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise

    async def _run_impl(
        self,
        process: asyncio.subprocess.Process,
        stdout_task: "asyncio.Task",
        stderr_task: "asyncio.Task",
    ) -> Dict[str, Any]:
        # 进程退出检测与管道收集解耦：process.wait() 在 3.11-3.13.4
        # 要等全部管道关闭才返回（孙进程持有管道 → 假超时）；3.10 则
        # 进程退出即返回（后续读管道可能永久挂起）。两段分别设上限。
        timed_out = False
        try:
            await asyncio.wait_for(process.wait(), timeout=self._timeout)
        except asyncio.TimeoutError:
            timed_out = True
            self._kill_tree(process)
            await process.wait()

        stdout, stdout_truncated = await self._collect(stdout_task, process)
        stderr, stderr_truncated = await self._collect(stderr_task, process)

        # 正常退出路径也清残留进程组：sandbox 是瞬态执行环境，代码
        # spawn 的后台进程（孙进程）不应存活到 run() 返回之后
        # （killpg 对已空进程组抛 ProcessLookupError，被内部捕获）
        self._kill_tree(process)
        await process.wait()

        if timed_out:
            message = f"执行超时（>{self._timeout} 秒），已终止"
            stderr_text = stderr.decode("utf-8", errors="replace")
            return {
                "stdout": stdout.decode("utf-8", errors="replace"),
                "stderr": (stderr_text + "\n" + message).strip(),
                "exit_code": -1,
                "stdout_truncated": stdout_truncated,
                "stderr_truncated": stderr_truncated,
            }
        return {
            "stdout": stdout.decode("utf-8", errors="replace"),
            "stderr": stderr.decode("utf-8", errors="replace"),
            "exit_code": process.returncode,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
        }

    async def _collect(
        self,
        task: "asyncio.Task",
        process: asyncio.subprocess.Process,
    ):
        """独立收集一路输出。

        正常路径 EOF 立即返回；超时说明孙进程持有该管道写端——杀整组
        清残留并标记截断，不连累另一路已收集到的输出。
        """
        try:
            return await asyncio.wait_for(task, timeout=self._drain_timeout)
        except asyncio.TimeoutError:
            self._kill_tree(process)
            await process.wait()
            return b"", True


def python_sandbox_skill(
    timeout: float = DEFAULT_TIMEOUT,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    **sandbox_kwargs: Any,
) -> Skill:
    sandbox = PythonSandbox(
        timeout=timeout, max_concurrency=max_concurrency, **sandbox_kwargs
    )

    async def handler(arguments: Dict[str, Any]) -> Dict[str, Any]:
        return await sandbox.run(arguments.get("code", ""))

    return Skill(
        name="run_python",
        description="执行 Python 代码并返回输出。用于精确计算（汇率换算、数学运算、数据统计）等直接推理不可靠的场景",
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "要执行的 Python 代码"},
            },
            "required": ["code"],
        },
        handler=handler,
        instructions="编写并执行 Python 代码以获得精确计算结果。用 print() 输出结果。不要执行可能长时间运行或产生大量输出的代码。",
    )
