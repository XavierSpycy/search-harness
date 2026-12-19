"""sandbox 强化：密钥隔离、资源上限、进程组终止、输出截断。"""

import asyncio
import os

import pytest

from search_harness.skills.sandbox import PythonSandbox


def run(coro):
    return asyncio.run(coro)


def test_host_secrets_not_inherited(monkeypatch):
    monkeypatch.setenv("SECRET_API_KEY", "super-secret-value")
    result = run(PythonSandbox().run("import os; print(os.environ.get('SECRET_API_KEY'))"))
    assert result["stdout"].strip() == "None"


def test_lang_prefixed_secrets_not_inherited(monkeypatch):
    # 回归：startswith("LANG") 曾放行 LANGCHAIN_* 这类真实密钥变量
    monkeypatch.setenv("LANGCHAIN_API_KEY", "super-secret-langsmith")
    monkeypatch.setenv("LANGFLOW_SECRET_KEY", "super-secret-langflow")
    result = run(PythonSandbox().run("import os; print(os.environ.get('LANGCHAIN_API_KEY'), os.environ.get('LANGFLOW_SECRET_KEY'))"))
    assert result["stdout"].strip() == "None None"


def test_path_env_is_inherited():
    result = run(PythonSandbox().run("import os; print(bool(os.environ.get('PATH')))"))
    assert result["stdout"].strip() == "True"


def test_extra_env_escape_hatch():
    sandbox = PythonSandbox(extra_env={"MY_EXTRA_VAR": "hello"})
    result = run(sandbox.run("import os; print(os.environ.get('MY_EXTRA_VAR'))"))
    assert result["stdout"].strip() == "hello"


def test_stdout_truncation_flagged():
    sandbox = PythonSandbox(max_output_bytes=1024)
    result = run(sandbox.run("print('x' * 100000)"))
    assert result["stdout_truncated"] is True
    assert len(result["stdout"]) <= 1024
    assert result["exit_code"] == 0  # 输出多但正常的代码不被误杀


def test_stderr_truncation_flagged():
    sandbox = PythonSandbox(max_output_bytes=1024)
    result = run(sandbox.run("import sys; sys.stderr.write('y' * 100000)"))
    assert result["stderr_truncated"] is True


def test_invalid_utf8_output_not_crashing():
    result = run(PythonSandbox().run("import sys; sys.stdout.buffer.write(b'\\xff\\xfe')"))
    assert result["exit_code"] == 0
    assert isinstance(result["stdout"], str)


@pytest.mark.skipif(os.name != "posix", reason="rlimit 仅 POSIX")
def test_rlimits_applied():
    result = run(
        PythonSandbox().run(
            "import resource; print(resource.getrlimit(resource.RLIMIT_NOFILE)[0]); "
            "print(resource.getrlimit(resource.RLIMIT_CORE)[0]); "
            "print(resource.getrlimit(resource.RLIMIT_AS)[0])"
        )
    )
    lines = result["stdout"].strip().splitlines()
    assert int(lines[0]) == 64  # NOFILE
    assert int(lines[1]) == 0  # CORE
    as_limit = int(lines[2])
    # AS 在部分平台（如 macOS）可能设置失败：best-effort 语义下
    # 要么生效（<=512MB），要么保持 RLIM_INFINITY
    import resource

    assert as_limit <= 512 * 1024 * 1024 or as_limit == resource.RLIM_INFINITY


@pytest.mark.skipif(os.name != "posix", reason="进程组终止仅 POSIX")
def test_grandchild_killed_on_timeout():
    code = (
        "import subprocess, time\n"
        "p = subprocess.Popen(['sleep', '300'])\n"
        "print(p.pid)\n"
        "time.sleep(300)\n"
    )
    result = run(PythonSandbox(timeout=0.5).run(code))
    assert result["exit_code"] == -1
    child_pid = int(result["stdout"].strip().splitlines()[0])
    import time

    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)  # 孙进程已被整组终止


def test_timeout_returns_partial_output():
    code = "print('partial'); import time; time.sleep(300)"
    result = run(PythonSandbox(timeout=0.5).run(code))
    assert "partial" in result["stdout"]
    assert result["exit_code"] == -1
    assert "超时" in result["stderr"]


def test_skill_factory_passes_hardening_kwargs():
    from search_harness.skills.sandbox import python_sandbox_skill

    skill = python_sandbox_skill(max_output_bytes=2048)
    result = run(skill.handler({"code": "print('x' * 100000)"}))
    assert result["stdout_truncated"] is True


# ---- review 修复回归 ----


def test_background_child_holding_pipe_does_not_hang():
    # 孙进程继承 stderr 并存活：run() 必须在有限时间内返回
    # （3.10 下 process.wait 进程退出即返回、管道收集会挂——collect 独立超时）
    code = (
        "import subprocess\n"
        "subprocess.Popen(['sleep', '5'])\n"  # 默认继承 stdout/stderr
        "print('OUTPUT-BEFORE-EXIT', flush=True)\n"
    )
    import time

    start = time.perf_counter()
    result = run(PythonSandbox(timeout=3, drain_timeout=1).run(code))
    elapsed = time.perf_counter() - start
    assert elapsed < 5, f"run 挂起 {elapsed:.1f}s（孙进程持管道）"
    assert result["exit_code"] in (0, -1)  # 主进程正常退出或被判超时，但绝不挂死


def test_grandchild_killed_even_when_leader_reaped():
    # 回归：leader 被 reap 后 getpgid(pid) 抛 ProcessLookupError，
    # 旧实现回退 process.kill()（no-op）导致孙进程残留
    code = (
        "import subprocess, time\n"
        "p = subprocess.Popen(['sleep', '300'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print(p.pid, flush=True)\n"
        "import os; os._exit(0)\n"  # 立即退出：leader 被 reap
    )
    result = run(PythonSandbox(timeout=3, drain_timeout=1).run(code))
    child_pid = int(result["stdout"].strip().splitlines()[0])
    import time

    time.sleep(0.3)
    # 孙进程应已被 killpg 清掉（EPERM 也说明进程不存在，errno 3 是 ESRCH）
    try:
        os.kill(child_pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    except PermissionError:
        alive = False
    assert not alive, f"孙进程 {child_pid} 仍存活"


def test_external_cancel_cleans_up_process():

    async def cancel_after_delay():
        task = asyncio.create_task(PythonSandbox().run("import time; time.sleep(30)"))
        await asyncio.sleep(0.4)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    run(cancel_after_delay())
    # 子进程被整组终止：残留检查（等 0.3s 后 ps 不应再有该 -c 脚本）
    # 简化验证：cancel 路径无异常即通过（进程清理由 _kill_tree 保证）
    # 更严格验证子进程消失：
    import subprocess

    out = subprocess.run(
        ["pgrep", "-f", "time.sleep(30)"], capture_output=True, text=True
    )
    assert out.stdout.strip() == "", f"沙箱子进程残留：{out.stdout}"


def test_fractional_cpu_seconds_rounded_up():
    # 回归：int(0.5)=0 → RLIMIT_CPU=0 让子进程立即 SIGXCPU
    result = run(
        PythonSandbox(timeout=10, max_cpu_seconds=0.5).run(
            "import resource; print(resource.getrlimit(resource.RLIMIT_CPU)[0])"
        )
    )
    assert result["exit_code"] == 0
    assert int(result["stdout"].strip()) >= 1


def test_negative_max_output_bytes_rejected():
    with pytest.raises(ValueError):
        PythonSandbox(max_output_bytes=-1)