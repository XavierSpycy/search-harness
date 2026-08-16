import asyncio
import sys
from typing import Any, Dict

from search_harness.skills import Skill

DEFAULT_TIMEOUT = 5.0
DEFAULT_MAX_CONCURRENCY = 4


class PythonSandbox:
    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    ):
        self._timeout = timeout
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def run(self, code: str) -> Dict[str, Any]:
        async with self._semaphore:
            return await self._execute(code)

    async def _execute(self, code: str) -> Dict[str, Any]:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            code,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=self._timeout
            )
            return {
                "stdout": stdout.decode(),
                "stderr": stderr.decode(),
                "exit_code": process.returncode,
            }
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return {
                "stdout": "",
                "stderr": f"执行超时（>{self._timeout} 秒），已终止",
                "exit_code": -1,
            }


def python_sandbox_skill(
    timeout: float = DEFAULT_TIMEOUT,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> Skill:
    sandbox = PythonSandbox(timeout=timeout, max_concurrency=max_concurrency)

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
