import asyncio

from search_harness.skills.sandbox import PythonSandbox, python_sandbox_skill


def test_simple_execution():
    result = asyncio.run(PythonSandbox().run("print(1 + 2)"))
    assert result["stdout"].strip() == "3"
    assert result["exit_code"] == 0


def test_exchange_rate_calculation():
    code = 'rate = 7.2\nprint(f"{100 * rate:.2f}")'
    result = asyncio.run(PythonSandbox().run(code))
    assert result["stdout"].strip() == "720.00"


def test_syntax_error_captured():
    result = asyncio.run(PythonSandbox().run("print("))
    assert result["exit_code"] != 0
    assert result["stderr"] != ""


def test_timeout_kills_process():
    result = asyncio.run(PythonSandbox(timeout=0.5).run("while True: pass"))
    assert result["exit_code"] == -1
    assert "超时" in result["stderr"]


def test_skill_factory():
    skill = python_sandbox_skill()
    assert skill.name == "run_python"
    assert skill.parameters["required"] == ["code"]
    result = asyncio.run(skill.handler({"code": "print(6 * 7)"}))
    assert result["stdout"].strip() == "42"


def test_max_concurrency_caps_processes():
    import time

    sandbox = PythonSandbox(max_concurrency=2)
    code = "import time; time.sleep(0.4); print('done')"

    async def burst():
        start = time.perf_counter()
        results = await asyncio.gather(*(sandbox.run(code) for _ in range(6)))
        elapsed = time.perf_counter() - start
        return results, elapsed

    results, elapsed = asyncio.run(burst())
    assert all(r["exit_code"] == 0 for r in results)
    assert elapsed >= 1.0, f"6 个任务并发上限 2，应分 3 批（约 1.2s），实际 {elapsed:.2f}s"
