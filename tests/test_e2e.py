"""e2e：真实 uvicorn 子进程——TestClient 覆盖不到的 ASGI server 行为。

覆盖：真实网络栈下的 health/metrics/SSE 流、uvicorn SIGTERM 信号路径
（lifespan shutdown → drain in-flight → 干净退出）。本文件测试较慢
（每个约 2-5s，起真实进程），是单元测试之外刻意控制的少量 e2e。
"""

import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_healthy(base_url: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError("uvicorn 未在超时内就绪")


class E2EServer:
    """真实 uvicorn 进程句柄：测试可自行 terminate 验证优雅退出路径。"""

    def __init__(self, proc: subprocess.Popen, base_url: str):
        self.proc = proc
        self.base_url = base_url

    def terminate_and_wait(self, timeout: float = 15.0) -> int:
        """SIGTERM → 等待退出，返回退出码；超时则 SIGKILL 并断言失败。"""
        self.proc.terminate()
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise AssertionError("uvicorn 未在 SIGTERM 后优雅退出（超时被 SIGKILL）") from None


def _start(app_ref: str) -> E2EServer:
    port = _free_port()
    # stdout 继承当前进程：服务日志直接进 pytest 输出，CI 排障友好
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            app_ref,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=FIXTURES,
    )
    server = E2EServer(proc, f"http://127.0.0.1:{port}")
    try:
        _wait_healthy(server.base_url)
    except Exception:
        proc.kill()
        proc.wait(timeout=5)
        raise
    return server


@pytest.fixture
def e2e_server():
    server = _start("e2e_app:app")
    yield server
    if server.proc.poll() is None:
        server.terminate_and_wait()


@pytest.fixture
def e2e_server_slow():
    server = _start("e2e_app:slow_app")
    yield server
    if server.proc.poll() is None:
        server.terminate_and_wait()


def test_health_and_metrics(e2e_server):
    assert httpx.get(f"{e2e_server.base_url}/health").json() == {"status": "ok"}

    # 真实 server 上 /metrics 可抓取且包含核心指标
    # （gauge 未触碰时不渲染：inflight_requests 需有请求活动才出现，此处不断言）
    text = httpx.get(f"{e2e_server.base_url}/metrics").text
    assert "search_harness_http_requests_total" in text
    assert "search_harness_http_request_duration_seconds" in text


def test_search_sse_full_flow(e2e_server):
    with httpx.Client(timeout=15.0) as client:
        with client.stream(
            "POST", f"{e2e_server.base_url}/search", json={"query": "你好"}
        ) as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers["content-type"]
            body = response.read().decode()

    events = [json.loads(line[len("data: "):]) for line in body.strip().split("\n\n")]
    chunks = [e["content"] for e in events if e.get("type") == "chunk"]
    assert "".join(chunks) == "流式答案"
    final = events[-1]
    assert final["type"] == "done"
    assert final["answer"] == "流式答案"
    assert final["steps"] == ["intent", "answer"]


def test_sigterm_drains_inflight_stream(e2e_server_slow):
    """SIGTERM 时 in-flight 流必须完整收尾：uvicorn 信号路径 + lifespan drain。"""
    server = e2e_server_slow
    events = []
    first_chunk = threading.Event()

    def consume():
        with httpx.Client(timeout=30.0) as client:
            with client.stream(
                "POST", f"{server.base_url}/search", json={"query": "你好"}
            ) as response:
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[len("data: "):]))
                        if events[0]["type"] == "chunk":
                            first_chunk.set()

    thread = threading.Thread(target=consume)
    thread.start()
    assert first_chunk.wait(10.0), "未收到首个 chunk（服务未正常响应）"

    # 首块已送达、慢流尚未结束：此刻 SIGTERM
    server.proc.terminate()
    # 优雅关闭的证据之一：进程没有立即死亡（drain 在等 in-flight 慢流完成）
    time.sleep(0.3)
    assert server.proc.poll() is None, "SIGTERM 后立即退出：未走 drain 优雅关闭"
    try:
        returncode = server.proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        server.proc.kill()
        raise AssertionError("uvicorn 未在 SIGTERM 后退出（超时被 SIGKILL）") from None
    # uvicorn 完成优雅关闭后 re-raise SIGTERM（POSIX 返回负信号），
    # 编排系统看到标准信号退出——退出码正是 -15，不是失败
    assert returncode == -15

    thread.join(timeout=15.0)
    assert not thread.is_alive()

    # drain 等待的决定性证据：in-flight 流完整收尾（done + 完整答案），而非被切断
    assert events[-1]["type"] == "done"
    assert events[-1]["answer"] == "流式答案"
