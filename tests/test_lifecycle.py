"""InFlightTracker 与 lifespan 优雅关闭。"""

import asyncio

import httpx
from test_server import scripted_transport

from search_harness.llm import ChatCompletionsClient
from search_harness.runtime.lifecycle import InFlightTracker
from search_harness.server import create_app


def run(coro):
    return asyncio.run(coro)


def test_drain_waits_for_fast_tasks():
    tracker = InFlightTracker()

    async def scenario():
        async def fast():
            await asyncio.sleep(0.01)
            return "done"

        tracker.track(asyncio.create_task(fast()))
        cancelled = await tracker.drain(timeout=1.0)
        assert cancelled == 0
        assert tracker.active == 0

    run(scenario())


def test_drain_cancels_slow_tasks():
    tracker = InFlightTracker()

    async def scenario():
        async def slow():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                raise

        task = tracker.track(asyncio.create_task(slow()))
        cancelled = await tracker.drain(timeout=0.05)
        assert cancelled == 1
        assert task.cancelled()
        assert tracker.active == 0

    run(scenario())


def test_drain_empty_returns_zero():
    assert run(InFlightTracker().drain(timeout=1.0)) == 0


def test_track_removes_completed_task():
    tracker = InFlightTracker()

    async def scenario():
        async def quick():
            return "x"

        task = tracker.track(asyncio.create_task(quick()))
        await task
        await asyncio.sleep(0)  # done callback 调度
        assert tracker.active == 0

    run(scenario())


def test_drain_includes_tasks_tracked_during_wait():
    # 回归：drain 只拍一次快照会让等待期间新 track 的任务绕过等待
    tracker = InFlightTracker()

    async def scenario():
        async def slow():
            await asyncio.sleep(0.15)
            return "late"

        async def track_later():
            await asyncio.sleep(0.05)
            tracker.track(asyncio.create_task(slow()))

        tracker.track(asyncio.create_task(track_later()))
        cancelled = await tracker.drain(timeout=1.0)
        assert cancelled == 0
        assert tracker.active == 0  # late 任务被等待完成

    run(scenario())


def test_drain_cancellation_reclaim_is_bounded():
    # 回归：任务吞掉取消后无限挂起时，drain 的二次回收必须有上限
    tracker = InFlightTracker()

    async def scenario():
        async def swallow_cancel():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                await asyncio.sleep(30)  # 吞掉取消，继续挂

        task = tracker.track(asyncio.create_task(swallow_cancel()))
        import time

        start = time.perf_counter()
        cancelled = await tracker.drain(timeout=0.05)
        elapsed = time.perf_counter() - start
        assert cancelled == 1
        assert elapsed < 3.0, f"drain 回收挂起 {elapsed:.1f}s"
        task.cancel()  # 清理：不留后台任务

    run(scenario())


def test_lifespan_shutdown_drains_and_closes():
    # lifespan 退出：draining=True、drain 取消慢任务、依次 close 依赖
    closed = []
    cancellations = []

    class FakeClient:
        async def close(self):
            closed.append("client")

    class FakeSearch:
        async def close(self):
            closed.append("search")

    class NoCloseEngine:
        pass  # 缺 close：不报错

    async def slow():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancellations.append(1)
            raise

    app = create_app(
        client=FakeClient(),
        search=FakeSearch(),
        crawl=NoCloseEngine(),
        shutdown_timeout=0.05,
    )

    async def scenario():
        async with app.router.lifespan_context(app):
            assert app.state.draining is False
            app.state.inflight.track(asyncio.create_task(slow()))
        # lifespan 退出后：draining 置位、慢任务被取消、依赖已关闭
        assert app.state.draining is True
        assert cancellations == [1]
        assert closed == ["client", "search"]

    run(scenario())


def test_draining_rejects_new_requests():
    client = ChatCompletionsClient(
        api_key="test", base_url="http://test", transport=scripted_transport()
    )
    app = create_app(client=client, search=None, crawl=None)

    async def scenario():
        async with app.router.lifespan_context(app):
            app.state.draining = True
            # ASGITransport 直连不触发 lifespan（TestClient 会重跑 lifespan
            # 把 draining 重置为 False）
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                response = await ac.post("/search", json={"query": "hi"})
                assert response.status_code == 503
                assert "shutting down" in response.text

    run(scenario())

# ---- 关闭超时的配置入口（docs 宣称 HARNESS_SHUTDOWN_TIMEOUT，代码必须认）----


def test_shutdown_timeout_explicit_param_wins(monkeypatch):
    import search_harness.config.env as env_module
    from search_harness.server import _resolve_shutdown_timeout

    monkeypatch.setattr(env_module, "_loaded", True)
    monkeypatch.setenv("HARNESS_SHUTDOWN_TIMEOUT", "5")
    assert _resolve_shutdown_timeout(1.5) == 1.5


def test_shutdown_timeout_env_used(monkeypatch):
    import search_harness.config.env as env_module
    from search_harness.server import _resolve_shutdown_timeout

    monkeypatch.setattr(env_module, "_loaded", True)
    monkeypatch.setenv("HARNESS_SHUTDOWN_TIMEOUT", "7.5")
    assert _resolve_shutdown_timeout(None) == 7.5


def test_shutdown_timeout_invalid_env_falls_back(monkeypatch):
    import search_harness.config.env as env_module
    from search_harness.server import _resolve_shutdown_timeout

    monkeypatch.setattr(env_module, "_loaded", True)
    for bad in ("abc", "-1", "nan", "inf"):
        monkeypatch.setenv("HARNESS_SHUTDOWN_TIMEOUT", bad)
        assert _resolve_shutdown_timeout(None) == 30.0, bad


def test_shutdown_timeout_default(monkeypatch):
    import search_harness.config.env as env_module
    from search_harness.server import _resolve_shutdown_timeout

    monkeypatch.setattr(env_module, "_loaded", True)
    monkeypatch.delenv("HARNESS_SHUTDOWN_TIMEOUT", raising=False)
    assert _resolve_shutdown_timeout(None) == 30.0
