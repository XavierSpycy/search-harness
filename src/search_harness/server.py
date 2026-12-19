import asyncio
import json
import logging
import math
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from search_harness.config import get_env, set_env_path
from search_harness.graph import (
    Runner,
    ShadowConfig,
    configure_trace_logging,
    graph_identity,
)
from search_harness.graph.trace_io import (
    DEFAULT_MAX_TRACE_BYTES,
    TraceEmitResult,
    log_trajectory_bounded_safely,
)
from search_harness.llm.latest_reminder import LatestReminder, create_latest_reminder
from search_harness.pipelines import (
    build_agentic_search_graph,
    default_client,
    default_crawl,
    default_search,
)
from search_harness.runtime import metrics
from search_harness.runtime.lifecycle import InFlightTracker

set_env_path(str(Path(__file__).parent.parent.parent / ".env"))

_logger = logging.getLogger(__name__)

BenchmarkName = Annotated[
    Literal["hotpotqa", "simpleqa", "browsercomp"],
    StringConstraints(strip_whitespace=True),
]


class SearchRequest(BaseModel):
    # 输入约束是最低成本的 DoS 防护（鉴权/限流属于网关职责，见 docs）
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=4096)
    benchmark: Optional[BenchmarkName] = None
    max_iters: int = Field(15, ge=1, le=50)


class SSEStreamingResponse(StreamingResponse):
    """SSE 响应：客户端断连时显式 aclose 生成器。

    Starlette 断连只取消 send 侧，async generator 会悬挂在 yield 直到
    GC——event_stream 的 finally（取消 runner、记 disconnect 指标）必须
    立即执行，而不是等 GC 兜底。
    """

    async def stream_response(self, send):
        try:
            await super().stream_response(send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                await aclose()


def _sse_error_event(error_id: str) -> str:
    """终止性 error 事件：客户端只拿通用摘要 + error_id。

    完整异常（含上游 URL/报错文本）只进服务端日志，绝不回传客户端。
    """
    return (
        "data: "
        + json.dumps(
            {
                "type": "error",
                "code": "internal_error",
                "detail": "internal server error",
                "error_id": error_id,
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )


async def _close_quietly(resource, name: str) -> None:
    """关闭持有连接的依赖；缺 close 的对象（测试 fake）不报错。"""
    close = getattr(resource, "close", None)
    if close is None:
        return
    try:
        await close()
    except Exception:
        _logger.exception("关闭 %s 失败（不影响进程退出）", name)


DEFAULT_SHUTDOWN_TIMEOUT = 30.0


def _resolve_shutdown_timeout(explicit: Optional[float]) -> float:
    """显式参数 > HARNESS_SHUTDOWN_TIMEOUT > 30s；非法值告警后回退。

    docs/production.md 把该 env 列为可配项，若只认参数会静默失效——这里
    保证两种入口语义一致，且绝不因坏配置阻断启动。
    """
    if explicit is not None:
        return explicit
    raw = get_env("HARNESS_SHUTDOWN_TIMEOUT")
    if not raw:
        return DEFAULT_SHUTDOWN_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        _logger.warning(
            "HARNESS_SHUTDOWN_TIMEOUT=%r 无法解析，使用默认 %ss",
            raw,
            DEFAULT_SHUTDOWN_TIMEOUT,
        )
        return DEFAULT_SHUTDOWN_TIMEOUT
    if not math.isfinite(value) or value < 0:
        _logger.warning(
            "HARNESS_SHUTDOWN_TIMEOUT=%r 非法，使用默认 %ss",
            raw,
            DEFAULT_SHUTDOWN_TIMEOUT,
        )
        return DEFAULT_SHUTDOWN_TIMEOUT
    return value


def create_app(
    client=None,
    search=None,
    crawl=None,
    *,
    trace_max_bytes: Optional[int] = None,
    shutdown_timeout: Optional[float] = None,
    latest_reminder: Optional[LatestReminder] = create_latest_reminder,
) -> FastAPI:
    shadow = ShadowConfig.from_env()
    # 服务侧 trace 发射上限（训练侧不设上限，见 trace_io docstring）。
    # 大小上限是部署形态相关的构造参数；env 入口只服务关闭超时
    trace_cap = DEFAULT_MAX_TRACE_BYTES if trace_max_bytes is None else trace_max_bytes
    drain_timeout = _resolve_shutdown_timeout(shutdown_timeout)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = client or default_client()
        app.state.search = search or default_search()
        app.state.crawl = crawl or default_crawl()
        app.state.shadow = shadow
        app.state.inflight = InFlightTracker()
        app.state.draining = False
        configure_trace_logging()
        yield
        # 优雅关闭：拒绝新请求 → drain（有上限）→ 依次关闭依赖
        app.state.draining = True
        cancelled = await app.state.inflight.drain(drain_timeout)
        if cancelled:
            _logger.warning("优雅关闭超时：取消 %d 个 in-flight 任务", cancelled)
        await _close_quietly(app.state.client, "LLM client")
        await _close_quietly(app.state.search, "search engine")
        await _close_quietly(app.state.crawl, "crawl engine")

    app = FastAPI(title="search-harness", lifespan=lifespan)
    # 预置：无 lifespan 的 ASGI 调用（嵌入/测试）不因缺 state 属性 500
    app.state.draining = False

    @app.middleware("http")
    async def http_metrics_middleware(request: Request, call_next):
        path = request.url.path
        if path not in ("/health", "/search", "/metrics"):
            path = "other"
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            metrics.http_requests.inc(path=path, status="500")
            metrics.http_request_duration.observe(time.perf_counter() - start, path=path)
            raise
        metrics.http_requests.inc(path=path, status=str(response.status_code))
        metrics.http_request_duration.observe(time.perf_counter() - start, path=path)
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        # 兜底：未预期异常绝不把 str(exc) 回传客户端（可能含上游 URL/凭证）
        error_id = uuid.uuid4().hex
        _logger.error(
            "未处理异常（error_id=%s, path=%s）", error_id, request.url.path, exc_info=exc
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "detail": "internal server error",
                    "error_id": error_id,
                }
            },
        )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint():
        return PlainTextResponse(
            metrics.registry().render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/search")
    async def search_endpoint(request: SearchRequest):
        if app.state.draining:
            raise HTTPException(status_code=503, detail="server is shutting down")

        async def event_stream():
            started = time.perf_counter()
            outcome = "disconnect"  # 断连是默认出口：done/error 在路径上改写
            metrics.inflight_requests.inc()
            queue: asyncio.Queue = asyncio.Queue()
            # 请求入口的采样决策：命中才开快照，未采样请求不付快照成本
            trace_id = uuid.uuid4().hex if app.state.shadow.sample() else None
            task: Optional[asyncio.Task] = None

            def on_chunk(text: str) -> None:
                queue.put_nowait(("chunk", text))

            try:
                graph = build_agentic_search_graph(
                    app.state.client,
                    app.state.search,
                    app.state.crawl,
                    benchmark=request.benchmark,
                    on_chunk=on_chunk,
                    latest_reminder=latest_reminder,
                )
                runner = Runner(
                    graph,
                    max_iters=request.max_iters,
                    capture_snapshots=trace_id is not None,
                )
                task = asyncio.create_task(runner.run({"query": request.query}))
                # 优雅关闭追踪：drain 等待/取消 runner 与 finish 任务
                app.state.inflight.track(task)

                # 独立的完成任务：trace 发射不依赖 SSE 生成器存活，
                # 客户端中途断连也不丢已完成的采样轨迹
                async def finish():
                    try:
                        trajectory = await task
                    except asyncio.CancelledError as error:
                        if task.cancelled():
                            # 断连或 shutdown drain 的取消：静默收尾；
                            # 生成器还活着时（shutdown 场景）给终止事件，
                            # 让 SSE 流收尾而不是永远阻塞在 queue.get()
                            queue.put_nowait(("error", trace_id or uuid.uuid4().hex))
                            return
                        # 节点透出的取消：入队错误事件，让流收尾而不是挂死
                        error_id = trace_id or uuid.uuid4().hex
                        _logger.error(
                            "请求执行被取消（error_id=%s）", error_id, exc_info=error
                        )
                        await queue.put(("error", error_id))
                        return
                    except Exception as error:
                        # 完整异常只进服务端日志；客户端拿通用摘要 + error_id
                        error_id = trace_id or uuid.uuid4().hex
                        _logger.error(
                            "请求执行失败（error_id=%s）", error_id, exc_info=error
                        )
                        await queue.put(("error", error_id))
                        return
                    try:
                        if trace_id:
                            trajectory.meta["trace_id"] = trace_id
                            # 图定义标识：复现与 shadow 对比的必需上下文
                            trajectory.meta.setdefault(
                                "graph_hash", graph_identity(graph)["graph_hash"]
                            )
                            try:
                                # 序列化（可能数 MB）在子线程执行，不阻塞事件
                                # 循环；大小上限防超长行；失败只告警，绝不影响响应
                                result: TraceEmitResult = await asyncio.to_thread(
                                    log_trajectory_bounded_safely, trajectory, trace_cap
                                )
                                if result.ok:
                                    metrics.trace_emit.inc(
                                        outcome="truncated" if result.truncated else "ok"
                                    )
                                    metrics.trace_emit_bytes.observe(result.emitted_bytes)
                                else:
                                    _logger.error("shadow trace 发射失败（trace_id=%s）", trace_id)
                                    metrics.trace_emit.inc(outcome="failed")
                            except Exception:
                                _logger.exception("shadow trace 发射失败（trace_id=%s）", trace_id)
                                metrics.trace_emit.inc(outcome="failed")
                    except Exception:
                        # trace 后处理异常（graph_hash 计算等）也是旁路失败
                        _logger.exception("shadow trace 后处理失败（trace_id=%s）", trace_id)
                    finally:
                        # done 必须在 finally 入队：trace 后处理异常/变慢
                        # 绝不延迟或吞掉终止事件（trace 是旁路产物）
                        await queue.put(("done", trajectory))

                app.state.inflight.track(asyncio.create_task(finish()))
            except Exception as error:
                # setup 失败（图构建/Runner 构造/任务创建）：以脱敏 error
                # 事件收尾（客户端已收到 200 流头，无法改写为 500）
                error_id = trace_id or uuid.uuid4().hex
                _logger.error(
                    "请求初始化失败（error_id=%s）", error_id, exc_info=error
                )
                outcome = "error"
                metrics.search_stream_duration.observe(
                    time.perf_counter() - started, outcome=outcome
                )
                metrics.inflight_requests.inc(-1)
                yield _sse_error_event(error_id)
                return

            try:
                while True:
                    kind, content = await queue.get()
                    if kind == "done":
                        outcome = "done"
                        break
                    if kind == "error":
                        # 执行失败：以终止性 error 事件收尾，而不是在已发 200
                        # 之后 re-raise（后者会让客户端收到协议级断流）
                        outcome = "error"
                        yield _sse_error_event(content)
                        return
                    yield f"data: {json.dumps({'type': 'chunk', 'content': content}, ensure_ascii=False)}\n\n"
            finally:
                # 客户端断连（GeneratorExit，SSEStreamingResponse 显式
                # aclose 触发）：取消执行管线，避免无消费者的 LLM/搜索
                # 开销与队列内存膨胀
                if task is not None:
                    task.cancel()
                metrics.search_stream_duration.observe(
                    time.perf_counter() - started, outcome=outcome
                )
                metrics.inflight_requests.inc(-1)

            trajectory = content
            final = {
                "type": "done",
                "answer": trajectory.final_payload.get("answer", ""),
                "steps": [s.node for s in trajectory.steps],
                "search_rounds": trajectory.final_payload.get("search_rounds"),
                "terminated": trajectory.terminated,
            }
            if trace_id:
                final["trace_id"] = trace_id
            yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"

        return SSEStreamingResponse(event_stream(), media_type="text/event-stream")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
