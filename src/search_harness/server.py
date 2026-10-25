import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from search_harness.config import set_env_path
from search_harness.graph import (
    Runner,
    ShadowConfig,
    configure_trace_logging,
    graph_identity,
    log_trajectory,
)
from search_harness.pipelines import (
    build_agentic_search_graph,
    default_client,
    default_crawl,
    default_search,
)

set_env_path(str(Path(__file__).parent.parent.parent / ".env"))

_logger = logging.getLogger(__name__)


class SearchRequest(BaseModel):
    query: str
    benchmark: Optional[str] = None
    max_iters: int = 15


def create_app(client=None, search=None, crawl=None) -> FastAPI:
    shadow = ShadowConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = client or default_client()
        app.state.search = search or default_search()
        app.state.crawl = crawl or default_crawl()
        app.state.shadow = shadow
        configure_trace_logging()
        yield
        await app.state.client.close()

    app = FastAPI(title="search-harness", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/search")
    async def search_endpoint(request: SearchRequest):
        async def event_stream():
            queue: asyncio.Queue = asyncio.Queue()
            # 请求入口的采样决策：命中才开快照，未采样请求不付快照成本
            trace_id = uuid.uuid4().hex if app.state.shadow.sample() else None

            def on_chunk(text: str) -> None:
                queue.put_nowait(("chunk", text))

            graph = build_agentic_search_graph(
                app.state.client,
                app.state.search,
                app.state.crawl,
                benchmark=request.benchmark,
                on_chunk=on_chunk,
            )
            runner = Runner(
                graph,
                max_iters=request.max_iters,
                capture_snapshots=trace_id is not None,
            )
            task = asyncio.create_task(runner.run({"query": request.query}))

            # 独立的完成任务：trace 发射不依赖 SSE 生成器存活，
            # 客户端中途断连也不丢已完成的采样轨迹
            async def finish():
                try:
                    trajectory = await task
                except asyncio.CancelledError as error:
                    if task.cancelled():
                        # 断连取消：生成器已死，静默收尾
                        return
                    # 节点透出的取消：入队错误事件，让流收尾而不是挂死
                    await queue.put(("error", error))
                    return
                except Exception as error:
                    await queue.put(("error", error))
                    return
                if trace_id:
                    trajectory.meta["trace_id"] = trace_id
                    # 图定义标识：复现与 shadow 对比的必需上下文
                    trajectory.meta.setdefault(
                        "graph_hash", graph_identity(graph)["graph_hash"]
                    )
                    try:
                        # 序列化（可能数 MB）在子线程执行，不阻塞事件循环；
                        # 发射失败只告警，绝不影响响应
                        await asyncio.to_thread(log_trajectory, trajectory)
                    except Exception:
                        _logger.exception("shadow trace 发射失败（trace_id=%s）", trace_id)
                await queue.put(("done", trajectory))

            asyncio.create_task(finish())

            try:
                while True:
                    kind, content = await queue.get()
                    if kind == "done":
                        break
                    if kind == "error":
                        # 执行失败：以终止性 error 事件收尾，而不是在已发 200
                        # 之后 re-raise（后者会让客户端收到协议级断流）
                        yield (
                            "data: "
                            + json.dumps(
                                {"type": "error", "detail": str(content)},
                                ensure_ascii=False,
                            )
                            + "\n\n"
                        )
                        return
                    yield f"data: {json.dumps({'type': 'chunk', 'content': content}, ensure_ascii=False)}\n\n"
            finally:
                # 客户端断连（GeneratorExit）：取消执行管线，
                # 避免无消费者的 LLM/搜索开销与队列内存膨胀
                task.cancel()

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

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
