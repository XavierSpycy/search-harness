import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from search_harness.config import set_env_path
from search_harness.graph import Runner
from search_harness.pipelines import (
    build_agentic_search_graph,
    default_client,
    default_search,
    default_crawl,
)

set_env_path(str(Path(__file__).parent.parent.parent / ".env"))


class SearchRequest(BaseModel):
    query: str
    benchmark: Optional[str] = None
    max_iters: int = 15


def create_app(client=None, search=None, crawl=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = client or default_client()
        app.state.search = search or default_search()
        app.state.crawl = crawl or default_crawl()
        yield
        await app.state.client.close()

    app = FastAPI(title="search-harness", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/search")
    async def search(request: SearchRequest):
        async def event_stream():
            queue: asyncio.Queue = asyncio.Queue()

            def on_chunk(text: str) -> None:
                queue.put_nowait(("chunk", text))

            graph = build_agentic_search_graph(
                app.state.client,
                app.state.search,
                app.state.crawl,
                benchmark=request.benchmark,
                on_chunk=on_chunk,
            )
            runner = Runner(graph, max_iters=request.max_iters)
            task = asyncio.create_task(runner.run({"query": request.query}))

            async def signal_done():
                try:
                    await task
                finally:
                    await queue.put(("done", None))

            asyncio.create_task(signal_done())

            while True:
                kind, content = await queue.get()
                if kind == "done":
                    break
                yield f"data: {json.dumps({'type': 'chunk', 'content': content}, ensure_ascii=False)}\n\n"

            trajectory = task.result()
            final = {
                "type": "done",
                "answer": trajectory.final_payload.get("answer", ""),
                "steps": [s.node for s in trajectory.steps],
                "search_rounds": trajectory.final_payload.get("search_rounds"),
                "terminated": trajectory.terminated,
            }
            yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
