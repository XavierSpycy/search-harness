"""e2e 独立 app 工厂：uvicorn 真进程加载，mock LLM + fake search，零外部依赖。

测试用 `python -m uvicorn e2e_app:app`（cwd 为本目录）起真实服务进程——
TestClient 覆盖不到真实 ASGI server 的行为（SIGTERM 信号路径、真实网络栈）。
"""

import asyncio
import json

import httpx

from search_harness.engines.schemas import SearchPayload, SearchResult
from search_harness.engines.search.base import BaseSearchEngine
from search_harness.llm import ChatCompletionsClient
from search_harness.server import create_app


class _SlowStream(httpx.AsyncByteStream):
    """按块异步产出、块间 sleep：e2e SIGTERM 测试的 in-flight 窗口。"""

    def __init__(self, chunks: list[bytes], delay_ms: float):
        self._chunks = chunks
        self._delay_ms = delay_ms

    async def __aiter__(self):
        for i, chunk in enumerate(self._chunks):
            if i > 0 and self._delay_ms:
                await asyncio.sleep(self._delay_ms / 1000)
            yield chunk


def scripted_transport(slow_ms: float = 0.0) -> httpx.MockTransport:
    """完整图流程 mock：intent 返回 need_search=false → 流式 answer「流式答案」。

    slow_ms>0 时流式首块后延迟发送剩余块，制造真实 in-flight 请求。
    """

    def handler(request):
        body = json.loads(request.content)
        if body.get("stream"):
            chunks = [
                'data: {"choices":[{"delta":{"content":"流式"}}]}\n\n'.encode("utf-8"),
                'data: {"choices":[{"delta":{"content":"答案"}}]}\n\n'.encode("utf-8"),
                b"data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                stream=_SlowStream(chunks, slow_ms),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "understand_query",
                                        "arguments": json.dumps(
                                            {
                                                "rewritten_query": "e2e",
                                                "need_search": False,
                                                "intent": "闲聊",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    return httpx.MockTransport(handler)


class FakeSearchEngine(BaseSearchEngine):
    """e2e 用假引擎：本流程 need_search=false 不会真正调用，兜底实现。"""

    async def _search(self, payload: SearchPayload) -> list[SearchResult]:
        return [SearchResult(index=0, title="e2e", snippet="snippet", url="https://example.com")]


def make_app(slow_ms: float = 0.0):
    client = ChatCompletionsClient(
        api_key="e2e-test-key",
        base_url="http://mock",
        transport=scripted_transport(slow_ms),
    )
    return create_app(client=client, search=FakeSearchEngine(), crawl=None)


app = make_app()
# SIGTERM drain 测试用：流式首块后 1500ms 才发剩余块（窗口余量抗调度抖动）
slow_app = make_app(slow_ms=1500)
