import json

import httpx
from fastapi.testclient import TestClient

from search_harness.llm import ChatCompletionsClient

from search_harness.server import create_app


def scripted_transport():
    def handler(request):
        body = json.loads(request.content)
        if body.get("stream"):
            payload = (
                'data: {"choices":[{"delta":{"content":"流式"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"答案"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, content=payload.encode(), headers={"content-type": "text/event-stream"}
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
                                                "rewritten_query": "重写的查询",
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


def test_health():
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        response = c.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_search_sse_stream():
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=scripted_transport())
    with TestClient(create_app(client=client, search=None, crawl=None)) as c:
        response = c.post("/search", json={"query": "你好"})
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

        events = [
            json.loads(line[len("data: "):])
            for line in response.text.strip().split("\n\n")
            if line.startswith("data: ")
        ]
        assert [e["type"] for e in events] == ["chunk", "chunk", "done"]
        assert "".join(e["content"] for e in events if e["type"] == "chunk") == "流式答案"
        done = events[-1]
        assert done["answer"] == "流式答案"
        assert done["steps"] == ["intent", "answer"]
        assert done["terminated"] is True
