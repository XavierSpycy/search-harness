import asyncio
import json

import httpx

from search_harness.graph import Graph, Runner, rollout
from search_harness.llm import ChatCompletionsClient, Message
from search_harness.nodes import BaseNode


def echo_transport():
    def handler(request):
        body = json.loads(request.content)
        user_content = body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": user_content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    return httpx.MockTransport(handler)


class EchoNode(BaseNode):
    def __init__(self, client):
        self._client = client

    async def forward(self, payload):
        response = await self._client.chat(messages=[Message.user(payload["query"])])
        payload["echo"] = response.content
        return payload


def make_graph(client):
    graph = Graph()
    graph.add_node("echo", EchoNode(client))
    graph.set_entry("echo")
    return graph


def test_llm_calls_collected_in_trajectory():
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=echo_transport())
    trajectory = asyncio.run(Runner(make_graph(client)).run({"query": "q1"}))
    assert len(trajectory.llm_calls) == 1
    body, response = trajectory.llm_calls[0]
    assert body["messages"][0]["content"] == "q1"
    assert response["choices"][0]["message"]["content"] == "q1"
    assert trajectory.final_payload["echo"] == "q1"


def test_concurrent_attribution():
    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=echo_transport())
    graph = make_graph(client)

    groups = asyncio.run(rollout(graph, [{"query": f"q{i}"} for i in range(6)], n_per_prompt=2))
    for group in groups:
        for trajectory in group:
            assert len(trajectory.llm_calls) == 1
            body, _ = trajectory.llm_calls[0]
            query = trajectory.final_payload["query"]
            assert body["messages"][0]["content"] == query
            assert trajectory.final_payload["echo"] == query


def test_recorder_hook():
    calls = []

    async def recorder(body, response):
        calls.append((body, response))

    client = ChatCompletionsClient(
        api_key="test", base_url="http://test", transport=echo_transport(), recorder=recorder
    )
    graph = make_graph(client)
    asyncio.run(Runner(graph).run({"query": "x"}))
    assert len(calls) == 1
    assert calls[0][0]["messages"][0]["content"] == "x"


def test_stream_records_chunks():
    chunks = ["hello", " world"]
    payload = "".join(
        f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks
    ) + "data: [DONE]\n\n"

    def handler(request):
        return httpx.Response(200, content=payload.encode(), headers={"content-type": "text/event-stream"})

    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=httpx.MockTransport(handler))

    async def collect():
        parts = []
        async for chunk in client.chat_stream(messages=[Message.user("hi")]):
            parts.append(chunk.content)
        return parts

    parts = asyncio.run(collect())
    assert "".join(parts) == "hello world"


def test_raw_response_preserved():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "hi"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = ChatCompletionsClient(api_key="test", base_url="http://test", transport=httpx.MockTransport(handler))
    response = asyncio.run(client.chat(messages=[Message.user("hi")]))
    assert response.raw is not None
    assert response.raw["usage"]["total_tokens"] == 2
    assert response.content == "hi"
