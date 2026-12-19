"""LLM 客户端的重试/熔断/流式首块语义（MockTransport 驱动）。"""

import asyncio

import httpx
import pytest

from search_harness.llm import ChatCompletionsClient, Message
from search_harness.llm.recording import current_call_sink
from search_harness.runtime.resilience import (
    BreakerRegistry,
    CircuitOpenError,
    PermanentProviderError,
    TransientProviderError,
)


def ok_response(content="ok"):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )


class _AsyncBytes(httpx.AsyncByteStream):
    """异步字节流包装：0.28 起 AsyncByteStream 是基类，裸 async gen 不被接受。"""

    def __init__(self, gen):
        self._gen = gen

    def __aiter__(self):
        return self._gen.__aiter__()

    async def aclose(self):
        await self._gen.aclose()


def sse_response(chunks):
    """chunks: list of (str | exception)；异常项在流中抛出（模拟中途断流）。"""

    async def byte_stream():
        for item in chunks:
            if isinstance(item, BaseException):
                raise item
            yield item.encode()

    return httpx.Response(
        200,
        stream=_AsyncBytes(byte_stream()),
        headers={"content-type": "text/event-stream"},
    )


def make_client(handler, *, recorder=None, breaker_registry=None, model="deepseek-flash"):
    client = ChatCompletionsClient(
        api_key="test",
        base_url="http://test",
        transport=httpx.MockTransport(handler),
        recorder=recorder,
        breaker_registry=breaker_registry,
        model=model,
    )
    return client


def run(coro):
    return asyncio.run(coro)


async def collect_chunks(client, messages=None):
    parts = []
    async for chunk in client.chat_stream(messages=messages or [Message.user("hi")]):
        parts.append(chunk.content)
    return parts


# ---- 非流式 chat ----


def test_chat_retries_transient_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(500, json={"error": "boom"})
        return ok_response("最终答案")

    recorded = []

    async def record(body, data):
        recorded.append(data)

    client = make_client(handler, recorder=record)
    response = run(client.chat(messages=[Message.user("hi")]))
    run(client.close())

    assert response.content == "最终答案"
    assert len(calls) == 3
    # recorder/sink 只记最终成功的一次
    assert len(recorded) == 1
    assert recorded[0]["choices"][0]["message"]["content"] == "最终答案"


def test_chat_exhausted_retries_raise_transient():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, json={"error": "boom"})

    client = make_client(handler)
    with pytest.raises(TransientProviderError):
        run(client.chat(messages=[Message.user("hi")]))
    run(client.close())
    assert len(calls) == 3  # 首次 + 2 次重试


def test_chat_permanent_401_no_retry():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, json={"error": "bad key"})

    client = make_client(handler)
    with pytest.raises(PermanentProviderError) as info:
        run(client.chat(messages=[Message.user("hi")]))
    run(client.close())
    assert info.value.status_code == 401
    assert len(calls) == 1
    # 消息不含 URL
    assert "http://test" not in str(info.value)


def test_chat_malformed_json_permanent():
    client = make_client(lambda r: httpx.Response(200, text="not json"))
    with pytest.raises(PermanentProviderError):
        run(client.chat(messages=[Message.user("hi")]))
    run(client.close())


def test_chat_sink_records_success_once():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(500, json={})
        return ok_response()

    client = make_client(handler)
    token = current_call_sink.set([])
    try:
        run(client.chat(messages=[Message.user("hi")]))
        sink = current_call_sink.get()
        assert len(sink) == 1
        assert sink[0][1]["choices"][0]["message"]["content"] == "ok"
    finally:
        current_call_sink.reset(token)
    run(client.close())


def test_chat_circuit_open_skips_request():
    registry = BreakerRegistry(failure_threshold=1)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(500, json={})

    client = make_client(handler, breaker_registry=registry)
    with pytest.raises(TransientProviderError):
        run(client.chat(messages=[Message.user("hi")]))
    # 熔断已打开：第二次直接 CircuitOpenError，不再发请求
    with pytest.raises(CircuitOpenError):
        run(client.chat(messages=[Message.user("hi")]))
    run(client.close())
    assert len(calls) == 3  # 第一次逻辑请求的 3 次尝试


# ---- 流式 chat_stream ----


def test_stream_retries_before_first_chunk():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(500, json={"error": "boom"})
        return sse_response(
            ['data: {"choices":[{"delta":{"content":"流"}}]}\n\n', "data: [DONE]\n\n"]
        )

    recorded = []

    async def record(body, data):
        recorded.append(data)

    client = make_client(handler, recorder=record)
    parts = run(collect_chunks(client))
    run(client.close())

    assert parts == ["流"]  # 无重复输出
    assert len(calls) == 2
    assert len(recorded) == 1
    assert len(recorded[0]) == 1  # 只有最终尝试的 chunk 数据


def test_stream_no_retry_after_first_chunk_yielded():
    calls = []

    def handler(request):
        calls.append(1)
        return sse_response(
            [
                'data: {"choices":[{"delta":{"content":"第一"}}]}\n\n',
                httpx.ReadError("mid-stream disconnect"),
            ]
        )

    client = make_client(handler)
    with pytest.raises(TransientProviderError):
        run(collect_chunks(client))
    run(client.close())
    # 已 yield 过内容：不重试
    assert len(calls) == 1


def test_stream_parse_error_after_first_chunk_no_retry():
    calls = []

    def handler(request):
        calls.append(1)
        return sse_response(
            [
                'data: {"choices":[{"delta":{"content":"第一"}}]}\n\n',
                "data: not-json\n\n",
            ]
        )

    client = make_client(handler)
    with pytest.raises(PermanentProviderError):
        run(collect_chunks(client))
    run(client.close())
    assert len(calls) == 1


def test_stream_empty_done_is_success():
    client = make_client(lambda r: sse_response(["data: [DONE]\n\n"]))
    parts = run(collect_chunks(client))
    run(client.close())
    assert parts == []


def test_stream_cancelled_does_not_trip_breaker():
    registry = BreakerRegistry(failure_threshold=1)

    async def consume_and_cancel():
        client = make_client(
            lambda r: sse_response(
                ['data: {"choices":[{"delta":{"content":"x"}}]}\n\n', "data: [DONE]\n\n"]
            ),
            breaker_registry=registry,
        )
        # 不消费完：提前 aclose 触发 GeneratorExit
        gen = client.chat_stream(messages=[Message.user("hi")])
        await gen.__anext__()
        await gen.aclose()
        await client.close()

    run(consume_and_cancel())
    breaker = registry.breaker("llm:http://test:deepseek-flash")
    assert breaker.state == "closed"


# ---- review 修复回归：role-only 首块、半开槽释放、EOF 截断、metrics ----


def test_stream_role_only_first_chunk_still_retryable():
    # OpenAI/DeepSeek 兼容流的首块常是 role-only（content=""）：其后断流
    # 仍应可重试（未向调用方交付过任何内容）
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return sse_response(
                [
                    'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n',
                    httpx.ReadError("disconnect after role chunk"),
                ]
            )
        return sse_response(
            ['data: {"choices":[{"delta":{"content":"重试成功"}}]}\n\n', "data: [DONE]\n\n"]
        )

    client = make_client(handler)
    parts = run(collect_chunks(client))
    run(client.close())
    # 空块交付一次、重试内容交付一次：无重复输出；
    # 关键语义是 role-only 首块不关闭重试窗口（calls == 2）
    assert parts == ["", "重试成功"]
    assert len(calls) == 2


def test_stream_aclose_during_half_open_releases_probe():
    # 半开探测：消费首块后 aclose（GeneratorExit）→ finally 释放探测槽，
    # 熔断器不会永久卡在 half_open
    registry = BreakerRegistry(failure_threshold=1)
    breaker = registry.breaker("llm:http://test:deepseek-flash")
    breaker.record_failure()  # open
    breaker._opened_at = -100.0  # 冷却到期：下一个请求成为半开探测

    async def consume_and_cancel():
        client = make_client(
            lambda r: sse_response(
                ['data: {"choices":[{"delta":{"content":"x"}}]}\n\n', "data: [DONE]\n\n"]
            ),
            breaker_registry=registry,
        )
        # client 内部 _allow() 占半开探测槽；aclose 触发 GeneratorExit
        gen = client.chat_stream(messages=[Message.user("hi")])
        await gen.__anext__()
        await gen.aclose()
        await client.close()

    run(consume_and_cancel())

    # 探测槽已释放：后续请求仍可成为探测（否则永久 CircuitOpenError）
    assert breaker._half_open_inflight == 0
    assert breaker.allow() is True
    breaker.release()  # 清理 allow() 占用的槽，避免影响其他测试


def test_stream_eof_without_done_before_content_retries():
    # 代理干净关闭（EOF 无 [DONE]）且未交付任何内容：可重试
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return sse_response([])  # 空流直接 EOF
        return sse_response(
            ['data: {"choices":[{"delta":{"content":"救回来了"}}]}\n\n', "data: [DONE]\n\n"]
        )

    client = make_client(handler)
    parts = run(collect_chunks(client))
    run(client.close())
    assert parts == ["救回来了"]
    assert len(calls) == 2


def test_stream_eof_without_done_after_content_raises_transient():
    calls = []

    def handler(request):
        calls.append(1)
        return sse_response(['data: {"choices":[{"delta":{"content":"半截"}}]}\n\n'])

    client = make_client(handler)
    with pytest.raises(TransientProviderError):
        run(collect_chunks(client))
    run(client.close())
    assert len(calls) == 1  # 已交付内容：不重试


def test_stream_metrics_include_gauge_and_duration():
    from search_harness.runtime import metrics

    registry = BreakerRegistry(failure_threshold=1)

    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    client = make_client(handler, breaker_registry=registry)
    with pytest.raises(TransientProviderError):
        run(collect_chunks(client))
    run(client.close())

    rendered = metrics.registry().render()
    # 流式路径与非流式对账：gauge 与 duration 都要出现
    assert 'search_harness_circuit_breaker_state{provider="llm:deepseek-flash"} 2' in rendered
    assert "search_harness_provider_duration_seconds" in rendered
    assert 'search_harness_provider_requests_total{outcome="error",provider="llm:deepseek-flash"}' in rendered


def test_stream_circuit_open_message_has_no_base_url():
    registry = BreakerRegistry(failure_threshold=1)
    client = make_client(lambda r: httpx.Response(500, json={}), breaker_registry=registry)
    with pytest.raises(TransientProviderError):
        run(collect_chunks(client))
    with pytest.raises(CircuitOpenError) as info:
        run(collect_chunks(client))
    run(client.close())
    assert "http://test" not in str(info.value)
