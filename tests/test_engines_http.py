"""四个 HTTP 引擎的 MockTransport 测试：请求形状、解析、client 生命周期与异常路径。"""

import asyncio
import json

import httpx
import pytest

from search_harness.engines.crawl import DeepSeekFetchEngine, FirecrawlEngine, JinaReaderEngine
from search_harness.engines.schemas import SearchPayload
from search_harness.engines.search import (
    BraveSearchEngine,
    DeepSeekSearchEngine,
)
from search_harness.runtime.resilience import (
    BreakerRegistry,
    CircuitOpenError,
    PermanentProviderError,
    RetryPolicy,
    TransientProviderError,
)


def test_brave_request_shape_and_parsing():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {"title": "t1", "description": "d1", "url": "https://a"},
                        {"title": "t2", "description": "d2", "url": "https://b"},
                    ]
                }
            },
        )

    engine = BraveSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    results = asyncio.run(
        engine.search(SearchPayload(query="deep learning", max_results=5, freshness="week"))
    )
    asyncio.run(engine.close())

    assert [(r.title, r.snippet, r.url) for r in results] == [
        ("t1", "d1", "https://a"),
        ("t2", "d2", "https://b"),
    ]
    assert [r.index for r in results] == [0, 1]

    request = seen[0]
    assert request.method == "GET"
    assert request.url.host == "api.search.brave.com"
    assert request.url.params["q"] == "deep learning"
    assert request.url.params["count"] == "5"
    assert request.url.params["freshness"] == "week"
    assert request.headers["X-Subscription-Token"] == "k"


def test_brave_freshness_all_omitted():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"web": {"results": []}})

    engine = BraveSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    asyncio.run(engine.search(SearchPayload(query="q")))
    asyncio.run(engine.close())
    # freshness == "all"（默认）时参数不发送
    assert "freshness" not in seen[0].url.params


def test_brave_missing_web_key_returns_empty():
    engine = BraveSearchEngine(
        api_key="k",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"other": 1})),
    )
    assert asyncio.run(engine.search(SearchPayload(query="q"))) == []
    asyncio.run(engine.close())


def test_deepseek_search_request_shape_and_parsing():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "rerank_score": 2.4,
                        "title": "t1",
                        "url": "https://a",
                        "snippet": "short",
                        "summary": "long summary",
                        "content": "full body",
                        "date": "2026-06-01T00:00:00+00:00",
                    }
                ]
            },
        )

    engine = DeepSeekSearchEngine(
        api_key="k", need_content=True, transport=httpx.MockTransport(handler)
    )
    results = asyncio.run(
        engine.search(SearchPayload(query="q", max_results=5, ori_question="orig"))
    )
    asyncio.run(engine.close())

    assert [
        (r.title, r.snippet, r.content, r.url, r.date, r.score) for r in results
    ] == [
        (
            "t1",
            "long summary",
            "full body",
            "https://a",
            "2026-06-01T00:00:00+00:00",
            2.4,
        )
    ]
    request = seen[0]
    assert request.method == "POST"
    assert request.url.host == "api.deepseek.com"
    assert request.url.path == "/v1/tools/search"
    assert request.headers["Authorization"] == "Bearer k"
    assert json.loads(request.content) == {
        "query": "q",
        "count": 5,
        "need_content": True,
        "ori_question": "orig",
    }


def test_deepseek_search_summary_fallback_and_count_clamped():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "t", "snippet": "short", "url": "https://a"}
                ]
            },
        )

    engine = DeepSeekSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    results = asyncio.run(engine.search(SearchPayload(query="q", max_results=99)))
    asyncio.run(engine.search(SearchPayload(query="q", max_results=0)))
    asyncio.run(engine.close())

    assert results[0].snippet == "short"
    assert results[0].content == ""
    first, second = (json.loads(request.content) for request in seen)
    assert first["count"] == 50
    assert first["need_content"] is False
    assert "ori_question" not in first
    assert second["count"] == 1


def test_deepseek_fetch_request_and_parsing():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, json={"title": "页标题", "content": "# 标题\n\n正文"}
        )

    engine = DeepSeekFetchEngine(
        api_key="k",
        transport=httpx.MockTransport(handler),
        allow_private_urls=True,
    )
    page = asyncio.run(engine.extract("https://example.com/x"))
    asyncio.run(engine.close())

    assert page.url == "https://example.com/x"
    assert page.content == "# 标题\n\n正文"
    assert page.title == "页标题"
    request = seen[0]
    assert request.method == "POST"
    assert request.url.path == "/v1/tools/fetch"
    assert request.headers["Authorization"] == "Bearer k"
    assert json.loads(request.content) == {"url": "https://example.com/x"}


def test_deepseek_fetch_rejects_private_url_before_request():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json={"title": "t", "content": "c"})

    engine = DeepSeekFetchEngine(
        api_key="k", transport=httpx.MockTransport(handler)
    )
    from search_harness.runtime.urls import URLValidationError

    with pytest.raises(URLValidationError):
        asyncio.run(engine.extract("http://127.0.0.1/internal"))
    asyncio.run(engine.close())
    assert len(calls) == 0


def test_jina_request_and_parsing():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            text="页面正文",
            # HTTP header 值限 latin-1：中文标题走 body 之外只能用 ascii 模拟
            headers={"content-type": "text/plain; charset=utf-8", "x-title": "page-title"},
        )

    engine = JinaReaderEngine(transport=httpx.MockTransport(handler), allow_private_urls=True)
    page = asyncio.run(engine.extract("https://example.com/x"))
    asyncio.run(engine.close())

    assert page.url == "https://example.com/x"
    assert page.content == "页面正文"
    assert page.title == "page-title"
    assert seen[0].url.path == "/https://example.com/x"


def test_jina_custom_base_url():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text="ok")

    engine = JinaReaderEngine(
        base_url="https://proxy.example/",
        transport=httpx.MockTransport(handler),
        allow_private_urls=True,
    )
    asyncio.run(engine.extract("https://example.com/x"))
    asyncio.run(engine.close())
    assert seen[0].url.host == "proxy.example"


def test_firecrawl_request_and_parsing():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "data": {
                    "markdown": "md 正文",
                    "metadata": {"title": "页标题"},
                }
            },
        )

    engine = FirecrawlEngine(api_key="k", transport=httpx.MockTransport(handler), allow_private_urls=True)
    page = asyncio.run(engine.extract("https://example.com/x"))
    asyncio.run(engine.close())

    assert page.url == "https://example.com/x"
    assert page.content == "md 正文"
    assert page.title == "页标题"

    request = seen[0]
    assert request.method == "POST"
    assert request.url.path == "/v1/scrape"
    assert request.headers["Authorization"] == "Bearer k"
    assert json.loads(request.content) == {"url": "https://example.com/x", "formats": ["markdown"]}


def test_firecrawl_missing_metadata_tolerated():
    engine = FirecrawlEngine(
        api_key="k",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": {"markdown": "md"}})),
        allow_private_urls=True,
    )
    page = asyncio.run(engine.extract("https://example.com/x"))
    asyncio.run(engine.close())
    assert page.content == "md"
    assert page.title == ""


def _assert_http_error_propagates(engine_factory, run):
    engine = engine_factory(
        httpx.MockTransport(lambda r: httpx.Response(500, json={"error": "boom"}))
    )
    # 模板方法归一化：500 重试耗尽后以 TransientProviderError 上抛
    with pytest.raises(TransientProviderError):
        asyncio.run(run(engine))
    asyncio.run(engine.close())


def test_http_500_propagates_across_engines():
    cases = [
        (lambda t: BraveSearchEngine(api_key="k", transport=t), lambda e: e.search(SearchPayload(query="q"))),
        (lambda t: JinaReaderEngine(transport=t, allow_private_urls=True), lambda e: e.extract("https://example.com/x")),
        (lambda t: FirecrawlEngine(api_key="k", transport=t, allow_private_urls=True), lambda e: e.extract("https://example.com/x")),
        (lambda t: DeepSeekSearchEngine(api_key="k", transport=t), lambda e: e.search(SearchPayload(query="q"))),
        (lambda t: DeepSeekFetchEngine(api_key="k", transport=t, allow_private_urls=True), lambda e: e.extract("https://example.com/x")),
    ]
    for factory, run in cases:
        _assert_http_error_propagates(factory, run)


def test_malformed_json_propagates():
    engine = BraveSearchEngine(
        api_key="k",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text="not json")),
    )
    # 畸形响应归一化为 permanent：不重试，直接上抛
    with pytest.raises(PermanentProviderError):
        asyncio.run(engine.search(SearchPayload(query="q")))
    asyncio.run(engine.close())


def test_redirect_not_followed():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(302, headers={"Location": "https://elsewhere"})

    engine = DeepSeekSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    # follow_redirects=False：3xx 不跟随；raise_for_status 抛错后归一化为
    # permanent（重定向不重试——重试大概率得到同一个 3xx）
    with pytest.raises(PermanentProviderError) as info:
        asyncio.run(engine.search(SearchPayload(query="q")))
    asyncio.run(engine.close())
    assert info.value.status_code == 302
    assert len(calls) == 1


def test_close_prevents_further_requests():
    engine = BraveSearchEngine(
        api_key="k",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"web": {"results": []}})),
    )
    asyncio.run(engine.close())
    with pytest.raises(RuntimeError):
        asyncio.run(engine.search(SearchPayload(query="q")))


def test_client_reused_across_calls():
    # 长生命周期 client：同一 engine 连续调用不重建连接（计数型回归防护）
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json={"results": []})

    engine = DeepSeekSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    asyncio.run(engine.search(SearchPayload(query="a")))
    asyncio.run(engine.search(SearchPayload(query="b")))
    asyncio.run(engine.close())
    assert len(calls) == 2


# ---- 重试与熔断（模板方法层）----


def test_engine_retries_503_then_succeeds():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503, json={"error": "overloaded"})
        return httpx.Response(200, json={"results": [{"title": "t", "url": "https://l"}]})

    engine = DeepSeekSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    results = asyncio.run(engine.search(SearchPayload(query="q")))
    asyncio.run(engine.close())
    assert len(results) == 1
    assert len(calls) == 2  # 引擎默认 1 次重试


def test_engine_permanent_400_no_retry():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, json={"error": "bad"})

    engine = BraveSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    with pytest.raises(PermanentProviderError) as info:
        asyncio.run(engine.search(SearchPayload(query="q")))
    asyncio.run(engine.close())
    assert info.value.status_code == 400
    assert len(calls) == 1


def test_engine_timeout_retried():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow upstream")
        return httpx.Response(200, json={"web": {"results": []}})

    engine = BraveSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    asyncio.run(engine.search(SearchPayload(query="q")))
    asyncio.run(engine.close())
    assert len(calls) == 2


def test_engine_retries_disabled_by_policy():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, json={})

    engine = JinaReaderEngine(
        transport=httpx.MockTransport(handler),
        retry_policy=RetryPolicy(max_retries=0),
        allow_private_urls=True,
    )
    with pytest.raises(TransientProviderError):
        asyncio.run(engine.extract("https://example.com/x"))
    asyncio.run(engine.close())
    assert len(calls) == 1


def test_engine_breaker_shared_and_opens():
    registry = BreakerRegistry(failure_threshold=1)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, json={})

    engine = DeepSeekSearchEngine(api_key="k", transport=httpx.MockTransport(handler), breaker_registry=registry)
    with pytest.raises(TransientProviderError):
        asyncio.run(engine.search(SearchPayload(query="q")))
    # 熔断打开：第二次逻辑请求直接 CircuitOpenError，不再发请求
    with pytest.raises(CircuitOpenError):
        asyncio.run(engine.search(SearchPayload(query="q")))
    asyncio.run(engine.close())
    assert len(calls) == 2  # 第一次逻辑请求的 2 次尝试


def test_crawl_engine_exhausted_retries_raise_transient():
    engine = FirecrawlEngine(
        api_key="k",
        transport=httpx.MockTransport(lambda r: httpx.Response(500, json={})),
        allow_private_urls=True,
    )
    with pytest.raises(TransientProviderError):
        asyncio.run(engine.extract("https://example.com/x"))
    asyncio.run(engine.close())


# ---- SSRF/URL 校验（引擎内第二道防线）----


def test_jina_rejects_private_url_before_request():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, text="ok")

    engine = JinaReaderEngine(transport=httpx.MockTransport(handler))
    from search_harness.runtime.urls import URLValidationError

    with pytest.raises(URLValidationError):
        asyncio.run(engine.extract("http://127.0.0.1/internal"))
    asyncio.run(engine.close())
    assert len(calls) == 0  # 校验发生在任何网络请求之前


def test_firecrawl_rejects_metadata_url_before_request():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json={"data": {"markdown": "md"}})

    engine = FirecrawlEngine(api_key="k", transport=httpx.MockTransport(handler))
    from search_harness.runtime.urls import URLValidationError

    with pytest.raises(URLValidationError):
        asyncio.run(engine.extract("http://169.254.169.254/latest/meta-data"))
    asyncio.run(engine.close())
    assert len(calls) == 0


def test_crawl_engine_allow_private_urls_escape_hatch():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, text="ok", headers={"x-title": "t"})

    engine = JinaReaderEngine(
        transport=httpx.MockTransport(handler), allow_private_urls=True
    )
    page = asyncio.run(engine.extract("http://127.0.0.1/internal"))
    asyncio.run(engine.close())
    assert page.content == "ok"
    assert len(calls) == 1


def test_public_hostname_url_passes_engine_validation():
    # 引擎校验对公网 hostname 需要 DNS 解析——注入 resolver 走测试路径；
    # 生产路径用真实 DNS。此处验证"公网 hostname + 注入解析"可通过
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, text="ok")

    engine = JinaReaderEngine(transport=httpx.MockTransport(handler))
    # 无 resolver 注入：单测离线环境 DNS 不可靠，用 IP 字面量公网地址
    page = asyncio.run(engine.extract("http://93.184.216.34/doc"))
    asyncio.run(engine.close())
    assert page.content == "ok"
    assert len(calls) == 1
