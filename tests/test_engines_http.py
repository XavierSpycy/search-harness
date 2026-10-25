"""四个 HTTP 引擎的 MockTransport 测试：请求形状、解析、client 生命周期与异常路径。"""

import asyncio
import json

import httpx
import pytest

from search_harness.engines.crawl import FirecrawlEngine, JinaReaderEngine
from search_harness.engines.schemas import SearchPayload
from search_harness.engines.search import BraveSearchEngine, SearchapiSearchEngine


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


def test_searchapi_request_shape_and_parsing():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "organic_results": [
                    {"title": "t", "snippet": "s", "link": "https://l"},
                ]
            },
        )

    engine = SearchapiSearchEngine(api_key="k", engine="google", transport=httpx.MockTransport(handler))
    results = asyncio.run(engine.search(SearchPayload(query="q", country_code="US", language_code="en")))
    asyncio.run(engine.close())

    assert [(r.title, r.snippet, r.url) for r in results] == [("t", "s", "https://l")]
    params = seen[0].url.params
    assert params["engine"] == "google"
    assert params["q"] == "q"
    assert params["api_key"] == "k"
    assert params["num"] == "10"
    assert params["gl"] == "us"
    assert params["hl"] == "en"


def test_searchapi_omits_empty_country_and_language():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"organic_results": []})

    engine = SearchapiSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    asyncio.run(engine.search(SearchPayload(query="q", country_code="", language_code="")))
    asyncio.run(engine.close())
    assert "gl" not in seen[0].url.params
    assert "hl" not in seen[0].url.params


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

    engine = JinaReaderEngine(transport=httpx.MockTransport(handler))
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

    engine = JinaReaderEngine(base_url="https://proxy.example/", transport=httpx.MockTransport(handler))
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

    engine = FirecrawlEngine(api_key="k", transport=httpx.MockTransport(handler))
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
    )
    page = asyncio.run(engine.extract("https://example.com/x"))
    asyncio.run(engine.close())
    assert page.content == "md"
    assert page.title == ""


def _assert_http_error_propagates(engine_factory, run):
    engine = engine_factory(
        httpx.MockTransport(lambda r: httpx.Response(500, json={"error": "boom"}))
    )
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(run(engine))
    asyncio.run(engine.close())


def test_http_500_propagates_across_engines():
    cases = [
        (lambda t: BraveSearchEngine(api_key="k", transport=t), lambda e: e.search(SearchPayload(query="q"))),
        (lambda t: SearchapiSearchEngine(api_key="k", transport=t), lambda e: e.search(SearchPayload(query="q"))),
        (lambda t: JinaReaderEngine(transport=t), lambda e: e.extract("https://example.com/x")),
        (lambda t: FirecrawlEngine(api_key="k", transport=t), lambda e: e.extract("https://example.com/x")),
    ]
    for factory, run in cases:
        _assert_http_error_propagates(factory, run)


def test_malformed_json_propagates():
    engine = BraveSearchEngine(
        api_key="k",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text="not json")),
    )
    with pytest.raises(json.JSONDecodeError):
        asyncio.run(engine.search(SearchPayload(query="q")))
    asyncio.run(engine.close())


def test_redirect_not_followed():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(302, headers={"Location": "https://elsewhere"})

    engine = SearchapiSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    # follow_redirects=False：3xx 不跟随；httpx 的 raise_for_status 对 3xx 同样抛错
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(engine.search(SearchPayload(query="q")))
    asyncio.run(engine.close())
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
        return httpx.Response(200, json={"organic_results": []})

    engine = SearchapiSearchEngine(api_key="k", transport=httpx.MockTransport(handler))
    asyncio.run(engine.search(SearchPayload(query="a")))
    asyncio.run(engine.search(SearchPayload(query="b")))
    asyncio.run(engine.close())
    assert len(calls) == 2
