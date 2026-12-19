import asyncio

import httpx
import pytest

from search_harness.engines import PageContent, SearchResult
from search_harness.engines.crawl import BaseCrawlEngine
from search_harness.engines.schemas import SearchPayload
from search_harness.engines.search import BaseSearchEngine
from search_harness.nodes import FetchNode, SearchNode


class RaisingEngine(BaseSearchEngine):
    def __init__(self):
        super().__init__()

    async def _search(self, payload):
        raise RuntimeError("invalid api key")


class EmptyEngine(BaseSearchEngine):
    async def _search(self, payload):
        return []


class OneResultEngine(BaseSearchEngine):
    async def _search(self, payload):
        return [SearchResult(index=0, title="t", snippet="s", url=f"http://x/{payload.query}")]


class RecordingEngine(BaseSearchEngine):
    def __init__(self):
        super().__init__()
        self.payloads = []

    async def _search(self, payload):
        self.payloads.append(payload)
        return []


class RaisingCrawl(BaseCrawlEngine):
    async def _extract(self, url):
        raise RuntimeError("boom")


class GoodCrawl(BaseCrawlEngine):
    async def _extract(self, url):
        return PageContent(url=url, content=f"content of {url}")


def test_search_error_captured():
    payload = asyncio.run(SearchNode(RaisingEngine()).forward({"query": "x"}))
    assert payload["search_error"] == "invalid api key"
    assert payload["search_empty"] is True
    assert payload["search_failed_count"] == 1
    assert payload["results"] == []


def test_search_empty_flagged():
    payload = asyncio.run(SearchNode(EmptyEngine()).forward({"query": "x"}))
    assert payload["search_error"] is None
    assert payload["search_empty"] is True
    assert payload["search_failed_count"] == 1


def test_failed_count_resets_on_success():
    node = SearchNode(OneResultEngine())
    payload = asyncio.run(node.forward({"query": "a", "search_failed_count": 3}))
    assert payload["search_failed_count"] == 0
    assert payload["search_empty"] is False
    assert len(payload["results"]) == 1


def test_search_passes_query_and_ori_question():
    engine = RecordingEngine()
    asyncio.run(
        SearchNode(engine).forward({"query": "原问题", "rewritten_query": "关键词"})
    )
    assert engine.payloads[0].query == "关键词"
    assert engine.payloads[0].ori_question == "原问题"


def test_results_accumulate_with_reindex():
    node = SearchNode(OneResultEngine())
    payload = asyncio.run(node.forward({"query": "a"}))
    payload = asyncio.run(node.forward({"query": "b", **payload}))
    assert len(payload["results"]) == 2
    assert [r.index for r in payload["results"]] == [0, 1]


def test_fetch_dedup_and_failure_count():
    # fake 测试 URL（http://a 等）非公网域名：显式 allow_private_urls
    payload = {
        "fetch_indices": [0, 1],
        "results": [
            SearchResult(index=0, title="a", url="http://a"),
            SearchResult(index=1, title="b", url="http://b"),
        ],
    }
    out = asyncio.run(FetchNode(GoodCrawl(), allow_private_urls=True).forward(payload))
    assert len(out["pages"]) == 2
    assert out["fetch_failed"] == 0
    assert out["fetched_indices"] == [0, 1]

    out = asyncio.run(FetchNode(GoodCrawl(), allow_private_urls=True).forward({
        "fetch_indices": [0],
        "results": out["results"],
        "fetched_indices": out["fetched_indices"],
        "pages": out["pages"],
    }))
    assert len(out["pages"]) == 2, "dedup: index 0 不应重复抓取"

    out = asyncio.run(FetchNode(RaisingCrawl(), allow_private_urls=True).forward({
        "fetch_indices": [1],
        "results": out["results"],
        "fetched_indices": [0],
        "pages": out["pages"],
    }))
    assert out["fetch_failed"] == 1


def test_fetch_filters_invalid_indices():
    results = [
        SearchResult(index=0, title="a", url="http://a"),
        SearchResult(index=1, title="b", url="http://b"),
        SearchResult(index=2, title="c", url=""),  # 空 URL
    ]
    out = asyncio.run(
        FetchNode(GoodCrawl(), allow_private_urls=True).forward(
            {
                "fetch_indices": [0, "1", -1, 99, True, 2, 0],  # 混合非法索引
                "results": results,
            }
        )
    )
    # 字符串/负数/越界/布尔/空 URL 被过滤；重复 0 同轮保序去重
    # （防模型放大付费抓取）
    assert out["fetched_indices"] == [0]
    assert len(out["pages"]) == 1


def test_fetch_rejects_private_url_by_default():
    class CountingCrawl(BaseCrawlEngine):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def _extract(self, url):
            self.calls += 1
            return PageContent(url=url, content="x")

    crawl = CountingCrawl()
    out = asyncio.run(
        FetchNode(crawl).forward(
            {
                "fetch_indices": [0],
                "results": [SearchResult(index=0, title="x", url="http://127.0.0.1/admin")],
            }
        )
    )
    assert crawl.calls == 0  # 校验发生在引擎调用前
    assert out["fetch_failed"] == 1
    assert out["fetch_error"]
    assert "非公网" in out["fetch_error"]


def test_fetch_concurrency_capped():
    class SlowCrawl(BaseCrawlEngine):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.peak = 0

        async def _extract(self, url):
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0.1)
            self.active -= 1
            return PageContent(url=url, content="x")

    crawl = SlowCrawl()
    results = [SearchResult(index=i, title="t", url=f"http://a/{i}") for i in range(8)]
    out = asyncio.run(
        FetchNode(crawl, max_concurrency=3, allow_private_urls=True).forward(
            {"fetch_indices": list(range(8)), "results": results}
        )
    )
    assert len(out["pages"]) == 8
    assert crawl.peak <= 3, f"并发峰值 {crawl.peak} 超过上限 3"
    assert crawl.peak == 3  # 8 个任务上限 3：应打满


def test_fetch_indices_not_list_does_not_crash():
    out = asyncio.run(
        FetchNode(GoodCrawl(), allow_private_urls=True).forward(
            {"fetch_indices": None, "results": []}
        )
    )
    assert out["pages"] == []
    assert out["fetch_failed"] == 0
    out = asyncio.run(
        FetchNode(GoodCrawl(), allow_private_urls=True).forward(
            {"fetch_indices": 3, "results": []}
        )
    )
    assert out["fetch_failed"] == 0


def test_fetch_max_concurrency_must_be_positive():
    with pytest.raises(ValueError):
        FetchNode(GoodCrawl(), max_concurrency=0)


def test_fetch_dict_result_elements_normalized():
    # trace 反序列化回退成 dict 的 results 元素：按 .get 归一化不崩溃
    out = asyncio.run(
        FetchNode(GoodCrawl(), allow_private_urls=True).forward(
            {
                "fetch_indices": [0],
                "results": [{"index": 0, "url": "http://a"}],
            }
        )
    )
    assert len(out["pages"]) == 1
    assert out["pages"][0].url == "http://a"


def test_fetch_round_cap_prevents_amplification():
    results = [SearchResult(index=i, title="t", url=f"http://a/{i}") for i in range(30)]
    out = asyncio.run(
        FetchNode(GoodCrawl(), allow_private_urls=True).forward(
            {"fetch_indices": list(range(30)), "results": results}
        )
    )
    assert len(out["fetched_indices"]) == 20  # 单轮上限


def test_fetch_no_network_engine_skips_url_validation():
    # MeiliCrawlEngine 等无网络引擎：合成 URL（NXDOMAIN）不做 DNS 校验，
    # 离线训练/评测环境可用
    from search_harness.engines.crawl.meilisearch import MeiliCrawlEngine
    from search_harness.engines.search.meilisearch import MeiliSearchEngine

    search = MeiliSearchEngine(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "url": "https://data.storage.net/entries/x",
                            "title": "t",
                            "content": "正文",
                        }
                    ]
                },
            )
        )
    )
    # 先 search 填充内存缓存（access 只读缓存）
    results = asyncio.run(search.search(SearchPayload(query="x")))
    crawl = MeiliCrawlEngine(search)
    out = asyncio.run(
        FetchNode(crawl).forward({"fetch_indices": [0], "results": results})
    )
    # 合成 URL 不解析 DNS：直接走内存缓存
    assert len(out["pages"]) == 1
    assert out["pages"][0].content == "正文"
    asyncio.run(search.close())
