import asyncio

from search_harness.engines import PageContent, SearchResult
from search_harness.engines.crawl import BaseCrawlEngine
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


def test_results_accumulate_with_reindex():
    node = SearchNode(OneResultEngine())
    payload = asyncio.run(node.forward({"query": "a"}))
    payload = asyncio.run(node.forward({"query": "b", **payload}))
    assert len(payload["results"]) == 2
    assert [r.index for r in payload["results"]] == [0, 1]


def test_fetch_dedup_and_failure_count():
    payload = {
        "fetch_indices": [0, 1],
        "results": [
            SearchResult(index=0, title="a", url="http://a"),
            SearchResult(index=1, title="b", url="http://b"),
        ],
    }
    out = asyncio.run(FetchNode(GoodCrawl()).forward(payload))
    assert len(out["pages"]) == 2
    assert out["fetch_failed"] == 0
    assert out["fetched_indices"] == [0, 1]

    out = asyncio.run(FetchNode(GoodCrawl()).forward({
        "fetch_indices": [0],
        "results": out["results"],
        "fetched_indices": out["fetched_indices"],
        "pages": out["pages"],
    }))
    assert len(out["pages"]) == 2, "dedup: index 0 不应重复抓取"

    out = asyncio.run(FetchNode(RaisingCrawl()).forward({
        "fetch_indices": [1],
        "results": out["results"],
        "fetched_indices": [0],
        "pages": out["pages"],
    }))
    assert out["fetch_failed"] == 1
