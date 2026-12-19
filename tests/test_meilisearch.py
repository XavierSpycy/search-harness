import asyncio
import json

import httpx

from search_harness.engines.crawl.meilisearch import MeiliCrawlEngine
from search_harness.engines.schemas import SearchPayload
from search_harness.engines.search.meilisearch import MeiliSearchEngine

HITS = [
    {
        "id": 1,
        "url": "https://data.storage.net/entries/Machine_Learning",
        "title": "Machine Learning",
        "abstract": "Machine learning is a field...",
        "content": "Machine learning is a field of study. Full text.",
    },
    {
        "id": 2,
        "url": "https://data.storage.net/entries/Neural_Network",
        "title": "Neural Network",
        "abstract": "Neural networks are models...",
        "content": "Neural networks are models of computation.",
    },
]


def make_engine(hits=HITS):
    """Engine backed by a MockTransport; records every request body sent."""
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"hits": hits})

    engine = MeiliSearchEngine(transport=httpx.MockTransport(handler))
    return engine, calls


def test_search_populates_access_cache():
    engine, calls = make_engine()
    results = asyncio.run(engine.search(SearchPayload(query="machine learning")))
    assert len(results) == 2
    assert calls == [{"q": "machine learning", "limit": 10}]

    # access is served from the client-side cache, no extra server round-trip
    assert asyncio.run(engine.access(HITS[0]["url"])) == HITS[0]["content"]
    assert asyncio.run(engine.access(HITS[1]["url"])) == HITS[1]["content"]
    assert len(calls) == 1


def test_search_result_fields():
    engine, _ = make_engine()
    results = asyncio.run(engine.search(SearchPayload(query="machine learning")))
    assert results[0].url == HITS[0]["url"]
    assert results[0].title == HITS[0]["title"]
    assert results[0].snippet == HITS[0]["abstract"]
    assert results[0].content == HITS[0]["content"]


def test_access_without_search_makes_no_request():
    engine, calls = make_engine()
    assert asyncio.run(engine.access(HITS[0]["url"])) == ""
    assert calls == []


def test_access_miss_returns_empty():
    engine, calls = make_engine()
    asyncio.run(engine.search(SearchPayload(query="machine learning")))
    assert asyncio.run(engine.access("https://unseen.example.com/x")) == ""
    assert len(calls) == 1


def test_no_filter_query_ever_sent():
    # regression: access used to send `filter: url = '...'` which requires
    # filterableAttributes on the index and 400s when it is not configured
    engine, calls = make_engine()
    asyncio.run(engine.search(SearchPayload(query="machine learning")))
    asyncio.run(engine.access(HITS[0]["url"]))
    for body in calls:
        assert "filter" not in body


def test_search_skips_blank_query():
    engine, calls = make_engine()
    assert asyncio.run(engine.search(SearchPayload(query="   "))) == []
    assert calls == []


def test_crawl_chain_serves_full_content_from_cache():
    engine, calls = make_engine()
    asyncio.run(engine.search(SearchPayload(query="machine learning")))
    crawl = MeiliCrawlEngine(engine)
    page = asyncio.run(crawl.extract(HITS[0]["url"]))
    assert page.url == HITS[0]["url"]
    assert page.content == HITS[0]["content"]
    assert page.title == "Machine Learning"
    assert len(calls) == 1


def test_crawl_chain_cache_miss_returns_empty_page():
    engine, calls = make_engine()
    crawl = MeiliCrawlEngine(engine)
    page = asyncio.run(crawl.extract("https://unseen.example.com/x"))
    assert page.url == "https://unseen.example.com/x"
    assert page.content == ""
    assert page.title == ""
    assert calls == []
