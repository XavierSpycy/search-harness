from search_harness.engines.schemas import SearchPayload, SearchResult
from search_harness.engines.search.base import BaseSearchEngine


class MockSearchEngine(BaseSearchEngine):
    async def _search(self, payload: SearchPayload) -> list[SearchResult]:
        return [
            SearchResult(
                index=0,
                title=f"Mock result for: {payload.query}",
                snippet="This is a mock search result used when no real search API key is configured.",
                url="https://example.com/mock",
                score=0.9,
            ),
        ]
