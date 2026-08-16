from search_harness.engines.schemas import SearchPayload, SearchResult


class BaseSearchEngine:
    async def search(self, payload: SearchPayload) -> list[SearchResult]:
        raise NotImplementedError
