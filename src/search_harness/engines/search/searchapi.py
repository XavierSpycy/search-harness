import httpx

from search_harness.engines.search.base import BaseSearchEngine
from search_harness.engines.schemas import SearchPayload, SearchResult


class SearchapiSearchEngine(BaseSearchEngine):
    def __init__(self, api_key: str, engine: str = "google_light"):
        self._api_key = api_key
        self._engine = engine
        self._base_url = "https://www.searchapi.io/api/v1/search"

    async def search(self, payload: SearchPayload) -> list[SearchResult]:
        params = {
            "engine": self._engine,
            "q": payload.query,
            "api_key": self._api_key,
            "num": payload.max_results,
        }
        if payload.country_code:
            params["gl"] = payload.country_code.lower()
        if payload.language_code:
            params["hl"] = payload.language_code

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(self._base_url, params=params)
            response.raise_for_status()
            data = response.json()

        results = []
        for item in data.get("organic_results", []):
            results.append(
                SearchResult(
                    index=len(results),
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                    url=item.get("link", ""),
                )
            )
        return results
