import httpx

from search_harness.engines.search.base import BaseSearchEngine
from search_harness.engines.schemas import SearchPayload, SearchResult


class BraveSearchEngine(BaseSearchEngine):
    def __init__(self, api_key: str):
        self._api_key = api_key
        self._base_url = "https://api.search.brave.com/res/v1/web/search"

    async def search(self, payload: SearchPayload) -> list[SearchResult]:
        params = {
            "q": payload.query,
            "count": payload.max_results,
            "country": payload.country_code,
            "search_lang": payload.language_code,
        }
        if payload.freshness != "all":
            params["freshness"] = payload.freshness

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                self._base_url,
                params=params,
                headers={"X-Subscription-Token": self._api_key},
            )
            response.raise_for_status()
            data = response.json()

        results = []
        for item in data.get("web", {}).get("results", []):
            results.append(
                SearchResult(
                    index=len(results),
                    title=item.get("title", ""),
                    snippet=item.get("description", ""),
                    url=item.get("url", ""),
                )
            )
        return results
