from typing import Optional

import httpx

from search_harness.engines.schemas import SearchPayload, SearchResult
from search_harness.engines.search.base import BaseSearchEngine
from search_harness.resilience import BreakerRegistry, RetryPolicy


class SearchapiSearchEngine(BaseSearchEngine):
    def __init__(
        self,
        api_key: str,
        engine: str = "google_light",
        *,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_policy: Optional[RetryPolicy] = None,
        breaker_registry: Optional[BreakerRegistry] = None,
    ):
        self._api_key = api_key
        self._engine = engine
        self._base_url = "https://www.searchapi.io/api/v1/search"
        super().__init__(
            retry_policy=retry_policy,
            breaker_registry=breaker_registry,
            breaker_key=f"{type(self).__name__}:{self._base_url}",
        )
        # 长生命周期 client：复用连接池，可注入 MockTransport 供测试与重试/熔断
        self._client = httpx.AsyncClient(
            timeout=timeout, transport=transport, follow_redirects=False
        )

    async def _search(self, payload: SearchPayload) -> list[SearchResult]:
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

        response = await self._client.get(self._base_url, params=params)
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

    async def close(self) -> None:
        await self._client.aclose()
