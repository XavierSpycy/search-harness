from typing import Optional

import httpx

from search_harness.engines.schemas import SearchPayload, SearchResult
from search_harness.engines.search.base import BaseSearchEngine
from search_harness.runtime.resilience import BreakerRegistry, RetryPolicy


class BraveSearchEngine(BaseSearchEngine):
    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_policy: Optional[RetryPolicy] = None,
        breaker_registry: Optional[BreakerRegistry] = None,
    ):
        self._api_key = api_key
        self._base_url = "https://api.search.brave.com/res/v1/web/search"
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
            "q": payload.query,
            "count": payload.max_results,
            "country": payload.country_code,
            "search_lang": payload.language_code,
        }
        if payload.freshness != "all":
            params["freshness"] = payload.freshness

        response = await self._client.get(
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

    async def close(self) -> None:
        await self._client.aclose()
