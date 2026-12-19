from typing import Optional

import httpx

from search_harness.engines.schemas import SearchPayload, SearchResult
from search_harness.engines.search.base import BaseSearchEngine
from search_harness.runtime.resilience import BreakerRegistry, RetryPolicy


class MeiliSearchEngine(BaseSearchEngine):
    """Search a local Meilisearch instance (SearchGym synthetic corpus).

    The SearchGym training environment runs Meilisearch with a
    ``wiki`` index holding the Mini-Wiki corpus; results carry an
    ``abstract`` (snippet) and a synthetic ``url`` used by the
    <access> action for full-document retrieval.

    ``access`` mirrors the reference SearchGym client: ``search`` stores
    ``url -> content`` in a client-side cache and ``access`` reads only
    from it. No server-side filter query is issued, so the index does not
    need ``filterableAttributes`` configured.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:7700",
        api_key: str = "aSampleMasterKey",
        index_name: str = "wiki",
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_policy: Optional[RetryPolicy] = None,
        breaker_registry: Optional[BreakerRegistry] = None,
    ):
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._index_name = index_name
        super().__init__(
            retry_policy=retry_policy,
            breaker_registry=breaker_registry,
            breaker_key=f"{type(self).__name__}:{self._base_url}",
        )
        # 长生命周期 client：复用连接池，可注入 MockTransport 供测试与重试/熔断
        self._client = httpx.AsyncClient(
            timeout=timeout, transport=transport, follow_redirects=False
        )
        # url -> full content, filled by search() (reference SearchGym client
        # behaviour); access() reads only from here, never the server
        self._content_cache: dict[str, str] = {}

    def _headers(self):
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    async def _search(self, payload: SearchPayload) -> list[SearchResult]:
        query = (payload.query or "").strip()
        if not query:
            return []
        response = await self._client.post(
            f"{self._base_url}/indexes/{self._index_name}/search",
            headers=self._headers(),
            json={"q": query, "limit": payload.max_results},
        )
        response.raise_for_status()
        hits = response.json().get("hits", [])

        results = []
        for i, hit in enumerate(hits):
            url = hit.get("url", "")
            content = hit.get("content", "")
            if url:
                self._content_cache[url] = content
            results.append(
                SearchResult(
                    index=i,
                    title=hit.get("title", ""),
                    snippet=hit.get("abstract", "") or hit.get("title", ""),
                    content=content,
                    url=url,
                    score=None,
                )
            )
        return results

    async def access(self, url: str) -> str:
        """Full-document lookup by url (the SearchGym <access> action).

        Served from the client-side cache filled by :meth:`search`, so no
        server round-trip is needed. Urls not surfaced by a prior search
        return an empty string.
        """
        return self._content_cache.get(url, "")

    async def close(self) -> None:
        await self._client.aclose()
