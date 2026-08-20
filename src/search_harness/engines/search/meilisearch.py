import httpx

from search_harness.engines.schemas import SearchPayload, SearchResult
from search_harness.engines.search.base import BaseSearchEngine


class MeiliSearchEngine(BaseSearchEngine):
    """Search a local Meilisearch instance (SearchGym synthetic corpus).

    The SearchGym training environment runs Meilisearch with a
    ``wiki`` index holding the Mini-Wiki corpus; results carry an
    ``abstract`` (snippet) and a synthetic ``url`` used by the
    <access> action for full-document retrieval.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:7700",
        api_key: str = "aSampleMasterKey",
        index_name: str = "wiki",
        timeout: float = 30.0,
    ):
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._index_name = index_name
        self._timeout = timeout

    def _headers(self):
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    async def search(self, payload: SearchPayload) -> list[SearchResult]:
        query = (payload.query or "").strip()
        if not query:
            return []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/indexes/{self._index_name}/search",
                headers=self._headers(),
                json={"q": query, "limit": payload.max_results},
            )
            response.raise_for_status()
            hits = response.json().get("hits", [])

        results = []
        for i, hit in enumerate(hits):
            results.append(
                SearchResult(
                    index=i,
                    title=hit.get("title", ""),
                    snippet=hit.get("abstract", "") or hit.get("title", ""),
                    content=hit.get("content", ""),
                    url=hit.get("url", ""),
                    score=None,
                )
            )
        return results

    async def access(self, url: str) -> str:
        """Full-document lookup by url (the SearchGym <access> action)."""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/indexes/{self._index_name}/search",
                headers=self._headers(),
                json={"q": "", "filter": f"url = '{url}'", "limit": 1},
            )
            response.raise_for_status()
            hits = response.json().get("hits", [])
        if not hits:
            return ""
        return hits[0].get("content", "")
