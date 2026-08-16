import httpx

from search_harness.engines.crawl.base import BaseCrawlEngine
from search_harness.engines.schemas import PageContent


class FirecrawlEngine(BaseCrawlEngine):
    def __init__(self, api_key: str, base_url: str = "https://api.firecrawl.dev"):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    async def extract(self, url: str) -> PageContent:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self._base_url}/v1/scrape",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"url": url, "formats": ["markdown"]},
            )
            response.raise_for_status()
            data = response.json()["data"]
        return PageContent(
            url=url,
            content=data.get("markdown", ""),
            title=(data.get("metadata") or {}).get("title", ""),
        )
