import httpx

from search_harness.engines.crawl.base import BaseCrawlEngine
from search_harness.engines.schemas import PageContent


class JinaReaderEngine(BaseCrawlEngine):
    def __init__(self, base_url: str = "https://r.jina.ai"):
        self._base_url = base_url.rstrip("/")

    async def extract(self, url: str) -> PageContent:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(f"{self._base_url}/{url}")
            response.raise_for_status()
        return PageContent(
            url=url,
            content=response.text,
            title=response.headers.get("x-title", ""),
        )
