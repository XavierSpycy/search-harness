import httpx

from search_harness.engines.crawl.base import BaseCrawlEngine
from search_harness.engines.schemas import PageContent


class FirecrawlEngine(BaseCrawlEngine):
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.firecrawl.dev",
        *,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        # 长生命周期 client：复用连接池，可注入 MockTransport 供测试与重试/熔断
        self._client = httpx.AsyncClient(
            timeout=timeout, transport=transport, follow_redirects=False
        )

    async def extract(self, url: str) -> PageContent:
        response = await self._client.post(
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

    async def close(self) -> None:
        await self._client.aclose()
