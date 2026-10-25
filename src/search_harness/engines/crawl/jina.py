import httpx

from search_harness.engines.crawl.base import BaseCrawlEngine
from search_harness.engines.schemas import PageContent


class JinaReaderEngine(BaseCrawlEngine):
    def __init__(
        self,
        base_url: str = "https://r.jina.ai",
        *,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._base_url = base_url.rstrip("/")
        # 长生命周期 client：复用连接池，可注入 MockTransport 供测试与重试/熔断
        self._client = httpx.AsyncClient(
            timeout=timeout, transport=transport, follow_redirects=False
        )

    async def extract(self, url: str) -> PageContent:
        response = await self._client.get(f"{self._base_url}/{url}")
        response.raise_for_status()
        return PageContent(
            url=url,
            content=response.text,
            title=response.headers.get("x-title", ""),
        )

    async def close(self) -> None:
        await self._client.aclose()
