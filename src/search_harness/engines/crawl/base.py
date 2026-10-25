from search_harness.engines.schemas import PageContent


class BaseCrawlEngine:
    async def extract(self, url: str) -> PageContent:
        raise NotImplementedError

    async def close(self) -> None:
        """释放底层连接。无资源的实现可保持默认空操作。"""
