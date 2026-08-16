from search_harness.engines.schemas import PageContent


class BaseCrawlEngine:
    async def extract(self, url: str) -> PageContent:
        raise NotImplementedError
