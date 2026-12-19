from search_harness.engines.crawl.base import BaseCrawlEngine
from search_harness.engines.schemas import PageContent
from search_harness.engines.search.meilisearch import MeiliSearchEngine


class MeiliCrawlEngine(BaseCrawlEngine):
    """Fetch full document content from the local Meilisearch corpus.

    Wraps the same Meilisearch instance/index as
    :class:`MeiliSearchEngine`; a url from search results resolves to
    the document's full ``content`` field (the <access> action).
    """

    # 无网络：合成 URL（data.storage.net 等）不做 SSRF/DNS 校验，
    # 离线训练/评测环境可用
    requires_public_urls = False

    def __init__(self, search_engine: MeiliSearchEngine):
        # 无自有网络连接（委托 search engine 的内存缓存）：不设熔断 key
        super().__init__()
        self._search_engine = search_engine

    async def _extract(self, url: str) -> PageContent:
        content = await self._search_engine.access(url)
        if not content:
            return PageContent(url=url, content="", title="")
        # titles are not needed by the caller; the content is self-contained
        return PageContent(url=url, content=content, title=url.rsplit("/", 1)[-1].replace("_", " "))
