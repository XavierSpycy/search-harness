from search_harness.engines.crawl.base import BaseCrawlEngine
from search_harness.engines.schemas import PageContent
from search_harness.engines.search.meilisearch import MeiliSearchEngine


class MeiliCrawlEngine(BaseCrawlEngine):
    """Fetch full document content from the local Meilisearch corpus.

    Wraps the same Meilisearch instance/index as
    :class:`MeiliSearchEngine`; a url from search results resolves to
    the document's full ``content`` field (the <access> action).
    """

    def __init__(self, search_engine: MeiliSearchEngine):
        self._search_engine = search_engine

    async def extract(self, url: str) -> PageContent:
        content = await self._search_engine.access(url)
        if not content:
            return PageContent(url=url, content="", title="")
        # titles are not needed by the caller; the content is self-contained
        return PageContent(url=url, content=content, title=url.rsplit("/", 1)[-1].replace("_", " "))
