import asyncio
from typing import Any, Dict

from search_harness.engines.crawl.base import BaseCrawlEngine
from search_harness.engines.schemas import PageContent
from search_harness.nodes.base import BaseNode


class FetchNode(BaseNode):
    def __init__(self, engine: BaseCrawlEngine):
        self._engine = engine

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        results = payload.get("results", [])
        indices = payload.get("fetch_indices", [])
        fetched = payload.setdefault("fetched_indices", [])

        valid = [
            i for i in indices
            if 0 <= i < len(results) and i not in fetched and results[i].url
        ]
        fetched.extend(valid)

        pages = await asyncio.gather(
            *(self._engine.extract(results[i].url) for i in valid),
            return_exceptions=True,
        )
        success = [page for page in pages if isinstance(page, PageContent)]
        payload.setdefault("pages", []).extend(success)
        payload["fetch_failed"] = payload.get("fetch_failed", 0) + len(valid) - len(success)
        return payload
