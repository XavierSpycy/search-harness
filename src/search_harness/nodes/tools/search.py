from typing import Any, Dict

from search_harness.engines.schemas import SearchPayload
from search_harness.engines.search.base import BaseSearchEngine
from search_harness.nodes.base import BaseNode


class SearchNode(BaseNode):
    def __init__(self, engine: BaseSearchEngine, max_results: int = 10):
        self._engine = engine
        self._max_results = max_results

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        search_payload = SearchPayload(
            query=payload.get("next_query")
            or payload.get("rewritten_query", payload["query"]),
            max_results=self._max_results,
            ori_question=payload.get("query", ""),
        )
        try:
            results = await self._engine.search(search_payload)
        except Exception as error:
            results = []
            payload["search_error"] = str(error)
        else:
            payload["search_error"] = None
        payload["search_empty"] = len(results) == 0

        if results:
            payload["search_failed_count"] = 0
        else:
            payload["search_failed_count"] = payload.get("search_failed_count", 0) + 1

        accumulated = payload.setdefault("results", [])
        for result in results:
            result.index = len(accumulated)
            accumulated.append(result)

        payload["search_rounds"] = payload.get("search_rounds", 0) + 1
        return payload
