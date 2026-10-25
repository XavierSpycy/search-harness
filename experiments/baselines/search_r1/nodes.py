import re
from typing import Any, Dict

from search_harness.engines import SearchPayload
from search_harness.llm import BaseClient, Message
from search_harness.nodes import BaseNode


class SearchR1PolicyNode(BaseNode):
    def __init__(self, client: BaseClient):
        self._client = client

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        messages = payload.setdefault("messages", [])
        response = await self._client.chat(messages=messages)
        content = response.content or ""
        messages.append(Message.assistant(content))

        if m := re.search(r"<search>(.*?)</search>", content, re.DOTALL):
            payload["action"] = "search"
            payload["next_query"] = m.group(1).strip()
        elif m := re.search(r"<answer>(.*?)</answer>", content, re.DOTALL):
            payload["action"] = "answer"
            payload["answer"] = m.group(1).strip()
        else:
            payload["action"] = "search"
            payload["next_query"] = payload["query"]
        return payload


class SearchR1SearchNode(BaseNode):
    def __init__(self, engine, max_results: int = 5):
        self._engine = engine
        self._max_results = max_results

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        search_payload = SearchPayload(query=payload["next_query"], max_results=self._max_results)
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

        information = "\n".join(f"[{r.index + 1}] {r.title}\n{r.snippet}" for r in results)
        payload.setdefault("messages", []).append(
            Message.user(f"<information>\n{information}\n</information>")
        )
        payload["search_rounds"] = payload.get("search_rounds", 0) + 1
        return payload
