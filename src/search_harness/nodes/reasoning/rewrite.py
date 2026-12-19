from typing import Any, Dict, Optional

from search_harness.config.constant.prompts import REWRITE_SYSTEM_PROMPT
from search_harness.llm.base import BaseClient
from search_harness.llm.latest_reminder import LatestReminder, build_user_messages
from search_harness.llm.schemas import Message
from search_harness.nodes.base import BaseNode


class RewriteQueryNode(BaseNode):
    def __init__(
        self,
        client: BaseClient,
        system_prompt: Optional[str] = None,
        latest_reminder: Optional[LatestReminder] = None,
    ):
        self._client = client
        self._system_prompt = system_prompt or REWRITE_SYSTEM_PROMPT
        self._latest_reminder = latest_reminder

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        response = await self._client.chat(
            messages=[
                Message.system(self._system_prompt),
                *(payload.get("history") or []),
                *build_user_messages(payload["query"], self._latest_reminder),
            ],
        )
        rewritten = (response.content or "").strip()
        payload["rewritten_query"] = rewritten or payload["query"]
        return payload
