from typing import Any, Callable, Dict, Optional

from search_harness.config.constant.prompts import ANSWER_SYSTEM_PROMPT
from search_harness.llm.base import BaseClient
from search_harness.llm.latest_reminder import LatestReminder, build_user_messages
from search_harness.llm.schemas import Message
from search_harness.nodes.base import BaseNode
from search_harness.nodes.context import build_evidence_context


class AnswerNode(BaseNode):
    def __init__(
        self,
        client: BaseClient,
        on_chunk: Optional[Callable[[str], None]] = None,
        system_prompt: Optional[str] = None,
        latest_reminder: Optional[LatestReminder] = None,
    ):
        self._client = client
        self._on_chunk = on_chunk
        self._system_prompt = system_prompt or ANSWER_SYSTEM_PROMPT
        self._latest_reminder = latest_reminder

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        messages = [
            Message.system(self._system_prompt),
            *(payload.get("history") or []),
            *build_user_messages(self._build_context(payload), self._latest_reminder),
        ]

        parts = []
        async for chunk in self._client.chat_stream(messages=messages):
            if chunk.content:
                parts.append(chunk.content)
                if self._on_chunk:
                    self._on_chunk(chunk.content)

        payload["answer"] = "".join(parts)
        return payload

    def _build_context(self, payload: Dict[str, Any]) -> str:
        query = payload.get("rewritten_query", payload["query"])
        return f"问题：{query}\n\n{build_evidence_context(payload, include_urls=True)}"
