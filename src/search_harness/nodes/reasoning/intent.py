from typing import Any, Dict, Optional

from search_harness.config.constant.prompts import INTENT_SYSTEM_PROMPT
from search_harness.llm.base import BaseClient
from search_harness.llm.latest_reminder import LatestReminder, build_user_messages
from search_harness.llm.schemas import Message, Tool
from search_harness.nodes.base import BaseNode

UNDERSTAND_QUERY_TOOL = Tool(
    name="understand_query",
    description="理解用户查询：改写搜索关键词、判断是否需要搜索、识别意图类别",
    parameters={
        "type": "object",
        "properties": {
            "rewritten_query": {"type": "string", "description": "改写后的搜索关键词查询"},
            "need_search": {"type": "boolean", "description": "是否需要联网搜索"},
            "intent": {"type": "string", "description": "查询意图类别"},
        },
        "required": ["rewritten_query", "need_search", "intent"],
    },
)


class IntentNode(BaseNode):
    def __init__(
        self,
        client: BaseClient,
        system_prompt: Optional[str] = None,
        latest_reminder: Optional[LatestReminder] = None,
    ):
        self._client = client
        self._system_prompt = system_prompt or INTENT_SYSTEM_PROMPT
        self._latest_reminder = latest_reminder

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        response = await self._client.chat(
            messages=[
                Message.system(self._system_prompt),
                *(payload.get("history") or []),
                *build_user_messages(payload["query"], self._latest_reminder),
            ],
            tools=[UNDERSTAND_QUERY_TOOL],
            tool_choice="required",
        )
        if not response.tool_calls:
            raise ValueError("LLM 未返回 understand_query 工具调用（tool_calls 为空）")
        arguments = response.tool_calls[0].arguments
        missing = [key for key in ("rewritten_query", "need_search") if key not in arguments]
        if missing:
            raise ValueError(f"understand_query 调用缺少必填参数：{missing}")
        payload["rewritten_query"] = arguments["rewritten_query"]
        payload["need_search"] = arguments["need_search"]
        payload["intent"] = arguments.get("intent", "")
        return payload
