from typing import Any, Dict, Optional

from search_harness.config.constant.prompts import REFLECT_SYSTEM_PROMPT
from search_harness.llm.base import BaseClient
from search_harness.llm.latest_reminder import LatestReminder, build_user_messages
from search_harness.llm.schemas import Message, Tool
from search_harness.nodes.base import BaseNode
from search_harness.nodes.context import build_evidence_context

JUDGE_EVIDENCE_TOOL = Tool(
    name="judge_evidence",
    description="评估已有证据是否足以回答问题",
    parameters={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["search", "fetch", "answer"]},
            "next_query": {
                "type": "string",
                "description": "action 为 search 时给出的改进查询词",
            },
            "fetch_indices": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "action 为 fetch 时要抓取正文的结果下标",
            },
            "reason": {"type": "string", "description": "判断理由"},
        },
        "required": ["action", "reason"],
    },
)


class ReflectNode(BaseNode):
    def __init__(
        self,
        client: BaseClient,
        system_prompt: Optional[str] = None,
        latest_reminder: Optional[LatestReminder] = None,
    ):
        self._client = client
        self._system_prompt = system_prompt or REFLECT_SYSTEM_PROMPT
        self._latest_reminder = latest_reminder

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        response = await self._client.chat(
            messages=[
                Message.system(self._system_prompt),
                *(payload.get("history") or []),
                *build_user_messages(self._build_context(payload), self._latest_reminder),
            ],
            tools=[JUDGE_EVIDENCE_TOOL],
            tool_choice="required",
        )
        if not response.tool_calls:
            raise ValueError("LLM 未返回 judge_evidence 工具调用（tool_calls 为空）")
        arguments = response.tool_calls[0].arguments
        if "action" not in arguments:
            raise ValueError(
                f"judge_evidence 调用缺少必填参数 action（收到 {sorted(arguments)}）"
            )
        payload["action"] = arguments["action"]
        payload["next_query"] = arguments.get("next_query", "")
        payload["fetch_indices"] = arguments.get("fetch_indices", [])
        payload["reflect_reason"] = arguments.get("reason", "")
        return payload

    def _build_context(self, payload: Dict[str, Any]) -> str:
        query = payload.get("rewritten_query", payload["query"])
        rounds = payload.get("search_rounds", 0)
        return f"原始问题：{query}\n当前搜索轮数：{rounds}\n\n{build_evidence_context(payload)}"
