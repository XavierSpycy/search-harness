import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

from search_harness.llm import BaseClient, Message, Tool
from search_harness.nodes import BaseNode


@dataclass
class Skill:
    name: str
    description: str
    parameters: dict
    handler: Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]
    instructions: str = ""

    def to_tool(self) -> Tool:
        return Tool(name=self.name, description=self.description, parameters=self.parameters)


class SkillPolicyNode(BaseNode):
    def __init__(self, client: BaseClient, skills: List[Skill], system_prompt: str = ""):
        self._client = client
        self._skills = skills
        self._system_prompt = system_prompt

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        messages = payload.setdefault("messages", [])
        payload.setdefault("skill_calls", [])
        response = await self._client.chat(
            messages=messages,
            tools=[skill.to_tool() for skill in self._skills],
        )
        if response.tool_calls:
            call = response.tool_calls[0]
            payload["skill_call"] = {"id": call.id, "name": call.name, "arguments": call.arguments}
            messages.append(Message.assistant(response.content, tool_calls=response.tool_calls))
        else:
            payload["skill_call"] = None
            payload["answer"] = response.content
        return payload


class SkillNode(BaseNode):
    def __init__(self, skill: Skill):
        self._skill = skill

    async def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        call = payload.get("skill_call") or {}
        result = await self._skill.handler(call.get("arguments", {}))

        content = f"[skill: {self._skill.name}]"
        if self._skill.instructions:
            content += f"\n{self._skill.instructions}"
        content += f"\n\n[result]\n{json.dumps(result, ensure_ascii=False)}"

        payload.setdefault("messages", []).append(Message.tool(content, tool_call_id=call.get("id", "")))
        payload.setdefault("skill_calls", []).append(
            {"name": self._skill.name, "arguments": call.get("arguments", {})}
        )
        return payload
