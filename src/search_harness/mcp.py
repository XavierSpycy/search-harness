from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from search_harness.skills import Skill


def _content_to_text(result) -> str:
    parts = []
    for block in getattr(result, "content", []) or []:
        if hasattr(block, "text"):
            parts.append(block.text)
    return "\n".join(parts)


class MCPServer:
    def __init__(
        self,
        command: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
    ):
        self._params = StdioServerParameters(command=command, args=args or [], env=env or {})
        self._stack: Optional[AsyncExitStack] = None
        self._session: Optional[ClientSession] = None

    async def connect(self) -> None:
        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(self._params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()

    async def close(self) -> None:
        if self._stack:
            await self._stack.aclose()

    async def discover_skills(self) -> List[Skill]:
        if self._session is None:
            raise RuntimeError("MCP server not connected")
        tools = await self._session.list_tools()

        skills = []
        for tool in tools.tools:
            async def handler(arguments: Dict[str, Any], _tool=tool) -> Dict[str, Any]:
                result = await self._session.call_tool(_tool.name, arguments or {})
                return {"text": _content_to_text(result), "is_error": result.isError}

            skills.append(
                Skill(
                    name=tool.name,
                    description=tool.description or "",
                    parameters=tool.inputSchema or {},
                    handler=handler,
                )
            )
        return skills
