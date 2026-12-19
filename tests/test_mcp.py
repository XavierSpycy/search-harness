import asyncio
import os
import sys

import pytest

pytest.importorskip("mcp")

from search_harness.skills.mcp import MCPServer

SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "fixtures", "mcp_server.py")


def test_discover_and_call_tools():
    async def main():
        # use the same interpreter as the test runner: a bare "python3"
        # resolves to whichever python is first on PATH, which may be a
        # different environment (e.g. base conda) than the one under test
        server = MCPServer(command=sys.executable, args=[SERVER_SCRIPT])
        await server.connect()
        skills = await server.discover_skills()
        names = {skill.name for skill in skills}
        assert "add" in names and "echo" in names

        add = next(skill for skill in skills if skill.name == "add")
        result = await add.handler({"a": 1, "b": 2})
        assert result["text"].strip() == "3"
        assert result["is_error"] is False

        echo = next(skill for skill in skills if skill.name == "echo")
        result = await echo.handler({"text": "hello"})
        assert result["text"].strip() == "hello"

        await server.close()

    asyncio.run(main())
