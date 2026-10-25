from typing import AsyncIterator, Optional

from search_harness.llm.schemas import ChatChunk, ChatResponse, Message, Tool


class BaseClient:
    async def chat(
        self,
        messages: list[Message],
        tools: Optional[list[Tool]] = None,
        response_format: Optional[dict] = None,
        **kwargs,
    ) -> ChatResponse:
        raise NotImplementedError

    async def chat_stream(
        self,
        messages: list[Message],
        tools: Optional[list[Tool]] = None,
        response_format: Optional[dict] = None,
        **kwargs,
    ) -> AsyncIterator[ChatChunk]:
        raise NotImplementedError
