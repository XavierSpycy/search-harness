import json
from typing import Any, Callable, Awaitable, Dict, Optional, AsyncIterator, Union

import httpx

from search_harness.llm.base import BaseClient
from search_harness.llm.recording import current_call_sink
from search_harness.llm.schemas import Message, Tool, ChatResponse, ChatChunk, ToolCall, Usage

RecordedResponse = Union[dict, list]
Recorder = Callable[[dict, RecordedResponse], Awaitable[None]]


class ChatCompletionsClient(BaseClient):
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        timeout: float = 60.0,
        trust_env: bool = True,
        recorder: Optional[Recorder] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self._model = model
        self._recorder = recorder
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            trust_env=trust_env,
            transport=transport,
        )

    async def chat(
        self,
        messages: list[Message],
        tools: Optional[list[Tool]] = None,
        response_format: Optional[dict] = None,
        **kwargs,
    ) -> ChatResponse:
        body = self._build_body(messages, tools, response_format, kwargs, stream=False)
        response = await self._client.post("/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        if self._recorder:
            await self._recorder(body, data)
        sink = current_call_sink.get()
        if sink is not None:
            sink.append((body, data))
        return self._parse_response(data)

    async def chat_stream(
        self,
        messages: list[Message],
        tools: Optional[list[Tool]] = None,
        response_format: Optional[dict] = None,
        **kwargs,
    ) -> AsyncIterator[ChatChunk]:
        body = self._build_body(messages, tools, response_format, kwargs, stream=True)
        chunks: list = []
        async with self._client.stream("POST", "/chat/completions", json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    break
                chunk_data = json.loads(payload)
                chunks.append(chunk_data)
                yield self._parse_chunk(chunk_data)
        if self._recorder:
            await self._recorder(body, chunks)
        sink = current_call_sink.get()
        if sink is not None:
            sink.append((body, chunks))

    async def close(self) -> None:
        await self._client.aclose()

    def _build_body(
        self,
        messages: list[Message],
        tools: Optional[list[Tool]],
        response_format: Optional[dict],
        kwargs: Dict[str, Any],
        stream: bool,
    ) -> dict:
        body = {
            "model": self._model,
            "messages": [self._build_message(msg) for msg in messages],
            "stream": stream,
        }
        if tools:
            body["tools"] = [self._build_tool(tool) for tool in tools]
        if response_format:
            body["response_format"] = response_format
        body.update(kwargs)
        return body

    def _build_message(self, message: Message) -> dict:
        built: dict = {"role": message.role, "content": message.content}
        if message.tool_calls:
            built["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in message.tool_calls
            ]
        if message.tool_call_id:
            built["tool_call_id"] = message.tool_call_id
        return built

    def _build_tool(self, tool: Tool) -> dict:
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }

    def _parse_response(self, data: dict) -> ChatResponse:
        choice = data["choices"][0]
        message = choice.get("message", {})

        tool_calls = []
        if message.get("tool_calls"):
            tool_calls = [
                ToolCall(
                    id=tc["id"],
                    name=tc["function"]["name"],
                    arguments=json.loads(tc["function"]["arguments"]),
                )
                for tc in message["tool_calls"]
            ]

        usage = None
        if data.get("usage"):
            usage = Usage(
                prompt_tokens=data["usage"]["prompt_tokens"],
                completion_tokens=data["usage"]["completion_tokens"],
            )

        return ChatResponse(
            content=message.get("content", ""),
            tool_calls=tool_calls,
            usage=usage,
            raw=data,
        )

    def _parse_chunk(self, data: dict) -> ChatChunk:
        choice = data["choices"][0] if data.get("choices") else {}
        delta = choice.get("delta", {})
        return ChatChunk(content=delta.get("content", ""))
