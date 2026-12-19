import asyncio
import json
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Union

import httpx

from search_harness.llm.base import BaseClient
from search_harness.llm.recording import current_call_sink
from search_harness.llm.schemas import (
    ChatChunk,
    ChatResponse,
    Message,
    TokenLogprob,
    Tool,
    ToolCall,
    Usage,
)
from search_harness.runtime import metrics
from search_harness.runtime.resilience import (
    BreakerRegistry,
    CircuitBreaker,
    CircuitOpenError,
    RetryPolicy,
    TransientProviderError,
    call_with_resilience,
    classify_exception,
    default_breaker_registry,
    update_breaker_gauge,
)

RecordedResponse = Union[dict, list]
Recorder = Callable[[dict, RecordedResponse], Awaitable[None]]


class ChatCompletionsClient(BaseClient):
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-flash",
        timeout: float = 60.0,
        trust_env: bool = True,
        recorder: Optional[Recorder] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        logprobs: bool = False,
        retry_policy: Optional[RetryPolicy] = None,
        breaker_registry: Optional[BreakerRegistry] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        """logprobs=True 时所有请求注入 logprobs 参数并解析 typed 结果。

        注意：多数 provider 在 function-calling 与流式生成时不回传
        logprobs（DeepSeek 已实测）；训练场景请使用非流式 chat()。

        retry_policy/breaker_registry 默认取环境变量配置（构造时冻结，
        与 ShadowConfig.from_env 一致）；熔断 key 为
        ``llm:{base_url}:{model}``（进程级默认注册表共享）。
        """
        self._model = model
        self._recorder = recorder
        self._logprobs = logprobs
        self._extra_body = dict(extra_body) if extra_body else {}
        self._base_url = base_url.rstrip("/")
        self._provider = f"llm:{model}"
        self._retry_policy = retry_policy or RetryPolicy.from_env("llm")
        registry = breaker_registry or default_breaker_registry()
        self._breaker: Optional[CircuitBreaker] = registry.breaker(
            f"llm:{self._base_url}:{model}"
        )
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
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

        async def _attempt():
            response = await self._client.post("/chat/completions", json=body)
            response.raise_for_status()
            data = response.json()
            return data, self._parse_response(data)

        # 解析异常（KeyError/JSONDecodeError 等）在尝试内归一化为 permanent，
        # 不会重试；recorder/sink 只记最终成功的一次调用
        data, parsed = await call_with_resilience(
            _attempt, self._provider, self._retry_policy, self._breaker
        )
        if self._recorder:
            await self._recorder(body, data)
        sink = current_call_sink.get()
        if sink is not None:
            sink.append((body, data))
        return parsed

    async def chat_stream(
        self,
        messages: list[Message],
        tools: Optional[list[Tool]] = None,
        response_format: Optional[dict] = None,
        **kwargs,
    ) -> AsyncIterator[ChatChunk]:
        body = self._build_body(messages, tools, response_format, kwargs, stream=True)

        # 流式重试的提交点语义：只有尚未向调用方交付过任何**非空 content**
        # 时才能安全重试（否则下游会看到重复内容）。role-only 首块
        # （content=""）不打开提交点——其后断流仍可重试。已交付后失败
        # 只做错误归一化，不再重试。
        start = time.perf_counter()
        probe = None
        if self._breaker is not None:
            probe = self._breaker._allow()
            if probe is None:
                metrics.provider_requests.inc(provider=self._provider, outcome="circuit_open")
                update_breaker_gauge(self._breaker, self._provider)
                raise CircuitOpenError(self._provider, self._breaker.key)

        chunks: list = []
        yielded_first = False
        attempts_used = 0
        settled = False
        try:
            while attempts_used <= self._retry_policy.max_retries:
                if attempts_used > 0:
                    # sleep 在 try 内：退避期间被取消也要走 finally 释放探测槽
                    await asyncio.sleep(self._retry_policy.delay_for(attempts_used))
                attempts_used += 1
                attempt_chunks: list = []
                saw_done = False
                try:
                    async with self._client.stream(
                        "POST", "/chat/completions", json=body
                    ) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            line = line.strip()
                            if not line.startswith("data:"):
                                continue
                            payload = line[len("data:"):].strip()
                            if payload == "[DONE]":
                                saw_done = True
                                break
                            chunk_data = json.loads(payload)
                            attempt_chunks.append(chunk_data)
                            chunk = self._parse_chunk(chunk_data)
                            if chunk.content:
                                yielded_first = True
                            yield chunk
                except (asyncio.CancelledError, GeneratorExit):
                    metrics.provider_requests.inc(
                        provider=self._provider, outcome="cancelled"
                    )
                    raise
                except Exception as exc:
                    provider_error = classify_exception(exc, self._provider)
                    can_retry = (
                        yielded_first is False
                        and provider_error is not None
                        and provider_error.retryable
                        and attempts_used <= self._retry_policy.max_retries
                    )
                    if can_retry:
                        continue
                    if provider_error is None:
                        # 未知异常：不吞业务 bug；不记熔断
                        metrics.provider_requests.inc(
                            provider=self._provider, outcome="unknown"
                        )
                        raise
                    if not provider_error.retryable:
                        if self._breaker is not None:
                            self._breaker.record_success(probe)
                            update_breaker_gauge(self._breaker, self._provider)
                        metrics.provider_requests.inc(
                            provider=self._provider, outcome="error"
                        )
                    else:
                        tripped = (
                            self._breaker.record_failure(probe)
                            if self._breaker is not None
                            else False
                        )
                        update_breaker_gauge(self._breaker, self._provider)
                        if tripped:
                            metrics.circuit_breaker_trips.inc(provider=self._provider)
                        metrics.provider_requests.inc(
                            provider=self._provider, outcome="error"
                        )
                    metrics.provider_retries.inc(
                        attempts_used - 1, provider=self._provider
                    )
                    metrics.provider_duration.observe(
                        time.perf_counter() - start, provider=self._provider
                    )
                    settled = True
                    # from None：底层 httpx 异常文本常含 URL，不进因果链
                    raise provider_error from None
                else:
                    if not saw_done:
                        # EOF 未见 [DONE]：流被中途截断（代理/LB 干净关闭）。
                        # 注意 else 块内的 raise 不会被同级 except 捕获，
                        # 错误终态在此直接展开处理
                        provider_error = TransientProviderError(
                            self._provider, "流在 [DONE] 前结束"
                        )
                        if yielded_first is False and attempts_used <= self._retry_policy.max_retries:
                            # 未交付过任何内容：可安全重试
                            continue
                        tripped = (
                            self._breaker.record_failure(probe)
                            if self._breaker is not None
                            else False
                        )
                        update_breaker_gauge(self._breaker, self._provider)
                        if tripped:
                            metrics.circuit_breaker_trips.inc(provider=self._provider)
                        metrics.provider_requests.inc(
                            provider=self._provider, outcome="error"
                        )
                        metrics.provider_retries.inc(
                            attempts_used - 1, provider=self._provider
                        )
                        metrics.provider_duration.observe(
                            time.perf_counter() - start, provider=self._provider
                        )
                        settled = True
                        raise provider_error from None
                    # 正常完成：提交本次尝试的 chunks，清零熔断
                    chunks = attempt_chunks
                    if self._breaker is not None:
                        self._breaker.record_success(probe)
                        update_breaker_gauge(self._breaker, self._provider)
                    metrics.provider_requests.inc(
                        provider=self._provider, outcome="success"
                    )
                    metrics.provider_retries.inc(
                        attempts_used - 1, provider=self._provider
                    )
                    metrics.provider_duration.observe(
                        time.perf_counter() - start, provider=self._provider
                    )
                    settled = True
                    break
            else:
                raise AssertionError("unreachable")  # pragma: no cover
        finally:
            # 取消/断连/未知异常出口：释放探测槽并刷新 gauge（状态可能已变）
            if not settled:
                if self._breaker is not None:
                    self._breaker.release(probe)
                    update_breaker_gauge(self._breaker, self._provider)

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
            **self._extra_body,
            "model": self._model,
            "messages": [self._build_message(msg) for msg in messages],
            "stream": stream,
        }
        if tools:
            body["tools"] = [self._build_tool(tool) for tool in tools]
        if response_format:
            body["response_format"] = response_format
        if self._logprobs:
            # 显式传入的 kwargs（如 logprobs=False）优先于客户端默认
            body["logprobs"] = True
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

        logprobs = _parse_logprobs(choice)
        return ChatResponse(
            content=message.get("content", ""),
            tool_calls=tool_calls,
            usage=usage,
            raw=data,
            logprobs=logprobs,
            finish_reason=choice.get("finish_reason"),
        )

    def _parse_chunk(self, data: dict) -> ChatChunk:
        choice = data["choices"][0] if data.get("choices") else {}
        delta = choice.get("delta", {})
        return ChatChunk(content=delta.get("content", ""))


def _parse_logprobs(choice: dict) -> Optional[list[TokenLogprob]]:
    """解析 OpenAI 兼容形状：choices[0].logprobs.content = [{token, logprob, bytes, top_logprobs}]。

    无 logprobs（未请求、function-calling、流式）或字段为 null 时返回
    None；条目畸形（缺 logprob/非数值）时整段视为不可用——绝不伪造 0.0。
    """
    entries = (choice.get("logprobs") or {}).get("content")
    if not entries:
        return None
    parsed = []
    for entry in entries:
        if not isinstance(entry, dict):
            return None
        logprob = entry.get("logprob")
        if not isinstance(logprob, (int, float)):
            return None
        parsed.append(
            TokenLogprob(
                token=entry.get("token", ""),
                logprob=logprob,
                bytes=list(entry.get("bytes") or []),
                top_logprobs=entry.get("top_logprobs") or [],
            )
        )
    return parsed
