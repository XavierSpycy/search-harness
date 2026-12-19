from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict


@dataclass
class Message:
    role: Literal["system", "user", "assistant", "tool", "latest_reminder"]
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None

    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str, tool_calls: Optional[list[ToolCall]] = None) -> "Message":
        return cls(role="assistant", content=content, tool_calls=tool_calls or [])

    @classmethod
    def tool(cls, content: str, tool_call_id: str) -> "Message":
        return cls(role="tool", content=content, tool_call_id=tool_call_id)

    @classmethod
    def latest_reminder(cls, content: str) -> "Message":
        return cls(role="latest_reminder", content=content)


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int


@dataclass
class TokenLogprob:
    """OpenAI 兼容 logprobs 形状的一个 token 条目。

    注意：该形状只含 token 字符串与 bytes，不含 token id——
    训练需要 id 时须由引擎原生接口（如 sglang 的 output_token_logprobs）
    提供，或在有对齐保证的前提下用同款 tokenizer 重建。
    """

    token: str
    logprob: float
    bytes: List[int] = field(default_factory=list)
    top_logprobs: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ChatResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Optional[Usage] = None
    raw: Optional[dict] = None
    # 请求带 logprobs=True 且 provider 支持时才有值（function-calling 与
    # 流式生成在多数 provider 上不回传 logprobs）
    logprobs: Optional[List[TokenLogprob]] = None
    finish_reason: Optional[str] = None


@dataclass
class ChatChunk:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
