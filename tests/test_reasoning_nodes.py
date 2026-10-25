"""Intent/Reflect/Answer 节点与证据上下文的单元测试（FakeClient 驱动）。"""

import asyncio

import pytest

from search_harness.engines.schemas import PageContent, SearchResult
from search_harness.llm.base import BaseClient
from search_harness.llm.schemas import ChatChunk, ChatResponse, ToolCall
from search_harness.nodes.context import build_evidence_context
from search_harness.nodes.reasoning.answer import AnswerNode
from search_harness.nodes.reasoning.intent import IntentNode
from search_harness.nodes.reasoning.reflect import ReflectNode


class FakeClient(BaseClient):
    def __init__(self, response=None, chunks=()):
        self._response = response
        self._chunks = list(chunks)
        self.sent = []

    async def chat(self, messages, tools=None, response_format=None, **kwargs):
        self.sent.extend(messages)
        return self._response

    async def chat_stream(self, messages, tools=None, response_format=None, **kwargs):
        self.sent.extend(messages)
        for chunk in self._chunks:
            yield chunk


def make_intent_response(**arguments):
    return ChatResponse(
        tool_calls=[ToolCall(id="c1", name="understand_query", arguments=arguments)]
    )


def make_reflect_response(**arguments):
    return ChatResponse(
        tool_calls=[ToolCall(id="c1", name="judge_evidence", arguments=arguments)]
    )


# ---- IntentNode ----


def test_intent_sets_payload_fields():
    node = IntentNode(
        FakeClient(make_intent_response(rewritten_query="kw", need_search=True, intent="factoid"))
    )
    payload = asyncio.run(node.forward({"query": "原问题"}))
    assert payload["rewritten_query"] == "kw"
    assert payload["need_search"] is True
    assert payload["intent"] == "factoid"


def test_intent_defaults_missing_optional_field():
    node = IntentNode(FakeClient(make_intent_response(rewritten_query="kw", need_search=False)))
    payload = asyncio.run(node.forward({"query": "q"}))
    assert payload["intent"] == ""


def test_intent_empty_tool_calls_raises():
    node = IntentNode(FakeClient(ChatResponse(tool_calls=[])))
    with pytest.raises(ValueError, match="tool_calls 为空"):
        asyncio.run(node.forward({"query": "q"}))


def test_intent_missing_required_arguments_raise():
    node = IntentNode(FakeClient(make_intent_response(rewritten_query="kw")))
    with pytest.raises(ValueError, match="need_search"):
        asyncio.run(node.forward({"query": "q"}))


def test_intent_custom_system_prompt_used():
    node = IntentNode(
        FakeClient(make_intent_response(rewritten_query="kw", need_search=True)),
        system_prompt="自定义系统提示",
    )
    asyncio.run(node.forward({"query": "q"}))
    assert node._client.sent[0].role == "system"
    assert node._client.sent[0].content == "自定义系统提示"
    assert node._client.sent[1].role == "user"
    assert node._client.sent[1].content == "q"


# ---- ReflectNode ----


def test_reflect_search_action():
    node = ReflectNode(
        FakeClient(make_reflect_response(action="search", next_query="better", reason="证据不足"))
    )
    payload = asyncio.run(node.forward({"query": "q"}))
    assert payload["action"] == "search"
    assert payload["next_query"] == "better"
    assert payload["fetch_indices"] == []
    assert payload["reflect_reason"] == "证据不足"


def test_reflect_fetch_action():
    node = ReflectNode(
        FakeClient(make_reflect_response(action="fetch", fetch_indices=[1, 2], reason="需要正文"))
    )
    payload = asyncio.run(node.forward({"query": "q"}))
    assert payload["action"] == "fetch"
    assert payload["fetch_indices"] == [1, 2]
    assert payload["next_query"] == ""


def test_reflect_empty_tool_calls_raises():
    node = ReflectNode(FakeClient(ChatResponse(tool_calls=[])))
    with pytest.raises(ValueError, match="tool_calls 为空"):
        asyncio.run(node.forward({"query": "q"}))


def test_reflect_missing_action_raises():
    node = ReflectNode(FakeClient(make_reflect_response(reason="只有理由")))
    with pytest.raises(ValueError, match="action"):
        asyncio.run(node.forward({"query": "q"}))


def test_reflect_context_prefers_rewritten_query():
    node = ReflectNode(FakeClient(make_reflect_response(action="answer", reason="ok")))
    asyncio.run(
        node.forward(
            {"query": "original", "rewritten_query": "rewritten", "search_rounds": 2}
        )
    )
    user_message = node._client.sent[1].content
    assert "rewritten" in user_message
    assert "original" not in user_message
    assert "当前搜索轮数：2" in user_message


# ---- AnswerNode ----


def test_answer_streams_chunks_and_on_chunk():
    chunks = [ChatChunk(content="hel"), ChatChunk(content=""), ChatChunk(content="lo")]
    seen = []
    node = AnswerNode(FakeClient(chunks=chunks), on_chunk=seen.append)
    payload = asyncio.run(node.forward({"query": "q"}))
    assert payload["answer"] == "hello"
    # 空 chunk 不触发 on_chunk（与 content 拼接行为一致）
    assert seen == ["hel", "lo"]


def test_answer_context_includes_urls():
    node = AnswerNode(FakeClient(chunks=[ChatChunk(content="答")]))
    results = [SearchResult(index=0, title="标题", snippet="摘要", url="https://x")]
    asyncio.run(node.forward({"query": "q", "results": results}))
    user_message = node._client.sent[1].content
    assert "问题：q" in user_message
    assert "https://x" in user_message


# ---- build_evidence_context ----


def test_context_search_error_and_empty():
    text = build_evidence_context({"search_error": "timeout", "search_failed_count": 2})
    assert "timeout" in text
    assert "连续失败 2 轮" in text

    text = build_evidence_context({"search_empty": True, "search_failed_count": 1})
    assert "没有返回任何结果" in text
    assert "连续失败 1 轮" in text


def test_context_results_and_urls():
    results = [SearchResult(index=0, title="标题", snippet="摘要", url="https://x")]
    text = build_evidence_context({"results": results})
    assert "[1] 标题\n摘要" in text
    assert "https://x" not in text

    text = build_evidence_context({"results": results}, include_urls=True)
    assert "[1] 标题\n摘要\nhttps://x" in text


def test_context_pages_truncated():
    page = PageContent(url="https://p", content="x" * 3000, title="页标题")
    text = build_evidence_context({"pages": [page]})
    assert "x" * 2000 in text
    assert "x" * 2100 not in text
    assert "页标题" in text


def test_context_fetch_failed_count():
    text = build_evidence_context({"fetch_failed": 3})
    assert "3 个页面抓取失败" in text
