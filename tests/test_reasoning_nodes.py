"""Intent/Reflect/Answer 节点与证据上下文的单元测试（FakeClient 驱动）。"""

import asyncio

import pytest

from search_harness.engines.schemas import PageContent, SearchResult
from search_harness.llm.base import BaseClient
from search_harness.llm.schemas import ChatChunk, ChatResponse, Message, ToolCall
from search_harness.nodes.context import build_evidence_context
from search_harness.nodes.reasoning.answer import AnswerNode
from search_harness.nodes.reasoning.intent import IntentNode
from search_harness.nodes.reasoning.reflect import ReflectNode
from search_harness.nodes.reasoning.rewrite import RewriteQueryNode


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


# ---- RewriteQueryNode ----


def test_rewrite_sets_stripped_query():
    node = RewriteQueryNode(
        FakeClient(ChatResponse(content="  rewritten keywords  ")),
        system_prompt="自定义改写提示",
    )
    payload = asyncio.run(node.forward({"query": "原问题"}))
    assert payload["rewritten_query"] == "rewritten keywords"
    assert node._client.sent[0].role == "system"
    assert node._client.sent[0].content == "自定义改写提示"
    assert node._client.sent[1].content == "原问题"


def test_rewrite_falls_back_to_original_query_when_empty():
    node = RewriteQueryNode(FakeClient(ChatResponse(content="  ")))
    payload = asyncio.run(node.forward({"query": "原问题"}))
    assert payload["rewritten_query"] == "原问题"


def test_rewrite_includes_history_and_latest_reminder():
    reminder = "2026-11-09,星期一,,Web,中文"
    node = RewriteQueryNode(
        FakeClient(ChatResponse(content="kw")), latest_reminder=reminder
    )
    asyncio.run(
        node.forward(
            {
                "query": "q2",
                "history": [Message.user("q1"), Message.assistant("a1")],
            }
        )
    )
    assert [(m.role, m.content) for m in node._client.sent] == [
        ("system", node._system_prompt),
        ("user", "q1"),
        ("assistant", "a1"),
        ("latest_reminder", reminder),
        ("user", "q2"),
    ]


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


def test_all_reasoning_nodes_include_history_before_current_user():
    history = [Message.user("q1"), Message.assistant("a1")]

    intent = IntentNode(
        FakeClient(make_intent_response(rewritten_query="kw", need_search=False))
    )
    asyncio.run(intent.forward({"query": "q2", "history": history}))
    assert [(m.role, m.content) for m in intent._client.sent] == [
        ("system", intent._system_prompt),
        ("user", "q1"),
        ("assistant", "a1"),
        ("user", "q2"),
    ]

    reflect = ReflectNode(FakeClient(make_reflect_response(action="answer", reason="ok")))
    asyncio.run(reflect.forward({"query": "q2", "history": history}))
    assert [(m.role, m.content) for m in reflect._client.sent[:3]] == [
        ("system", reflect._system_prompt),
        ("user", "q1"),
        ("assistant", "a1"),
    ]
    assert reflect._client.sent[3].role == "user"
    assert "原始问题：q2" in reflect._client.sent[3].content

    answer = AnswerNode(FakeClient(chunks=[ChatChunk(content="答")]))
    asyncio.run(answer.forward({"query": "q2", "history": history}))
    assert [(m.role, m.content) for m in answer._client.sent[:3]] == [
        ("system", answer._system_prompt),
        ("user", "q1"),
        ("assistant", "a1"),
    ]
    assert answer._client.sent[3].content.startswith("问题：q2\n\n")


def test_latest_reminder_follows_history_and_precedes_user():
    reminder = "2026-11-09,星期一,,Web,中文"
    node = IntentNode(
        FakeClient(make_intent_response(rewritten_query="kw", need_search=False)),
        latest_reminder=reminder,
    )
    asyncio.run(
        node.forward(
            {
                "query": "q2",
                "history": [Message.user("q1"), Message.assistant("a1")],
            }
        )
    )
    assert [m.role for m in node._client.sent] == [
        "system",
        "user",
        "assistant",
        "latest_reminder",
        "user",
    ]
    assert node._client.sent[3].content == reminder
    assert node._client.sent[4].content == "q2"


def test_all_reasoning_nodes_inject_latest_reminder_before_user():
    reminder = "2026-11-09,星期一,新加坡,Web,中文"
    intent = IntentNode(
        FakeClient(make_intent_response(rewritten_query="kw", need_search=False)),
        latest_reminder=reminder,
    )
    asyncio.run(intent.forward({"query": "q"}))
    assert [m.role for m in intent._client.sent] == ["system", "latest_reminder", "user"]
    assert intent._client.sent[1].content == reminder

    reflect = ReflectNode(
        FakeClient(make_reflect_response(action="answer", reason="ok")),
        latest_reminder=reminder,
    )
    asyncio.run(reflect.forward({"query": "q"}))
    assert [m.role for m in reflect._client.sent] == ["system", "latest_reminder", "user"]
    assert reflect._client.sent[1].content == reminder

    answer = AnswerNode(
        FakeClient(chunks=[ChatChunk(content="答")]),
        latest_reminder=reminder,
    )
    asyncio.run(answer.forward({"query": "q"}))
    assert [m.role for m in answer._client.sent] == ["system", "latest_reminder", "user"]
    assert answer._client.sent[1].content == reminder


def test_intent_latest_reminder_callable_resolved_each_forward():
    values = iter(["first", "second"])
    client = FakeClient(make_intent_response(rewritten_query="kw", need_search=False))
    node = IntentNode(client, latest_reminder=lambda: next(values))
    asyncio.run(node.forward({"query": "q1"}))
    asyncio.run(node.forward({"query": "q2"}))
    reminders = [m.content for m in client.sent if m.role == "latest_reminder"]
    assert reminders == ["first", "second"]
    assert [m.content for m in client.sent if m.role == "user"] == ["q1", "q2"]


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
