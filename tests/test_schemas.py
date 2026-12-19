from search_harness.llm import ChatChunk, ChatResponse, Message, ToolCall


def test_message_factories():
    assert Message.system("s").role == "system"
    assert Message.user("u").role == "user"
    assert Message.assistant("a").role == "assistant"
    assert Message.tool("t", tool_call_id="id1").tool_call_id == "id1"
    reminder = Message.latest_reminder("2026-11-09,星期一,,Web,中文")
    assert reminder.role == "latest_reminder"
    assert reminder.content == "2026-11-09,星期一,,Web,中文"

    call = ToolCall(id="c1", name="fn", arguments={"x": 1})
    msg = Message.assistant("", tool_calls=[call])
    assert msg.tool_calls[0].name == "fn"
    assert Message.assistant("x").tool_calls == []


def test_response_defaults():
    response = ChatResponse()
    assert response.content == ""
    assert response.tool_calls == []
    assert response.usage is None
    assert response.raw is None

    chunk = ChatChunk(content="hi")
    assert chunk.content == "hi"
    assert chunk.tool_calls == []
