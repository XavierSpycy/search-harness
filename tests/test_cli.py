"""CLI 输入解析、模型覆盖、流式输出与资源清理。"""

import asyncio
import io
import json

import pytest

from search_harness import cli
from search_harness.llm.schemas import ChatChunk, ChatResponse, Message


class FakeLLM:
    def __init__(self, fail=False, delay=0.0):
        self.fail = fail
        self.delay = delay
        self.closed = False
        self.sent = []

    async def chat(self, messages, tools=None, response_format=None, **kwargs):
        self.sent.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("boom")
        return ChatResponse(content="q")

    async def chat_stream(self, messages, tools=None, response_format=None, **kwargs):
        self.sent.append(messages)
        yield ChatChunk(content="答")
        yield ChatChunk(content="案")

    async def close(self):
        self.closed = True


class FakeResource:
    def __init__(self):
        self.closed = False
        self.search_payloads = []

    async def search(self, payload):
        self.search_payloads.append(payload)
        return []

    async def close(self):
        self.closed = True


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


def patch_factories(monkeypatch, llm):
    seen_clients = []
    search = FakeResource()

    def fake_default_client(model=None, *, extra_body=None):
        seen_clients.append({"model": model, "extra_body": extra_body})
        return llm

    monkeypatch.setattr(cli, "default_client", fake_default_client)
    monkeypatch.setattr(cli, "default_search", lambda: search)
    return seen_clients, search


def test_parse_input_plain_text():
    assert cli.parse_input("帮我查一下今天的天气") == {"query": "帮我查一下今天的天气"}


def test_parse_input_json_object():
    assert cli.parse_input('{"query": "天气", "extra": 1}') == {
        "query": "天气",
        "extra": 1,
    }
    assert cli.parse_input('  {"query": "天气"}  ') == {"query": "天气"}


def test_parse_input_conversation_array_and_object():
    raw_messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    expected_history = [Message.user("q1"), Message.assistant("a1")]

    payload = cli.parse_input(json.dumps(raw_messages))
    assert payload == {"query": "q2", "history": expected_history}

    wrapped = cli.parse_input(json.dumps({"messages": raw_messages, "extra": 1}))
    assert wrapped == {"query": "q2", "history": expected_history, "extra": 1}

    single = cli.parse_input('[{"role": "user", "content": "你好"}]')
    assert single == {"query": "你好", "history": []}


def test_parse_input_rejects_invalid_messages():
    with pytest.raises(cli.CLIError, match="system"):
        cli.parse_input(
            '[{"role": "system", "content": "x"}, {"role": "user", "content": "q"}]'
        )
    with pytest.raises(cli.CLIError, match="user 或 assistant"):
        cli.parse_input('[{"role": "tool", "content": "x"}]')
    with pytest.raises(cli.CLIError, match="必须是对象"):
        cli.parse_input('["q"]')
    with pytest.raises(cli.CLIError, match="content 必须是字符串"):
        cli.parse_input('[{"role": "user", "content": 1}]')
    with pytest.raises(cli.CLIError, match="非空数组"):
        cli.parse_input('{"messages": []}')
    with pytest.raises(cli.CLIError, match="非空数组"):
        cli.parse_input('{"messages": "q"}')
    with pytest.raises(cli.CLIError, match="最后一条必须是 user"):
        cli.parse_input(
            '[{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]'
        )
    with pytest.raises(cli.CLIError, match="不能为空"):
        cli.parse_input('[{"role": "user", "content": "  "}]')
    with pytest.raises(cli.CLIError, match="不是合法 JSON"):
        cli.parse_input("[bad")


def test_parse_input_rejects_invalid_input():
    with pytest.raises(cli.CLIError, match="不能为空"):
        cli.parse_input("   ")
    with pytest.raises(cli.CLIError, match="不是合法 JSON"):
        cli.parse_input("{bad")
    with pytest.raises(cli.CLIError, match="query"):
        cli.parse_input('{"other": 1}')
    with pytest.raises(cli.CLIError, match="query"):
        cli.parse_input('{"query": "  "}')
    with pytest.raises(cli.CLIError, match="query"):
        cli.parse_input('{"query": 123}')


def test_run_once_streams_answer_and_closes(monkeypatch):
    llm = FakeLLM()
    seen_clients, search = patch_factories(monkeypatch, llm)
    out = io.StringIO()

    trajectory = asyncio.run(
        cli.run_once(
            {"query": "你好"}, model="custom-model", out=out, err=io.StringIO()
        )
    )

    assert out.getvalue() == "答案\n"
    assert trajectory.final_payload["answer"] == "答案"
    assert trajectory.final_payload["rewritten_query"] == "q"
    assert len(llm.sent) == 2
    assert [m.role for m in llm.sent[0]] == ["system", "latest_reminder", "user"]
    assert [m.role for m in llm.sent[1]] == ["system", "latest_reminder", "user"]
    assert search.search_payloads[0].query == "q"
    assert search.search_payloads[0].ori_question == "你好"
    assert seen_clients == [
        {"model": "custom-model", "extra_body": {"thinking": {"type": "disabled"}}}
    ]
    assert llm.closed
    assert search.closed


def test_run_once_passes_conversation_history_to_nodes(monkeypatch):
    llm = FakeLLM()
    patch_factories(monkeypatch, llm)
    payload = cli.parse_input(
        json.dumps(
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
            ]
        )
    )

    trajectory = asyncio.run(
        cli.run_once(payload, out=io.StringIO(), err=io.StringIO())
    )

    rewrite_messages, answer_messages = llm.sent
    assert [m.role for m in rewrite_messages] == [
        "system",
        "user",
        "assistant",
        "latest_reminder",
        "user",
    ]
    assert [m.content for m in rewrite_messages[1:3]] == ["q1", "a1"]
    assert rewrite_messages[4].content == "q2"
    assert [m.role for m in answer_messages] == [
        "system",
        "user",
        "assistant",
        "latest_reminder",
        "user",
    ]
    assert [m.content for m in answer_messages[1:3]] == ["q1", "a1"]
    assert answer_messages[4].content.startswith("问题：q\n\n")
    assert trajectory.final_payload["history"] == [
        Message.user("q1"),
        Message.assistant("a1"),
    ]


def test_run_once_closes_resources_on_failure(monkeypatch):
    llm = FakeLLM(fail=True)
    _, search = patch_factories(monkeypatch, llm)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(
            cli.run_once({"query": "你好"}, out=io.StringIO(), err=io.StringIO())
        )

    assert llm.closed
    assert search.closed


def test_thinking_indicator_animates_on_tty_and_clears():
    async def scenario():
        stream = FakeTTY()
        indicator = cli._ThinkingIndicator(stream, interval=0.001)
        indicator.start()
        await asyncio.sleep(0.05)
        indicator.stop()
        await indicator.close()
        return stream.getvalue()

    value = asyncio.run(scenario())
    assert "Thinking." in value
    assert "Thinking.." in value
    assert "Thinking..." in value
    assert value.endswith("\r" + " " * cli._THINKING_WIDTH + "\r")


def test_thinking_indicator_complete_shows_elapsed(monkeypatch):
    times = iter([100.0, 102.9])

    class FakeTime:
        @staticmethod
        def monotonic():
            return next(times)

    monkeypatch.setattr(cli, "time", FakeTime)

    async def scenario():
        stream = FakeTTY()
        indicator = cli._ThinkingIndicator(stream, interval=0.001)
        indicator.start()
        await asyncio.sleep(0.01)
        indicator.complete()
        await indicator.close()
        return stream.getvalue()

    value = asyncio.run(scenario())
    assert value.endswith(
        "\r" + " " * cli._THINKING_WIDTH + "\rThought for 2 s\n"
    )


def test_thinking_indicator_disabled_for_non_tty():
    async def scenario():
        stream = io.StringIO()
        indicator = cli._ThinkingIndicator(stream, interval=0.001)
        indicator.start()
        await asyncio.sleep(0.01)
        await indicator.close()
        return stream.getvalue()

    assert asyncio.run(scenario()) == ""


def test_run_once_shows_thinking_indicator_until_answer(monkeypatch):
    llm = FakeLLM(delay=0.02)
    patch_factories(monkeypatch, llm)
    out = io.StringIO()
    err = FakeTTY()

    asyncio.run(cli.run_once({"query": "你好"}, out=out, err=err))

    assert out.getvalue() == "答案\n"
    assert "Thinking." in err.getvalue()
    assert "Thought for " in err.getvalue()
    assert err.getvalue().endswith(" s\n")


def test_run_once_debug_outputs_stage_timings_to_stderr(monkeypatch):
    llm = FakeLLM()
    patch_factories(monkeypatch, llm)
    out = io.StringIO()
    err = io.StringIO()

    asyncio.run(cli.run_once({"query": "你好"}, debug=True, out=out, err=err))

    assert out.getvalue() == "答案\n"
    lines = err.getvalue().splitlines()
    assert any(line.startswith("[debug] rewrite:") for line in lines)
    assert any(line.startswith("[debug] search:") for line in lines)
    assert any(line.startswith("[debug] answer:") for line in lines)
    assert any(line.startswith("[debug] time to first chunk:") for line in lines)
    assert any(line.startswith("[debug] total:") for line in lines)


def test_main_accepts_plain_and_json_input(monkeypatch):
    captured = []

    async def fake_run_once(payload, *, model=None, debug=False, out=None):
        captured.append((payload, model, debug))

    monkeypatch.setattr(cli, "_configure_env", lambda: None)
    monkeypatch.setattr(cli, "run_once", fake_run_once)

    assert cli.main(["--input", "今天天气", "--model", "test-model"]) == 0
    assert cli.main(["--input", '{"query": "今天天气", "extra": 1}']) == 0
    assert cli.main(
        [
            "--input",
            '[{"role": "user", "content": "上一轮"}, '
            '{"role": "assistant", "content": "回答"}, '
            '{"role": "user", "content": "今天天气"}]',
            "--debug",
        ]
    ) == 0
    assert captured == [
        ({"query": "今天天气"}, "test-model", False),
        ({"query": "今天天气", "extra": 1}, None, False),
        (
            {
                "query": "今天天气",
                "history": [Message.user("上一轮"), Message.assistant("回答")],
            },
            None,
            True,
        ),
    ]


def test_main_invalid_input_exits_with_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--input", "{bad"])
    assert exc.value.code == 2
    assert "不是合法 JSON" in capsys.readouterr().err


def test_main_runtime_error_returns_1(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_configure_env", lambda: None)

    async def boom(payload, *, model=None, debug=False, out=None):
        raise RuntimeError("缺少环境变量")

    monkeypatch.setattr(cli, "run_once", boom)

    assert cli.main(["--input", "q"]) == 1
    assert "错误：缺少环境变量" in capsys.readouterr().err


def test_main_keyboard_interrupt_returns_130(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_configure_env", lambda: None)

    async def interrupt(payload, *, model=None, debug=False, out=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_once", interrupt)

    assert cli.main(["--input", "q"]) == 130
    assert "已取消" in capsys.readouterr().err


def test_configure_env_prefers_cwd_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("HARNESS_LLM_MODEL=test\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    called = []
    monkeypatch.setattr(cli, "set_env_path", called.append)

    cli._configure_env()

    assert called == [str(env_file)]
