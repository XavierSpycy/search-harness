"""DeepSeek latest_reminder 的格式化、消息构造与 HTTP 序列化。"""

import asyncio
import json
from datetime import datetime

import httpx
import pytest

from search_harness.llm import ChatCompletionsClient, Message
from search_harness.llm.latest_reminder import (
    build_user_messages,
    create_latest_reminder,
    resolve_latest_reminder,
)


def test_create_latest_reminder_zh_defaults():
    assert create_latest_reminder(now=datetime(2026, 11, 9)) == (
        "2026-11-09,星期一,,Web,中文"
    )
    assert create_latest_reminder(now=datetime(2026, 11, 9), location="新加坡") == (
        "2026-11-09,星期一,新加坡,Web,中文"
    )


def test_create_latest_reminder_english_and_platform():
    reminder = create_latest_reminder(
        now=datetime(2026, 11, 9),
        location="Singapore",
        platform="App",
        language="English",
    )
    assert reminder == "2026-11-09,Monday,Singapore,App,English"


def test_create_latest_reminder_allows_commas_in_location():
    reminder = create_latest_reminder(
        now=datetime(2026, 11, 9), location="California, US"
    )
    assert reminder == "2026-11-09,星期一,California, US,Web,中文"


def test_create_latest_reminder_custom_weekday():
    reminder = create_latest_reminder(
        now=datetime(2026, 11, 9), language="Deutsch", weekday="Montag"
    )
    assert reminder == "2026-11-09,Montag,,Web,Deutsch"


def test_create_latest_reminder_validation():
    with pytest.raises(ValueError, match="platform"):
        create_latest_reminder(platform="Desktop")
    with pytest.raises(ValueError, match="language"):
        create_latest_reminder(language="")
    with pytest.raises(ValueError, match="weekday"):
        create_latest_reminder(language="Deutsch")


def test_resolve_latest_reminder_and_build_user_messages():
    assert resolve_latest_reminder(None) is None
    assert resolve_latest_reminder("") is None
    assert resolve_latest_reminder("r") == "r"
    assert resolve_latest_reminder(lambda: "r") == "r"

    assert [m.role for m in build_user_messages("q")] == ["user"]
    messages = build_user_messages("q", "reminder")
    assert [m.role for m in messages] == ["latest_reminder", "user"]
    assert messages[0].content == "reminder"
    assert messages[1].content == "q"
    assert [m.role for m in build_user_messages("q", lambda: "")] == ["user"]

    values = iter(["first", "second"])

    def provider():
        return next(values)

    assert build_user_messages("q", provider)[0].content == "first"
    assert build_user_messages("q", provider)[0].content == "second"


def test_chat_completions_serializes_latest_reminder_before_user():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    client = ChatCompletionsClient(
        api_key="test",
        base_url="http://test",
        transport=httpx.MockTransport(handler),
    )
    response = asyncio.run(
        client.chat(
            messages=[
                Message.system("sys"),
                Message.latest_reminder("2026-11-09,星期一,新加坡,Web,中文"),
                Message.user("今天有什么新闻"),
            ]
        )
    )
    asyncio.run(client.close())

    assert response.content == "ok"
    assert bodies[0]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "latest_reminder", "content": "2026-11-09,星期一,新加坡,Web,中文"},
        {"role": "user", "content": "今天有什么新闻"},
    ]
