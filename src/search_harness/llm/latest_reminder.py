"""DeepSeek ``latest_reminder`` 用户元信息消息。

格式：``<date>,<weekday>,<location>,<platform>,<language>``；该消息必须紧挨在
所属的 ``user`` 消息之前，且不能插入工具调用与工具结果之间。
"""

from datetime import datetime
from typing import Callable, Literal, Optional, Union

from .schemas import Message

_WEEKDAYS = {
    "中文": ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"),
    "中文繁體": ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"),
    "中文香港": ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"),
    "English": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "日本語": ("月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日", "日曜日"),
    "한국어": ("월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"),
}

LatestReminder = Union[str, Callable[[], str]]


def create_latest_reminder(
    *,
    now: Optional[datetime] = None,
    location: str = "",
    platform: Literal["App", "Web"] = "Web",
    language: str = "中文",
    weekday: Optional[str] = None,
) -> str:
    """生成一条 DeepSeek ``latest_reminder`` 消息内容。

    ``now`` 默认取当前本地时间，日期按该时间所在时区的 ``YYYY-MM-DD`` 输出。
    ``location`` 可选、可为空、可包含逗号。``weekday`` 默认按 ``language``
    自动生成；其他语言请显式传入与 ``language`` 匹配的星期名。
    """
    if platform not in ("App", "Web"):
        raise ValueError(f"platform 必须是 'App' 或 'Web'，收到 {platform!r}")
    if not language:
        raise ValueError("language 不能为空")
    moment = now or datetime.now()
    if weekday is None:
        names = _WEEKDAYS.get(language)
        if names is None:
            raise ValueError(f"不支持自动生成 {language!r} 的星期名，请显式传入 weekday")
        weekday = names[moment.weekday()]
    return ",".join([moment.date().isoformat(), weekday, location, platform, language])


def resolve_latest_reminder(reminder: Optional[LatestReminder]) -> Optional[str]:
    if reminder is None:
        return None
    value = reminder() if callable(reminder) else reminder
    return value or None


def build_user_messages(
    content: str, latest_reminder: Optional[LatestReminder] = None
) -> list[Message]:
    messages: list[Message] = []
    resolved = resolve_latest_reminder(latest_reminder)
    if resolved is not None:
        messages.append(Message.latest_reminder(resolved))
    messages.append(Message.user(content))
    return messages
