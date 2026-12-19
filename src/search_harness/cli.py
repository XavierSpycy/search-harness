"""search-harness 命令行入口：单次运行简单的 rewrite → search → answer 图。"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, TextIO

from search_harness.config import set_env_path
from search_harness.graph import Runner, Trajectory
from search_harness.llm.schemas import Message
from search_harness.pipelines import (
    build_simple_search_graph,
    default_client,
    default_search,
)

DEFAULT_MAX_ITERS = 15
_THINKING_FRAMES = ("Thinking.", "Thinking..", "Thinking...")
_THINKING_WIDTH = max(len(frame) for frame in _THINKING_FRAMES)


class CLIError(ValueError):
    """命令行输入错误。"""


class _ThinkingIndicator:
    """等待回答时在 TTY stderr 上显示动态 Thinking 指示。"""

    def __init__(self, stream: TextIO, interval: float = 0.1):
        self._stream = stream
        self._interval = interval
        self._task: Optional[asyncio.Task[None]] = None
        self._active = False
        self._started_at = 0.0

    def _is_tty(self) -> bool:
        isatty = getattr(self._stream, "isatty", None)
        return bool(isatty and isatty())

    def _clear(self) -> None:
        if not self._is_tty():
            return
        self._stream.write("\r" + " " * _THINKING_WIDTH + "\r")
        self._stream.flush()

    async def _animate(self) -> None:
        index = 0
        while True:
            frame = _THINKING_FRAMES[index % len(_THINKING_FRAMES)]
            self._stream.write(f"\r{frame:<{_THINKING_WIDTH}}")
            self._stream.flush()
            index += 1
            await asyncio.sleep(self._interval)

    def start(self) -> None:
        if self._task is not None or not self._is_tty():
            return
        self._active = True
        self._started_at = time.monotonic()
        self._task = asyncio.create_task(self._animate())

    def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        if self._task is not None:
            self._task.cancel()
        self._clear()

    def complete(self) -> None:
        if not self._active:
            return
        self._active = False
        if self._task is not None:
            self._task.cancel()
        elapsed = int(time.monotonic() - self._started_at)
        self._clear()
        self._stream.write(f"Thought for {elapsed} s\n")
        self._stream.flush()

    async def close(self) -> None:
        self.stop()
        task = self._task
        self._task = None
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                pass


def _parse_conversation(value: Any) -> tuple[list[Message], str]:
    if not isinstance(value, list) or not value:
        raise CLIError("--input messages 必须是非空数组")
    messages: list[Message] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise CLIError(f"--input messages[{index}] 必须是对象")
        role = item.get("role")
        if role == "system":
            raise CLIError("不支持 system 消息：系统提示词由 SearchHarness 节点固定，无法覆盖")
        if role not in ("user", "assistant"):
            raise CLIError(f"--input messages[{index}].role 必须是 user 或 assistant")
        content = item.get("content")
        if not isinstance(content, str):
            raise CLIError(f"--input messages[{index}].content 必须是字符串")
        messages.append(Message(role=role, content=content))
    if messages[-1].role != "user":
        raise CLIError("--input messages 最后一条必须是 user 消息")
    query = messages[-1].content
    if not query.strip():
        raise CLIError("--input 最后一条 user 消息不能为空")
    return messages, query


def _payload_from_messages(data: Dict[str, Any]) -> Dict[str, Any]:
    messages, query = _parse_conversation(data["messages"])
    payload = {key: value for key, value in data.items() if key != "messages"}
    payload["query"] = query
    payload["history"] = messages[:-1]
    return payload


def parse_input(raw: str) -> Dict[str, Any]:
    """把 ``--input`` 解析为 Runner 初始 payload。

    纯文本包装为 ``{"query": raw}``；JSON 对象包含非空字符串 ``query`` 时
    原样作为 payload；JSON 对象带 ``messages`` 或直接是 JSON 数组时，按
    多轮对话解析：最后一条必须是 user 消息，作为 ``query``，之前的
    user/assistant 消息作为 ``history``。system 消息不支持（系统提示词由
    节点固定）。
    """
    if not raw.strip():
        raise CLIError("--input 不能为空")
    stripped = raw.strip()
    if not stripped.startswith(("{", "[")):
        return {"query": raw}
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise CLIError(f"--input 不是合法 JSON：{exc}") from exc
    if isinstance(data, list):
        return _payload_from_messages({"messages": data})
    if "messages" in data:
        return _payload_from_messages(data)
    query = data.get("query")
    if not isinstance(query, str) or not query.strip():
        raise CLIError("--input JSON 必须包含非空字符串字段 query 或 messages 数组")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="search-harness",
        description="运行一次 query rewrite → search → answer 并输出回答",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="查询文本、含 query 的 JSON 对象，或含 messages 的多轮对话 JSON（对象或数组）",
    )
    parser.add_argument(
        "--model",
        help="覆盖 HARNESS_LLM_MODEL（默认 deepseek-flash）",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="向 stderr 输出各阶段耗时",
    )
    return parser


def _configure_env() -> None:
    for candidate in (
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ):
        if candidate.is_file():
            set_env_path(str(candidate))
            return


async def _close(resource) -> None:
    close = getattr(resource, "close", None)
    if close is not None:
        await close()


async def run_once(
    payload: Dict[str, Any],
    *,
    model: Optional[str] = None,
    debug: bool = False,
    out: Optional[TextIO] = None,
    err: Optional[TextIO] = None,
) -> Trajectory:
    stream = out or sys.stdout
    debug_stream = err or sys.stderr
    indicator = _ThinkingIndicator(debug_stream)
    client = default_client(
        model=model,
        extra_body={"thinking": {"type": "disabled"}},
    )
    search = None
    started_at = time.monotonic()
    first_chunk_at: Optional[float] = None
    try:
        search = default_search()

        def on_chunk(chunk: str) -> None:
            nonlocal first_chunk_at
            if first_chunk_at is None:
                first_chunk_at = time.monotonic()
            indicator.complete()
            stream.write(chunk)
            stream.flush()

        indicator.start()
        graph = build_simple_search_graph(
            client,
            search,
            on_chunk=on_chunk,
        )
        trajectory = await Runner(graph, max_iters=DEFAULT_MAX_ITERS).run(payload)
        finished_at = time.monotonic()
        stream.write("\n")
        stream.flush()
        if debug:
            _write_debug_summary(
                debug_stream,
                trajectory,
                started_at=started_at,
                finished_at=finished_at,
                first_chunk_at=first_chunk_at,
            )
        return trajectory
    finally:
        await indicator.close()
        await _close(search)
        await _close(client)


def _write_debug_summary(
    stream: TextIO,
    trajectory: Trajectory,
    *,
    started_at: float,
    finished_at: float,
    first_chunk_at: Optional[float],
) -> None:
    for step in trajectory.steps:
        stream.write(f"[debug] {step.node}: {step.latency_ms:.0f} ms\n")
    if first_chunk_at is not None:
        stream.write(
            f"[debug] time to first chunk: "
            f"{(first_chunk_at - started_at) * 1000:.0f} ms\n"
        )
    stream.write(f"[debug] total: {(finished_at - started_at) * 1000:.0f} ms\n")
    stream.flush()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = parse_input(args.input)
    except CLIError as exc:
        parser.error(str(exc))
    _configure_env()
    try:
        asyncio.run(run_once(payload, model=args.model, debug=args.debug))
    except KeyboardInterrupt:
        print("已取消", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0
