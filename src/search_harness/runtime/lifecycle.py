"""进程内 in-flight 任务追踪与优雅关闭。

服务 shutdown 顺序：新请求 503 → 等待 in-flight 完成（有上限）→
超时取消并回收 → 关闭依赖（LLM/引擎）。只追踪应用层后台任务
（runner/finish）；SSE 生成器本体由 ASGI server 管理。
"""
import asyncio
import logging
import time
from typing import Set

_logger = logging.getLogger(__name__)

# 取消后的二次回收上限：吞掉/延迟 CancelledError 的任务不能无限拖住 shutdown
_RECLAIM_TIMEOUT = 1.0


class InFlightTracker:
    """追踪后台任务；drain 等待完成或超时取消（含 drain 期间新 track 的任务）。"""

    def __init__(self):
        self._tasks: Set[asyncio.Task] = set()

    @property
    def active(self) -> int:
        return len(self._tasks)

    def track(self, task: asyncio.Task) -> asyncio.Task:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def drain(self, timeout: float) -> int:
        """等待全部任务完成；超时则取消剩余并二次回收（二次回收也有上限）。

        返回被取消的任务数。drain 期间新 track 的任务会纳入等待
        （每一轮完成后重新快照），直到总预算耗尽。
        """
        deadline = time.monotonic() + timeout
        cancelled_total = 0
        while True:
            tasks = list(self._tasks)
            if not tasks:
                return cancelled_total
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                for task in tasks:
                    task.cancel()
                await asyncio.wait(tasks, timeout=_RECLAIM_TIMEOUT)
                return cancelled_total + len(tasks)
            _, pending = await asyncio.wait(tasks, timeout=remaining)
            if not pending:
                # 全部完成：再拍快照，纳入等待期间新 track 的任务
                continue
            for task in pending:
                task.cancel()
            await asyncio.wait(pending, timeout=_RECLAIM_TIMEOUT)
            return cancelled_total + len(pending)
