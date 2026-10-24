"""在线 shadow 采样与 trace 发射。

请求级采样：入口掷一次硬币决定整条 trajectory 是否作为 trace 发射
（走结构化日志，服务不落盘）。fork 在哪些节点做由离线 replay 时
决定，在线路径不感知。

emit_trace 是采样+身份+发射的共享助手：服务端与离线 rollout
共用一个发射路径，保证 trace 语义一致。
"""
import logging
import math
import random
import uuid
from dataclasses import dataclass
from typing import Optional

from search_harness.config import get_env
from search_harness.graph.trace import Trajectory
from search_harness.graph.trace_io import log_trajectory

SHADOW_SAMPLING_RATE = "SHADOW_SAMPLING_RATE"

_logger = logging.getLogger(__name__)


@dataclass
class ShadowConfig:
    sampling_rate: float = 0.0

    @classmethod
    def from_env(cls) -> "ShadowConfig":
        raw = get_env(SHADOW_SAMPLING_RATE, "0") or "0"
        try:
            rate = float(raw)
        except ValueError:
            _logger.warning(
                "SHADOW_SAMPLING_RATE=%r 无法解析为浮点数，shadow 采样已关闭", raw
            )
            return cls(sampling_rate=0.0)
        if not math.isfinite(rate):
            # NaN/inf 会穿过 min/max clamp 变成 1.0：显式按关闭处理
            _logger.warning("SHADOW_SAMPLING_RATE=%r 非法，shadow 采样已关闭", raw)
            return cls(sampling_rate=0.0)
        return cls(sampling_rate=max(0.0, min(1.0, rate)))

    @property
    def enabled(self) -> bool:
        return self.sampling_rate > 0

    def sample(self, rng: Optional[random.Random] = None) -> bool:
        if self.sampling_rate <= 0:
            return False
        if self.sampling_rate >= 1:
            return True
        return (rng or random).random() < self.sampling_rate


def emit_trace(
    trajectory: Trajectory,
    shadow: ShadowConfig,
    rng: Optional[random.Random] = None,
) -> Optional[str]:
    """按采样率决定是否发射一条 trace；命中则赋 trace_id 并输出一行 JSON。

    返回 trace_id（未命中返回 None）。同步调用；服务端可在
    asyncio.to_thread 中执行以避免阻塞事件循环。
    """
    if not shadow.sample(rng):
        return None
    trace_id = uuid.uuid4().hex
    trajectory.meta["trace_id"] = trace_id
    log_trajectory(trajectory)
    return trace_id
