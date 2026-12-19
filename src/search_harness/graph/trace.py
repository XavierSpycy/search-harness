from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class StepRecord:
    node: str
    payload: Dict[str, Any]
    latency_ms: float
    # 本步产生的 LLM 调用在 trajectory.llm_calls 中的区间 [start, end)；
    # 纯 tool 步（无 LLM 调用）为 None。训练折叠按此归因策略 token
    call_range: Optional[Tuple[int, int]] = None


@dataclass(kw_only=True)
class Trajectory:
    steps: List[StepRecord] = field(default_factory=list)
    final_payload: Optional[Dict[str, Any]] = None
    terminated: bool = False
    truncated: bool = False
    llm_calls: List[tuple] = field(default_factory=list)
    # 入口 payload 快照：replay 从第 0 步 fork 时的输入状态
    initial_payload: Optional[Dict[str, Any]] = None
    # 附加元信息（trace_id、fork 来源等），随序列化一起落盘
    meta: Dict[str, Any] = field(default_factory=dict)


class Tracer:
    def on_step(self, node: str, payload: Dict[str, Any], latency_ms: float) -> None:
        pass

    def on_end(self, terminated: bool, truncated: bool = False) -> None:
        pass
