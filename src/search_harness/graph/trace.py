from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class StepRecord:
    node: str
    payload: Dict[str, Any]
    latency_ms: float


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
