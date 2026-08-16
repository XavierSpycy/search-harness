from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class StepRecord:
    node: str
    payload: Dict[str, Any]
    latency_ms: float


@dataclass
class Trajectory:
    steps: List[StepRecord] = field(default_factory=list)
    final_payload: Optional[Dict[str, Any]] = None
    terminated: bool = False
    llm_calls: List[tuple] = field(default_factory=list)


class Tracer:
    def on_step(self, node: str, payload: Dict[str, Any], latency_ms: float) -> None:
        pass

    def on_end(self, terminated: bool) -> None:
        pass
