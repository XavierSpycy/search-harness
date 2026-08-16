from typing import Any, Dict, List, Optional
from time import perf_counter
from dataclasses import dataclass

from search_harness.graph.graph import Graph
from search_harness.graph.trace import Tracer, StepRecord, Trajectory
from search_harness.llm.recording import current_call_sink


@dataclass
class StepResult:
    node: str
    payload: Dict[str, Any]
    done: bool


class Runner:
    def __init__(self, graph: Graph, max_iters: int = 10):
        self._graph = graph
        self._max_iters = max_iters
        self._payload: Optional[Dict[str, Any]] = None
        self._current: Optional[str] = None
        self._step_count = 0
        self._done = False
        self._tracer: Optional[Tracer] = None
        self._steps: List[StepRecord] = []

    def reset(self, payload: Dict[str, Any]) -> None:
        self._payload = payload
        self._current = self._graph.entry
        self._step_count = 0
        self._done = False
        self._steps = []
        self._llm_calls: List[tuple] = []

    def attach(self, tracer: Tracer) -> None:
        self._tracer = tracer

    async def step(self) -> StepResult:
        if self._done:
            raise RuntimeError("runner already terminated")
        if self._payload is None:
            raise RuntimeError("runner not reset")
        if self._current is None:
            raise RuntimeError("runner has no entry")

        node_name = self._current
        self._payload["_meta"] = {
            "current_node": node_name,
            "step_count": self._step_count,
            "max_iters": self._max_iters,
        }

        start = perf_counter()
        token = current_call_sink.set(self._llm_calls)
        try:
            await self._graph.get_node(node_name).forward(self._payload)
            latency_ms = (perf_counter() - start) * 1000
            self._step_count += 1
        finally:
            current_call_sink.reset(token)

        next_node = self._graph.route(node_name, self._payload)

        self._steps.append(
            StepRecord(node=node_name, payload=self._payload, latency_ms=latency_ms)
        )
        if self._tracer:
            self._tracer.on_step(node_name, self._payload, latency_ms)

        truncated = self._step_count >= self._max_iters
        self._current = next_node
        self._done = next_node is None or truncated
        if self._done and self._tracer:
            self._tracer.on_end(terminated=next_node is None)

        return StepResult(node=node_name, payload=self._payload, done=self._done)

    async def run(self, payload: Dict[str, Any]) -> Trajectory:
        self.reset(payload)
        while not self._done:
            await self.step()
        return Trajectory(
            steps=self._steps,
            final_payload=self._payload,
            terminated=self._current is None,
            llm_calls=self._llm_calls,
        )
