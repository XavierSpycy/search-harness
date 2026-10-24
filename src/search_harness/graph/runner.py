import copy
from typing import Any, Awaitable, Callable, Dict, List, Optional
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
    def __init__(
        self,
        graph: Graph,
        max_iters: int = 10,
        on_output: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
        capture_snapshots: bool = True,
    ):
        self._graph = graph
        self._max_iters = max_iters
        self._on_output = on_output
        # 关闭时不做每步深拷贝：服务端未采样请求无需快照，省掉 O(steps²) 拷贝
        self._capture_snapshots = capture_snapshots
        self._payload: Optional[Dict[str, Any]] = None
        self._initial_payload: Optional[Dict[str, Any]] = None
        self._current: Optional[str] = None
        self._step_count = 0
        self._start_step = 0
        self._done = False
        self._truncated = False
        self._tracer: Optional[Tracer] = None
        self._steps: List[StepRecord] = []
        self._llm_calls: List[tuple] = []

    def reset(
        self, payload: Dict[str, Any], start_node: Optional[str] = None, start_step: int = 0
    ) -> None:
        # 浅拷贝：节点写入不进调用方的 dict（历史行为是原地污染调用方 payload）
        self._payload = dict(payload)
        self._initial_payload = self._snapshot(payload)
        self._current = start_node or self._graph.entry
        self._step_count = 0
        self._start_step = start_step
        self._done = False
        self._truncated = False
        self._steps = []
        self._llm_calls = []

    def _snapshot(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """步骤级快照。不可拷贝的值打标记占位，保证运行不因快照崩溃。

        按顶层 key 逐个 deepcopy：单个 key 失败只标记该 key，其余照常；
        绝不与活 payload 共享嵌套引用——否则后续步骤会追溯改写已记录的快照。
        capture_snapshots 关闭且无观察者时返回 None（省拷贝）；
        挂了 Tracer 时必须快照，否则观察者又会拿到活引用。
        """
        if not self._capture_snapshots and self._tracer is None:
            return None
        snapshot: Dict[str, Any] = {}
        for key, value in payload.items():
            try:
                snapshot[key] = copy.deepcopy(value)
            except Exception:
                snapshot[key] = f"<不可深拷贝: {type(value).__name__}>"
        return snapshot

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
            "step_count": self._step_count + self._start_step,
            "max_iters": self._max_iters,
        }

        start = perf_counter()
        call_start = len(self._llm_calls)
        token = current_call_sink.set(self._llm_calls)
        try:
            await self._graph.get_node(node_name).forward(self._payload)
            latency_ms = (perf_counter() - start) * 1000

            # 输出钩子：replay/训练注入替代输出的 seam。
            # 在路由之前调用（注入结果影响走向），且在 sink 作用域内
            # （钩子内的 LLM 调用归属本轨迹，嵌套 Runner 各自互不污染）。
            if self._on_output:
                await self._on_output(node_name, self._payload)

            # 自增放在钩子之后：钩子抛异常时与 forward 抛异常语义一致
            # （计数不前进、无记录），调用方重试 step() 不会跳下标
            self._step_count += 1
        finally:
            current_call_sink.reset(token)

        call_end = len(self._llm_calls)
        next_node = self._graph.route(node_name, self._payload)

        # 快照而非引用：payload 后续会被其他节点原地修改；
        # StepRecord 与观察者（Tracer/StepResult）共享同一份快照
        snapshot = self._snapshot(self._payload)
        self._steps.append(
            StepRecord(
                node=node_name,
                payload=snapshot or {},
                latency_ms=latency_ms,
                call_range=(call_start, call_end) if call_end > call_start else None,
            )
        )
        if self._tracer:
            self._tracer.on_step(node_name, snapshot or {}, latency_ms)

        # 仅在步数预算耗尽且尚未自然结束时才算截断
        truncated = next_node is not None and self._step_count >= self._max_iters
        self._truncated = self._truncated or truncated
        self._current = next_node
        self._done = next_node is None or truncated
        if self._done and self._tracer:
            self._tracer.on_end(terminated=next_node is None, truncated=self._truncated)

        return StepResult(node=node_name, payload=snapshot or {}, done=self._done)

    async def run(
        self,
        payload: Dict[str, Any],
        start_node: Optional[str] = None,
        start_step: int = 0,
    ) -> Trajectory:
        self.reset(payload, start_node=start_node, start_step=start_step)
        while not self._done:
            await self.step()
        # 开启快照时 final_payload 与最后一步快照同一对象：调用方事后修改时，
        # 序列化与 replay 输入保持一致，不会出现快照/终态分叉；
        # 关闭快照时（未采样请求）返回活 payload，保证业务读取终态正确
        final_payload = (
            self._steps[-1].payload
            if self._steps and self._capture_snapshots
            else self._payload
        )
        return Trajectory(
            steps=self._steps,
            final_payload=final_payload,
            terminated=self._current is None,
            truncated=self._truncated,
            llm_calls=self._llm_calls,
            initial_payload=self._initial_payload,
        )
