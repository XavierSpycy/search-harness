"""离线 replay：从轨迹快照恢复执行，产出 shadow fork 分支。

在线服务只负责按采样率保存 trace；节点级对比实验由 replay_fork 离线完成。
fork 的本质是"给定节点输入状态，重新产出该节点的输出"——shadow 场景下
就是冻结模型重采样；未来训练场景复用同一个 seam（Runner 的 on_output
钩子）做 on-policy 注入采样。
"""
import copy
import uuid
from typing import Any, Awaitable, Callable, Dict, Optional

from search_harness.graph.graph import Graph
from search_harness.graph.runner import Runner
from search_harness.graph.trace import Trajectory


async def replay_fork(
    graph: Graph,
    trajectory: Trajectory,
    fork_step: int,
    *,
    max_iters: Optional[int] = None,
    on_output: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
) -> Trajectory:
    """从 fork_step 处重新执行，产生一条新的 shadow 轨迹。

    - fork_step=0：从入口节点重新执行（输入为 initial_payload）；
    - fork_step=k>0：以 step k-1 的快照为输入，重新执行 step k 的节点。
    on_output 在每个节点执行完成后调用，可注入/覆盖替代输出（影响路由）。
    默认步数上限 = fork 点之后原轨迹的剩余步数（保可比性、控成本）；
    _meta.step_count 从 fork_step 起算，与在线执行的计步语义一致。
    每条 fork 自带独立 trace_id，meta 记录 forked_from/ fork_at/ fork_node。
    """
    if not trajectory.steps:
        raise ValueError("无法在空轨迹上 replay")
    if not 0 <= fork_step < len(trajectory.steps):
        raise ValueError(f"fork_step 越界：{fork_step}（轨迹共 {len(trajectory.steps)} 步）")
    if trajectory.meta.get("emit_truncated"):
        # 服务侧发射上限截断过的轨迹：payload 已不可用（打标记/清空），
        # 基于垃圾快照 replay 会静默产出错误结论——显式拒绝
        raise ValueError(
            "截断的 trace 不可 replay（meta.emit_truncated）：步骤 payload 已不可用"
        )

    start_node = trajectory.steps[fork_step].node
    input_payload = (
        trajectory.initial_payload if fork_step == 0 else trajectory.steps[fork_step - 1].payload
    )
    if input_payload is None or (fork_step > 0 and not input_payload):
        raise ValueError(
            "轨迹缺少步骤快照（可能采集时未开启 capture_snapshots），无法重放"
        )

    # 绝对计步基准：优先取源轨迹该步记录下来的 _meta.step_count，
    # 链式 fork（fork 的 fork）也能延续在线执行的绝对计步语义
    source_meta = trajectory.steps[fork_step].payload.get("_meta")
    base_step_count = fork_step
    if isinstance(source_meta, dict) and isinstance(source_meta.get("step_count"), int):
        base_step_count = source_meta["step_count"]

    # deepcopy 保护源轨迹快照不被 fork 运行的原地修改污染；
    # 剥离 _meta：Runner 每步会重写，且让 fork 的 initial_payload 与根轨迹一致
    input_payload = copy.deepcopy(input_payload)
    input_payload.pop("_meta", None)

    runner = Runner(
        graph,
        max_iters=(
            max_iters if max_iters is not None else len(trajectory.steps) - fork_step
        ),
        on_output=on_output,
    )
    result = await runner.run(
        input_payload, start_node=start_node, start_step=base_step_count
    )
    result.meta.update(
        {
            "trace_id": uuid.uuid4().hex,
            "forked_from": trajectory.meta.get("trace_id"),
            "fork_at": fork_step,
            "fork_node": start_node,
        }
    )
    return result
