import asyncio

from helpers import CountNode, make_loop_graph

from search_harness.graph import Graph, Runner, replay_fork


class MetaStepCountGraph:
    """路由谓词读取 _meta.step_count 的图：验证 replay 计步语义。"""

    @staticmethod
    def build():
        graph = Graph()
        graph.add_node("count", CountNode())
        graph.add_edge("count", "count", when=lambda p: p["_meta"]["step_count"] < 2)
        graph.set_entry("count")
        return graph


def test_replay_from_entry():
    graph = make_loop_graph()
    original = asyncio.run(Runner(graph).run({"count": 0}))
    forked = asyncio.run(replay_fork(graph, original, fork_step=0))
    assert forked.final_payload["count"] == 3
    assert forked.meta["fork_at"] == 0
    assert forked.meta["fork_node"] == "count"
    assert forked.meta["forked_from"] is None
    assert forked.meta["trace_id"]
    # 重放不污染原始轨迹的快照
    assert [s.payload["count"] for s in original.steps] == [1, 2, 3]
    assert original.final_payload["count"] == 3


def test_replay_from_mid_trajectory():
    graph = make_loop_graph()
    original = asyncio.run(Runner(graph).run({"count": 0}))
    # 以 step0 的快照（count=1）为输入，重新执行第 1 步的节点；
    # 默认预算 = fork 点后的剩余步数（2）
    forked = asyncio.run(replay_fork(graph, original, fork_step=1))
    assert len(forked.steps) == 2
    assert forked.final_payload["count"] == 3
    assert forked.meta["fork_at"] == 1


def test_replay_default_budget_is_remaining_steps():
    # 原轨迹 5 步被截断；fork 在最后一步，剩余预算 = 1
    graph = make_loop_graph(limit=100)
    original = asyncio.run(Runner(graph, max_iters=5).run({"count": 0}))
    assert len(original.steps) == 5 and original.truncated

    forked = asyncio.run(replay_fork(graph, original, fork_step=4))
    # 重放第 5 步（输入 count=4 → 输出 count=5），预算耗尽即止
    assert len(forked.steps) == 1
    assert forked.final_payload["count"] == 5


def test_replay_explicit_max_iters_zero():
    # 显式 max_iters=0 不再被当"未设"：Runner 语义为执行 1 步后截断
    graph = make_loop_graph()
    original = asyncio.run(Runner(graph).run({"count": 0}))
    forked = asyncio.run(replay_fork(graph, original, fork_step=0, max_iters=0))
    assert len(forked.steps) == 1
    assert forked.truncated is True


def test_replay_on_output_injection():
    graph = make_loop_graph()
    original = asyncio.run(Runner(graph).run({"count": 0}))

    async def inject(node, payload):
        payload["count"] = 99

    forked = asyncio.run(replay_fork(graph, original, fork_step=0, on_output=inject))
    # 注入在路由之前生效：count=99 后不再回环
    assert len(forked.steps) == 1
    assert forked.final_payload["count"] == 99


def test_replay_meta_step_count_continues_from_fork():
    graph = MetaStepCountGraph.build()
    # 原轨迹 3 步（step_count 0,1,2 后自然终止）
    original = asyncio.run(Runner(graph).run({"count": 0}))
    assert len(original.steps) == 3

    # fork_step=1 且 start_step=1：重放的 step_count 从 1 起算，
    # 谓词 <2 → 只再走 2 步（而非按 0 起算走 3 步）
    forked = asyncio.run(replay_fork(graph, original, fork_step=1))
    assert len(forked.steps) == 2
    assert [s.payload["_meta"]["step_count"] for s in forked.steps] == [1, 2]


def test_fork_initial_payload_strips_meta():
    graph = make_loop_graph()
    original = asyncio.run(Runner(graph).run({"count": 0}))
    # fork_step>0 的输入（step0 快照）含 _meta：剥离后才作为 initial_payload
    forked = asyncio.run(replay_fork(graph, original, fork_step=1))
    assert "_meta" not in forked.initial_payload
    # 但重放步骤自身的 payload 快照仍带 _meta（在线行为一致）
    assert "_meta" in forked.steps[0].payload


def test_chained_fork_keeps_absolute_step_count():
    graph = make_loop_graph()
    original = asyncio.run(Runner(graph).run({"count": 0}))
    # 根轨迹 step_count 0,1,2；fork@1 后绝对计步 1,2
    fork1 = asyncio.run(replay_fork(graph, original, fork_step=1))
    assert [s.payload["_meta"]["step_count"] for s in fork1.steps] == [1, 2]

    # fork 的 fork：基准取源轨迹该步的绝对 step_count=2，而非重新从 1 起算
    fork2 = asyncio.run(replay_fork(graph, fork1, fork_step=1))
    assert [s.payload["_meta"]["step_count"] for s in fork2.steps] == [2]


def test_replay_rejects_snapshotless_trace():
    graph = make_loop_graph()
    snapshotless = asyncio.run(
        Runner(graph, capture_snapshots=False).run({"count": 0})
    )
    # fork_step=0：initial_payload 为 None → 拒绝
    try:
        asyncio.run(replay_fork(graph, snapshotless, fork_step=0))
        raise AssertionError("should have raised")
    except ValueError:
        pass
    # fork_step>0：步骤快照为空 dict → 同样拒绝，而不是把 {} 喂给节点
    try:
        asyncio.run(replay_fork(graph, snapshotless, fork_step=1))
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_replay_errors():
    graph = make_loop_graph()
    original = asyncio.run(Runner(graph).run({"count": 0}))
    for bad in [-1, len(original.steps)]:
        try:
            asyncio.run(replay_fork(graph, original, fork_step=bad))
            raise AssertionError("should have raised")
        except ValueError:
            pass


def test_replay_empty_trajectory_rejected():
    from search_harness.graph.trace import Trajectory

    try:
        asyncio.run(replay_fork(make_loop_graph(), Trajectory(), fork_step=0))
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_replay_rejects_truncated_trace():
    # 服务侧发射上限截断过的轨迹：payload 已打标记，replay 必须显式拒绝
    # 而不是基于垃圾快照静默产出错误结论
    import pytest

    graph = make_loop_graph()
    original = asyncio.run(Runner(graph).run({"count": 0}))
    original.meta["emit_truncated"] = True
    with pytest.raises(ValueError, match="截断"):
        asyncio.run(replay_fork(graph, original, fork_step=1))
