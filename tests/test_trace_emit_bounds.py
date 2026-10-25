"""trace 发射大小上限：三级截断、cap 关闭、失败安全、原对象不可变。"""

import asyncio
import json

from helpers import capture_trace_logger, make_loop_graph

from search_harness.graph import (
    Runner,
    log_trajectory,
    log_trajectory_bounded_safely,
    read_trajectories,
)


def make_trajectory():
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    # 大 payload 内容：可预测地撑大 trace
    trajectory.final_payload["big"] = "x" * 100_000
    return trajectory


def test_within_cap_equals_plain_emit():
    trajectory = make_trajectory()
    with capture_trace_logger() as bounded:
        result = log_trajectory_bounded_safely(trajectory, max_bytes=1_000_000)
    with capture_trace_logger() as plain:
        log_trajectory(trajectory)

    assert result.ok is True
    assert result.truncated is False
    assert result.emitted_bytes == result.original_bytes
    assert bounded.getvalue() == plain.getvalue()


def test_cap_zero_disables_limit():
    trajectory = make_trajectory()
    with capture_trace_logger() as stream:
        result = log_trajectory_bounded_safely(trajectory, max_bytes=0)
    assert result.ok is True
    assert result.truncated is False
    assert json.loads(stream.getvalue().strip())["event"] == "trace"


def test_truncation_level_one_drops_llm_calls(tmp_path):
    # payload 保持小（无 big 字段）：超限全来自 llm_calls → 一级截断即够
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    trajectory.llm_calls = [({"model": "m"}, {"choices": [{"huge": "y" * 50_000}]})]
    with capture_trace_logger() as stream:
        result = log_trajectory_bounded_safely(trajectory, max_bytes=20_000)

    assert result.ok is True
    assert result.truncated is True
    assert result.emitted_bytes <= 20_000
    data = json.loads(stream.getvalue().strip())
    assert data["meta"]["emit_truncated"] is True
    assert data["meta"]["emit_original_bytes"] == result.original_bytes
    assert data["llm_calls"] == []
    # 一级截断后 steps 仍完整（payload 未动）
    assert data["steps"][-1]["payload"].get("count") == 3
    # 原 trajectory 未被修改
    assert len(trajectory.llm_calls) == 1


def test_truncation_level_two_marks_payloads(tmp_path):
    trajectory = make_trajectory()
    with capture_trace_logger() as stream:
        result = log_trajectory_bounded_safely(trajectory, max_bytes=4096)

    assert result.truncated is True
    assert result.emitted_bytes <= 4096
    data = json.loads(stream.getvalue().strip())
    # 步数与归因信息保留，payload 打标记
    assert len(data["steps"]) == 3
    assert all(step["payload"] == {"_truncated": True} for step in data["steps"])
    assert all(step["node"] == "count" for step in data["steps"])
    assert "initial_payload" not in data and "final_payload" not in data
    # 原 trajectory 未被修改
    assert trajectory.steps[-1].payload["count"] == 3


def test_truncated_trace_parseable_by_tolerant_reader(tmp_path):
    trajectory = make_trajectory()
    with capture_trace_logger() as stream:
        result = log_trajectory_bounded_safely(trajectory, max_bytes=4096)

    assert result.truncated is True
    log_file = tmp_path / "service.log"
    log_file.write_text("INFO:uvicorn.access: GET /health 200\n" + stream.getvalue(), encoding="utf-8")
    restored = list(read_trajectories(str(log_file), strict=False))
    assert len(restored) == 1
    assert restored[0].meta["emit_truncated"] is True
    assert [s.node for s in restored[0].steps] == ["count", "count", "count"]


def test_extreme_cap_still_emits_valid_envelope():
    trajectory = make_trajectory()
    trajectory.meta["trace_id"] = "abc123"
    trajectory.meta["graph_hash"] = "deadbeef"
    trajectory.meta["junk"] = "z" * 50_000
    with capture_trace_logger() as stream:
        result = log_trajectory_bounded_safely(trajectory, max_bytes=1024)

    assert result.ok is True
    assert result.truncated is True
    assert result.emitted_bytes <= 1024
    data = json.loads(stream.getvalue().strip())
    # 三级截断：meta 只留标识字段 + 步序摘要
    assert set(data["meta"]) == {
        "trace_id",
        "graph_hash",
        "emit_truncated",
        "emit_original_bytes",
        "emit_step_count",
        "emit_step_nodes",
    }
    assert data["meta"]["trace_id"] == "abc123"


def test_unserializable_payload_returns_failure():
    trajectory = make_trajectory()
    trajectory.final_payload["weird"] = object()
    with capture_trace_logger() as stream:
        result = log_trajectory_bounded_safely(trajectory, max_bytes=4096)
    assert result.ok is False
    assert stream.getvalue() == ""


def test_original_trajectory_never_mutated():
    trajectory = make_trajectory()
    trajectory.llm_calls = [({"model": "m"}, {"choices": []})]
    original_meta = dict(trajectory.meta)
    log_trajectory_bounded_safely(trajectory, max_bytes=1024)
    assert trajectory.meta == original_meta
    assert trajectory.final_payload["big"] == "x" * 100_000
    # 一级截断的 copy-on-write：原 llm_calls 不被清空
    assert len(trajectory.llm_calls) == 1


def test_many_steps_still_respect_cap():
    # 回归：三级截断只裁 meta 时，步数多会让输出超限（50 步 → 5.6KB > 2KB）
    from helpers import CountNode

    from search_harness.graph import Graph
    from search_harness.graph.runner import Runner

    graph = Graph()
    graph.add_node("count", CountNode())
    graph.add_edge("count", "count", when=lambda p: p["count"] < 50)
    graph.set_entry("count")
    trajectory = asyncio.run(Runner(graph, max_iters=50).run({"count": 0}))
    assert len(trajectory.steps) == 50

    with capture_trace_logger() as stream:
        result = log_trajectory_bounded_safely(trajectory, max_bytes=2048)

    assert result.ok is True
    assert result.truncated is True
    assert result.emitted_bytes <= 2048
    data = json.loads(stream.getvalue().strip())
    # 三级截断：steps 清空，步序摘要进 meta
    assert data["steps"] == []
    assert data["meta"]["emit_step_count"] == 50
    assert data["meta"]["emit_step_nodes"] == ["count"] * 50
