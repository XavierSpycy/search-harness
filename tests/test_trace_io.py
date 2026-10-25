import asyncio
import json
from datetime import datetime

from helpers import capture_trace_logger, make_loop_graph

from search_harness.engines.schemas import PageContent, SearchResult
from search_harness.graph import (
    Graph,
    JsonlTraceWriter,
    Runner,
    TraceSchemaError,
    emit_training_trace,
    read_trajectories,
    trajectory_from_dict,
    trajectory_to_dict,
)
from search_harness.graph import trace_io as trace_io_module
from search_harness.graph.trace_io import SCHEMA_VERSION, log_trajectory, log_trajectory_safely
from search_harness.llm.schemas import Message
from search_harness.nodes import BaseNode


class CountNode(BaseNode):
    async def forward(self, payload):
        payload["count"] = payload.get("count", 0) + 1
        return payload


def make_meta_graph():
    """路由谓词读取 _meta.step_count 的图：验证 replay 计步语义。"""
    graph = Graph()
    graph.add_node("count", CountNode())
    graph.add_edge("count", "count", when=lambda p: p["_meta"]["step_count"] < 2)
    graph.set_entry("count")
    return graph


def test_step_payloads_are_snapshots():
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    # 每一步记录的是该步执行后的状态，而非共享的最终引用
    assert [s.payload["count"] for s in trajectory.steps] == [1, 2, 3]
    assert trajectory.steps[0].payload is not trajectory.steps[1].payload
    # 运行结束后继续修改 final_payload 不影响其他快照，且与最后一步一致
    trajectory.final_payload["count"] = 99
    assert trajectory.steps[-1].payload["count"] == 99
    assert trajectory.steps[0].payload["count"] == 1


def test_initial_payload_snapshot_and_caller_isolation():
    payload = {"count": 0}
    trajectory = asyncio.run(Runner(make_loop_graph()).run(payload))
    assert trajectory.initial_payload == {"count": 0}
    # runner 不再原地污染调用方的 dict
    assert payload == {"count": 0}


def test_truncated_flag():
    graph = Graph()
    graph.add_node("loop", CountNode())
    graph.add_edge("loop", "loop")
    graph.set_entry("loop")

    trajectory = asyncio.run(Runner(graph, max_iters=3).run({}))
    assert trajectory.truncated is True
    assert trajectory.terminated is False

    # 自然结束不算截断（即使步数恰好等于 max_iters）
    bounded = Graph()
    bounded.add_node("once", CountNode())
    bounded.set_entry("once")
    trajectory = asyncio.run(Runner(bounded, max_iters=1).run({}))
    assert trajectory.truncated is False
    assert trajectory.terminated is True


def test_snapshots_off_skips_deepcopy():
    payload = {"count": 0}
    trajectory = asyncio.run(
        Runner(make_loop_graph(), capture_snapshots=False).run(payload)
    )
    assert [s.node for s in trajectory.steps] == ["count", "count", "count"]
    assert all(s.payload == {} for s in trajectory.steps)
    assert trajectory.initial_payload is None
    # 未采样场景业务终态仍可读
    assert trajectory.final_payload["count"] == 3


def test_snapshot_marks_undeepcopyable_values():
    import threading

    payload = {"count": 0, "lock": threading.Lock()}
    trajectory = asyncio.run(Runner(make_loop_graph()).run(payload))
    # 锁不可深拷贝：该 key 打标记占位，其余 key 正常，运行不崩
    assert isinstance(trajectory.steps[-1].payload["lock"], str)
    assert "不可深拷贝" in trajectory.steps[-1].payload["lock"]
    assert [s.payload["count"] for s in trajectory.steps] == [1, 2, 3]
    # 标记替代共享引用：快照不与活 payload 的锁对象纠缠
    assert isinstance(trajectory.initial_payload["lock"], str)


def test_trajectory_roundtrip_with_dataclasses():
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    trajectory.final_payload["results"] = [
        SearchResult(index=0, title="标题", snippet="摘要", url="https://x")
    ]
    trajectory.final_payload["pages"] = [PageContent(url="https://x", content="正文", title="标题")]
    trajectory.final_payload["messages"] = [Message.user("你好")]
    trajectory.meta["trace_id"] = "abc"
    trajectory.llm_calls = [({"model": "m"}, {"choices": []})]

    restored = trajectory_from_dict(trajectory_to_dict(trajectory))

    assert restored.meta == {"trace_id": "abc"}
    assert isinstance(restored.final_payload["results"][0], SearchResult)
    assert restored.final_payload["results"][0].url == "https://x"
    assert isinstance(restored.final_payload["pages"][0], PageContent)
    assert isinstance(restored.final_payload["messages"][0], Message)
    assert restored.final_payload["messages"][0].role == "user"
    assert [s.node for s in restored.steps] == [s.node for s in trajectory.steps]
    assert [s.payload["count"] for s in restored.steps] == [1, 2, 3]
    assert restored.initial_payload == {"count": 0}
    assert restored.llm_calls == [({"model": "m"}, {"choices": []})]


def test_roundtrip_rejects_unknown_schema():
    data = trajectory_to_dict(asyncio.run(Runner(make_loop_graph()).run({"count": 0})))
    data["schema_version"] = 999
    try:
        trajectory_from_dict(data)
        raise AssertionError("should have raised")
    except TraceSchemaError:
        pass


def test_foreign_json_line_is_not_a_trace():
    # 混在日志里的外来 JSON 即使带 schema_version 也按非 trace 拒绝
    try:
        trajectory_from_dict({"schema_version": 1, "event": "startup"})
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_type_tag_collision_preserved():
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    trajectory.final_payload["plain"] = {"_type": "item", "id": 1}
    # 与注册类型撞名但字段不符的普通数据：不崩溃、不丢数据
    trajectory.final_payload["collision"] = {
        "_type": "search_harness.engines.schemas.SearchResult",
        "foo": 1,
    }
    # _type 值为非字符串（dict）：普通数据，不当作类型标签
    trajectory.final_payload["unhashable"] = {"_type": {"id": 1}, "v": 2}
    restored = trajectory_from_dict(trajectory_to_dict(trajectory))
    assert restored.final_payload["plain"] == {"_type": "item", "id": 1}
    assert restored.final_payload["collision"] == {
        "_type": "search_harness.engines.schemas.SearchResult",
        "foo": 1,
    }
    assert restored.final_payload["unhashable"] == {"_type": {"id": 1}, "v": 2}


def test_nan_encoded_as_string():
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    # final_payload 与最后一步快照同对象：去重后 NaN 在最后一步 payload 里
    trajectory.final_payload["score"] = float("nan")
    data = trajectory_to_dict(trajectory)
    assert data["steps"][-1]["payload"]["score"] == "nan"
    # 整条记录是合法 JSON（json.dumps 不报错、不产生 NaN 字面量）
    json.dumps(data)


def test_meta_datetime_and_dataclass_roundtrip():
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    trajectory.meta["started_at"] = datetime(2026, 10, 24, 12, 0, 0)
    trajectory.meta["best"] = SearchResult(index=0, title="t", url="u")
    restored = trajectory_from_dict(trajectory_to_dict(trajectory))
    assert restored.meta["started_at"] == "2026-10-24T12:00:00"
    assert isinstance(restored.meta["best"], SearchResult)
    assert restored.meta["best"].url == "u"


def test_final_payload_dedup_on_serialize():
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    data = trajectory_to_dict(trajectory)
    # run 产出的轨迹 final_payload 与最后一步快照相同：序列化时省略整个 key
    assert "final_payload" not in data
    restored = trajectory_from_dict(data)
    assert restored.final_payload == restored.steps[-1].payload
    assert restored.final_payload["count"] == 3


def test_explicit_null_final_payload_not_fabricated():
    # steps 非空但 final_payload 显式为 None 的轨迹：roundtrip 不得凭空补出 final
    from search_harness.graph.trace import StepRecord, Trajectory

    trajectory = Trajectory(
        steps=[StepRecord(node="count", payload={"count": 1}, latency_ms=1.0)],
        final_payload=None,
    )
    data = trajectory_to_dict(trajectory)
    assert data["final_payload"] is None
    restored = trajectory_from_dict(data)
    assert restored.final_payload is None


def test_explicit_null_fields_fall_back_to_defaults():
    # llm_calls/steps 显式 null 视为缺省，不抛 TypeError
    data = trajectory_to_dict(asyncio.run(Runner(make_loop_graph()).run({"count": 0})))
    data["llm_calls"] = None
    data["steps"] = None
    restored = trajectory_from_dict(data)
    assert restored.llm_calls == []
    assert restored.steps == []
    # steps 被清空后无法还原去重的 final_payload：按显式缺省处理
    assert restored.final_payload is None


def test_llm_calls_shape_validated():
    data = trajectory_to_dict(asyncio.run(Runner(make_loop_graph()).run({"count": 0})))
    data["llm_calls"] = [{"body": {}, "response": {}}]
    try:
        trajectory_from_dict(data)
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_jsonl_writer_roundtrip(tmp_path):
    writer = JsonlTraceWriter(str(tmp_path))
    t1 = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    t2 = asyncio.run(Runner(make_loop_graph(limit=1)).run({"count": 10}))
    asyncio.run(writer.write(t1))
    asyncio.run(writer.write(t2))
    writer.close()

    restored = list(read_trajectories(str(writer.path)))
    assert len(restored) == 2
    assert restored[0].final_payload["count"] == 3
    assert restored[1].final_payload["count"] == 11


def test_log_trajectory_emits_pure_json_line():
    with capture_trace_logger() as stream:
        trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
        log_trajectory(trajectory)

    # 一行纯 JSON，无日志前缀，与落盘 schema 一致
    data = json.loads(stream.getvalue().strip())
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["event"] == "trace"
    restored = trajectory_from_dict(data)
    assert restored.final_payload["count"] == 3
    assert [s.payload["count"] for s in restored.steps] == [1, 2, 3]


def test_log_trajectory_safely_never_raises():
    # 载荷含不可序列化对象：裸发射会炸，安全发射只返回 False
    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    trajectory.final_payload["weird"] = object()
    try:
        log_trajectory(trajectory)
        raise AssertionError("should have raised")
    except TypeError:
        pass

    with capture_trace_logger():
        assert log_trajectory_safely(trajectory) is False

    # 正常轨迹：安全发射等价裸发射，返回 True 且输出一行
    good = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    with capture_trace_logger() as stream:
        assert log_trajectory_safely(good) is True
    data = json.loads(stream.getvalue().strip())
    assert data["event"] == "trace"


def test_read_trajectories_tolerant_mode(tmp_path):
    writer = JsonlTraceWriter(str(tmp_path))
    asyncio.run(writer.write(asyncio.run(Runner(make_loop_graph()).run({"count": 0}))))
    with open(writer.path, "a", encoding="utf-8") as f:
        # 噪音行 + 带前缀的 trace 行 + 外来 JSON 行 + 花括号噪音行
        f.write("INFO:uvicorn.access: GET /health 200\n")
        f.write("{broken json\n")
        f.write('2026-10-24 12:00:00 INFO search_harness.trace {"event": "trace", "schema_version": 1, "meta": {}, "initial_payload": {"count": 0}, "steps": [{"node": "count", "payload": {"count": 1}, "latency_ms": 0.1}], "final_payload": null, "terminated": false, "truncated": false, "llm_calls": []}\n')
        f.write('{"schema_version": 1, "event": "startup"}\n')
        f.write('INFO payload={"a": not-json}\n')

    restored = list(read_trajectories(str(writer.path), strict=False))
    assert len(restored) == 2
    assert restored[0].final_payload["count"] == 3

    # strict 模式遇到非法行直接报错
    try:
        list(read_trajectories(str(writer.path), strict=True))
        raise AssertionError("should have raised")
    except (json.JSONDecodeError, ValueError):
        pass


def test_read_trajectories_schema_mismatch_raises_even_tolerant(tmp_path):
    writer = JsonlTraceWriter(str(tmp_path))
    asyncio.run(writer.write(asyncio.run(Runner(make_loop_graph()).run({"count": 0}))))
    with open(writer.path, "a", encoding="utf-8") as f:
        f.write('{"event": "trace", "schema_version": 2, "meta": {}, "steps": []}\n')

    try:
        list(read_trajectories(str(writer.path), strict=False))
        raise AssertionError("should have raised")
    except TraceSchemaError:
        pass


def test_read_trajectories_non_utf8_tolerated(tmp_path):
    writer = JsonlTraceWriter(str(tmp_path))
    asyncio.run(writer.write(asyncio.run(Runner(make_loop_graph()).run({"count": 0}))))
    with open(writer.path, "ab") as f:
        f.write(b"\xff\xfe binary noise\n")

    restored = list(read_trajectories(str(writer.path), strict=False))
    assert len(restored) == 1
    assert restored[0].final_payload["count"] == 3


def test_trajectory_requires_keyword_args():
    try:
        from search_harness.graph import Trajectory

        Trajectory([], {}, True, [])  # 位置参数构造应直接 TypeError
        raise AssertionError("should have raised")
    except TypeError:
        pass


# ---- 训练侧 trace 落盘（emit_training_trace）----


def _reset_training_writer(monkeypatch):
    monkeypatch.setattr(trace_io_module, "_training_writer_initialized", False)
    monkeypatch.setattr(trace_io_module, "_training_writer", None)


def test_training_trace_writes_per_process_file(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_OUTPUT_DIR", str(tmp_path))
    _reset_training_writer(monkeypatch)

    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    assert asyncio.run(emit_training_trace(trajectory)) is True

    import os

    expected = tmp_path / f"traces_pid{os.getpid()}.jsonl"
    assert expected.exists()
    restored = list(read_trajectories(str(expected)))
    assert len(restored) == 1
    assert restored[0].final_payload["count"] == 3
    # 行内容与落盘 schema 一致（非日志前缀格式）
    first_line = expected.read_text(encoding="utf-8").splitlines()[0]
    assert json.loads(first_line)["event"] == "trace"


def test_training_trace_writer_is_per_process_singleton(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_OUTPUT_DIR", str(tmp_path))
    _reset_training_writer(monkeypatch)

    import os

    writer1 = trace_io_module._get_training_writer()
    writer2 = trace_io_module._get_training_writer()
    assert writer1 is writer2  # 单例
    assert os.getpid() != 0  # 文件名来自 pid（每进程一个文件，防跨进程交错）
    writer1.close()


def test_training_trace_falls_back_to_logger_without_env(monkeypatch):
    monkeypatch.delenv("TRACE_OUTPUT_DIR", raising=False)
    _reset_training_writer(monkeypatch)

    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    with capture_trace_logger() as stream:
        assert asyncio.run(emit_training_trace(trajectory)) is True
    data = json.loads(stream.getvalue().strip())
    assert data["event"] == "trace"
    assert trace_io_module._get_training_writer() is None


def test_training_trace_failure_returns_false(tmp_path, monkeypatch):
    # 落盘目录不可写（文件当父目录 → mkdir 失败）：失败只返回 False，绝不上抛
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    monkeypatch.setenv("TRACE_OUTPUT_DIR", str(blocker / "sub"))
    _reset_training_writer(monkeypatch)

    trajectory = asyncio.run(Runner(make_loop_graph()).run({"count": 0}))
    assert asyncio.run(emit_training_trace(trajectory)) is False
