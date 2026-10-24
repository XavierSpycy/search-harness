import asyncio
import json

from search_harness.graph import Graph, ShadowConfig, rollout
from search_harness.nodes import BaseNode

from helpers import capture_trace_logger


class AccumNode(BaseNode):
    async def forward(self, payload):
        payload["total"] = payload.get("total", 0) + 1
        return payload


def make_graph():
    graph = Graph()
    graph.add_node("acc", AccumNode())
    graph.add_edge("acc", "acc", when=lambda p: p["total"] - p.get("start", 0) < 2)
    graph.set_entry("acc")
    return graph


def test_grouping_and_isolation():
    groups = asyncio.run(
        rollout(
            make_graph(),
            [{"start": 0, "total": 0}, {"start": 10, "total": 10}],
            n_per_prompt=3,
        )
    )
    assert len(groups) == 2 and all(len(g) == 3 for g in groups)
    assert all(t.final_payload["total"] == 2 for t in groups[0])
    assert all(t.final_payload["total"] == 12 for t in groups[1])
    assert all(t.terminated for g in groups for t in g)


def test_rollout_emits_traces_with_shadow():
    with capture_trace_logger() as stream:
        asyncio.run(
            rollout(
                make_graph(),
                [{"start": 0, "total": 0}],
                n_per_prompt=2,
                shadow=ShadowConfig(sampling_rate=1.0),
            )
        )

    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    for line in lines:
        data = json.loads(line)
        assert data["event"] == "trace"
        assert data["meta"]["trace_id"]
        # run 产出的轨迹 final_payload 与末步快照一致：序列化时省略该 key
        assert data["steps"][-1]["payload"]["total"] == 2
