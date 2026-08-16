import asyncio

from search_harness.graph import Graph, rollout
from search_harness.nodes import BaseNode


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
