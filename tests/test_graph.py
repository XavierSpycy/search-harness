import asyncio

from search_harness.graph import Graph, Runner
from search_harness.nodes import BaseNode


class CountNode(BaseNode):
    async def forward(self, payload):
        payload["count"] = payload.get("count", 0) + 1
        return payload


class StopNode(BaseNode):
    async def forward(self, payload):
        payload["stopped"] = True
        return payload


def run(coro):
    return asyncio.run(coro)


def test_conditional_edge_and_loop():
    graph = Graph()
    graph.add_node("count", CountNode())
    graph.add_node("stop", StopNode())
    graph.add_edge("count", "count", when=lambda p: p["count"] < 3)
    graph.add_edge("count", "stop")
    graph.set_entry("count")

    trajectory = run(Runner(graph).run({"count": 0}))
    assert trajectory.terminated
    assert [s.node for s in trajectory.steps] == ["count", "count", "count", "stop"]
    assert trajectory.final_payload["stopped"] is True


def test_priority_routing():
    graph = Graph()
    graph.add_node("a", CountNode())
    graph.add_node("b", StopNode())
    graph.add_edge("a", "b", when=lambda p: p["count"] >= 0, priority=2)
    graph.add_edge("a", "a", when=lambda p: p["count"] < 10, priority=1)
    graph.set_entry("a")

    trajectory = run(Runner(graph).run({}))
    assert [s.node for s in trajectory.steps] == ["a", "b"]


def test_max_iters_truncation():
    graph = Graph()
    graph.add_node("loop", CountNode())
    graph.add_edge("loop", "loop")
    graph.set_entry("loop")

    trajectory = run(Runner(graph, max_iters=3).run({}))
    assert trajectory.terminated is False
    assert len(trajectory.steps) == 3


def test_step_and_reset():
    graph = Graph()
    graph.add_node("a", CountNode())
    graph.add_node("b", StopNode())
    graph.add_edge("a", "b")
    graph.set_entry("a")

    runner = Runner(graph)
    runner.reset({})
    first = run(runner.step())
    assert first.node == "a" and first.done is False
    assert first.payload["_meta"]["current_node"] == "a"
    second = run(runner.step())
    assert second.node == "b" and second.done is True

    runner.reset({"fresh": True})
    again = run(runner.step())
    assert again.payload["fresh"] is True and again.done is False


def test_step_after_done_raises():
    graph = Graph()
    graph.add_node("a", CountNode())
    graph.set_entry("a")

    runner = Runner(graph)
    run(runner.run({}))
    try:
        run(runner.step())
        raise AssertionError("should have raised")
    except RuntimeError:
        pass
