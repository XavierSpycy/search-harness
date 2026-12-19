"""测试共享工具：节点 fixture、trace logger 捕获、SSE 解析。"""
import io
import json
import logging
from contextlib import contextmanager

from search_harness.graph import Graph
from search_harness.graph.trace_io import trace_logger
from search_harness.nodes import BaseNode


class CountNode(BaseNode):
    async def forward(self, payload):
        payload["count"] = payload.get("count", 0) + 1
        return payload


def make_loop_graph(limit=3):
    graph = Graph()
    graph.add_node("count", CountNode())
    graph.add_edge("count", "count", when=lambda p: p["count"] < limit)
    graph.set_entry("count")
    return graph


@contextmanager
def capture_trace_logger():
    """把 trace logger 输出接进 StringIO，退出时完整恢复全局状态。"""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    saved_handlers = list(trace_logger.handlers)
    saved_level = trace_logger.level
    saved_propagate = trace_logger.propagate
    trace_logger.handlers[:] = [handler]
    trace_logger.setLevel(logging.INFO)
    trace_logger.propagate = False
    try:
        yield stream
    finally:
        trace_logger.handlers[:] = saved_handlers
        trace_logger.setLevel(saved_level)
        trace_logger.propagate = saved_propagate


def parse_sse(text):
    """解析 SSE 响应文本，返回事件字典列表。"""
    return [
        json.loads(line[len("data: "):])
        for line in text.strip().split("\n\n")
        if line.startswith("data: ")
    ]
