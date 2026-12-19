from search_harness.graph import Graph

from .nodes import SearchR1PolicyNode, SearchR1SearchNode


def build_graph(client, search_engine, max_iters: int = 10) -> Graph:
    graph = Graph()
    graph.add_node("policy", SearchR1PolicyNode(client))
    graph.add_node("search", SearchR1SearchNode(search_engine))
    graph.set_entry("policy")
    graph.add_edge("policy", "search", when=lambda p: p["action"] == "search")
    graph.add_edge("search", "policy")
    return graph
