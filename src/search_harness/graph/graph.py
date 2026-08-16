from typing import Any, Callable, Dict, Optional

from search_harness.nodes.base import BaseNode


class Graph:
    def __init__(self):
        self._nodes: Dict[str, BaseNode] = {}
        self._edges: Dict[str, list] = {}
        self._entry: Optional[str] = None

    def add_node(self, name: str, node: BaseNode) -> None:
        self._nodes[name] = node

    def add_edge(
        self,
        src: str,
        dst: str,
        when: Optional[Callable[[Dict[str, Any]], bool]] = None,
        priority: int = 0,
    ) -> None:
        self._edges.setdefault(src, []).append((priority, when, dst))
        self._edges[src].sort(key=lambda e: e[0], reverse=True)

    def set_entry(self, name: str) -> None:
        self._entry = name

    @property
    def entry(self) -> Optional[str]:
        return self._entry

    def get_node(self, name: str) -> BaseNode:
        return self._nodes[name]

    def route(self, name: str, payload: Dict[str, Any]) -> Optional[str]:
        for _, when, dst in self._edges.get(name, []):
            if when is None or when(payload):
                return dst
        return None
