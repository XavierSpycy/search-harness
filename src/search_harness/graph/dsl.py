"""Graph JSON DSL：可序列化的图结构与边条件。

动机：lambda 谓词不可序列化，trace 里记录不了图定义，复现不完整。
Expr 同时满足运行时与序列化——既可直接传给 ``Graph.add_edge``
（可调用），也能 roundtrip 成 JSON：

- cmp：字段比较（eq/ne/lt/le/gt/ge/in/not_in/contains/truthy/falsy），
  点路径取值，缺失键按 None 参与比较（比 lambda 更宽容，不会 KeyError）
- and / or / not：布尔组合

``graph_to_dict`` 只序列化结构（节点名、边、谓词、入口）；节点实例
持有 client/engine，由调用方通过 node_factory 注入重建。非 Expr 的
谓词在序列化时显式报错——诚实拒绝，不产出静默失真的定义。

``graph_identity`` 给出结构的稳定哈希，可写进 trace meta 实现复现。
"""
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from search_harness.graph.graph import Graph
from search_harness.nodes.base import BaseNode

_COMPARE_OPS = {"eq", "ne", "lt", "le", "gt", "ge", "in", "not_in", "contains", "truthy", "falsy"}


@dataclass
class Expr:
    """可序列化且可调用的边条件表达式。

    注意：字段名是 cmp_op 而非 cmp——避免与构造助手 Expr.cmp() 在
    类属性上互相遮蔽（dataclass 字段默认值会被同名 classmethod 覆盖）。
    DSL 键名仍为 "cmp"。
    """

    op: str
    args: List[Any] = field(default_factory=list)
    field: Optional[str] = None
    cmp_op: Optional[str] = None
    value: Any = None

    # ---- 构造助手 ----
    @classmethod
    def cmp(cls, field: str, cmp: str, value: Any = None) -> "Expr":
        if cmp not in _COMPARE_OPS:
            raise ValueError(f"未知比较操作：{cmp}（可选 {sorted(_COMPARE_OPS)}）")
        return cls(op="cmp", field=field, cmp_op=cmp, value=value)

    @classmethod
    def and_(cls, *exprs: "Expr") -> "Expr":
        return cls(op="and", args=list(exprs))

    @classmethod
    def or_(cls, *exprs: "Expr") -> "Expr":
        return cls(op="or", args=list(exprs))

    @classmethod
    def not_(cls, expr: "Expr") -> "Expr":
        return cls(op="not", args=[expr])

    # ---- 运行时求值（与 lambda 谓词同签名）----
    def __call__(self, payload: Dict[str, Any]) -> bool:
        if self.op == "cmp":
            return _compare(_resolve(payload, self.field), self.cmp_op, self.value)
        if self.op == "and":
            return all(_eval(arg, payload) for arg in self.args)
        if self.op == "or":
            return any(_eval(arg, payload) for arg in self.args)
        if self.op == "not":
            return not _eval(self.args[0], payload)
        raise ValueError(f"未知表达式操作：{self.op}")

    # ---- 序列化 ----
    def to_dict(self) -> Dict[str, Any]:
        if self.op == "cmp":
            return {"op": "cmp", "field": self.field, "cmp": self.cmp_op, "value": self.value}
        return {"op": self.op, "args": [_to_dict_expr(arg) for arg in self.args]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Expr":
        op = data.get("op")
        if op == "cmp":
            field, cmp_op = data.get("field"), data.get("cmp")
            if not field or not cmp_op:
                # 缺 field/cmp 的 cmp 表达式会退化成恒真/恒假谓词：显式拒绝
                raise ValueError(f"cmp 表达式缺少 field/cmp：{data}")
            return cls.cmp(field, cmp_op, data.get("value"))
        if op in ("and", "or", "not"):
            args = data.get("args")
            if not isinstance(args, list):
                raise ValueError(f"{op} 表达式的 args 必须是列表：{data}")
            if op == "not" and len(args) != 1:
                raise ValueError(f"not 表达式必须恰好一个操作数：{data}")
            return cls(op=op, args=[cls.from_dict(arg) for arg in args])
        raise ValueError(f"未知表达式操作：{op}")


def _eval(arg: Any, payload: Dict[str, Any]) -> bool:
    return arg(payload) if isinstance(arg, Expr) else bool(arg)


def _to_dict_expr(arg: Any) -> Any:
    return arg.to_dict() if isinstance(arg, Expr) else arg


def _resolve(payload: Dict[str, Any], field: Optional[str]) -> Any:
    """点路径取值；任何一层缺失返回 None（比 lambda 的 KeyError 宽容）。"""
    current: Any = payload
    for part in (field or "").split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _compare(actual: Any, cmp: Optional[str], expected: Any) -> bool:
    if cmp in ("eq", "ne", "truthy", "falsy"):
        pass
    elif cmp in ("in", "not_in") and expected is None:
        # DSL 里 value 缺省/null 的成员判断：按缺失语义直接 False，
        # 避免 actual in None 的 TypeError
        return False
    elif cmp == "contains":
        if actual is None or expected is None:
            return False
    else:
        # 排序类比较：任一侧为 None（缺失字段）直接 False，
        # 与 lambda 时代 .get(..., 0) 的宽容语义对齐，避免 TypeError
        if actual is None or expected is None:
            return False
    if cmp == "eq":
        return actual == expected
    if cmp == "ne":
        return actual != expected
    if cmp == "lt":
        return actual < expected
    if cmp == "le":
        return actual <= expected
    if cmp == "gt":
        return actual > expected
    if cmp == "ge":
        return actual >= expected
    if cmp == "in":
        return actual in expected
    if cmp == "not_in":
        return actual not in expected
    if cmp == "contains":
        return expected in actual
    if cmp == "truthy":
        return bool(actual)
    if cmp == "falsy":
        return not bool(actual)
    raise ValueError(f"未知比较操作：{cmp}")


def graph_to_dict(graph: Graph) -> Dict[str, Any]:
    """序列化图结构。非 Expr 谓词（lambda）显式报错。"""
    edges = []
    for src, priority, when, dst in graph.edge_entries():
        if when is not None and not isinstance(when, Expr):
            raise ValueError(
                f"边 {src} -> {dst} 的谓词不可序列化：{when!r}"
                "（lambda 请迁移为 Expr.cmp/and_/or_/not_）"
            )
        edges.append(
            {
                "src": src,
                "dst": dst,
                "priority": priority,
                "when": when.to_dict() if when is not None else None,
            }
        )
    return {
        "entry": graph.entry,
        "nodes": graph.node_names(),
        "edges": edges,
    }


def graph_from_dict(
    data: Dict[str, Any], node_factory: Callable[[str], BaseNode]
) -> Graph:
    """按 DSL 重建图。节点实例由 node_factory(name) 注入（client/engine
    不可序列化，属于调用方）。

    引用完整性在加载时校验：边/入口引用了未定义节点、节点名重复都
    显式报错——坏 DSL 在构建期失败，而不是运行时 KeyError。
    """
    names = data.get("nodes", [])
    if len(set(names)) != len(names):
        raise ValueError(f"节点名重复：{names}")
    for edge in data.get("edges", []):
        src, dst = edge.get("src"), edge.get("dst")
        if src not in names or dst not in names:
            raise ValueError(f"边 {src} -> {dst} 引用了未定义节点（nodes={names}）")
    entry = data.get("entry")
    if entry and entry not in names:
        raise ValueError(f"entry {entry!r} 不在 nodes 中（{names}）")

    graph = Graph()
    for name in names:
        graph.add_node(name, node_factory(name))
    for edge in data.get("edges", []):
        when = edge.get("when")
        graph.add_edge(
            edge["src"],
            edge["dst"],
            when=Expr.from_dict(when) if when is not None else None,
            priority=edge.get("priority", 0),
        )
    if entry:
        graph.set_entry(entry)
    return graph


def graph_identity(graph: Graph) -> Dict[str, str]:
    """图结构的稳定标识（可写进 trace meta）。"""
    canonical = json.dumps(graph_to_dict(graph), sort_keys=True, ensure_ascii=False)
    return {"graph_hash": hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]}
