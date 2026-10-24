"""Graph JSON DSL：Expr 谓词、图结构序列化、稳定标识。"""
from search_harness.graph import (
    Expr,
    Graph,
    graph_from_dict,
    graph_identity,
    graph_to_dict,
)
from search_harness.nodes import BaseNode
from search_harness.pipelines import build_agentic_search_graph


class DummyNode(BaseNode):
    async def forward(self, payload):
        return payload


def make_node_factory():
    return lambda name: DummyNode()


# ---- Expr 求值 ----


def test_expr_cmp_ops():
    payload = {"count": 3, "action": "search", "tags": ["a", "b"], "nested": {"x": 1}}
    assert Expr.cmp("count", "eq", 3)(payload) is True
    assert Expr.cmp("count", "ne", 2)(payload) is True
    assert Expr.cmp("count", "lt", 5)(payload) is True
    assert Expr.cmp("count", "le", 3)(payload) is True
    assert Expr.cmp("count", "gt", 5)(payload) is False
    assert Expr.cmp("count", "ge", 3)(payload) is True
    assert Expr.cmp("action", "in", ["search", "fetch"])(payload) is True
    assert Expr.cmp("action", "not_in", ["fetch"])(payload) is True
    assert Expr.cmp("tags", "contains", "a")(payload) is True
    assert Expr.cmp("count", "truthy")(payload) is True
    assert Expr.cmp("missing", "falsy")(payload) is True
    # 点路径取值
    assert Expr.cmp("nested.x", "eq", 1)(payload) is True


def test_expr_missing_field_lenient():
    # 缺失字段按 None 参与比较：排序类为 False、eq/truthy 自然为 False
    payload = {}
    assert Expr.cmp("missing", "ge", 0)(payload) is False
    assert Expr.cmp("missing", "eq", 0)(payload) is False
    assert Expr.cmp("missing", "truthy")(payload) is False
    assert Expr.cmp("missing", "falsy")(payload) is True
    assert Expr.cmp("missing", "contains", "x")(payload) is False
    # 成员判断的 expected 为 None（DSL value 缺省/null）：按缺失语义 False，
    # 绝不 TypeError
    assert Expr.cmp("action", "in", None)(payload) is False
    assert Expr.cmp("action", "not_in", None)(payload) is False


def test_expr_from_dict_rejects_malformed():
    # cmp 缺 field/cmp：会退化成恒真/恒假谓词，显式拒绝
    for bad in [{"op": "cmp", "cmp": "eq", "value": 1}, {"op": "cmp", "field": "x"}]:
        try:
            Expr.from_dict(bad)
            raise AssertionError("should have raised")
        except ValueError:
            pass
    # not 元数必须恰好 1
    try:
        Expr.from_dict({"op": "not", "args": []})
        raise AssertionError("should have raised")
    except ValueError:
        pass
    # args 必须是列表
    try:
        Expr.from_dict({"op": "and", "args": None})
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_graph_from_dict_rejects_broken_references():
    factory = make_node_factory()
    # 边引用未定义节点
    try:
        graph_from_dict(
            {"entry": "a", "nodes": ["a"], "edges": [{"src": "a", "dst": "ghost"}]},
            factory,
        )
        raise AssertionError("should have raised")
    except ValueError:
        pass
    # entry 不在 nodes
    try:
        graph_from_dict({"entry": "ghost", "nodes": ["a"], "edges": []}, factory)
        raise AssertionError("should have raised")
    except ValueError:
        pass
    # 节点名重复
    try:
        graph_from_dict({"entry": "a", "nodes": ["a", "a"], "edges": []}, factory)
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_expr_combinators():
    payload = {"a": 1, "b": 2}
    assert Expr.and_(Expr.cmp("a", "eq", 1), Expr.cmp("b", "gt", 1))(payload) is True
    assert Expr.and_(Expr.cmp("a", "eq", 1), Expr.cmp("b", "gt", 5))(payload) is False
    assert Expr.or_(Expr.cmp("a", "eq", 9), Expr.cmp("b", "eq", 2))(payload) is True
    assert Expr.not_(Expr.cmp("a", "eq", 1))(payload) is False


def test_expr_roundtrip():
    expr = Expr.and_(
        Expr.cmp("count", "ge", 2),
        Expr.not_(Expr.cmp("action", "eq", "stop")),
    )
    restored = Expr.from_dict(expr.to_dict())
    payload = {"count": 3, "action": "go"}
    assert restored(payload) is True
    assert restored({"count": 1, "action": "go"}) is False
    assert restored({"count": 3, "action": "stop"}) is False


def test_expr_rejects_unknown_ops():
    try:
        Expr.cmp("x", "bogus")
        raise AssertionError("should have raised")
    except ValueError:
        pass


# ---- 图结构序列化 ----


def make_serializable_graph():
    graph = Graph()
    graph.add_node("a", DummyNode())
    graph.add_node("b", DummyNode())
    graph.add_edge("a", "b", when=Expr.cmp("go", "truthy"), priority=2)
    graph.add_edge("a", "a", when=Expr.and_(Expr.cmp("retry", "lt", 3)), priority=1)
    graph.set_entry("a")
    return graph


def test_graph_to_dict_and_roundtrip():
    graph = make_serializable_graph()
    data = graph_to_dict(graph)
    assert data["entry"] == "a"
    assert data["nodes"] == ["a", "b"]
    assert len(data["edges"]) == 2

    rebuilt = graph_from_dict(data, make_node_factory())
    assert graph_to_dict(rebuilt) == data
    # 路由语义一致
    assert rebuilt.route("a", {"go": True}) == "b"
    assert rebuilt.route("a", {"go": False, "retry": 1}) == "a"
    assert rebuilt.route("a", {"go": False, "retry": 5}) is None


def test_graph_to_dict_rejects_lambda_predicate():
    graph = Graph()
    graph.add_node("a", DummyNode())
    graph.add_edge("a", "a", when=lambda p: p.get("x"))
    try:
        graph_to_dict(graph)
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_graph_identity_stable_and_distinct():
    graph = make_serializable_graph()
    first = graph_identity(graph)["graph_hash"]
    assert first == graph_identity(graph)["graph_hash"]

    other = make_serializable_graph()
    other.add_edge("a", "b", when=Expr.cmp("go", "falsy"), priority=3)
    assert graph_identity(other)["graph_hash"] != first


def test_pipelines_graph_serializes():
    # 真实服务图：全部谓词已迁移为 Expr，可完整序列化且路由语义不变
    graph = build_agentic_search_graph(None, None, None)
    data = graph_to_dict(graph)
    assert len(data["nodes"]) == 5

    assert graph.route("intent", {"need_search": True}) == "search"
    assert graph.route("intent", {"need_search": False}) == "answer"
    assert graph.route("reflect", {"action": "search", "search_failed_count": 0}) == "search"
    assert graph.route("reflect", {"action": "fetch", "search_failed_count": 0}) == "fetch"
    # 连续失败达到上限 → 优先走 answer（priority 2）
    assert graph.route("reflect", {"action": "search", "search_failed_count": 2}) == "answer"
    # 无谓词兜底
    assert graph.route("reflect", {"action": "answer"}) == "answer"

    rebuilt = graph_from_dict(data, make_node_factory())
    assert graph_to_dict(rebuilt) == data
