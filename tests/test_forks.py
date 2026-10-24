"""fork 树：按血缘组树与遍历助手。"""
from search_harness.graph import (
    Trajectory,
    build_fork_tree,
    leaves,
    size,
    walk,
)


def traj(trace_id=None, forked_from=None):
    meta = {}
    if trace_id:
        meta["trace_id"] = trace_id
    if forked_from:
        meta["forked_from"] = forked_from
    return Trajectory(meta=meta)


def test_build_fork_tree_shapes():
    root = traj("r")
    f1 = traj("f1", forked_from="r")
    f2 = traj("f2", forked_from="r")
    f11 = traj("f11", forked_from="f1")

    roots = build_fork_tree([f1, root, f11, f2])
    assert len(roots) == 1
    tree = roots[0]
    assert tree.trace_id == "r"
    assert {c.trace_id for c in tree.children} == {"f1", "f2"}
    f1_node = next(c for c in tree.children if c.trace_id == "f1")
    assert [c.trace_id for c in f1_node.children] == ["f11"]
    assert size(tree) == 4
    assert {n.trace_id for n in leaves(tree)} == {"f2", "f11"}
    assert [n.trace_id for n in walk(tree)] == ["r", "f1", "f11", "f2"]


def test_orphan_and_missing_references_promoted_to_root():
    root = traj("r")
    orphan = traj("o", forked_from="missing")  # 父轨迹不在集合
    anonymous = traj()  # 无 trace_id

    roots = build_fork_tree([orphan, root, anonymous])
    assert len(roots) == 3


def test_self_reference_promoted_to_root():
    selfy = traj("s", forked_from="s")
    roots = build_fork_tree([selfy])
    assert len(roots) == 1
    assert roots[0].children == []


def test_cycle_promoted_to_root():
    # A ↔ B 互相引用：两节点都提升为根，不无限递归
    a = traj("a", forked_from="b")
    b = traj("b", forked_from="a")
    roots = build_fork_tree([a, b])
    assert len(roots) == 2
    assert all(not r.children for r in roots)


def test_cycle_descendants_stay_attached():
    # 环成员的子孙不连带孤儿化：只断环边，子孙仍挂在提升为根的父节点下
    a = traj("a", forked_from="b")
    b = traj("b", forked_from="a")
    c = traj("c", forked_from="a")
    d = traj("d", forked_from="c")
    roots = build_fork_tree([a, b, c, d])
    assert len(roots) == 2
    a_node = next(r for r in roots if r.trace_id == "a")
    assert [child.trace_id for child in a_node.children] == ["c"]
    assert [child.trace_id for child in a_node.children[0].children] == ["d"]


def test_deep_chain_walk_no_recursion_error():
    # 1500 层链式 fork：组树与遍历均为迭代实现，不触发递归上限
    depth = 1500
    trajectories = [traj("t0")]
    for i in range(1, depth):
        trajectories.append(traj(f"t{i}", forked_from=f"t{i-1}"))
    roots = build_fork_tree(trajectories)
    assert len(roots) == 1
    assert size(roots[0]) == depth
    assert len(list(walk(roots[0]))) == depth
    assert len(list(leaves(roots[0]))) == 1


def test_duplicate_trace_id_keeps_first():
    root = traj("r")
    dup = traj("r")
    child = traj("c", forked_from="r")
    roots = build_fork_tree([root, dup, child])
    # 首个 "r" 保留为父节点（child 挂到它下面），重复的 dup 提升为根
    assert len(roots) == 2
    parent = next(r for r in roots if r.children)
    assert parent.trajectory is root
    assert parent.children[0].trace_id == "c"


def test_empty_input():
    assert build_fork_tree([]) == []
