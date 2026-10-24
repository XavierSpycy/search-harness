"""fork 树：把扁平轨迹集按 meta 血缘组成树，供 shadow 对比分析。

血缘字段（replay_fork 产出）：meta["trace_id"]（自身身份）、
meta["forked_from"]（源轨迹 trace_id）。树是分析侧视图——trace 存储
格式保持扁平，不进 schema。

容错语义（宁可提升为根，不可丢轨迹）：
- 无 trace_id 或 forked_from 为空 → 根
- forked_from 指向未知/缺失轨迹 → 根（孤儿）
- 重复 trace_id → 保留首个，后续轨迹提升为根
- 血缘成环 → 精确计算环上成员并提升为根；环成员的子孙仍挂在
  提升后的根下面，血缘不丢（只断环边，不连带孤儿化）

遍历助手（walk/leaves/size）为迭代实现，任意深度链不触发
递归上限。
"""
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

from search_harness.graph.trace import Trajectory


@dataclass
class ForkNode:
    trajectory: Trajectory
    children: List["ForkNode"] = field(default_factory=list)

    @property
    def trace_id(self) -> Optional[str]:
        return self.trajectory.meta.get("trace_id")

    @property
    def forked_from(self) -> Optional[str]:
        return self.trajectory.meta.get("forked_from")


def _cycle_members(nodes: dict) -> set:
    """找出血缘图上位于环内的 trace_id 集合。

    每个节点只有一条 forked_from 边（函数图），沿祖先链走一遍即可：
    回环点的路径后缀全部是环成员。走链上的 visited 保证终止。
    """
    members: set = set()
    for trace_id in nodes:
        if trace_id in members:
            continue
        path: List[str] = []
        seen: set = set()
        current: Optional[str] = trace_id
        while current is not None and current in nodes and current not in seen:
            seen.add(current)
            path.append(current)
            parent = nodes[current].forked_from
            if not parent or parent not in nodes:
                break
            current = parent
        if current is not None and current in nodes and current in seen:
            members.update(path[path.index(current):])
    return members


def build_fork_tree(trajectories) -> List[ForkNode]:
    """按 meta.forked_from 组森林，返回根节点列表。"""
    roots: List[ForkNode] = []
    nodes: dict = {}
    for trajectory in trajectories:
        trace_id = trajectory.meta.get("trace_id")
        if not trace_id:
            roots.append(ForkNode(trajectory=trajectory))
            continue
        if trace_id in nodes:
            # 重复 trace_id：保留首个，后续提升为根
            roots.append(ForkNode(trajectory=trajectory))
            continue
        nodes[trace_id] = ForkNode(trajectory=trajectory)

    cycle_members = _cycle_members(nodes)
    for trace_id, node in nodes.items():
        parent_id = node.forked_from
        if (
            trace_id in cycle_members
            or not parent_id
            or parent_id == trace_id
            or parent_id not in nodes
        ):
            roots.append(node)
            continue
        # 父节点即便已被提升为根（环成员），子孙仍挂其下：只断环边，
        # 不连带孤儿化
        nodes[parent_id].children.append(node)
    return roots


def walk(node: ForkNode) -> Iterator[ForkNode]:
    """先序遍历子树（含自身），迭代实现无递归深度限制。"""
    stack: List[ForkNode] = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def leaves(node: ForkNode) -> Iterator[ForkNode]:
    """叶子节点（没有 fork 子分支的轨迹），迭代实现。"""
    stack: List[ForkNode] = [node]
    while stack:
        current = stack.pop()
        if not current.children:
            yield current
            continue
        stack.extend(reversed(current.children))


def size(node: ForkNode) -> int:
    """子树节点数（含自身），迭代实现。"""
    total = 0
    stack: List[ForkNode] = [node]
    while stack:
        current = stack.pop()
        total += 1
        stack.extend(current.children)
    return total
