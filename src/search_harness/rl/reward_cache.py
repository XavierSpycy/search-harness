"""轨迹 reward 的独立缓存（score store）。

政策：轨迹保持纯数据（reward 不落 trace 字段，重放友好），打分默认
重算；缓存只服务于昂贵打分器（PRM/LLM-judge），按
(trace_id, 打分器名) 键控，持久化到独立 JSONL side file——
不进 trace schema，不破坏轨迹的可重放性。

无 trace_id 的轨迹按序列化内容的稳定哈希键控：内容相同的轨迹共享
同一分数。
"""
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

from search_harness.graph.trace import Trajectory
from search_harness.graph.trace_io import trajectory_to_dict


def trajectory_key(trajectory: Trajectory) -> str:
    """轨迹的缓存键：优先 trace_id，否则序列化内容的稳定哈希。"""
    trace_id = trajectory.meta.get("trace_id")
    if trace_id:
        return trace_id
    canonical = json.dumps(
        trajectory_to_dict(trajectory), sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class RewardCache:
    """按 (轨迹键, 打分器名) 记忆 outcome reward。"""

    _values: Dict[Tuple[str, str], float] = field(default_factory=dict)

    def outcome(self, trajectory: Trajectory, reward_fn) -> float:
        """有缓存取缓存；否则重算并记忆。打分器身份（含配置，见
        RewardFunction.cache_identity）参与键控——换打分器或改配置
        自动失效，不存在串值问题。"""
        key = (trajectory_key(trajectory), reward_fn.cache_identity())
        if key not in self._values:
            self._values[key] = reward_fn.outcome_reward(trajectory)
        return self._values[key]

    def to_jsonl(self, path: str) -> None:
        """持久化到 side file（一行一条 {trajectory, fn, value}）。

        原子写：先写临时文件再 rename，进程中途被杀也不会留下
        截断行毁掉整个缓存。
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for (trajectory_id, fn_name), value in sorted(self._values.items()):
                f.write(
                    json.dumps(
                        {
                            "trajectory": trajectory_id,
                            "fn": fn_name,
                            "value": value,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        tmp.replace(target)

    @classmethod
    def from_jsonl(cls, path: str) -> "RewardCache":
        """从 side file 读回缓存（缺文件返回空缓存）。

        缓存是可弃资产：坏行/坏值跳过而不中止整次加载——宁可丢一条
        缓存，不可让全部缓存因一行损坏而不可用。
        """
        cache = cls()
        source = Path(path)
        if not source.exists():
            return cache
        with open(source, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    value = float(record["value"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                cache._values[(record["trajectory"], record["fn"])] = value
        return cache
