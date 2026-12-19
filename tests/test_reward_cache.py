"""RewardCache：独立 score store 的键控、持久化与内容哈希回退。"""
from pathlib import Path

from search_harness.graph import Trajectory
from search_harness.rl import RewardCache, RewardFunction, RewardSum


class LengthReward(RewardFunction):
    def outcome_reward(self, trajectory) -> float:
        return float(len(trajectory.meta.get("trace_id", "") or ""))


class OtherReward(RewardFunction):
    def outcome_reward(self, trajectory) -> float:
        return 1.0


def test_cache_memoizes_per_trajectory_and_fn():
    cache = RewardCache()
    trajectory = Trajectory(meta={"trace_id": "abc"})
    assert cache.outcome(trajectory, LengthReward()) == 3.0
    assert cache.outcome(trajectory, LengthReward()) == 3.0  # 命中缓存
    # 换打分器：键含 fn 名，独立计算，不串值
    assert cache.outcome(trajectory, OtherReward()) == 1.0


def test_cache_keyed_by_trace_id():
    cache = RewardCache()
    t1 = Trajectory(meta={"trace_id": "abc"})
    t2 = Trajectory(meta={"trace_id": "abcd"})
    assert cache.outcome(t1, LengthReward()) == 3.0
    assert cache.outcome(t2, LengthReward()) == 4.0


def test_cache_falls_back_to_content_hash():
    cache = RewardCache()
    # 无 trace_id：内容相同的两条轨迹共享同一分数
    t1 = Trajectory(final_payload={"answer": "Paris"})
    t2 = Trajectory(final_payload={"answer": "Paris"})
    t3 = Trajectory(final_payload={"answer": "London"})
    assert cache.outcome(t1, OtherReward()) == 1.0
    assert cache.outcome(t2, OtherReward()) == 1.0
    assert cache.outcome(t3, OtherReward()) == 1.0
    # 键独立存在（内容哈希 + fn 名）
    assert len(cache._values) == 2


def test_cache_persistence_roundtrip(tmp_path):
    path = str(tmp_path / "scores.jsonl")
    cache = RewardCache()
    cache.outcome(Trajectory(meta={"trace_id": "abc"}), LengthReward())
    cache.outcome(Trajectory(meta={"trace_id": "abcd"}), OtherReward())
    cache.to_jsonl(path)

    restored = RewardCache.from_jsonl(path)
    assert restored._values == cache._values
    # 缺文件安全返回空缓存
    empty = RewardCache.from_jsonl(str(tmp_path / "nope.jsonl"))
    assert empty._values == {}
    # 原子写：不留临时文件
    assert not list(Path(path).parent.glob("*.tmp"))


def test_cache_isolates_same_class_different_config():
    # RewardSum 不同权重配置：身份含配置，缓存互不串值
    cache = RewardCache()
    trajectory = Trajectory(meta={"trace_id": "abc"})
    light = RewardSum([(LengthReward(), 1.0)])
    heavy = RewardSum([(LengthReward(), 2.0)])
    assert cache.outcome(trajectory, light) == 3.0
    assert cache.outcome(trajectory, heavy) == 6.0


def test_cache_tolerates_corrupt_lines(tmp_path):
    path = tmp_path / "scores.jsonl"
    path.write_text(
        '{"trajectory": "ok", "fn": "X", "value": 0.5}\n'
        "{broken json\n"
        '{"trajectory": "nonnum", "fn": "Y", "value": "abc"}\n'
        '{"trajectory": "missing", "fn": "Z"}\n'
        '{"trajectory": "coerced", "fn": "W", "value": "1.0"}\n',
        encoding="utf-8",
    )
    cache = RewardCache.from_jsonl(str(path))
    assert ("ok", "X") in cache._values
    assert ("nonnum", "Y") not in cache._values  # 非数值跳过
    assert ("missing", "Z") not in cache._values  # 缺字段跳过
    # 可强转为数值的字符串正常恢复为 float（不把字符串当 reward 返回）
    assert cache._values[("coerced", "W")] == 1.0
