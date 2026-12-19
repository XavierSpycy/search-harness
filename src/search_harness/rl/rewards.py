from typing import List, Tuple

from search_harness.graph.trace import Trajectory


class RewardFunction:
    def outcome_reward(self, trajectory: Trajectory) -> float:
        raise NotImplementedError

    def process_rewards(self, trajectory: Trajectory) -> List[float]:
        """Default per-step decomposition: sparse outcome reward.

        Outcome-only reward functions attach the whole reward to the
        final step (zeros elsewhere). Override for per-step designs.
        """
        rewards = [0.0] * len(trajectory.steps)
        if rewards:
            rewards[-1] = self.outcome_reward(trajectory)
        return rewards

    def cache_identity(self) -> str:
        """RewardCache 键的一部分：不同配置的打分器必须产出不同身份。

        默认 = 类的模块限定名；带配置的打分器（如 RewardSum）必须
        重写，把配置纳入身份——否则换配置后缓存串值。
        """
        cls = type(self)
        return f"{cls.__module__}.{cls.__qualname__}"


class RewardSum(RewardFunction):
    def __init__(self, components: List[Tuple[RewardFunction, float]]):
        self._components = components

    def outcome_reward(self, trajectory: Trajectory) -> float:
        return sum(
            weight * component.outcome_reward(trajectory)
            for component, weight in self._components
        )

    def cache_identity(self) -> str:
        parts = [
            f"{component.cache_identity()}:{weight}"
            for component, weight in self._components
        ]
        return f"{type(self).__module__}.{type(self).__qualname__}[{','.join(parts)}]"
