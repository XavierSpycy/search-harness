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


class RewardSum(RewardFunction):
    def __init__(self, components: List[Tuple[RewardFunction, float]]):
        self._components = components

    def outcome_reward(self, trajectory: Trajectory) -> float:
        return sum(
            weight * component.outcome_reward(trajectory)
            for component, weight in self._components
        )
