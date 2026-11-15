
import math

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


class SpaceEnvV32(SpaceEnvHierarchical):
    """
    GALACTICA-RL V3.2-A.

    Hierarchical PPO environment with
    potential-based reward shaping.

    Physics, observations, actions, and docking
    conditions remain unchanged.
    """

    def __init__(
        self,
        asteroid_count: int = 0,
        max_desired_speed: float = 5.0,
        controller_kp: float = 0.5,
        shaping_scale: float = 0.05,
        gamma: float = 0.99,
    ):
        super().__init__(
            asteroid_count=asteroid_count,
            max_desired_speed=max_desired_speed,
            controller_kp=controller_kp,
        )

        if shaping_scale < 0:
            raise ValueError(
                "shaping_scale must be non-negative."
            )

        if not 0.0 < gamma <= 1.0:
            raise ValueError(
                "gamma must be in (0, 1]."
            )

        self.shaping_scale = shaping_scale
        self.gamma = gamma

    def _distance_to_goal(self):
        ship = self.spaceship
        base = self.base_env

        return math.hypot(
            base.goal_x - ship.x,
            base.goal_y - ship.y,
        )

    def _potential(self):
        distance = self._distance_to_goal()
        goal_radius = self.base_env.goal_radius

        return -self.shaping_scale * max(
            0.0,
            distance - goal_radius,
        )

    def step(self, action):
        previous_potential = self._potential()

        (
            observation,
            base_reward,
            terminated,
            truncated,
            info,
        ) = super().step(action)

        if terminated:
            # Terminal states have zero potential.
            next_potential = 0.0
        else:
            next_potential = self._potential()

        shaping_reward = (
            self.gamma * next_potential
            - previous_potential
        )

        total_reward = base_reward + shaping_reward

        info = dict(info)
        info["base_reward"] = float(base_reward)
        info["shaping_reward"] = float(shaping_reward)
        info["total_reward"] = float(total_reward)

        return (
            observation,
            float(total_reward),
            terminated,
            truncated,
            info,
        )
