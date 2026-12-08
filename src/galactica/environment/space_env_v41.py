
import math

from galactica.environment.space_env_v4 import SpaceEnvV4


class SpaceEnvV41(SpaceEnvV4):
    """
    GALACTICA-RL V4.1.

    Adds a penalty for dangerous approaches
    to static asteroids.

    Preserves V4.0 physics, observations,
    actions, radar and docking conditions.
    """

    def __init__(
        self,
        asteroid_count: int = 3,
        danger_distance: float = 10.0,
        danger_penalty_scale: float = 0.01,
        **kwargs,
    ):
        super().__init__(
            asteroid_count=asteroid_count,
            **kwargs,
        )

        if danger_distance <= 0:
            raise ValueError(
                "danger_distance must be positive."
            )

        if danger_penalty_scale < 0:
            raise ValueError(
                "danger_penalty_scale must be non-negative."
            )

        self.danger_distance = danger_distance
        self.danger_penalty_scale = danger_penalty_scale

    def _danger_penalty(self):
        ship = self.spaceship
        total_penalty = 0.0

        for asteroid in self.base_env.asteroids:
            dx = asteroid.x - ship.x
            dy = asteroid.y - ship.y

            center_distance = math.hypot(dx, dy)

            if center_distance == 0:
                continue

            clearance = (
                center_distance
                - ship.radius
                - asteroid.radius
            )

            if clearance >= self.danger_distance:
                continue

            # Velocity toward the asteroid.
            closing_speed = (
                ship.vx * dx + ship.vy * dy
            ) / center_distance

            if closing_speed <= 0:
                continue

            # Stronger penalty when closer.
            proximity = max(
                0.0,
                1.0 - max(0.0, clearance)
                / self.danger_distance,
            )

            penalty = (
                self.danger_penalty_scale
                * proximity
                * closing_speed
            )

            total_penalty += penalty

        return total_penalty

    def step(self, action):
        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = super().step(action)

        # Do not add an extra danger penalty
        # after the episode has ended.
        if terminated or truncated:
            danger_penalty = 0.0
        else:
            danger_penalty = self._danger_penalty()

        total_reward = reward - danger_penalty

        info = dict(info)
        info["danger_penalty"] = float(danger_penalty)
        info["total_reward"] = float(total_reward)

        return (
            observation,
            float(total_reward),
            terminated,
            truncated,
            info,
        )
