import numpy as np

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


class SpaceEnvHierarchicalRandom(SpaceEnvHierarchical):
    """
    GALACTICA-RL V3.1

    Hierarchical control with randomized initial states.

    PPO controls desired velocity.
    VelocityController controls the engines.
    """

    def __init__(
        self,
        asteroid_count: int = 0,
        max_desired_speed: float = 5.0,
        controller_kp: float = 0.5,
    ):
        super().__init__(
            asteroid_count=asteroid_count,
            max_desired_speed=max_desired_speed,
            controller_kp=controller_kp,
        )

    def reset(self, *, seed=None, options=None):
        # Reset physics, fuel, asteroids and episode state.
        super().reset(seed=seed, options=options)

        ship = self.spaceship

        # Random initial position.
        ship.x = float(
            self.np_random.uniform(5.0, 30.0)
        )
        ship.y = float(
            self.np_random.uniform(20.0, 80.0)
        )

        # Random initial velocity.
        ship.vx = float(
            self.np_random.uniform(-2.0, 2.0)
        )
        ship.vy = float(
            self.np_random.uniform(-2.0, 2.0)
        )

        # Random initial orientation.
        ship.angle = float(
            self.np_random.uniform(-np.pi, np.pi)
        )

        # Rebuild observation after changing ship state.
        observation = self.base_env._get_observation()

        info = {
            "initial_x": ship.x,
            "initial_y": ship.y,
            "initial_vx": ship.vx,
            "initial_vy": ship.vy,
            "initial_angle": ship.angle,
        }

        return observation, info
