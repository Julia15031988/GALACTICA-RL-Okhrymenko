import numpy as np

from galactica.environment.space_env_v32 import SpaceEnvV32


class SpaceEnvV32Random(SpaceEnvV32):
    """
    GALACTICA-RL V3.2-A.

    Hierarchical PPO with:
    - Randomized initial states.
    - Potential-based reward shaping.
    - Unchanged spaceship physics.
    - Unchanged docking conditions.
    """

    def reset(self, *, seed=None, options=None):
        # Reset physics, fuel and episode state.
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

        # Refresh observation after randomization.
        observation = self.base_env._get_observation()

        info = {
            "initial_x": ship.x,
            "initial_y": ship.y,
            "initial_vx": ship.vx,
            "initial_vy": ship.vy,
            "initial_angle": ship.angle,
        }

        return observation, info
