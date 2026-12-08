import numpy as np

from galactica.environment.space_env_v32 import SpaceEnvV32
from galactica.environment.obstacles import (
    AsteroidPlacementError,
    generate_asteroid_field,
)
from galactica.environment.path_validator import is_field_navigable


class SpaceEnvV4(SpaceEnvV32):
    """
    GALACTICA-RL V4.0.

    Hierarchical PPO navigation with static asteroids.

    Preserves V3.2-A:
    - 72-ray radar
    - 81-dimensional observations
    - VelocityController
    - Maneuvering physics
    - Docking conditions

    Adds:
    - Randomized initial spaceship state
    - Static asteroids
    - Geometrically navigable asteroid fields
    - Collision-safe reward shaping
    """

    def __init__(
        self,
        asteroid_count: int = 5,
        max_desired_speed: float = 5.0,
        controller_kp: float = 0.5,
        shaping_scale: float = 0.05,
        gamma: float = 0.99,
        max_field_attempts: int = 100,
    ):
        if asteroid_count < 0:
            raise ValueError(
                "Asteroid count cannot be negative."
            )

        if max_field_attempts < 1:
            raise ValueError(
                "max_field_attempts must be positive."
            )

        # Initialize V3.2-A without asteroids.
        super().__init__(
            asteroid_count=0,
            max_desired_speed=max_desired_speed,
            controller_kp=controller_kp,
            shaping_scale=shaping_scale,
            gamma=gamma,
        )

        self.v4_asteroid_count = asteroid_count
        self.max_field_attempts = max_field_attempts

    def reset(self, *, seed=None, options=None):
        # Reset physics, fuel and episode state.
        super().reset(seed=seed, options=options)

        ship = self.spaceship
        base = self.base_env

        # ---------------------------------
        # 1. Randomize initial position
        # ---------------------------------

        ship.x = float(
            self.np_random.uniform(5.0, 30.0)
        )

        ship.y = float(
            self.np_random.uniform(20.0, 80.0)
        )

        # ---------------------------------
        # 2. Randomize initial velocity
        # ---------------------------------

        ship.vx = float(
            self.np_random.uniform(-2.0, 2.0)
        )

        ship.vy = float(
            self.np_random.uniform(-2.0, 2.0)
        )

        # ---------------------------------
        # 3. Randomize initial orientation
        # ---------------------------------

        ship.angle = float(
            self.np_random.uniform(-np.pi, np.pi)
        )

        # ---------------------------------
        # 4. Generate navigable asteroid field
        # ---------------------------------

        for attempt in range(
            1,
            self.max_field_attempts + 1,
        ):
            try:
                asteroids = generate_asteroid_field(
                    rng=self.np_random,
                    spaceship=ship,
                    count=self.v4_asteroid_count,
                    width=base.field_width,
                    height=base.field_height,
                    min_radius=2.0,
                    max_radius=5.0,
                    safety_margin=5.0,
                    goal_x=base.goal_x,
                    goal_y=base.goal_y,
                    goal_radius=base.goal_radius,
                )

            except AsteroidPlacementError:
                # Retry if asteroid placement fails.
                continue

            navigable = is_field_navigable(
                spaceship=ship,
                asteroids=asteroids,
                goal_x=base.goal_x,
                goal_y=base.goal_y,
                goal_radius=base.goal_radius,
                field_width=base.field_width,
                field_height=base.field_height,
                safety_margin=2.0,
            )

            if navigable:
                base.asteroids = asteroids
                break

        else:
            raise RuntimeError(
                "Could not generate a navigable asteroid "
                f"field after {self.max_field_attempts} attempts."
            )

        # ---------------------------------
        # 5. Build observation
        # ---------------------------------

        observation = base._get_observation()

        # ---------------------------------
        # 6. Diagnostic information
        # ---------------------------------

        info = {
            "initial_x": ship.x,
            "initial_y": ship.y,
            "initial_vx": ship.vx,
            "initial_vy": ship.vy,
            "initial_angle": ship.angle,
            "asteroid_count": len(base.asteroids),
            "field_attempts": attempt,
            "field_navigable": True,
        }

        return observation, info

    def step(self, action):
        """
        Execute an action with collision-safe
        potential-based reward shaping.
        """

        previous_potential = self._potential()

        # Call hierarchical physics directly,
        # bypassing V3.2-A reward shaping.
        (
            observation,
            base_reward,
            terminated,
            truncated,
            info,
        ) = super(SpaceEnvV32, self).step(action)

        # Zero terminal potential only after
        # successful docking.
        if terminated and info.get("goal_reached", False):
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
