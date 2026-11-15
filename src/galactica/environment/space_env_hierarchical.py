import gymnasium as gym
import numpy as np

from galactica.environment.space_env_v2 import SpaceEnvV2
from galactica.environment.velocity_controller import VelocityController


class SpaceEnvHierarchical(gym.Env):
    """
    GALACTICA-RL V3: Hierarchical spacecraft control.

    High-level PPO:
        action = [desired_vx, desired_vy]

    Low-level VelocityController:
        converts desired velocity into engine commands.

    Physical environment:
        SpaceEnvV2
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        asteroid_count: int = 0,
        max_desired_speed: float = 5.0,
        controller_kp: float = 0.5,
    ):
        super().__init__()

        self.base_env = SpaceEnvV2(
            asteroid_count=asteroid_count
        )

        self.controller = VelocityController(
            kp=controller_kp,
            max_desired_speed=max_desired_speed,
        )

        self.max_desired_speed = max_desired_speed

        # PPO controls desired world-frame velocity.
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

        # Reuse the existing 81-dimensional observation.
        self.observation_space = self.base_env.observation_space

    @property
    def spaceship(self):
        return self.base_env.spaceship

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        return self.base_env.reset(
            seed=seed,
            options=options,
        )

    def step(self, action):
        action = np.asarray(
            action,
            dtype=np.float32,
        )

        if action.shape != (2,):
            raise ValueError(
                "Expected action shape (2,)."
            )

        if not np.all(np.isfinite(action)):
            raise ValueError(
                "Action must contain finite values."
            )

        action = np.clip(action, -1.0, 1.0)

        # PPO outputs normalized desired velocity.
        desired_vx = float(
            action[0] * self.max_desired_speed
        )

        desired_vy = float(
            action[1] * self.max_desired_speed
        )

        # Convert desired velocity to engine commands.
        engine_action = self.controller.calculate_action(
            spaceship=self.spaceship,
            desired_vx=desired_vx,
            desired_vy=desired_vy,
        )

        # Execute through existing physical simulation.
        observation, reward, terminated, truncated, info = (
            self.base_env.step(engine_action)
        )

        info = dict(info)
        info["desired_velocity"] = (
            desired_vx,
            desired_vy,
        )
        info["engine_action"] = engine_action.copy()

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

    def close(self):
        self.base_env.close()
        super().close()
