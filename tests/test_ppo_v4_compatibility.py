from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_v4 import SpaceEnvV4


def test_pretrained_ppo_v4_compatibility():
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "ppo_v32_shaping_300k.zip"
    )

    assert model_path.is_file(), (
        f"Pretrained PPO model not found: {model_path}"
    )

    env = SpaceEnvV4(asteroid_count=5)

    try:
        model = PPO.load(str(model_path))

        # The pretrained policy must use the same spaces.
        assert model.observation_space == env.observation_space
        assert model.action_space == env.action_space

        observation, info = env.reset(seed=42)

        assert observation.shape == (81,)

        action, _ = model.predict(
            observation,
            deterministic=True,
        )

        assert np.asarray(action).shape == (2,)

        next_observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        assert next_observation.shape == (81,)
        assert np.isfinite(reward)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

    finally:
        env.close()
