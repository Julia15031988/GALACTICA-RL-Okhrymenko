"""PPO compatibility with the 81-observation, 2-action environments.

Tests without the `checkpoint` marker run on a clean clone. Checkpoint tests
use local, git-ignored model files and are skipped when these are absent.
"""

import hashlib

import numpy as np
import pytest
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical_random import (
    SpaceEnvHierarchicalRandom,
)
from galactica.environment.space_env_v4 import SpaceEnvV4
from galactica.environment.space_env_v41 import SpaceEnvV41

# SHA-256 of the checkpoints used in recorded experiments. SpaceEnvV42 is
# deliberately absent: these policies were trained with a ship-frame radar.
CHECKPOINTS = [
    (
        "ppo_v31_random_300k.zip",
        "035a51582b1a54a658b5e63df6f5964b5283c9433f8a42c5cabe79c83c6fe0a7",
        SpaceEnvHierarchicalRandom,
    ),
    (
        "ppo_v32_shaping_300k.zip",
        "d885df8a2ddc087fea8e0f7584c6f10ea9be66e351bd30cff4dcfe30b9bdae5a",
        SpaceEnvV4,
    ),
    (
        "ppo_v4_static_3asteroids.zip",
        "12d952bf25c4ce43589f75a18eb6ab4d6c65d4d2136e9d8d5d57ac20616b3274",
        SpaceEnvV4,
    ),
    (
        "ppo_v41_danger_3asteroids.zip",
        "ff3ac37991bbca4bcd7aea434062d89f0896a08ae9d1b66462eeaec0a0ac3d73",
        SpaceEnvV41,
    ),
]


def assert_model_runs(model, env):
    assert model.observation_space == env.observation_space
    assert model.action_space == env.action_space

    observation, _ = env.reset(seed=42)
    action, _ = model.predict(observation, deterministic=True)

    assert np.asarray(action).shape == (2,)

    observation, reward, terminated, truncated, _ = env.step(action)

    assert env.observation_space.contains(observation)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_spaces_match_saved_checkpoint_contract():
    """Changing these spaces would break loading of existing checkpoints."""
    env = SpaceEnvV4()
    low = np.array(
        [0, 0, -np.inf, -np.inf, -1, 0, 0] + [0] * 72 + [-1, -1],
        dtype=np.float32,
    )
    high = np.array(
        [1, 1, np.inf, np.inf, 1, 1, 1] + [1] * 72 + [1, 1],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(env.observation_space.low, low)
    np.testing.assert_array_equal(env.observation_space.high, high)
    np.testing.assert_array_equal(env.action_space.low, [-1.0, -1.0])
    np.testing.assert_array_equal(env.action_space.high, [1.0, 1.0])


def test_saved_policy_round_trip(tmp_path):
    """Save and load an untrained policy. No training is performed."""
    env = SpaceEnvV4(asteroid_count=3)
    path = tmp_path / "untrained.zip"
    PPO("MlpPolicy", env, seed=0, device="cpu").save(path)

    assert_model_runs(PPO.load(path, device="cpu"), env)


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    ("name", "sha256", "env_class"),
    CHECKPOINTS,
    ids=[name for name, _, _ in CHECKPOINTS],
)
def test_checkpoint_compatibility(checkpoint, name, sha256, env_class):
    path = checkpoint(name)

    # Verify identity before loading: model archives contain pickled objects.
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256

    assert_model_runs(PPO.load(path, device="cpu"), env_class())
