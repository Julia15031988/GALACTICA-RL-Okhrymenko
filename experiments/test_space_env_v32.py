import math

import numpy as np
import pytest

from galactica.environment.space_env_v32 import SpaceEnvV32


def test_observation_and_action_shapes():
    env = SpaceEnvV32()

    try:
        observation, _ = env.reset(seed=42)

        assert observation.shape == (81,)
        assert env.action_space.shape == (2,)
    finally:
        env.close()


def test_initial_potential():
    env = SpaceEnvV32()

    try:
        env.reset(seed=42)

        assert env._potential() == pytest.approx(-3.75)
    finally:
        env.close()


def test_potential_near_goal():
    env = SpaceEnvV32()

    try:
        env.reset(seed=42)

        env.spaceship.x = 84.0
        env.spaceship.y = 50.0

        assert env._potential() == pytest.approx(-0.05)
    finally:
        env.close()


def test_potential_inside_goal():
    env = SpaceEnvV32()

    try:
        env.reset(seed=42)

        env.spaceship.x = 88.0
        env.spaceship.y = 50.0

        assert env._potential() == pytest.approx(0.0)
    finally:
        env.close()


def test_shaping_reward_formula():
    env = SpaceEnvV32()

    try:
        env.reset(seed=42)

        previous_potential = env._potential()

        action = np.array(
            [0.2, 0.0],
            dtype=np.float32,
        )

        _, reward, terminated, truncated, info = env.step(
            action
        )

        next_potential = (
            0.0 if terminated else env._potential()
        )

        expected_shaping = (
            env.gamma * next_potential
            - previous_potential
        )

        assert info["shaping_reward"] == pytest.approx(
            expected_shaping
        )

        assert reward == pytest.approx(
            info["base_reward"]
            + info["shaping_reward"]
        )

    finally:
        env.close()


def test_terminal_goal_reward():
    env = SpaceEnvV32()

    try:
        env.reset(seed=42)

        env.spaceship.x = 85.1
        env.spaceship.y = 50.0
        env.spaceship.vx = 0.0
        env.spaceship.vy = 0.0

        action = np.array(
            [0.1, 0.0],
            dtype=np.float32,
        )

        _, reward, terminated, _, info = env.step(action)

        assert terminated is True
        assert info["goal_reached"] is True
        assert info["shaping_reward"] == pytest.approx(
            0.005
        )

        assert reward == pytest.approx(
            info["base_reward"]
            + info["shaping_reward"]
        )

    finally:
        env.close()


def test_invalid_parameters():
    with pytest.raises(ValueError):
        SpaceEnvV32(shaping_scale=-0.1)

    with pytest.raises(ValueError):
        SpaceEnvV32(gamma=0.0)

    with pytest.raises(ValueError):
        SpaceEnvV32(gamma=1.1)
