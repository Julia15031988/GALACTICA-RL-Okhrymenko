import pytest

from galactica.environment.space_env_v41 import SpaceEnvV41


def test_danger_penalty_approaching():
    env = SpaceEnvV41()
    try:
        env.reset(seed=42)

        ship = env.spaceship
        asteroid = env.base_env.asteroids[0]

        env.base_env.asteroids = [asteroid]

        ship.x = (
            asteroid.x
            - asteroid.radius
            - ship.radius
            - 3.0
        )
        ship.y = asteroid.y
        ship.vx = 3.0
        ship.vy = 0.0

        assert env._danger_penalty() == pytest.approx(0.021)
    finally:
        env.close()


def test_danger_penalty_moving_away():
    env = SpaceEnvV41()
    try:
        env.reset(seed=42)

        ship = env.spaceship
        asteroid = env.base_env.asteroids[0]

        env.base_env.asteroids = [asteroid]

        ship.x = (
            asteroid.x
            - asteroid.radius
            - ship.radius
            - 3.0
        )
        ship.y = asteroid.y
        ship.vx = -3.0
        ship.vy = 0.0

        assert env._danger_penalty() == 0.0
    finally:
        env.close()


def test_danger_penalty_far_away():
    env = SpaceEnvV41()
    try:
        env.reset(seed=42)

        ship = env.spaceship
        asteroid = env.base_env.asteroids[0]

        env.base_env.asteroids = [asteroid]

        ship.x = asteroid.x - asteroid.radius - ship.radius - 20.0
        ship.y = asteroid.y
        ship.vx = 3.0
        ship.vy = 0.0

        assert env._danger_penalty() == 0.0
    finally:
        env.close()


def test_v41_observation_shape():
    env = SpaceEnvV41()
    try:
        observation, info = env.reset(seed=42)

        assert observation.shape == (81,)
        assert len(env.base_env.asteroids) == 3
    finally:
        env.close()


def test_v41_collision_reward():
    env = SpaceEnvV41()

    try:
        env.reset(seed=42)

        ship = env.spaceship
        asteroid = env.base_env.asteroids[0]

        # Place the ship close to the asteroid,
        # but outside its collision boundary.
        ship.x = (
            asteroid.x
            - asteroid.radius
            - ship.radius
            - 0.1
        )
        ship.y = asteroid.y

        # Move directly toward the asteroid.
        ship.vx = 3.0
        ship.vy = 0.0

        _, reward, terminated, truncated, info = env.step(
            [1.0, 0.0]
        )

        assert terminated is True
        assert info["danger_penalty"] == 0.0
        assert reward == pytest.approx(
            info["base_reward"] + info["shaping_reward"]
        )

    finally:
        env.close()
