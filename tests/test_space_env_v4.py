import numpy as np

from galactica.environment.space_env_v4 import SpaceEnvV4


def test_v4_reset():
    env = SpaceEnvV4(asteroid_count=5)

    try:
        observation, info = env.reset(seed=42)

        # PPO observation must remain compatible.
        assert observation.shape == (81,)
        assert observation.dtype == np.float32
        assert env.observation_space.contains(observation)

        # Exactly five asteroids.
        assert len(env.base_env.asteroids) == 5

        ship = env.spaceship
        asteroids = env.base_env.asteroids

        # No asteroid may overlap the starting ship.
        for asteroid in asteroids:
            distance = np.hypot(
                ship.x - asteroid.x,
                ship.y - asteroid.y,
            )

            minimum_distance = (
                ship.radius + asteroid.radius + 5.0
            )

            assert distance >= minimum_distance

        # Radar must have 72 readings.
        radar = observation[7:79]

        assert radar.shape == (72,)
        assert np.all(radar >= 0.0)
        assert np.all(radar <= 1.0)

        assert info["asteroid_count"] == 5

    finally:
        env.close()

def test_v4_multiple_random_fields():
    env = SpaceEnvV4(asteroid_count=5)

    try:
        for seed in range(100):
            observation, info = env.reset(seed=seed)

            # PPO compatibility.
            assert observation.shape == (81,)
            assert env.observation_space.contains(observation)

            # Correct asteroid count.
            assert len(env.base_env.asteroids) == 5

            # Every generated field must be navigable.
            assert info["field_navigable"] is True

            # The generator must respect the attempt limit.
            assert 1 <= info["field_attempts"] <= 100

            # Static asteroids must not move.
            for asteroid in env.base_env.asteroids:
                assert asteroid.vx == 0.0
                assert asteroid.vy == 0.0

    finally:
        env.close()
