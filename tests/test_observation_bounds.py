"""Regression tests: observations stay inside observation_space."""

import math

import numpy as np
import pytest

from galactica.environment.space_env_hierarchical import SpaceEnvHierarchical
from galactica.environment.space_env_v2 import SpaceEnvV2
from galactica.environment.space_env_v4 import SpaceEnvV4
from galactica.environment.space_env_v41 import SpaceEnvV41

# (x, y, vx, vy, observation index, expected bound)
BOUNDARY_CASES = {
    "left": (4.0, 50.0, -8.0, 0.0, 0, 0.0),
    "right": (96.0, 50.0, 8.0, 0.0, 0, 1.0),
    "bottom": (50.0, 4.0, 0.0, -8.0, 1, 0.0),
    "top": (50.0, 96.0, 0.0, 8.0, 1, 1.0),
}


def place_ship(env, x, y, vx, vy):
    env.reset(seed=42)
    base = getattr(env, "base_env", env)
    base.asteroids = []
    ship = base.spaceship
    ship.x, ship.y, ship.vx, ship.vy, ship.angle = x, y, vx, vy, 0.0

    return ship


@pytest.mark.parametrize(
    "env_class", [SpaceEnvV2, SpaceEnvHierarchical, SpaceEnvV4, SpaceEnvV41]
)
@pytest.mark.parametrize("side", BOUNDARY_CASES)
def test_observation_stays_in_space_after_leaving_field(env_class, side):
    x, y, vx, vy, index, bound = BOUNDARY_CASES[side]
    env = env_class(asteroid_count=0)
    ship = place_ship(env, x, y, vx, vy)

    action = np.zeros(env.action_space.shape, dtype=np.float32)
    observation, _, terminated, truncated, info = env.step(action)

    assert terminated and not truncated
    assert info["out_of_bounds"]
    assert env.observation_space.contains(observation)
    assert observation[index] == pytest.approx(bound)

    # Only the observation is limited, never the physical state.
    position = (ship.x, ship.y)[index]
    assert position < 0.0 or position > 100.0
    assert info["distance_to_goal"] == pytest.approx(
        math.hypot(90.0 - ship.x, 50.0 - ship.y)
    )


@pytest.mark.parametrize(
    ("x", "y", "vx", "vy", "index", "bound"),
    [
        (5.0, 50.0, -30.0, 0.0, 79, 1.0),
        (95.0, 50.0, 120.0, 0.0, 79, -1.0),
        (50.0, 5.0, 0.0, -70.0, 80, 1.0),
        (50.0, 95.0, 0.0, 70.0, 80, -1.0),
    ],
)
def test_goal_vector_is_limited_after_large_overshoot(x, y, vx, vy, index, bound):
    env = SpaceEnvV2(asteroid_count=0)
    place_ship(env, x, y, vx, vy)

    observation, _, terminated, _, _ = env.step(np.zeros(3, dtype=np.float32))

    assert terminated
    assert env.observation_space.contains(observation)
    assert observation[index] == pytest.approx(bound)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_observations_inside_field_are_not_altered(seed):
    env = SpaceEnvV4(asteroid_count=3)
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed)

    for _ in range(50):
        ship = env.spaceship
        np.testing.assert_array_equal(
            observation[[0, 1, 79, 80]],
            np.array(
                [
                    ship.x / 100.0,
                    ship.y / 100.0,
                    (90.0 - ship.x) / 100.0,
                    (50.0 - ship.y) / 100.0,
                ],
                dtype=np.float32,
            ),
        )

        observation, _, terminated, truncated, _ = env.step(
            env.action_space.sample()
        )

        if terminated or truncated:
            break
