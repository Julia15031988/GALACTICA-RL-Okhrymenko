"""Regression tests for asteroid field generation retries in V4."""

import numpy as np
import pytest

from galactica.environment import space_env_v4
from galactica.environment.obstacles import (
    AsteroidPlacementError,
    generate_asteroid_field,
)
from galactica.environment.space_env_v4 import SpaceEnvV4
from galactica.environment.spaceship import SpaceshipState


def patch_generator(monkeypatch, failures=0, error=AsteroidPlacementError):
    """Make the first `failures` calls raise and record every call."""
    calls = []

    def generator(**kwargs):
        calls.append(kwargs)

        if len(calls) <= failures:
            raise error("Simulated failure.")

        return generate_asteroid_field(**kwargs)

    monkeypatch.setattr(space_env_v4, "generate_asteroid_field", generator)

    return calls


def test_reset_retries_after_failed_placement(monkeypatch):
    calls = patch_generator(monkeypatch, failures=1)
    env = SpaceEnvV4(asteroid_count=3)

    _, info = env.reset(seed=42)

    assert len(calls) == 2
    assert info["field_attempts"] == 2
    assert len(env.base_env.asteroids) == 3


def test_reset_stops_after_allowed_attempts(monkeypatch):
    calls = patch_generator(monkeypatch, failures=100)
    env = SpaceEnvV4(asteroid_count=3, max_field_attempts=4)

    with pytest.raises(RuntimeError, match="after 4 attempts"):
        env.reset(seed=42)

    assert len(calls) == 4


def test_impossible_field_exhausts_attempts_with_real_generator():
    env = SpaceEnvV4(asteroid_count=200, max_field_attempts=2)

    with pytest.raises(RuntimeError, match="after 2 attempts"):
        env.reset(seed=42)


def test_configuration_error_is_not_retried(monkeypatch):
    calls = patch_generator(monkeypatch)
    env = SpaceEnvV4(asteroid_count=3)
    env.v4_asteroid_count = -1

    with pytest.raises(ValueError, match="cannot be negative"):
        env.reset(seed=42)

    assert len(calls) == 1


def make_generator_arguments(**overrides):
    arguments = {
        "rng": np.random.default_rng(0),
        "spaceship": SpaceshipState(x=20.0, y=50.0, radius=3.0),
        "count": 3,
        "width": 100.0,
        "height": 100.0,
        "min_radius": 2.0,
        "max_radius": 5.0,
    }
    arguments.update(overrides)

    return arguments


def test_failed_placement_raises_placement_error():
    with pytest.raises(AsteroidPlacementError):
        generate_asteroid_field(**make_generator_arguments(count=200))


@pytest.mark.parametrize(
    "overrides",
    [
        {"count": -1},
        {"safety_margin": -1.0},
        {"max_attempts": 0},
        {"goal_radius": -1.0},
        {"goal_x": 90.0},
        {"width": 0.0},
        {"width": 3.0},
        {"min_radius": 6.0},
    ],
)
def test_configuration_errors_are_not_placement_errors(overrides):
    with pytest.raises(ValueError) as error:
        generate_asteroid_field(**make_generator_arguments(**overrides))

    assert not isinstance(error.value, AsteroidPlacementError)


# Reference values recorded before the retry fix (commit a79ad6b).
@pytest.mark.parametrize(
    ("seed", "ship_state", "asteroids", "next_random"),
    [
        (
            0,
            (20.924042, 36.187203, -1.836106, -1.933889, 1.968335),
            [
                (59.653040, 70.774824, 4.738267),
                (90.347855, 79.291706, 3.630875),
                (84.304938, 5.231879, 2.008216),
            ],
            0.729655,
        ),
        (
            42,
            (24.348901, 46.332706, 1.434392, 0.789472, -2.549859),
            [
                (73.540769, 75.787629, 4.926867),
                (45.275187, 37.695926, 2.384341),
                (63.011077, 79.190370, 4.780295),
            ],
            0.443414,
        ),
    ],
)
def test_scenarios_without_retry_are_unchanged(
    seed, ship_state, asteroids, next_random
):
    env = SpaceEnvV4(asteroid_count=3)

    _, info = env.reset(seed=seed)
    ship = env.spaceship
    field = env.base_env.asteroids

    assert info["field_attempts"] == 1
    assert (ship.x, ship.y, ship.vx, ship.vy, ship.angle) == pytest.approx(
        ship_state, abs=1e-5
    )
    assert len(field) == len(asteroids)

    for asteroid, expected in zip(field, asteroids, strict=True):
        assert (asteroid.x, asteroid.y, asteroid.radius) == pytest.approx(
            expected, abs=1e-5
        )

    # The random generator must be consumed exactly as before.
    assert env.np_random.random() == pytest.approx(next_random, abs=1e-5)
