"""Tests for SpaceEnvV42: V4.0 with a world-frame radar."""

import math
from dataclasses import astuple

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from galactica.environment import space_env_v4, space_env_v42
from galactica.environment.asteroid import AsteroidState
from galactica.environment.obstacles import (
    AsteroidPlacementError,
    generate_asteroid_field,
)
from galactica.environment.space_env_v4 import SpaceEnvV4
from galactica.environment.space_env_v41 import SpaceEnvV41
from galactica.environment.space_env_v42 import SpaceEnvV42

RADAR = slice(7, 79)
NOT_RADAR = np.r_[0:7, 79:81]
HEADINGS = [2.5, 7.0, 45.0, 90.0, -135.0, 180.0]


def make_scene(x=50.0, y=50.0, degrees=0.0, asteroids=()):
    env = SpaceEnvV42(asteroid_count=0)
    env.reset(seed=0)
    ship = env.spaceship
    ship.x, ship.y, ship.vx, ship.vy = x, y, 0.0, 0.0
    ship.angle = math.radians(degrees)
    env.base_env.asteroids = list(asteroids)

    return env


def radar_of(env):
    return env.base_env._get_observation()[RADAR]


@pytest.mark.parametrize("degrees", HEADINGS)
def test_radar_does_not_depend_on_heading(degrees):
    asteroids = [AsteroidState(x=70.0, y=63.0, radius=4.0)]

    reference = radar_of(make_scene(20.0, 40.0, 0.0, asteroids))
    rotated = radar_of(make_scene(20.0, 40.0, degrees, asteroids))

    np.testing.assert_array_equal(rotated, reference)


@pytest.mark.parametrize("degrees", HEADINGS)
@pytest.mark.parametrize(
    ("ray", "dx", "dy"),
    [(0, 1, 0), (9, 1, 1), (18, 0, 1), (36, -1, 0), (54, 0, -1)],
)
def test_asteroid_is_detected_in_world_direction(degrees, ray, dx, dy):
    distance = 20.0
    scale = distance / math.hypot(dx, dy)
    asteroid = AsteroidState(x=50.0 + dx * scale, y=50.0 + dy * scale, radius=4.0)

    radar = radar_of(make_scene(degrees=degrees, asteroids=[asteroid]))

    # Center distance minus asteroid radius minus ship radius.
    assert radar[ray] == pytest.approx((distance - 4.0 - 3.0) / 50.0, abs=1e-6)
    # The opposite ray only sees the wall or nothing within range.
    assert radar[(ray + 36) % 72] > radar[ray]


@pytest.mark.parametrize("degrees", HEADINGS)
@pytest.mark.parametrize(
    ("x", "y", "ray"),
    [(90.0, 50.0, 0), (50.0, 90.0, 18), (10.0, 50.0, 36), (50.0, 10.0, 54)],
)
def test_wall_is_detected_in_world_direction(degrees, x, y, ray):
    radar = radar_of(make_scene(x, y, degrees))

    assert radar[ray] == pytest.approx((10.0 - 3.0) / 50.0, abs=1e-6)


@pytest.mark.parametrize("degrees", HEADINGS)
def test_scan_never_modifies_the_spaceship(degrees, monkeypatch):
    env = make_scene(degrees=degrees)
    ship = env.spaceship
    before = astuple(ship)
    original = space_env_v42.scan_radar
    seen = []

    def spy(**kwargs):
        seen.append((kwargs["spaceship"], astuple(ship)))
        return original(**kwargs)

    monkeypatch.setattr(space_env_v42, "scan_radar", spy)
    env.base_env._get_observation()

    scanned, state_during_scan = seen[0]
    assert scanned is not ship
    assert scanned.angle == pytest.approx(0.0)
    assert state_during_scan == before
    assert astuple(ship) == before


def assert_same_physics(reference, env):
    assert astuple(env.spaceship) == astuple(reference.spaceship)
    assert env.base_env.asteroids == reference.base_env.asteroids


def assert_same_step(reference, env, action):
    expected = reference.step(action)
    actual = env.step(action)

    np.testing.assert_array_equal(actual[0][NOT_RADAR], expected[0][NOT_RADAR])
    assert actual[1:4] == expected[1:4]
    assert actual[4].keys() == expected[4].keys()

    for key, value in expected[4].items():
        np.testing.assert_array_equal(actual[4][key], value)

    assert_same_physics(reference, env)
    assert env.observation_space.contains(actual[0])

    return actual


@pytest.mark.parametrize("seed", range(30))
def test_episodes_match_v40(seed):
    reference = SpaceEnvV4(asteroid_count=3)
    env = SpaceEnvV42(asteroid_count=3)
    expected, expected_info = reference.reset(seed=seed)
    observation, info = env.reset(seed=seed)

    np.testing.assert_array_equal(observation[NOT_RADAR], expected[NOT_RADAR])
    assert info == expected_info
    assert env.observation_space.contains(observation)
    assert_same_physics(reference, env)

    rng = np.random.default_rng(seed)
    constant = rng.uniform(-1.0, 1.0, 2).astype(np.float32)

    for _ in range(600):
        random_action = rng.uniform(-1.0, 1.0, 2).astype(np.float32)
        # Alternate between steady and random control.
        action = constant if seed % 2 else random_action
        _, _, terminated, truncated, _ = assert_same_step(reference, env, action)

        if terminated or truncated:
            break

    assert terminated or truncated


# (x, y, vx, vy, asteroids, max_steps, expected event)
ENDINGS = {
    "left": (4.0, 50.0, -8.0, 0.0, [], 500, "out_of_bounds"),
    "right": (96.0, 50.0, 8.0, 0.0, [], 500, "out_of_bounds"),
    "bottom": (50.0, 4.0, 0.0, -8.0, [], 500, "out_of_bounds"),
    "top": (50.0, 96.0, 0.0, 8.0, [], 500, "out_of_bounds"),
    "collision": (30.0, 50.0, 8.0, 0.0, [(42.0, 50.0, 4.0)], 500, "collision"),
    "goal": (88.0, 50.0, 0.5, 0.0, [], 500, "goal_reached"),
    "time_limit": (50.0, 50.0, 0.0, 0.0, [], 1, "truncated"),
}


@pytest.mark.parametrize("name", ENDINGS)
def test_episode_endings_match_v40(name):
    x, y, vx, vy, asteroids, max_steps, event = ENDINGS[name]
    reference = SpaceEnvV4(asteroid_count=0)
    env = SpaceEnvV42(asteroid_count=0)

    for each in (reference, env):
        each.reset(seed=1)
        ship = each.spaceship
        ship.x, ship.y, ship.vx, ship.vy = x, y, vx, vy
        ship.angle = 0.7
        each.base_env.asteroids = [AsteroidState(*item) for item in asteroids]
        each.base_env.max_steps = max_steps

    observation, _, terminated, truncated, info = assert_same_step(
        reference, env, np.zeros(2, dtype=np.float32)
    )

    if event == "truncated":
        assert truncated and not terminated
    else:
        assert terminated and not truncated
        assert info[event]

    np.testing.assert_array_equal(observation[RADAR], radar_of(env))


def test_reset_and_step_return_world_frame_radar():
    env = SpaceEnvV42(asteroid_count=3)
    observation, _ = env.reset(seed=3)

    for _ in range(3):
        base = env.base_env
        expected = space_env_v42.scan_radar(
            spaceship=space_env_v42.replace(env.spaceship, angle=0.0),
            asteroids=base.asteroids,
            num_rays=72,
            max_distance=50.0,
            field_width=100.0,
            field_height=100.0,
        )
        np.testing.assert_array_equal(observation[RADAR], expected)
        observation = env.step(np.zeros(2, dtype=np.float32))[0]


def test_inheritance_and_spaces():
    env = SpaceEnvV42()
    reference = SpaceEnvV4()

    assert isinstance(env, SpaceEnvV4)
    assert not isinstance(env, SpaceEnvV41)
    assert env.observation_space == reference.observation_space
    assert env.action_space == reference.action_space
    assert env.observation_space.shape == (81,)
    assert env.action_space.shape == (2,)
    assert env.base_env.num_rays == 72
    assert env.base_env.radar_max_distance == pytest.approx(50.0)


def test_placement_retry_is_inherited(monkeypatch):
    calls = []

    def fail_once(**kwargs):
        calls.append(kwargs)

        if len(calls) == 1:
            raise AsteroidPlacementError("Simulated failure.")

        return generate_asteroid_field(**kwargs)

    monkeypatch.setattr(space_env_v4, "generate_asteroid_field", fail_once)

    _, info = SpaceEnvV42(asteroid_count=3).reset(seed=0)

    assert info["field_attempts"] == 2


def test_gymnasium_api_compatibility():
    check_env(SpaceEnvV42(asteroid_count=3), warn=True)
