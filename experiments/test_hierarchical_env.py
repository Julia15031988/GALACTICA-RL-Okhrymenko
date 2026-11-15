import numpy as np

from gymnasium.utils.env_checker import check_env

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


def make_env():
    return SpaceEnvHierarchical(
        asteroid_count=0,
        max_desired_speed=5.0,
        controller_kp=0.5,
    )


def test_gymnasium():
    env = make_env()
    try:
        check_env(env, skip_render_check=True)
        print("TEST 1: Gymnasium compatibility PASSED")
    finally:
        env.close()


def test_spaces():
    env = make_env()
    try:
        observation, info = env.reset(seed=42)

        assert observation.shape == (81,)
        assert env.action_space.shape == (2,)
        assert np.all(np.isfinite(observation))
        assert isinstance(info, dict)

        print("TEST 2: Observation and action spaces PASSED")
    finally:
        env.close()


def test_forward_velocity():
    env = make_env()
    try:
        env.reset(seed=42)

        # PPO requests world velocity (3, 0).
        action = np.array([0.6, 0.0], dtype=np.float32)

        _, _, terminated, truncated, info = env.step(action)

        assert not terminated
        assert not truncated
        assert env.spaceship.vx > 0
        assert abs(env.spaceship.vy) < 1e-5
        assert info["engine_action"][1] > 0

        print("TEST 3: Forward velocity PASSED")
    finally:
        env.close()


def test_braking():
    env = make_env()
    try:
        env.reset(seed=42)

        env.spaceship.vx = 4.0

        # PPO requests zero velocity.
        action = np.array([0.0, 0.0], dtype=np.float32)

        _, _, terminated, truncated, info = env.step(action)

        assert env.spaceship.vx < 4.0
        assert info["engine_action"][1] < 0

        print("TEST 4: Braking PASSED")
    finally:
        env.close()


def test_lateral_velocity():
    env = make_env()
    try:
        env.reset(seed=42)

        # PPO requests world velocity (0, 2).
        action = np.array([0.0, 0.4], dtype=np.float32)

        _, _, terminated, truncated, info = env.step(action)

        assert env.spaceship.vy > 0
        assert abs(env.spaceship.vx) < 1e-5
        assert info["engine_action"][2] > 0

        print("TEST 5: Lateral velocity PASSED")
    finally:
        env.close()


def test_inertia():
    env = make_env()
    try:
        env.reset(seed=42)

        env.spaceship.vx = 2.0

        # Request the SAME velocity as current.
        # The controller should not fire engines.
        action = np.array([0.4, 0.0], dtype=np.float32)

        initial_x = env.spaceship.x
        initial_fuel = env.spaceship.fuel

        _, _, terminated, truncated, info = env.step(action)

        assert np.isclose(env.spaceship.vx, 2.0)
        assert env.spaceship.x > initial_x
        assert np.isclose(env.spaceship.fuel, initial_fuel)
        assert np.allclose(
            info["engine_action"],
            np.zeros(3),
            atol=1e-5,
        )

        print("TEST 6: Inertia without fuel consumption PASSED")
    finally:
        env.close()


def test_invalid_action():
    env = make_env()
    try:
        env.reset(seed=42)

        try:
            env.step(np.array([0.5], dtype=np.float32))
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Invalid action shape was not rejected."
            )

        print("TEST 7: Invalid action validation PASSED")
    finally:
        env.close()


def main():
    print("=" * 55)
    print("GALACTICA-RL V3: HIERARCHICAL ENVIRONMENT TESTS")
    print("=" * 55)

    test_gymnasium()
    test_spaces()
    test_forward_velocity()
    test_braking()
    test_lateral_velocity()
    test_inertia()
    test_invalid_action()

    print("=" * 55)
    print("ALL 7 HIERARCHICAL ENVIRONMENT TESTS PASSED!")
    print("=" * 55)


if __name__ == "__main__":
    main()
