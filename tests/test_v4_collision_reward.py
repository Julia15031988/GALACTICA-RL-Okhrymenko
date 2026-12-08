import pytest

from galactica.environment.space_env_v4 import SpaceEnvV4


def test_collision_does_not_create_terminal_shaping_bonus(
    monkeypatch,
):
    env = SpaceEnvV4(asteroid_count=0)

    try:
        env.reset(seed=42)

        previous_potential = env._potential()

        # Simulate a collision result from the base environment.
        def fake_step(self, action):
            return (
                env.base_env._get_observation(),
                -1.0,
                True,
                False,
                {
                    "collision": True,
                    "goal_reached": False,
                    "out_of_bounds": False,
                },
            )

        # Patch the parent step used by V4.
        from galactica.environment.space_env_hierarchical import (
            SpaceEnvHierarchical,
        )

        monkeypatch.setattr(
            SpaceEnvHierarchical,
            "step",
            fake_step,
        )

        _, reward, terminated, truncated, info = env.step(
            [0.0, 0.0]
        )

        expected_shaping = (
            env.gamma * previous_potential
            - previous_potential
        )

        assert terminated is True
        assert truncated is False
        assert info["collision"] is True

        assert info["shaping_reward"] == pytest.approx(
            expected_shaping
        )

        assert reward == pytest.approx(
            -1.0 + expected_shaping
        )

        assert reward < 0.0

    finally:
        env.close()
