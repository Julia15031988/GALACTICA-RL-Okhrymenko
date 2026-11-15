from copy import copy
import math

import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


MODEL_PATH = "models/ppo_v31_random_300k.zip"
TEST_SEED = 987654
TARGET_EPISODE = 75
TARGET_STEP = 200

GOAL_X = 90.0
GOAL_Y = 50.0


def get_initial_state():
    rng = np.random.default_rng(TEST_SEED)
    state = None

    for _ in range(TARGET_EPISODE):
        state = {
            "x": float(rng.uniform(5.0, 30.0)),
            "y": float(rng.uniform(20.0, 80.0)),
            "vx": float(rng.uniform(-2.0, 2.0)),
            "vy": float(rng.uniform(-2.0, 2.0)),
            "angle": float(rng.uniform(-np.pi, np.pi)),
        }

    return state


def distance_to_goal(ship):
    return math.hypot(
        GOAL_X - ship.x,
        GOAL_Y - ship.y,
    )


def main():
    model = PPO.load(MODEL_PATH)
    env = SpaceEnvHierarchical(asteroid_count=0)

    initial_state = get_initial_state()

    try:
        observation, _ = env.reset(
            seed=TEST_SEED + TARGET_EPISODE
        )

        ship = env.spaceship

        for name, value in initial_state.items():
            setattr(ship, name, value)

        observation = env.base_env._get_observation()

        # Reproduce the failed flight.
        for step in range(1, TARGET_STEP + 1):
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, _, terminated, truncated, _ = (
                env.step(action)
            )

            if terminated or truncated:
                raise RuntimeError(
                    f"Episode ended unexpectedly at step {step}"
                )

        saved_ship = copy(env.spaceship)
        saved_step = env.base_env.current_step

        print("=" * 65)
        print("GALACTICA-RL V3.1 | DOCKING REWARD ANALYSIS")
        print(f"Episode: {TARGET_EPISODE}")
        print(f"State after step: {TARGET_STEP}")
        print("=" * 65)

        print(
            f"Position: ({saved_ship.x:.6f}, "
            f"{saved_ship.y:.6f})"
        )
        print(
            f"Distance: {distance_to_goal(saved_ship):.6f}"
        )
        print(
            f"Velocity: ({saved_ship.vx:.6f}, "
            f"{saved_ship.vy:.6f})"
        )
        print(f"Fuel: {saved_ship.fuel:.4f}")

        # Test different high-level velocity commands.
        dx = GOAL_X - saved_ship.x
        dy = GOAL_Y - saved_ship.y
        distance = math.hypot(dx, dy)

        direction = np.array(
            [dx / distance, dy / distance],
            dtype=np.float32,
        )

        candidate_actions = {
            "No movement": np.array(
                [0.0, 0.0], dtype=np.float32
            ),
            "Small correction": direction * 0.02,
            "Medium correction": direction * 0.10,
            "Strong correction": direction * 0.30,
        }

        print("\nONE-STEP ACTION COMPARISON")
        print("-" * 65)

        for name, candidate in candidate_actions.items():
            # Restore the same physical state.
            env.base_env.spaceship = copy(saved_ship)
            env.base_env.current_step = saved_step

            _, reward, terminated, truncated, info = (
                env.step(candidate)
            )

            current_ship = env.spaceship

            print(f"\n{name}")
            print(f"  Action: {np.round(candidate, 4)}")
            print(f"  Reward: {reward:.6f}")
            print(
                "  Distance: "
                f"{distance_to_goal(current_ship):.6f}"
            )
            print(
                "  Speed: "
                f"{math.hypot(current_ship.vx, current_ship.vy):.6f}"
            )
            print(
                f"  Fuel: {current_ship.fuel:.4f}"
            )
            print(
                f"  Goal reached: {info['goal_reached']}"
            )
            print(
                f"  Terminated: {terminated}, "
                f"Truncated: {truncated}"
            )

        # Restore state and inspect PPO's own decision.
        env.base_env.spaceship = copy(saved_ship)
        env.base_env.current_step = saved_step

        observation = env.base_env._get_observation()

        ppo_action, _ = model.predict(
            observation,
            deterministic=True,
        )

        print("\nPPO DECISION")
        print("-" * 65)
        print(
            f"PPO normalized action: "
            f"{np.round(ppo_action, 6)}"
        )
        print(
            f"PPO desired velocity: "
            f"{np.round(ppo_action * env.max_desired_speed, 6)}"
        )

        print("\nAnalysis completed.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
