from copy import copy
import math

import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


MODEL_PATH = "models/ppo_v31_random_300k.zip"
TEST_SEED = 987654
NUM_EPISODES = 1000
MAX_STEPS = 500
CHECKPOINT_STEP = 200

CORRECTION_STRENGTHS = (0.02, 0.05, 0.10, 0.20, 0.30)


def get_distance(env):
    ship = env.spaceship
    base = env.base_env

    return math.hypot(
        base.goal_x - ship.x,
        base.goal_y - ship.y,
    )


def make_initial_state(rng):
    return {
        "x": float(rng.uniform(5.0, 30.0)),
        "y": float(rng.uniform(20.0, 80.0)),
        "vx": float(rng.uniform(-2.0, 2.0)),
        "vy": float(rng.uniform(-2.0, 2.0)),
        "angle": float(rng.uniform(-np.pi, np.pi)),
    }


def test_corrections(env, saved_ship, saved_step):
    base = env.base_env

    dx = base.goal_x - saved_ship.x
    dy = base.goal_y - saved_ship.y
    distance = math.hypot(dx, dy)

    if distance == 0:
        return []

    direction = np.array(
        [dx / distance, dy / distance],
        dtype=np.float32,
    )

    successful = []

    for strength in CORRECTION_STRENGTHS:
        base.spaceship = copy(saved_ship)
        base.current_step = saved_step

        action = direction * strength

        _, reward, _, _, info = env.step(action)

        if info["goal_reached"]:
            successful.append(
                (strength, float(reward))
            )

    return successful


def main():
    model = PPO.load(MODEL_PATH)
    env = SpaceEnvHierarchical(asteroid_count=0)

    rng = np.random.default_rng(TEST_SEED)

    failures = []
    successes = 0

    print("=" * 72)
    print("GALACTICA-RL V3.1 | ALL FAILURE ANALYSIS")
    print("=" * 72)

    try:
        for episode in range(1, NUM_EPISODES + 1):
            initial_state = make_initial_state(rng)

            observation, _ = env.reset(
                seed=TEST_SEED + episode
            )

            ship = env.spaceship

            for name, value in initial_state.items():
                setattr(ship, name, value)

            observation = env.base_env._get_observation()

            checkpoint_ship = None
            checkpoint_step = None
            final_info = {}

            for step in range(1, MAX_STEPS + 1):
                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )

                (
                    observation,
                    _,
                    terminated,
                    truncated,
                    final_info,
                ) = env.step(action)

                if step == CHECKPOINT_STEP:
                    checkpoint_ship = copy(env.spaceship)
                    checkpoint_step = env.base_env.current_step

                if terminated or truncated:
                    break

            if final_info.get("goal_reached", False):
                successes += 1
                continue

            final_distance = get_distance(env)
            final_speed = math.hypot(
                env.spaceship.vx,
                env.spaceship.vy,
            )
            final_fuel = env.spaceship.fuel

            corrections = []

            if checkpoint_ship is not None:
                corrections = test_corrections(
                    env,
                    checkpoint_ship,
                    checkpoint_step,
                )

            failures.append(
                {
                    "episode": episode,
                    "steps": step,
                    "distance": final_distance,
                    "speed": final_speed,
                    "fuel": final_fuel,
                    "corrections": corrections,
                }
            )

        print(f"\nEpisodes tested: {NUM_EPISODES}")
        print(f"Successful docking: {successes}")
        print(f"Failed episodes: {len(failures)}")
        print(
            f"Success rate: "
            f"{successes / NUM_EPISODES * 100:.2f}%"
        )

        print("\nFAILED EPISODES")
        print("-" * 72)

        for failure in failures:
            corrections = failure["corrections"]

            correction_text = (
                ", ".join(
                    f"{strength:.2f}"
                    for strength, _ in corrections
                )
                if corrections
                else "None"
            )

            print(
                f"Episode {failure['episode']:04d} | "
                f"steps={failure['steps']:3d} | "
                f"distance={failure['distance']:.4f} | "
                f"speed={failure['speed']:.4f} | "
                f"fuel={failure['fuel']:.2f} | "
                f"one-step corrections={correction_text}"
            )

        correctable = sum(
            bool(failure["corrections"])
            for failure in failures
        )

        print("\nSUMMARY")
        print("-" * 72)
        print(f"Failed episodes: {len(failures)}")
        print(
            "Correctable from step 200 "
            f"with one tested action: {correctable}"
        )
        print(
            "Not corrected by tested one-step actions: "
            f"{len(failures) - correctable}"
        )

        print("\nAnalysis completed.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
