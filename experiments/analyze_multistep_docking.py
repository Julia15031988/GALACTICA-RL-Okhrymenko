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

CORRECTION_STRENGTHS = (
    0.02,
    0.05,
    0.10,
    0.20,
    0.30,
    0.50,
)

CORRECTION_STEPS = (1, 2, 3, 5, 10)


def make_initial_state(rng):
    return {
        "x": float(rng.uniform(5.0, 30.0)),
        "y": float(rng.uniform(20.0, 80.0)),
        "vx": float(rng.uniform(-2.0, 2.0)),
        "vy": float(rng.uniform(-2.0, 2.0)),
        "angle": float(rng.uniform(-np.pi, np.pi)),
    }


def distance_to_goal(env):
    ship = env.spaceship
    base = env.base_env

    return math.hypot(
        base.goal_x - ship.x,
        base.goal_y - ship.y,
    )


def test_multistep_correction(
    env,
    saved_ship,
    saved_step,
    strength,
    max_correction_steps,
):
    base = env.base_env

    base.spaceship = copy(saved_ship)
    base.current_step = saved_step

    for step in range(1, max_correction_steps + 1):
        ship = env.spaceship

        dx = base.goal_x - ship.x
        dy = base.goal_y - ship.y
        distance = math.hypot(dx, dy)

        if distance == 0:
            break

        direction = np.array(
            [dx / distance, dy / distance],
            dtype=np.float32,
        )

        action = direction * strength

        _, _, terminated, truncated, info = env.step(action)

        if info["goal_reached"]:
            return {
                "success": True,
                "steps": step,
                "strength": strength,
                "distance": info["distance_to_goal"],
                "speed": info["speed"],
            }

        if terminated or truncated:
            break

    return {
        "success": False,
        "steps": step,
        "strength": strength,
        "distance": distance_to_goal(env),
        "speed": math.hypot(
            env.spaceship.vx,
            env.spaceship.vy,
        ),
    }


def main():
    model = PPO.load(MODEL_PATH)
    env = SpaceEnvHierarchical(asteroid_count=0)

    rng = np.random.default_rng(TEST_SEED)

    failures = []
    successes = 0

    print("=" * 75)
    print("GALACTICA-RL V3.1 | MULTISTEP DOCKING ANALYSIS")
    print("=" * 75)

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

            failures.append(
                {
                    "episode": episode,
                    "checkpoint_ship": checkpoint_ship,
                    "checkpoint_step": checkpoint_step,
                    "original_distance": distance_to_goal(env),
                }
            )

        print(f"\nOriginal successful episodes: {successes}")
        print(f"Original failed episodes: {len(failures)}")

        rescued = 0

        print("\nCORRECTION EXPERIMENTS")
        print("-" * 75)

        for failure in failures:
            episode = failure["episode"]
            saved_ship = failure["checkpoint_ship"]
            saved_step = failure["checkpoint_step"]

            if saved_ship is None:
                print(
                    f"Episode {episode:04d}: "
                    "No checkpoint available"
                )
                continue

            successful_results = []

            for strength in CORRECTION_STRENGTHS:
                for max_steps in CORRECTION_STEPS:
                    result = test_multistep_correction(
                        env=env,
                        saved_ship=saved_ship,
                        saved_step=saved_step,
                        strength=strength,
                        max_correction_steps=max_steps,
                    )

                    if result["success"]:
                        successful_results.append(result)

            if successful_results:
                best = min(
                    successful_results,
                    key=lambda result: (
                        result["steps"],
                        result["strength"],
                    ),
                )

                rescued += 1

                print(
                    f"Episode {episode:04d} | "
                    f"RESCUED | "
                    f"steps={best['steps']} | "
                    f"strength={best['strength']:.2f} | "
                    f"distance={best['distance']:.4f} | "
                    f"speed={best['speed']:.4f}"
                )

            else:
                print(
                    f"Episode {episode:04d} | "
                    "NOT RESCUED by tested corrections"
                )

        print("\nSUMMARY")
        print("-" * 75)
        print(f"Original failures: {len(failures)}")
        print(f"Rescued from step 200: {rescued}")
        print(
            "Not rescued by tested corrections: "
            f"{len(failures) - rescued}"
        )

        print("\nAnalysis completed.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
