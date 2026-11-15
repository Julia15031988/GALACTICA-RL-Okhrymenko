import math
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical_random import (
    SpaceEnvHierarchicalRandom,
)
from galactica.environment.space_env_v32_random import (
    SpaceEnvV32Random,
)


EPISODES = 1000
TEST_SEED = 987654

MODEL_V31 = Path("models/ppo_v31_random_300k.zip")
MODEL_V32 = Path("models/ppo_v32_shaping_300k.zip")


def evaluate(model_path, env_class):
    model = PPO.load(str(model_path), device="cpu")
    env = env_class(
        asteroid_count=0,
        max_desired_speed=5.0,
        controller_kp=0.5,
    )

    successes = 0
    failures = 0
    success_steps = []
    success_fuel = []
    failure_details = []

    try:
        for episode in range(EPISODES):
            seed = TEST_SEED + episode

            observation, initial_info = env.reset(seed=seed)

            for step in range(1, 501):
                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )

                observation, reward, terminated, truncated, info = (
                    env.step(action)
                )

                if terminated or truncated:
                    ship = env.spaceship
                    distance = math.hypot(
                        env.base_env.goal_x - ship.x,
                        env.base_env.goal_y - ship.y,
                    )
                    speed = math.hypot(ship.vx, ship.vy)

                    # Docking is defined by the physical
                    # conditions, not by shaped reward.
                    docked = (
                        distance <= env.base_env.goal_radius
                        and speed <= 1.0
                    )

                    if docked:
                        successes += 1
                        success_steps.append(step)
                        success_fuel.append(ship.fuel)
                    else:
                        failures += 1
                        failure_details.append({
                            "episode": episode,
                            "seed": seed,
                            "distance": distance,
                            "speed": speed,
                            "steps": step,
                            "terminated": terminated,
                            "truncated": truncated,
                        })

                    break
            else:
                raise RuntimeError(
                    f"Episode {episode} exceeded 500 steps."
                )

    finally:
        env.close()

    return {
        "successes": successes,
        "failures": failures,
        "success_rate": 100 * successes / EPISODES,
        "avg_steps": (
            float(np.mean(success_steps))
            if success_steps else float("nan")
        ),
        "avg_fuel": (
            float(np.mean(success_fuel))
            if success_fuel else float("nan")
        ),
        "failure_details": failure_details,
    }


def print_results(name, result):
    print(f"\n{name}")
    print("-" * 55)
    print(f"Successes:     {result['successes']}/{EPISODES}")
    print(f"Failures:      {result['failures']}")
    print(f"Success rate:  {result['success_rate']:.2f}%")
    print(f"Avg steps:     {result['avg_steps']:.2f}")
    print(f"Avg fuel left: {result['avg_fuel']:.2f}")

    if result["failure_details"]:
        print("\nFailure details:")
        for failure in result["failure_details"][:20]:
            print(
                f"  Episode {failure['episode']:4d} | "
                f"seed={failure['seed']} | "
                f"distance={failure['distance']:.3f} | "
                f"speed={failure['speed']:.3f} | "
                f"steps={failure['steps']}"
            )


def main():
    for path in (MODEL_V31, MODEL_V32):
        if not path.is_file():
            raise FileNotFoundError(
                f"Model not found: {path}"
            )

    print("=" * 60)
    print("GALACTICA-RL | V3.1 vs V3.2-A")
    print(f"Episodes: {EPISODES}")
    print(f"Test seed: {TEST_SEED}")
    print("Deterministic evaluation: True")
    print("=" * 60)

    v31 = evaluate(
        MODEL_V31,
        SpaceEnvHierarchicalRandom,
    )

    v32 = evaluate(
        MODEL_V32,
        SpaceEnvV32Random,
    )

    print_results("V3.1 BASELINE", v31)
    print_results("V3.2-A REWARD SHAPING", v32)

    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(
        f"Success rate difference: "
        f"{v32['success_rate'] - v31['success_rate']:+.2f} "
        f"percentage points"
    )
    print(
        f"Avg successful steps difference: "
        f"{v32['avg_steps'] - v31['avg_steps']:+.2f}"
    )
    print(
        f"Avg fuel left difference: "
        f"{v32['avg_fuel'] - v31['avg_fuel']:+.2f}"
    )


if __name__ == "__main__":
    main()
