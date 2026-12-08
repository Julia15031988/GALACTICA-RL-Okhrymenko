from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_v4 import SpaceEnvV4
from galactica.environment.space_env_v41 import SpaceEnvV41


ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1000, 1100)


def evaluate(model_path, env_class):
    model = PPO.load(model_path, device="cpu")
    env = env_class(asteroid_count=3)

    results = {
        "success": 0,
        "collision": 0,
        "other": 0,
        "steps": [],
        "fuel_used": [],
    }

    try:
        for seed in SEEDS:
            obs, _ = env.reset(seed=seed)
            initial_fuel = env.spaceship.fuel

            for step in range(1, 501):
                action, _ = model.predict(
                    obs,
                    deterministic=True,
                )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                if terminated or truncated:
                    if info.get("goal_reached", False):
                        results["success"] += 1
                    elif info.get("collision", False):
                        results["collision"] += 1
                    else:
                        results["other"] += 1

                    results["steps"].append(step)
                    results["fuel_used"].append(
                        initial_fuel - env.spaceship.fuel
                    )
                    break
            else:
                results["other"] += 1
                results["steps"].append(500)
                results["fuel_used"].append(
                    initial_fuel - env.spaceship.fuel
                )

    finally:
        env.close()

    return results


def print_results(name, results):
    print(f"\n========== {name} ==========")
    print("Successes:", results["success"])
    print("Collisions:", results["collision"])
    print("Timeouts/other:", results["other"])
    print(
        "Mean episode length:",
        round(np.mean(results["steps"]), 2),
    )
    print(
        "Mean fuel used:",
        round(np.mean(results["fuel_used"]), 3),
    )


def main():
    v4 = evaluate(
        ROOT / "models" / "ppo_v4_static_3asteroids.zip",
        SpaceEnvV4,
    )

    v41 = evaluate(
        ROOT / "models" / "ppo_v41_danger_3asteroids.zip",
        SpaceEnvV41,
    )

    print_results("V4.0", v4)
    print_results("V4.1", v41)

    print("\n========== DIFFERENCE ==========")
    print(
        "Success difference:",
        v41["success"] - v4["success"],
    )
    print(
        "Collision difference:",
        v41["collision"] - v4["collision"],
    )


if __name__ == "__main__":
    main()
