from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


MODEL_PATH = Path("models/ppo_v3_hierarchical_100k.zip")

SCENARIOS = [
    ("Baseline", 10.0, 50.0, 0.0, 0.0),
    ("Start above", 10.0, 65.0, 0.0, 0.0),
    ("Start below", 10.0, 35.0, 0.0, 0.0),
    ("Forward velocity", 10.0, 50.0, 2.0, 0.0),
    ("Lateral velocity", 10.0, 50.0, 0.0, 2.0),
    ("Reverse velocity", 10.0, 50.0, -2.0, 0.0),
]


def run_scenario(model, scenario):
    name, x, y, vx, vy = scenario

    env = SpaceEnvHierarchical(asteroid_count=0)

    try:
        observation, _ = env.reset(seed=42)

        ship = env.spaceship
        ship.x = x
        ship.y = y
        ship.vx = vx
        ship.vy = vy

        # IMPORTANT:
        # After changing the physical state manually,
        # refresh the observation before PPO predicts.
        #
        # We use the same observation construction
        # as the underlying environment.
        observation = env.base_env._get_observation()

        terminated = False
        truncated = False
        info = {}
        steps = 0

        while not (terminated or truncated):
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            steps += 1

            if steps >= 500:
                break

        final_speed = float(
            np.hypot(ship.vx, ship.vy)
        )

        final_distance = float(
            np.hypot(ship.x - 90.0, ship.y - 50.0)
        )

        # Calculate success from actual docking criteria.
        success = (
            final_distance <= 5.0
            and final_speed <= 1.0
            and bool(info.get("goal_reached", False))
        )

        return {
            "name": name,
            "success": success,
            "steps": steps,
            "distance": final_distance,
            "speed": final_speed,
            "fuel": float(ship.fuel),
        }

    finally:
        env.close()


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = PPO.load(str(MODEL_PATH))

    print("=" * 75)
    print("GALACTICA-RL V3 | GENERALIZATION TEST")
    print("=" * 75)

    results = []

    for scenario in SCENARIOS:
        result = run_scenario(model, scenario)
        results.append(result)

        print(
            f"{result['name']:<20} "
            f"success={str(result['success']):<5} "
            f"steps={result['steps']:<4} "
            f"distance={result['distance']:.3f} "
            f"speed={result['speed']:.3f} "
            f"fuel={result['fuel']:.2f}"
        )

    successes = sum(
        result["success"] for result in results
    )

    print("=" * 75)
    print(f"SUCCESSFUL SCENARIOS: {successes}/{len(results)}")
    print(
        f"SUCCESS RATE: "
        f"{successes / len(results) * 100:.1f}%"
    )
    print("=" * 75)


if __name__ == "__main__":
    main()
