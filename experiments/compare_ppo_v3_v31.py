from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


SEED = 42
EPISODES = 100
MAX_STEPS = 500

MODELS = {
    "PPO V3": Path("models/ppo_v3_hierarchical_100k.zip"),
    "PPO V3.1": Path("models/ppo_v31_random_300k.zip"),
}

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_starts():
    rng = np.random.default_rng(SEED)
    starts = []

    for _ in range(EPISODES):
        starts.append({
            "x": float(rng.uniform(5, 30)),
            "y": float(rng.uniform(20, 80)),
            "vx": float(rng.uniform(-2, 2)),
            "vy": float(rng.uniform(-2, 2)),
            "angle": float(rng.uniform(-np.pi, np.pi)),
        })

    return starts


def evaluate(model, start, episode):
    env = SpaceEnvHierarchical(asteroid_count=0)

    try:
        env.reset(seed=SEED + episode)
        ship = env.spaceship

        ship.x = start["x"]
        ship.y = start["y"]
        ship.vx = start["vx"]
        ship.vy = start["vy"]
        ship.angle = start["angle"]

        observation = env.base_env._get_observation()

        info = {}
        steps = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, _, terminated, truncated, info = (
                env.step(action)
            )
            steps += 1

            if steps >= MAX_STEPS:
                break

        distance = float(
            np.hypot(ship.x - 90.0, ship.y - 50.0)
        )
        speed = float(np.hypot(ship.vx, ship.vy))

        success = (
            bool(info.get("goal_reached", False))
            and distance <= 5.0
            and speed <= 1.0
        )

        return {
            "success": success,
            "steps": steps,
            "distance": distance,
            "speed": speed,
            "fuel": float(ship.fuel),
        }
    finally:
        env.close()


def main():
    starts = generate_starts()
    all_results = []

    for model_name, path in MODELS.items():
        if not path.exists():
            raise FileNotFoundError(path)

        model = PPO.load(str(path))
        print(f"\nEvaluating {model_name}...")

        for episode, start in enumerate(starts, start=1):
            result = evaluate(model, start, episode)
            result["model"] = model_name
            result["episode"] = episode
            all_results.append(result)

        model_results = [
            r for r in all_results
            if r["model"] == model_name
        ]
        successes = sum(r["success"] for r in model_results)

        print(
            f"{model_name}: {successes}/{EPISODES} "
            f"({successes / EPISODES * 100:.1f}%)"
        )

    csv_path = OUTPUT_DIR / "ppo_v3_v31_comparison.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model", "episode", "success",
                "steps", "distance", "speed", "fuel",
            ],
        )
        writer.writeheader()
        writer.writerows(all_results)

    labels = list(MODELS.keys())

    rates = [
        sum(
            r["success"]
            for r in all_results
            if r["model"] == name
        ) / EPISODES * 100
        for name in labels
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(labels, rates)

    ax.set_title(
        "GALACTICA-RL | PPO V3 vs V3.1\n"
        "Docking Success on 100 Random Starts",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_ylabel("Successful dockings (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.3)

    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 2,
            f"{rate:.0f}%",
            ha="center",
            fontweight="bold",
            fontsize=13,
        )

    fig.tight_layout()

    image_path = OUTPUT_DIR / "ppo_v3_v31_comparison.png"
    fig.savefig(image_path, dpi=200)

    print("\nSaved:")
    print(csv_path)
    print(image_path)

    plt.show()


if __name__ == "__main__":
    main()
