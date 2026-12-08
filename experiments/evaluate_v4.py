from pathlib import Path
from collections import Counter

import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_v4 import SpaceEnvV4


EPISODES = 100
MAX_STEPS = 2000


def evaluate(model, env):
    outcomes = Counter()
    rewards = []
    lengths = []
    fuel_used = []

    for episode in range(EPISODES):
        observation, _ = env.reset(seed=1000 + episode)

        initial_fuel = env.spaceship.fuel
        total_reward = 0.0
        steps = 0

        terminated = False
        truncated = False
        info = {}

        while not (terminated or truncated) and steps < MAX_STEPS:
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward
            steps += 1

        if info.get("goal_reached", False):
            outcome = "success"
        elif info.get("collision", False):
            outcome = "collision"
        elif truncated or steps >= MAX_STEPS:
            outcome = "timeout"
        else:
            outcome = "other_failure"

        outcomes[outcome] += 1

        rewards.append(total_reward)
        lengths.append(steps)
        fuel_used.append(
            initial_fuel - env.spaceship.fuel
        )

    print("\n========== V4.0 EVALUATION ==========")
    print(f"Episodes: {EPISODES}")

    for outcome in (
        "success",
        "collision",
        "timeout",
        "other_failure",
    ):
        count = outcomes[outcome]
        percentage = 100 * count / EPISODES
        print(f"{outcome}: {count} ({percentage:.1f}%)")

    print(f"Mean reward: {np.mean(rewards):.3f}")
    print(f"Mean episode length: {np.mean(lengths):.2f}")
    print(f"Mean fuel used: {np.mean(fuel_used):.3f}")
    print("=====================================\n")


def main():
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "ppo_v4_static_3asteroids.zip"
    )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    env = SpaceEnvV4(asteroid_count=3)

    try:
        model = PPO.load(str(model_path), device="auto")
        evaluate(model, env)
    finally:
        env.close()


if __name__ == "__main__":
    main()
