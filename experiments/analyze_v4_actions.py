from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from galactica.environment.space_env_v4 import SpaceEnvV4


EPISODES = 100
MAX_STEPS = 2000


def get_raw_action(model, observation):
    obs_tensor, _ = model.policy.obs_to_tensor(
        observation
    )

    with torch.no_grad():
        distribution = model.policy.get_distribution(
            obs_tensor
        )
        raw_action = distribution.distribution.mean

    return raw_action.cpu().numpy()[0]


def main():
    root = Path(__file__).resolve().parents[1]

    model = PPO.load(
        str(root / "models" / "ppo_v4_static_3asteroids.zip"),
        device="cpu",
    )

    env = SpaceEnvV4(asteroid_count=3)

    total_steps = 0
    clipped_steps = 0
    both_clipped_steps = 0

    collision_steps = 0
    collision_clipped = 0

    success_steps = 0
    success_clipped = 0

    collisions = 0
    successes = 0
    timeouts = 0

    try:
        for episode in range(EPISODES):
            observation, _ = env.reset(
                seed=1000 + episode
            )

            episode_steps = 0
            episode_clipped = 0
            episode_both_clipped = 0

            outcome = "timeout"

            for _ in range(MAX_STEPS):
                raw = get_raw_action(
                    model,
                    observation,
                )

                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )

                clipped = bool(
                    np.any(np.abs(raw) > 1.0)
                )

                both_clipped = bool(
                    np.all(np.abs(raw) > 1.0)
                )

                episode_steps += 1
                episode_clipped += int(clipped)
                episode_both_clipped += int(both_clipped)

                observation, _, terminated, truncated, info = (
                    env.step(action)
                )

                if terminated or truncated:
                    if info.get("collision", False):
                        outcome = "collision"
                    elif info.get("goal_reached", False):
                        outcome = "success"
                    break

            total_steps += episode_steps
            clipped_steps += episode_clipped
            both_clipped_steps += episode_both_clipped

            if outcome == "collision":
                collisions += 1
                collision_steps += episode_steps
                collision_clipped += episode_clipped

            elif outcome == "success":
                successes += 1
                success_steps += episode_steps
                success_clipped += episode_clipped

            else:
                timeouts += 1

        def percent(count, total):
            return 100 * count / total if total else 0.0

        print("\n========== PPO ACTION ANALYSIS ==========")

        print(f"Episodes: {EPISODES}")
        print(f"Total steps: {total_steps}")

        print(
            f"Steps with clipping: "
            f"{percent(clipped_steps, total_steps):.2f}%"
        )

        print(
            f"Both components clipped: "
            f"{percent(both_clipped_steps, total_steps):.2f}%"
        )

        print(f"\nSuccesses: {successes}")
        print(f"Collisions: {collisions}")
        print(f"Timeouts/other: {timeouts}")

        print(
            f"\nClipping in collision episodes: "
            f"{percent(collision_clipped, collision_steps):.2f}%"
        )

        print(
            f"Clipping in successful episodes: "
            f"{percent(success_clipped, success_steps):.2f}%"
        )

        print("\n--- DEBUG COUNTERS ---")

        print("Total steps:", total_steps)
        print("Total clipped:", clipped_steps)

        print("Collision steps:", collision_steps)
        print("Collision clipped:", collision_clipped)

        print("Success steps:", success_steps)
        print("Success clipped:", success_clipped)

        print(
            "Other steps:",
            total_steps - collision_steps - success_steps,
        )

        print(
            "Other clipped:",
            clipped_steps - collision_clipped - success_clipped,
        )

        print("=========================================\n")

    finally:
        env.close()


if __name__ == "__main__":
    main()
