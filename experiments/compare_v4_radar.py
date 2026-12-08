from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_v4 import SpaceEnvV4


SEED = 1001
MAX_STEPS = 5


def run_episode(model, env, remove_asteroids=False):
    observation, _ = env.reset(seed=SEED)

    if remove_asteroids:
        # Keep exactly the same initial spaceship state.
        # Remove only the obstacles.
        env.base_env.asteroids = []

        # Recalculate radar observations.
        observation = env.base_env._get_observation()

    ship = env.spaceship

    initial_state = (
        ship.x,
        ship.y,
        ship.vx,
        ship.vy,
        ship.angle,
    )

    history = []

    for step in range(1, MAX_STEPS + 1):
        radar = observation[7:79]

        action, _ = model.predict(
            observation,
            deterministic=True,
        )

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        history.append({
            "step": step,
            "action": np.asarray(action).copy(),
            "desired_velocity": info["desired_velocity"],
            "position": (
                env.spaceship.x,
                env.spaceship.y,
            ),
            "speed": info["speed"],
            "radar_min": float(np.min(radar)),
            "collision": info["collision"],
        })

        if terminated or truncated:
            break

    return initial_state, history


def main():
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "ppo_v4_static_3asteroids.zip"
    )

    model = PPO.load(str(model_path), device="auto")

    env_a = SpaceEnvV4(asteroid_count=3)
    env_b = SpaceEnvV4(asteroid_count=3)

    try:
        initial_a, history_a = run_episode(
            model,
            env_a,
            remove_asteroids=False,
        )

        initial_b, history_b = run_episode(
            model,
            env_b,
            remove_asteroids=True,
        )

        print("\n========== INITIAL STATE ==========")
        print("With asteroids:   ", initial_a)
        print("Without asteroids:", initial_b)

        print("\n========== PPO COMPARISON ==========")

        for a, b in zip(history_a, history_b):
            print(f"\nSTEP {a['step']}")

            print(
                "WITH asteroids:    ",
                np.round(a["action"], 3),
                "| radar:",
                round(a["radar_min"], 3),
                "| speed:",
                round(a["speed"], 3),
            )

            print(
                "WITHOUT asteroids: ",
                np.round(b["action"], 3),
                "| radar:",
                round(b["radar_min"], 3),
                "| speed:",
                round(b["speed"], 3),
            )

            difference = np.linalg.norm(
                a["action"] - b["action"]
            )

            print(
                "Action difference:",
                round(float(difference), 4),
            )

        print("\n====================================")

    finally:
        env_a.close()
        env_b.close()


if __name__ == "__main__":
    main()
