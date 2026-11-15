from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


TOTAL_TIMESTEPS = 100_000
MODEL_PATH = Path("models/ppo_v3_hierarchical_100k")


def make_env():
    return Monitor(
        SpaceEnvHierarchical(
            asteroid_count=0,
            max_desired_speed=5.0,
            controller_kp=0.5,
        )
    )


def main():
    print("=" * 60)
    print("GALACTICA-RL V3: HIERARCHICAL PPO TRAINING")
    print("=" * 60)

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    env = make_env()

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=42,
        device="auto",
    )

    print("\nTraining PPO V3...")
    print(f"Timesteps: {TOTAL_TIMESTEPS}")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
    )

    model.save(str(MODEL_PATH))

    print(f"\nModel saved: {MODEL_PATH}.zip")

    env.close()

    print("\n" + "=" * 60)
    print("EVALUATING PPO V3")
    print("=" * 60)

    successes = 0
    results = []

    for episode in range(10):
        eval_env = make_env()

        observation, _ = eval_env.reset(
            seed=100 + episode,
        )

        terminated = False
        truncated = False
        total_reward = 0.0
        steps = 0
        info = {}

        while not (terminated or truncated):
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, reward, terminated, truncated, info = (
                eval_env.step(action)
            )

            total_reward += reward
            steps += 1

        ship = eval_env.unwrapped.spaceship

        speed = float(
            np.hypot(ship.vx, ship.vy)
        )

        success = bool(
            info.get("goal_reached", False)
        )

        if success:
            successes += 1

        results.append(
            {
                "episode": episode + 1,
                "success": success,
                "steps": steps,
                "speed": speed,
                "fuel": float(ship.fuel),
                "reward": total_reward,
                "distance": info.get(
                    "distance_to_goal"
                ),
            }
        )

        print(
            f"Episode {episode + 1}: "
            f"success={success}, "
            f"steps={steps}, "
            f"speed={speed:.3f}, "
            f"fuel={ship.fuel:.2f}, "
            f"reward={total_reward:.3f}, "
            f"distance={info.get('distance_to_goal')}"
        )

        eval_env.close()

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    print(f"Successful dockings: {successes}/10")
    print(f"Success rate: {successes * 10:.1f}%")

    print("=" * 60)


if __name__ == "__main__":
    main()
