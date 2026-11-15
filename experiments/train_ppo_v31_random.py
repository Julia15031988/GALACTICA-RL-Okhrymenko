from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env

from galactica.environment.space_env_hierarchical_random import (
    SpaceEnvHierarchicalRandom,
)


TOTAL_TIMESTEPS = 300_000
MODEL_PATH = Path("models/ppo_v31_random_300k")


def make_env():
    return Monitor(
        SpaceEnvHierarchicalRandom(
            asteroid_count=0,
            max_desired_speed=5.0,
            controller_kp=0.5,
        )
    )


def main():
    print("=" * 60)
    print("GALACTICA-RL V3.1 | RANDOMIZED PPO TRAINING")
    print("=" * 60)

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Validate the new Gymnasium environment.
    check_env(
        SpaceEnvHierarchicalRandom(
            asteroid_count=0
        ),
        warn=True,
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

    print(f"\nTraining for {TOTAL_TIMESTEPS} timesteps...")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=False,
    )

    model.save(str(MODEL_PATH))

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print(f"Model saved: {MODEL_PATH}.zip")
    print("=" * 60)

    env.close()


if __name__ == "__main__":
    main()
