from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


TOTAL_TIMESTEPS = 300_000

MODEL_PATH = Path(
    "models/ppo_v3_control_300k"
)


def main():
    print("=" * 60)
    print("GALACTICA-RL | CONTROL EXPERIMENT")
    print("PPO V3 | FIXED START | 300K TIMESTEPS")
    print("=" * 60)

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    env = Monitor(
        SpaceEnvHierarchical(
            asteroid_count=0,
            max_desired_speed=5.0,
            controller_kp=0.5,
        )
    )

    try:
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

        print("\nStarting control training...")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            progress_bar=False,
        )

        model.save(str(MODEL_PATH))

        print("\n" + "=" * 60)
        print("CONTROL TRAINING COMPLETED")
        print(f"Saved: {MODEL_PATH}.zip")
        print("=" * 60)

    finally:
        env.close()


if __name__ == "__main__":
    main()
