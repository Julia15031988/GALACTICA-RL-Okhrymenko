from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from galactica.environment.space_env_v32_random import (
    SpaceEnvV32Random,
)


TOTAL_TIMESTEPS = 300_000
MODEL_PATH = Path("models/ppo_v32_shaping_300k")

SEED = 42
GAMMA = 0.99
SHAPING_SCALE = 0.05


def make_env():
    return Monitor(
        SpaceEnvV32Random(
            asteroid_count=0,
            max_desired_speed=5.0,
            controller_kp=0.5,
            shaping_scale=SHAPING_SCALE,
            gamma=GAMMA,
        )
    )


def main():
    print("=" * 65)
    print("GALACTICA-RL V3.2-A | PPO TRAINING")
    print("POTENTIAL-BASED REWARD SHAPING")
    print("=" * 65)

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Check Gymnasium API compatibility.
    check_env(
        SpaceEnvV32Random(
            asteroid_count=0,
            shaping_scale=SHAPING_SCALE,
            gamma=GAMMA,
        ),
        warn=True,
    )

    env = make_env()

    try:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=GAMMA,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            seed=SEED,
            device="auto",
        )

        print(f"\nTraining for {TOTAL_TIMESTEPS} timesteps...")
        print(f"Seed: {SEED}")
        print(f"Gamma: {GAMMA}")
        print(f"Shaping scale: {SHAPING_SCALE}")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            progress_bar=False,
        )

        model.save(str(MODEL_PATH))

        print("\n" + "=" * 65)
        print("TRAINING COMPLETED")
        print(f"Model saved: {MODEL_PATH}.zip")
        print("=" * 65)

    finally:
        env.close()


if __name__ == "__main__":
    main()
