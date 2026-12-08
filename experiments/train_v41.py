from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from galactica.environment.space_env_v41 import SpaceEnvV41


def main():
    project_root = Path(__file__).resolve().parents[1]

    source_model = (
        project_root
        / "models"
        / "ppo_v4_static_3asteroids.zip"
    )

    output_model = (
        project_root
        / "models"
        / "ppo_v41_danger_3asteroids.zip"
    )

    if not source_model.is_file():
        raise FileNotFoundError(
            f"V4.0 model not found: {source_model}"
        )

    env = Monitor(
        SpaceEnvV41(
            asteroid_count=3,
            danger_distance=10.0,
            danger_penalty_scale=0.01,
        )
    )

    try:
        model = PPO.load(
            source_model,
            env=env,
            device="auto",
        )

        print("Starting GALACTICA-RL V4.1 training")

        model.learn(
            total_timesteps=100_000,
            reset_num_timesteps=False,
            progress_bar=True,
        )

        model.save(output_model)

        print(f"Model saved: {output_model}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
