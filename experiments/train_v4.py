from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from galactica.environment.space_env_v4 import SpaceEnvV4


def main():
    # Project root directory
    project_root = Path(__file__).resolve().parents[1]

    # Pretrained V3.2-A model
    pretrained_path = (
        project_root
        / "models"
        / "ppo_v32_shaping_300k.zip"
    )

    # Final V4.0 model
    output_path = (
        project_root
        / "models"
        / "ppo_v4_static_3asteroids.zip"
    )

    # Checkpoint directory
    checkpoint_dir = (
        project_root
        / "models"
        / "checkpoints_v4"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not pretrained_path.is_file():
        raise FileNotFoundError(
            f"Pretrained model not found: {pretrained_path}"
        )

    # Environment with 3 static asteroids
    env = Monitor(
        SpaceEnvV4(asteroid_count=3)
    )

    try:
        # Continue training from V3.2-A weights
        model = PPO.load(
            str(pretrained_path),
            env=env,
            device="auto",
        )

        # Save checkpoints every 10,000 steps
        checkpoint_callback = CheckpointCallback(
            save_freq=10_000,
            save_path=str(checkpoint_dir),
            name_prefix="ppo_v4_static_3asteroids",
            save_replay_buffer=False,
            save_vecnormalize=False,
        )

        print("Starting GALACTICA-RL V4.0 training...")
        print("Pretrained model:", pretrained_path)
        print("Asteroids: 3")
        print("Additional timesteps: 100,000")
        print("Checkpoint interval: 10,000")

        # Fine-tune pretrained PPO
        model.learn(
            total_timesteps=100_000,
            reset_num_timesteps=False,
            callback=checkpoint_callback,
            progress_bar=True,
        )

        # Save final model
        model.save(str(output_path))

        print("Training completed!")
        print("V4.0 model saved to:", output_path)

    finally:
        env.close()


if __name__ == "__main__":
    main()
