from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from galactica.environment.space_env_v4 import SpaceEnvV4


SEED = 1001
RADAR_START = 7
RADAR_END = 79


def get_policy_mean(model, observation):
    """
    Get PPO policy mean before action clipping.
    """
    obs_tensor, _ = model.policy.obs_to_tensor(
        observation
    )

    with torch.no_grad():
        distribution = model.policy.get_distribution(
            obs_tensor
        )

        mean = distribution.distribution.mean

    return mean.cpu().numpy()[0]


def main():
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "ppo_v4_static_3asteroids.zip"
    )

    model = PPO.load(
        str(model_path),
        device="cpu",
    )

    env = SpaceEnvV4(asteroid_count=3)

    try:
        observation, _ = env.reset(seed=SEED)

        scenarios = {}

        scenarios["REAL RADAR"] = observation.copy()

        empty = observation.copy()
        empty[RADAR_START:RADAR_END] = 1.0
        scenarios["ALL CLEAR"] = empty

        danger = observation.copy()
        danger[RADAR_START:RADAR_END] = 0.01
        scenarios["DANGER EVERYWHERE"] = danger

        front = observation.copy()
        front[RADAR_START:RADAR_END] = 1.0
        front[RADAR_START] = 0.01
        scenarios["FRONT OBSTACLE"] = front

        side = observation.copy()
        side[RADAR_START:RADAR_END] = 1.0
        side[RADAR_START + 18] = 0.01
        scenarios["SIDE OBSTACLE"] = side

        print("\n========== PPO INTERNAL ACTIONS ==========")

        baseline_mean = get_policy_mean(
            model,
            scenarios["REAL RADAR"],
        )

        for name, obs in scenarios.items():
            mean = get_policy_mean(model, obs)

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            difference = np.linalg.norm(
                mean - baseline_mean
            )

            print(f"\n{name}")

            print(
                "RAW POLICY MEAN:",
                np.round(mean, 4),
            )

            print(
                "FINAL ACTION:",
                np.round(action, 4),
            )

            print(
                "RAW DIFFERENCE:",
                round(float(difference), 4),
            )

        print("\n==========================================")

    finally:
        env.close()


if __name__ == "__main__":
    main()
