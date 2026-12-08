import math
import numpy as np
from pathlib import Path

from stable_baselines3 import PPO

from galactica.environment.space_env_v4 import SpaceEnvV4


EPISODES = 100
MAX_STEPS = 2000


def nearest_asteroid(ship, asteroids):
    nearest = None
    min_clearance = float("inf")

    for index, asteroid in enumerate(asteroids):
        center_distance = math.hypot(
            ship.x - asteroid.x,
            ship.y - asteroid.y,
        )

        clearance = (
            center_distance
            - ship.radius
            - asteroid.radius
        )

        if clearance < min_clearance:
            min_clearance = clearance
            nearest = index

    return nearest, min_clearance


def main():
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "ppo_v4_static_3asteroids.zip"
    )

    env = SpaceEnvV4(asteroid_count=3)

    try:
        model = PPO.load(
            str(model_path),
            device="auto",
        )

        for episode in range(EPISODES):
            seed = 1000 + episode
            observation, _ = env.reset(seed=seed)

            history = []
            terminated = False
            truncated = False

            for step in range(1, MAX_STEPS + 1):
                ship = env.spaceship

                before = {
                    "x": ship.x,
                    "y": ship.y,
                    "vx": ship.vx,
                    "vy": ship.vy,
                    "angle": ship.angle,
                    "fuel": ship.fuel,
                }

                radar = observation[7:79]

                min_radar = float(np.min(radar))
                closest_ray = int(np.argmin(radar))

                print(
                    f"Step {step:3d} | "
                    f"radar_min={min_radar:.3f} | "
                    f"distance={min_radar * 50:.2f} | "
                    f"ray={closest_ray}"
                )

                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )

                observation, reward, terminated, truncated, info = (
                    env.step(action)
                )

                asteroid_id, clearance = nearest_asteroid(
                    env.spaceship,
                    env.base_env.asteroids,
                )

                history.append({
                    "step": step,
                    "before": before,
                    "action": action.tolist(),
                    "x": env.spaceship.x,
                    "y": env.spaceship.y,
                    "vx": env.spaceship.vx,
                    "vy": env.spaceship.vy,
                    "speed": info["speed"],
                    "fuel": env.spaceship.fuel,
                    "nearest_asteroid": asteroid_id,
                    "clearance": clearance,
                    "collision": info["collision"],
                })

                if terminated or truncated:
                    break

            if info.get("collision", False):
                print("\n===== COLLISION DIAGNOSIS =====")
                print(f"Episode: {episode + 1}")
                print(f"Seed: {seed}")
                print(f"Collision step: {step}")

                print("\nASTEROIDS:")
                for index, asteroid in enumerate(
                    env.base_env.asteroids
                ):
                    print(
                        f"  {index}: "
                        f"x={asteroid.x:.2f}, "
                        f"y={asteroid.y:.2f}, "
                        f"radius={asteroid.radius:.2f}"
                    )

                print("\nLAST 10 STEPS:")
                for item in history[-10:]:
                    print(
                        f"Step {item['step']:3d} | "
                        f"pos=({item['x']:.2f}, "
                        f"{item['y']:.2f}) | "
                        f"vel=({item['vx']:.2f}, "
                        f"{item['vy']:.2f}) | "
                        f"speed={item['speed']:.2f} | "
                        f"asteroid={item['nearest_asteroid']} | "
                        f"clearance={item['clearance']:.2f} | "
                        f"action={item['action']}"
                    )

                print("===============================\n")
                return

        print("No collisions found in tested episodes.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
