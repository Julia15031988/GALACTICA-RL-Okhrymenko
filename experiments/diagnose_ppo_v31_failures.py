import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)

MODEL_PATH = "models/ppo_v31_random_300k.zip"

TEST_SEED = 987654
TARGET_EPISODE = 75
MAX_STEPS = 500

def main():
    model = PPO.load(MODEL_PATH)
    rng = np.random.default_rng(TEST_SEED)

    env = SpaceEnvHierarchical(asteroid_count=0)

    # Reproduce the same random initial conditions
    # as in the original 1000-episode test.
    initial_state = None

    for episode in range(1, TARGET_EPISODE + 1):
        initial_state = {
            "x": float(rng.uniform(5.0, 30.0)),
            "y": float(rng.uniform(20.0, 80.0)),
            "vx": float(rng.uniform(-2.0, 2.0)),
            "vy": float(rng.uniform(-2.0, 2.0)),
            "angle": float(rng.uniform(-np.pi, np.pi)),
        }

    observation, _ = env.reset(
        seed=TEST_SEED + TARGET_EPISODE
    )

    ship = env.spaceship

    ship.x = initial_state["x"]
    ship.y = initial_state["y"]
    ship.vx = initial_state["vx"]
    ship.vy = initial_state["vy"]
    ship.angle = initial_state["angle"]

    observation = env.base_env._get_observation()

    print("=" * 75)
    print("GALACTICA-RL V3.1 | FAILED DOCKING DIAGNOSTICS")
    print(f"Episode: {TARGET_EPISODE}")
    print(f"Initial state: {initial_state}")
    print("=" * 75)

    try:
        for step in range(1, MAX_STEPS + 1):
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            distance = float(
                np.hypot(
                    ship.x - 90.0,
                    ship.y - 50.0,
                )
            )

            speed = float(
                np.hypot(ship.vx, ship.vy)
            )

            desired_vx, desired_vy = info["desired_velocity"]
            engine_action = info["engine_action"]

            # Show early flight and the final docking attempts.
            if step <= 10 or step % 50 == 0 or step >= 490:
                print(
                    f"Step {step:03d} | "
                    f"dist={distance:7.3f} | "
                    f"speed={speed:6.3f} | "
                    f"desired=({desired_vx:7.3f}, "
                    f"{desired_vy:7.3f}) | "
                    f"engine={np.round(engine_action, 3)} | "
                    f"fuel={ship.fuel:6.2f}"
                )

            if terminated or truncated:
                print(
                    f"\nEpisode ended at step {step}"
                )
                print(
                    f"Goal reached: "
                    f"{info.get('goal_reached', False)}"
                )
                break

        print("\n" + "=" * 75)
        print("FINAL STATE")
        print("=" * 75)
        print(f"Position: ({ship.x:.4f}, {ship.y:.4f})")
        print(f"Distance: {distance:.4f}")
        print(f"Speed: {speed:.4f}")
        print(f"Fuel: {ship.fuel:.2f}")

    finally:
        env.close()

if __name__ == "__main__":
    main()
