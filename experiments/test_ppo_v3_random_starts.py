from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


MODEL_PATH = Path("models/ppo_v31_random_300k.zip")
EPISODES = 100
MAX_STEPS = 500
SEED = 42

GOAL_X = 90.0
GOAL_Y = 50.0


def run_episode(model, rng, episode):
    env = SpaceEnvHierarchical(asteroid_count=0)

    try:
        env.reset(seed=SEED + episode)
        ship = env.spaceship

        # Random initial position.
        ship.x = float(rng.uniform(5.0, 30.0))
        ship.y = float(rng.uniform(20.0, 80.0))

        # Random initial velocity.
        ship.vx = float(rng.uniform(-2.0, 2.0))
        ship.vy = float(rng.uniform(-2.0, 2.0))

        # Random initial orientation.
        ship.angle = float(rng.uniform(-np.pi, np.pi))

        # Refresh observation after changing ship state.
        observation = env.base_env._get_observation()

        terminated = False
        truncated = False
        steps = 0
        info = {}

        while not (terminated or truncated):
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            steps += 1

            if steps >= MAX_STEPS:
                break

        distance = float(
            np.hypot(
                ship.x - GOAL_X,
                ship.y - GOAL_Y,
            )
        )

        speed = float(np.hypot(ship.vx, ship.vy))

        success = (
            bool(info.get("goal_reached", False))
            and distance <= 5.0
            and speed <= 1.0
        )

        return {
            "success": success,
            "steps": steps,
            "distance": distance,
            "speed": speed,
            "fuel": float(ship.fuel),
        }

    finally:
        env.close()


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = PPO.load(str(MODEL_PATH))
    rng = np.random.default_rng(SEED)

    results = []

    print("=" * 65)
    print("GALACTICA-RL V3 | 100 RANDOM STARTS")
    print("=" * 65)

    for episode in range(1, EPISODES + 1):
        result = run_episode(model, rng, episode)
        results.append(result)

        status = "SUCCESS" if result["success"] else "FAIL"

        print(
            f"Episode {episode:03d}: "
            f"{status:<7} "
            f"steps={result['steps']:<4} "
            f"distance={result['distance']:.2f} "
            f"speed={result['speed']:.2f} "
            f"fuel={result['fuel']:.2f}"
        )

    successes = sum(r["success"] for r in results)
    success_rate = successes / EPISODES * 100

    successful = [r for r in results if r["success"]]

    print("\n" + "=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)
    print(f"Successful dockings: {successes}/{EPISODES}")
    print(f"Success rate: {success_rate:.1f}%")

    if successful:
        print(
            "Average successful docking steps: "
            f"{np.mean([r['steps'] for r in successful]):.2f}"
        )
        print(
            "Average remaining fuel (successes): "
            f"{np.mean([r['fuel'] for r in successful]):.2f}"
        )

    print("=" * 65)


if __name__ == "__main__":
    main()
