import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


MODEL_PATH = "models/ppo_v31_random_300k.zip"
EPISODES = 1000
TEST_SEED = 987654


def main():
    model = PPO.load(MODEL_PATH)

    rng = np.random.default_rng(TEST_SEED)
    env = SpaceEnvHierarchical(asteroid_count=0)

    successes = 0
    successful_steps = []
    successful_fuel = []
    failures = []

    print("=" * 60)
    print("GALACTICA-RL V3.1 | 1000 UNSEEN RANDOM STARTS")
    print("=" * 60)

    try:
        for episode in range(1, EPISODES + 1):
            env.reset(seed=TEST_SEED + episode)

            ship = env.spaceship

            ship.x = float(rng.uniform(5.0, 30.0))
            ship.y = float(rng.uniform(20.0, 80.0))
            ship.vx = float(rng.uniform(-2.0, 2.0))
            ship.vy = float(rng.uniform(-2.0, 2.0))
            ship.angle = float(
                rng.uniform(-np.pi, np.pi)
            )

            observation = env.base_env._get_observation()

            terminated = False
            truncated = False
            info = {}
            steps = 0

            while not (terminated or truncated):
                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )

                observation, _, terminated, truncated, info = (
                    env.step(action)
                )

                steps += 1

                if steps >= 500:
                    break

            distance = float(
                np.hypot(ship.x - 90.0, ship.y - 50.0)
            )
            speed = float(np.hypot(ship.vx, ship.vy))

            success = bool(info.get("goal_reached", False))

            if success:
                successes += 1
                successful_steps.append(steps)
                successful_fuel.append(ship.fuel)
            else:
                failures.append(
                    (episode, steps, distance, speed, ship.fuel)
                )

            if episode % 100 == 0:
                print(
                    f"Tested: {episode}/{EPISODES} | "
                    f"Success rate: "
                    f"{successes / episode * 100:.1f}%"
                )

    finally:
        env.close()

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    print(f"Successful dockings: {successes}/{EPISODES}")
    print(f"Success rate: {successes / EPISODES * 100:.2f}%")

    if successful_steps:
        print(
            "Average successful docking steps: "
            f"{np.mean(successful_steps):.2f}"
        )
        print(
            "Average remaining fuel: "
            f"{np.mean(successful_fuel):.2f}"
        )

    print(f"Failed dockings: {len(failures)}")

    for episode, steps, distance, speed, fuel in failures[:10]:
        print(
            f"FAIL {episode:04d}: "
            f"steps={steps}, "
            f"distance={distance:.2f}, "
            f"speed={speed:.2f}, "
            f"fuel={fuel:.2f}"
        )


if __name__ == "__main__":
    main()
