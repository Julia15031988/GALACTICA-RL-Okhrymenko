import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


MODEL_PATH = "models/ppo_v3_control_300k.zip"

EPISODES = 100
MAX_STEPS = 500
SEED = 42


def main():
    print("=" * 65)
    print("GALACTICA-RL | PPO V3 CONTROL 300K")
    print("100 RANDOM STARTS | NO DOMAIN RANDOMIZATION IN TRAINING")
    print("=" * 65)

    model = PPO.load(MODEL_PATH)
    env = SpaceEnvHierarchical(asteroid_count=0)

    rng = np.random.default_rng(SEED)

    successes = 0
    successful_steps = []
    successful_fuel = []
    failures = []

    try:
        for episode in range(1, EPISODES + 1):
            env.reset(seed=SEED + episode)

            ship = env.spaceship

            # Same random initial conditions as previous tests.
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

                if steps >= MAX_STEPS:
                    break

            distance = float(
                np.hypot(
                    ship.x - 90.0,
                    ship.y - 50.0,
                )
            )

            speed = float(
                np.hypot(ship.vx, ship.vy)
            )

            success = bool(
                info.get("goal_reached", False)
            )

            if success:
                successes += 1
                successful_steps.append(steps)
                successful_fuel.append(float(ship.fuel))
            else:
                failures.append(
                    (
                        episode,
                        steps,
                        distance,
                        speed,
                        float(ship.fuel),
                    )
                )

            status = "SUCCESS" if success else "FAIL"

            print(
                f"Episode {episode:03d}: {status:<7} "
                f"steps={steps:<4} "
                f"distance={distance:.2f} "
                f"speed={speed:.2f} "
                f"fuel={ship.fuel:.2f}"
            )

    finally:
        env.close()

    print("\n" + "=" * 65)
    print("FINAL RESULTS | PPO V3 CONTROL 300K")
    print("=" * 65)

    print(
        f"Successful dockings: {successes}/{EPISODES}"
    )
    print(
        f"Success rate: {successes / EPISODES * 100:.2f}%"
    )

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

    print("\nFirst 10 failures:")

    for episode, steps, distance, speed, fuel in failures[:10]:
        print(
            f"FAIL {episode:03d}: "
            f"steps={steps}, "
            f"distance={distance:.2f}, "
            f"speed={speed:.2f}, "
            f"fuel={fuel:.2f}"
        )


if __name__ == "__main__":
    main()
