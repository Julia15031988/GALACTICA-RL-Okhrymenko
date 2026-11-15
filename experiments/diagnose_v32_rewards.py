import numpy as np

from galactica.environment.space_env_v32 import SpaceEnvV32


GAMMA = 0.99


def run_scenario(name, position, velocity, action):
    env = SpaceEnvV32(
        asteroid_count=0,
        shaping_scale=0.05,
        gamma=GAMMA,
    )

    try:
        env.reset(seed=42)

        ship = env.spaceship

        ship.x, ship.y = position
        ship.vx, ship.vy = velocity
        ship.angle = 0.0

        initial_distance = env._distance_to_goal()
        initial_potential = env._potential()

        observation, reward, terminated, truncated, info = (
            env.step(
                np.array(action, dtype=np.float32)
            )
        )

        print(f"\n{'=' * 60}")
        print(name)
        print("=" * 60)

        print(f"Initial distance: {initial_distance:.4f}")
        print(f"Initial potential: {initial_potential:.6f}")

        print(f"Final distance: {info['distance_to_goal']:.4f}")
        print(f"Final speed: {info['speed']:.4f}")

        print(f"Base reward: {info['base_reward']:.6f}")
        print(f"Shaping reward: {info['shaping_reward']:.6f}")
        print(f"Total reward: {reward:.6f}")

        print(f"Goal reached: {info['goal_reached']}")
        print(f"Out of bounds: {info['out_of_bounds']}")
        print(f"Terminated: {terminated}")
        print(f"Truncated: {truncated}")

        return {
            "base_reward": info["base_reward"],
            "shaping_reward": info["shaping_reward"],
            "total_reward": reward,
            "goal_reached": info["goal_reached"],
            "out_of_bounds": info["out_of_bounds"],
        }

    finally:
        env.close()


def main():
    print("GALACTICA-RL V3.2-A | REWARD DIAGNOSTICS")

    docking = run_scenario(
        name="SCENARIO A: SUCCESSFUL DOCKING",
        position=(84.9, 50.0),
        velocity=(0.0, 0.0),
        action=(0.1, 0.0),
    )

    failure = run_scenario(
        name="SCENARIO B: OUT-OF-BOUNDS FAILURE",
        position=(99.0, 50.0),
        velocity=(5.0, 0.0),
        action=(0.0, 0.0),
    )

    print(f"\n{'=' * 60}")
    print("REWARD COMPARISON")
    print("=" * 60)

    print(
        f"Docking total reward: "
        f"{docking['total_reward']:.6f}"
    )

    print(
        f"Failure total reward: "
        f"{failure['total_reward']:.6f}"
    )

    difference = (
        docking["total_reward"]
        - failure["total_reward"]
    )

    print(f"Reward difference: {difference:.6f}")

    if docking["total_reward"] > failure["total_reward"]:
        print(
            "RESULT: Docking receives a higher "
            "one-step reward."
        )
    else:
        print(
            "WARNING: Failure receives an equal "
            "or higher one-step reward."
        )


if __name__ == "__main__":
    main()
