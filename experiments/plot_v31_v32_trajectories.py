from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical_random import (
    SpaceEnvHierarchicalRandom,
)
from galactica.environment.space_env_v32_random import (
    SpaceEnvV32Random,
)


TEST_SEED = 987663
MAX_STEPS = 500

RESULTS_DIR = Path("results")
OUTPUT_PATH = RESULTS_DIR / "v31_vs_v32_trajectories.png"

MODEL_V31 = Path("models/ppo_v31_random_300k.zip")
MODEL_V32 = Path("models/ppo_v32_shaping_300k.zip")


def simulate(model_path, env_class):
    model = PPO.load(str(model_path), device="cpu")

    env = env_class(
        asteroid_count=0,
        max_desired_speed=5.0,
        controller_kp=0.5,
    )

    try:
        observation, initial_info = env.reset(seed=TEST_SEED)

        trajectory = [
            (env.spaceship.x, env.spaceship.y)
        ]

        success = False
        final_info = {}

        for step in range(1, MAX_STEPS + 1):
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            trajectory.append(
                (env.spaceship.x, env.spaceship.y)
            )

            if terminated or truncated:
                distance = np.hypot(
                    env.base_env.goal_x - env.spaceship.x,
                    env.base_env.goal_y - env.spaceship.y,
                )
                speed = np.hypot(
                    env.spaceship.vx,
                    env.spaceship.vy,
                )

                success = (
                    distance <= env.base_env.goal_radius
                    and speed <= 1.0
                )

                final_info = {
                    "steps": step,
                    "distance": float(distance),
                    "speed": float(speed),
                    "success": success,
                }
                break

        return (
            np.array(trajectory),
            initial_info,
            final_info,
        )

    finally:
        env.close()


def main():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in (MODEL_V31, MODEL_V32):
        if not path.is_file():
            raise FileNotFoundError(
                f"Model not found: {path}"
            )

    trajectory_v31, initial_v31, result_v31 = simulate(
        MODEL_V31,
        SpaceEnvHierarchicalRandom,
    )

    trajectory_v32, initial_v32, result_v32 = simulate(
        MODEL_V32,
        SpaceEnvV32Random,
    )

    if initial_v31 != initial_v32:
        raise RuntimeError(
            "Initial states do not match!"
        )

    print("V3.1:", result_v31)
    print("V3.2-A:", result_v32)
    # Distance to the docking station at each step.
    goal = np.array([90.0, 50.0])

    distances_v31 = np.linalg.norm(
        trajectory_v31 - goal,
        axis=1,
    )

    distances_v32 = np.linalg.norm(
        trajectory_v32 - goal,
        axis=1,
    )

    fig_distance, ax_distance = plt.subplots(
        figsize=(10, 6)
    )

    ax_distance.plot(
        distances_v31,
        color="orange",
        linewidth=2,
        label="V3.1 Baseline",
    )

    ax_distance.plot(
        distances_v32,
        color="royalblue",
        linewidth=2,
        label="V3.2-A PBRS",
    )

    ax_distance.axhline(
        y=5.0,
        color="green",
        linestyle="--",
        linewidth=2,
        label="Docking radius (5.0)",
    )

    ax_distance.set_title(
        "GALACTICA-RL: Distance to Docking Station\n"
        f"V3.1 vs V3.2-A | Seed {TEST_SEED}"
    )

    ax_distance.set_xlabel("Simulation step")
    ax_distance.set_ylabel("Distance to docking station")

    ax_distance.grid(True, alpha=0.3)
    ax_distance.legend()

    fig_distance.tight_layout()

    distance_path = (
        RESULTS_DIR / "v31_vs_v32_distance.png"
    )

    fig_distance.savefig(
        distance_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig_distance)

    print(f"Distance graph saved: {distance_path}")

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.plot(
        trajectory_v31[:, 0],
        trajectory_v31[:, 1],
        color="orange",
        linewidth=2,
        label="V3.1 Baseline",
    )

    ax.plot(
        trajectory_v32[:, 0],
        trajectory_v32[:, 1],
        color="royalblue",
        linewidth=2,
        label="V3.2-A PBRS",
    )

    # Starting point.
    ax.scatter(
        trajectory_v31[0, 0],
        trajectory_v31[0, 1],
        color="black",
        marker="o",
        s=70,
        label="Initial position",
        zorder=5,
    )

    # Docking region.
    goal_x = 90.0
    goal_y = 50.0
    goal_radius = 5.0

    docking_zone = Circle(
        (goal_x, goal_y),
        goal_radius,
        color="green",
        alpha=0.2,
        label="Docking region",
    )

    ax.add_patch(docking_zone)

    ax.scatter(
        goal_x,
        goal_y,
        color="green",
        marker="*",
        s=200,
        zorder=5,
    )

    # Final positions.
    ax.scatter(
        trajectory_v31[-1, 0],
        trajectory_v31[-1, 1],
        color="darkorange",
        marker="x",
        s=110,
        linewidths=2,
        zorder=6,
    )

    ax.scatter(
        trajectory_v32[-1, 0],
        trajectory_v32[-1, 1],
        color="navy",
        marker="x",
        s=110,
        linewidths=2,
        zorder=6,
    )

    ax.set_title(
        "GALACTICA-RL: Spacecraft Docking Trajectories\n"
        f"V3.1 vs V3.2-A | Seed {TEST_SEED}"
    )

    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    print(f"\nGraph saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
