from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from galactica.environment.space_env_hierarchical import (
    SpaceEnvHierarchical,
)


MODEL_PATH = Path("models/ppo_v3_hierarchical_100k.zip")
OUTPUT_PATH = Path("results/ppo_v3_flight_diagnostics.png")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = PPO.load(str(MODEL_PATH))

    env = SpaceEnvHierarchical(asteroid_count=0)
    observation, _ = env.reset(seed=42)

    ship = env.spaceship

    positions_x = [float(ship.x)]
    positions_y = [float(ship.y)]
    speeds = [float(np.hypot(ship.vx, ship.vy))]
    fuels = [float(ship.fuel)]
    distances = []

    # Goal coordinates from our V3 environment.
    goal_x = 90.0
    goal_y = 50.0

    distances.append(
        float(np.hypot(ship.x - goal_x, ship.y - goal_y))
    )

    terminated = False
    truncated = False
    steps = 0
    final_info = {}

    while not (terminated or truncated):
        action, _ = model.predict(
            observation,
            deterministic=True,
        )

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        ship = env.spaceship

        positions_x.append(float(ship.x))
        positions_y.append(float(ship.y))
        speeds.append(
            float(np.hypot(ship.vx, ship.vy))
        )
        fuels.append(float(ship.fuel))
        distances.append(
            float(
                np.hypot(
                    ship.x - goal_x,
                    ship.y - goal_y,
                )
            )
        )

        steps += 1
        final_info = info

        if steps >= 500:
            break

    success = bool(final_info.get("goal_reached", False))

    print("=" * 55)
    print("GALACTICA-RL V3 FLIGHT DIAGNOSTICS")
    print("=" * 55)
    print(f"Successful docking: {success}")
    print(f"Steps: {steps}")
    print(f"Final distance: {distances[-1]:.3f}")
    print(f"Final speed: {speeds[-1]:.3f}")
    print(f"Fuel remaining: {fuels[-1]:.2f}")
    print("=" * 55)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
    )

    fig.suptitle(
        "GALACTICA-RL V3 | Hierarchical PPO Flight Diagnostics",
        fontsize=16,
        fontweight="bold",
    )

    # 1. Trajectory
    ax = axes[0, 0]
    ax.plot(
        positions_x,
        positions_y,
        linewidth=2,
        label="Spacecraft trajectory",
    )
    ax.scatter(
        positions_x[0],
        positions_y[0],
        s=90,
        marker="o",
        label="Start",
    )
    ax.scatter(
        goal_x,
        goal_y,
        s=150,
        marker="*",
        label="Docking target",
    )

    docking_zone = plt.Circle(
        (goal_x, goal_y),
        radius=5.0,
        fill=False,
        linestyle="--",
        label="Docking zone",
    )
    ax.add_patch(docking_zone)

    ax.set_title("Spacecraft Trajectory")
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend()

    # 2. Speed
    ax = axes[0, 1]
    ax.plot(speeds, linewidth=2, label="Spacecraft speed")
    ax.axhline(
        y=1.0,
        linestyle="--",
        label="Docking speed limit",
    )
    ax.set_title("Velocity and Braking")
    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Speed")
    ax.grid(alpha=0.3)
    ax.legend()

    # 3. Distance
    ax = axes[1, 0]
    ax.plot(
        distances,
        linewidth=2,
        label="Distance to target",
    )
    ax.axhline(
        y=5.0,
        linestyle="--",
        label="Docking radius",
    )
    ax.set_title("Distance to Docking Target")
    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Distance")
    ax.grid(alpha=0.3)
    ax.legend()

    # 4. Fuel
    ax = axes[1, 1]
    ax.plot(
        fuels,
        linewidth=2,
        label="Remaining fuel",
    )
    ax.set_title("Fuel Consumption")
    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Fuel")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        OUTPUT_PATH,
        dpi=200,
        bbox_inches="tight",
    )

    print(f"Graph saved: {OUTPUT_PATH}")

    plt.show()
    env.close()


if __name__ == "__main__":
    main()
