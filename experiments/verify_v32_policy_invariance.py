import numpy as np

from galactica.environment.space_env_v32 import SpaceEnvV32


GAMMA = 0.99
SEED = 42


def run_trajectory(name, initial_state, actions, max_steps=500):
    env = SpaceEnvV32(
        asteroid_count=0,
        shaping_scale=0.05,
        gamma=GAMMA,
    )

    try:
        env.reset(seed=SEED)

        ship = env.spaceship
        ship.x, ship.y, ship.vx, ship.vy, ship.angle = initial_state

        initial_potential = env._potential()

        base_return = 0.0
        shaped_return = 0.0
        shaping_return = 0.0

        terminated = False
        truncated = False
        info = {}

        for step in range(max_steps):
            action = np.asarray(
                actions(step, env),
                dtype=np.float32,
            )

            _, reward, terminated, truncated, info = env.step(
                action
            )

            discount = GAMMA ** step

            base_return += (
                discount * info["base_reward"]
            )
            shaped_return += discount * reward
            shaping_return += (
                discount * info["shaping_reward"]
            )

            if terminated or truncated:
                break

        steps = step + 1

        # A true terminal state has zero potential.
        # A time-limit truncation retains its potential.
        final_potential = (
            0.0 if terminated else env._potential()
        )

        expected_shaping_return = (
            -initial_potential
            + (GAMMA ** steps) * final_potential
        )

        error = abs(
            shaping_return - expected_shaping_return
        )

        result = {
            "name": name,
            "steps": steps,
            "terminated": terminated,
            "truncated": truncated,
            "goal_reached": info.get(
                "goal_reached", False
            ),
            "out_of_bounds": info.get(
                "out_of_bounds", False
            ),
            "base_return": base_return,
            "shaped_return": shaped_return,
            "shaping_return": shaping_return,
            "initial_potential": initial_potential,
            "final_potential": final_potential,
            "expected_shaping_return": (
                expected_shaping_return
            ),
            "error": error,
        }

        return result

    finally:
        env.close()


def zero_action(step, env):
    return [0.0, 0.0]


def forward_action(step, env):
    return [0.1, 0.0]


def reverse_action(step, env):
    return [-0.1, 0.0]


def print_result(result):
    print("\n" + "=" * 65)
    print(result["name"])
    print("=" * 65)

    print(f"Steps: {result['steps']}")
    print(f"Terminated: {result['terminated']}")
    print(f"Truncated: {result['truncated']}")
    print(f"Goal reached: {result['goal_reached']}")
    print(f"Out of bounds: {result['out_of_bounds']}")

    print(
        f"Discounted base return: "
        f"{result['base_return']:.8f}"
    )
    print(
        f"Discounted shaped return: "
        f"{result['shaped_return']:.8f}"
    )
    print(
        f"Discounted shaping return: "
        f"{result['shaping_return']:.8f}"
    )
    print(
        f"Expected shaping return: "
        f"{result['expected_shaping_return']:.8f}"
    )
    print(
        f"Telescoping error: "
        f"{result['error']:.12f}"
    )


def main():
    print(
        "GALACTICA-RL V3.2-A | "
        "POTENTIAL-BASED SHAPING VERIFICATION"
    )

    # All trajectories start from the same state.
    initial_state = (
        84.9, 50.0,
        0.0, 0.0,
        0.0,
    )

    scenarios = [
        (
            "SCENARIO A: FORWARD ACTION",
            forward_action,
        ),
        (
            "SCENARIO B: ZERO ACTION",
            zero_action,
        ),
        (
            "SCENARIO C: REVERSE ACTION",
            reverse_action,
        ),
    ]

    results = []

    for name, policy in scenarios:
        result = run_trajectory(
            name=name,
            initial_state=initial_state,
            actions=policy,
        )

        results.append(result)
        print_result(result)

        assert result["error"] < 1e-8, (
            f"Telescoping identity failed: {name}"
        )

    print("\n" + "=" * 65)
    print("POLICY RANKING COMPARISON")
    print("=" * 65)

    base_ranking = sorted(
        results,
        key=lambda r: r["base_return"],
        reverse=True,
    )

    shaped_ranking = sorted(
        results,
        key=lambda r: r["shaped_return"],
        reverse=True,
    )

    print("\nRanking by base return:")
    for rank, result in enumerate(base_ranking, 1):
        print(
            f"{rank}. {result['name']}: "
            f"{result['base_return']:.8f}"
        )

    print("\nRanking by shaped return:")
    for rank, result in enumerate(shaped_ranking, 1):
        print(
            f"{rank}. {result['name']}: "
            f"{result['shaped_return']:.8f}"
        )

    base_names = [r["name"] for r in base_ranking]
    shaped_names = [r["name"] for r in shaped_ranking]

    same_ranking = base_names == shaped_names

    print(f"\nSame ranking: {same_ranking}")

    if same_ranking:
        print(
            "PASS: Tested trajectories preserve "
            "their relative ranking."
        )
    else:
        print(
            "WARNING: Ranking differs. "
            "Inspect truncation and terminal handling."
        )

    # A stricter invariance check for genuinely
    # terminated trajectories from the same state.
    terminal_results = [
        r for r in results if r["terminated"]
    ]

    if len(terminal_results) >= 2:
        offsets = [
            r["shaped_return"] - r["base_return"]
            for r in terminal_results
        ]

        assert np.allclose(
            offsets,
            offsets[0],
            atol=1e-8,
        )

        print(
            "PASS: Terminal trajectories have "
            "the same shaping offset."
        )


if __name__ == "__main__":
    main()
