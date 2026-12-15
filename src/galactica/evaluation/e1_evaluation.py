"""Evaluation of E1 models. Never trains and never overwrites results."""

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import zipfile
from collections import deque
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from galactica.environment.collisions import check_path_collision
from galactica.environment.sensors import scan_radar
from galactica.environment.space_env_v4 import SpaceEnvV4
from galactica.environment.space_env_v42 import SpaceEnvV42
from galactica.environment.spaceship import SpaceshipState
from galactica.evaluation.e1_statistics import decide, t_interval

ASTEROID_COUNT = 3
RADAR_SLICE = slice(7, 79)
GROUPS = {"v40": SpaceEnvV4, "v42": SpaceEnvV42}
BASE_BUDGET = 501_760
DOUBLED_BUDGET = 1_003_520
# The final budget depends on the pilot outcome, so it is given explicitly.
PILOT_BUDGETS = {"pilot": BASE_BUDGET, "pilot-repeat": DOUBLED_BUDGET}

# Mode -> (training seeds, evaluation seeds).
MODES = {
    "reproduce": ((), range(50_000, 51_000)),
    "pilot": ((999,), range(70_000, 70_500)),
    "pilot-repeat": ((998,), range(70_000, 70_500)),
    "final": (tuple(range(100, 110)), range(60_000, 62_000)),
}

# Models of the 2026-12-08 record, all evaluated in SpaceEnvV4.
RECORDED_MODELS = {
    "v32a": (
        "ppo_v32_shaping_300k.zip",
        "d885df8a2ddc087fea8e0f7584c6f10ea9be66e351bd30cff4dcfe30b9bdae5a",
    ),
    "v40-recorded": (
        "ppo_v4_static_3asteroids.zip",
        "12d952bf25c4ce43589f75a18eb6ab4d6c65d4d2136e9d8d5d57ac20616b3274",
    ),
    "v41-recorded": (
        "ppo_v41_danger_3asteroids.zip",
        "ff3ac37991bbca4bcd7aea434062d89f0896a08ae9d1b66462eeaec0a0ac3d73",
    ),
}


def goal_state(env):
    base = env.base_env

    return SpaceshipState(x=base.goal_x, y=base.goal_y, radius=env.spaceship.radius)


def is_direct_path_blocked(env):
    return any(
        check_path_collision(env.spaceship, goal_state(env), asteroid)
        for asteroid in env.base_env.asteroids
    )


def ablate_radar(env, observation):
    """Remove asteroids from the radar, keeping walls and the model's frame."""
    base = env.base_env
    ship = env.spaceship

    if isinstance(env, SpaceEnvV42):
        ship = replace(ship, angle=0.0)

    result = observation.copy()
    result[RADAR_SLICE] = scan_radar(
        spaceship=ship,
        asteroids=[],
        num_rays=base.num_rays,
        max_distance=base.radar_max_distance,
        field_width=base.field_width,
        field_height=base.field_height,
    )

    return result


def path_clearance(start, end, asteroid):
    """Smallest hull-to-surface distance along one movement segment."""
    delta = np.array([end.x - start.x, end.y - start.y])
    offset = np.array([asteroid.x - start.x, asteroid.y - start.y])
    length = float(delta @ delta)
    t = min(1.0, max(0.0, float(offset @ delta) / length)) if length else 0.0

    return float(np.linalg.norm(offset - t * delta)) - start.radius - asteroid.radius


def classify(info):
    if info["collision"]:
        return "collision"
    if info["out_of_bounds"]:
        return "out_of_bounds"
    if info["goal_reached"]:
        return "success"
    return "timeout"


def raw_action_mean(model, observation):
    tensor, _ = model.policy.obs_to_tensor(observation)

    with torch.no_grad():
        mean = model.policy.get_distribution(tensor).distribution.mean

    return mean[0].numpy()


def model_policy(model, ablated=False):
    """Return a policy factory for a trained model."""

    def start(env):
        def act(observation):
            if ablated:
                observation = ablate_radar(env, observation)

            action, _ = model.predict(observation, deterministic=True)
            clipped = np.abs(raw_action_mean(model, observation)) > 1.0

            return action, clipped

        return act

    return start


def _velocity_action(velocity, limit):
    norm = float(np.linalg.norm(velocity))

    if norm > limit:
        velocity = velocity * (limit / norm)

    return (velocity / 5.0).astype(np.float32), None


def go_to_goal(env):
    def act(_observation):
        ship, goal = env.spaceship, goal_state(env)

        return _velocity_action(
            0.2 * np.array([goal.x - ship.x, goal.y - ship.y]), 3.0
        )

    return act


def plan_path(env):
    """8-connected grid search using the true asteroid positions."""
    ship, goal = env.spaceship, goal_state(env)
    asteroids = env.base_env.asteroids
    steps = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))

    for margin in (3.0, 2.0, 1.0, 0.5):
        clearance = ship.radius + margin

        def free(x, y, clearance=clearance):
            return (
                clearance <= x <= 100 - clearance
                and clearance <= y <= 100 - clearance
                and all(
                    math.hypot(x - a.x, y - a.y) > a.radius + clearance
                    for a in asteroids
                )
            )

        start = (round(ship.x), round(ship.y))
        parents = {start: None}
        queue = deque([start])

        while queue:
            node = queue.popleft()

            if math.hypot(node[0] - goal.x, node[1] - goal.y) <= 2:
                path = []

                while node:
                    path.append(node)
                    node = parents[node]

                return np.array(path[::-1], float)

            for dx, dy in steps:
                neighbor = (node[0] + dx, node[1] + dy)

                if neighbor not in parents and free(*neighbor):
                    parents[neighbor] = node
                    queue.append(neighbor)

    return None


def planner(env):
    path = plan_path(env)

    if path is None:
        return go_to_goal(env)

    def act(_observation):
        ship, goal = env.spaceship, goal_state(env)
        position = np.array([ship.x, ship.y])
        to_goal = np.array([goal.x, goal.y]) - position
        nearest = int(np.argmin(np.linalg.norm(path - position, axis=1)))
        velocity = path[min(nearest + 4, len(path) - 1)] - position

        if nearest + 4 >= len(path) - 1:
            velocity = 0.2 * to_goal

        return _velocity_action(
            velocity, min(2.0, 0.2 * float(np.linalg.norm(to_goal)) + 0.3)
        )

    return act


def run_episode(env, policy, seed):
    observation, _ = env.reset(seed=seed)
    blocked = is_direct_path_blocked(env)
    act = policy(env)
    initial_fuel = env.spaceship.fuel
    clearance = math.inf
    clipped_steps = np.zeros(2)
    steps = 0
    has_clipping = False

    while True:
        action, clipped = act(observation)
        before = replace(env.spaceship)
        observation, _, terminated, truncated, info = env.step(action)
        steps += 1

        if clipped is not None:
            has_clipping = True
            clipped_steps += clipped

        for asteroid in env.base_env.asteroids:
            clearance = min(
                clearance, path_clearance(before, env.spaceship, asteroid)
            )

        if terminated or truncated:
            break

    rates = clipped_steps / steps if has_clipping else (None, None)

    return {
        "scenario_seed": seed,
        "blocked": blocked,
        "outcome": classify(info),
        "steps": steps,
        "fuel_used": initial_fuel - env.spaceship.fuel,
        "min_clearance": clearance,
        "clipped_vx": rates[0],
        "clipped_vy": rates[1],
    }


def percentage(rows, outcome):
    if not rows:
        return float("nan")

    return 100.0 * sum(row["outcome"] == outcome for row in rows) / len(rows)


def summarize(rows):
    """Aggregate the episodes of one model and condition."""
    summary = {}

    for name, subset in (
        ("all", rows),
        ("blocked", [row for row in rows if row["blocked"]]),
        ("clear", [row for row in rows if not row["blocked"]]),
    ):
        summary[f"n_{name}"] = len(subset)

        for outcome in ("success", "collision", "out_of_bounds", "timeout"):
            summary[f"{outcome}_{name}"] = percentage(subset, outcome)

    successful = [row for row in rows if row["outcome"] == "success"]

    for key in ("steps", "fuel_used"):
        summary[f"{key}_successful"] = (
            float(np.mean([row[key] for row in successful])) if successful else None
        )

    summary["min_clearance_mean"] = float(
        np.mean([row["min_clearance"] for row in rows])
    )

    for key in ("clipped_vx", "clipped_vy"):
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = float(np.mean(values)) if values else None

    return summary


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified(path, expected_hash):
    """Check identity before loading: model archives contain pickled objects."""
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}")

    if sha256(path) != expected_hash:
        raise ValueError(f"SHA-256 mismatch: {path}")

    return PPO.load(path, device="cpu")


def required_budget(mode, budget=None):
    """Return the training budget every model of a mode must have."""
    if mode == "final":
        if budget not in (BASE_BUDGET, DOUBLED_BUDGET):
            raise ValueError(
                "The final mode needs the budget fixed by the pilot: "
                f"{BASE_BUDGET} or {DOUBLED_BUDGET}."
            )

        return budget

    if budget is not None:
        raise ValueError(f"A budget cannot be chosen for mode '{mode}'.")

    return PILOT_BUDGETS.get(mode)


def manifest_model_path(directory, group, seed, relative):
    """
    Resolve a manifest path inside the E1 model directory.

    A repeated run lives in `seed<seed>-rerun<k>`. The path must belong to the
    group and seed of its manifest entry and stay inside `directory`.
    """
    pattern = rf"{group}/seed{seed}(-rerun[1-9][0-9]*)?/model\.zip"

    if not isinstance(relative, str) or not re.fullmatch(pattern, relative):
        raise ValueError(f"Invalid model path for {group}/seed{seed}: {relative!r}")

    path = (directory / relative).resolve()

    # Resolving follows links, which could lead outside the directory.
    if path != directory.resolve() / relative:
        raise ValueError(f"Model path leaves its directory: {relative!r}")

    return path


def collect_models(root, mode, budget=None):
    """Return (label, group, training seed, environment class, model)."""
    if mode == "reproduce":
        return [
            (label, label, None, SpaceEnvV4, load_verified(root / "models" / f, h))
            for label, (f, h) in RECORDED_MODELS.items()
        ]

    directory = root / "models" / "e1"
    manifest_path = directory / f"manifest-{mode}.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    entries = []

    # All paths, hashes and budgets are checked before any episode is run.
    for group, env_class in GROUPS.items():
        for seed in MODES[mode][0]:
            key = f"{group}/seed{seed}"

            if key not in manifest:
                raise ValueError(f"Model missing from manifest: {key}")

            entry = manifest[key]
            path = manifest_model_path(directory, group, seed, entry["path"])
            model = load_verified(path, entry["sha256"])

            with zipfile.ZipFile(path) as archive:
                steps = json.loads(archive.read("data"))["num_timesteps"]

            if steps != budget:
                raise ValueError(
                    f"Unexpected training budget of {key}: {steps}, "
                    f"required {budget}."
                )

            entries.append((f"{group}-seed{seed}", group, seed, env_class, model))

    return entries


def model_identity(root, mode):
    """
    Hash of the manifest and path and SHA-256 of every model of a mode.

    Called right after collect_models, which has checked each model against its
    entry, and before the first episode.
    """
    if mode == "reproduce":
        return {}

    manifest_path = root / "models" / "e1" / f"manifest-{mode}.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    keys = [f"{group}/seed{seed}" for group in GROUPS for seed in MODES[mode][0]]

    return {
        "manifest_sha256": sha256(manifest_path),
        "models": {
            key: {"path": manifest[key]["path"], "sha256": manifest[key]["sha256"]}
            for key in keys
        },
    }


def git_state(root):
    def git(*arguments):
        return subprocess.run(
            ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()

    return git("rev-parse", "HEAD"), git("status", "--porcelain")


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(
    root, mode, *, budget=None, scenario_seeds=None, state=git_state, approval=None
):
    """
    Evaluate every model of a mode and save the raw and aggregated results.

    The final mode needs the budget approved from the pilot results and the
    pilot-repeat mode a pilot that did not pass.
    `scenario_seeds`, `state` and `approval` exist for tests only.
    """
    root = Path(root)
    budget = required_budget(mode, budget)
    commit, changes = state(root)

    if changes:
        raise RuntimeError("Working tree is not clean:\n" + changes)

    # e1_budget imports this module, so it is imported here.
    from galactica.evaluation import e1_budget

    if mode in e1_budget.GATED_MODES:
        (approval or e1_budget.gate_for(mode))(root, budget)

    output = root / "results" / "e1" / "evaluation" / mode

    if output.exists():
        raise FileExistsError(f"Results already exist: {output}")

    models = collect_models(root, mode, budget)
    identity = model_identity(root, mode)
    seeds = MODES[mode][1] if scenario_seeds is None else scenario_seeds
    jobs = []

    for label, group, seed, env_class, model in models:
        for condition in ("intact", "ablated"):
            policy = model_policy(model, ablated=condition == "ablated")
            jobs.append((label, group, seed, condition, env_class, policy))

    for label, policy in (("go-to-goal", go_to_goal), ("planner", planner)):
        jobs.append((label, "reference", None, "intact", SpaceEnvV4, policy))

    output.mkdir(parents=True)
    episodes, aggregates = [], []

    for label, group, training_seed, condition, env_class, policy in jobs:
        env = env_class(asteroid_count=ASTEROID_COUNT)
        rows = [run_episode(env, policy, seed) for seed in seeds]
        key = {
            "model": label,
            "group": group,
            "training_seed": training_seed,
            "condition": condition,
        }
        episodes.extend({**key, **row} for row in rows)
        aggregates.append({**key, **summarize(rows)})
        print(f"done: {label} {condition}", flush=True)

    write_csv(output / "episodes.csv", episodes)
    write_csv(output / "per_model.csv", aggregates)

    config = {
        "mode": mode,
        "training_budget": budget,
        "commit": commit,
        **identity,
        "scenario_seeds": [min(seeds), max(seeds), len(seeds)],
        "python": platform.python_version(),
        "libraries": {
            name: version(name)
            for name in ("stable-baselines3", "torch", "numpy", "gymnasium")
        },
        "policy_std": {
            label: model.policy.log_std.exp().tolist()
            for label, *_, model in models
        },
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), "utf-8")

    if mode == "final":
        write_csv(output / "secondary.csv", secondary_intervals(aggregates))
        verdict = decide(**decision_inputs(aggregates))
        (output / "decision.json").write_text(json.dumps(verdict, indent=2), "utf-8")

    return output


def secondary_intervals(aggregates):
    """Mean and 95% interval across the 10 models of each group."""
    rows = []

    for group in GROUPS:
        for condition in ("intact", "ablated"):
            models = [
                row
                for row in aggregates
                if row["group"] == group and row["condition"] == condition
            ]

            for metric in models[0]:
                if metric in ("model", "group", "training_seed", "condition"):
                    continue

                values = [row[metric] for row in models]
                complete = all(
                    value is not None and math.isfinite(value) for value in values
                )
                low, high = t_interval(values) if complete else (None, None)
                rows.append(
                    {
                        "group": group,
                        "condition": condition,
                        "metric": metric,
                        "mean": float(np.mean(values)) if complete else None,
                        "low": low,
                        "high": high,
                    }
                )

    return rows


def decision_inputs(aggregates):
    def column(group, condition, key):
        rows = sorted(
            (
                row
                for row in aggregates
                if row["group"] == group and row["condition"] == condition
            ),
            key=lambda row: row["training_seed"],
        )

        return [row[key] for row in rows]

    return {
        "blocked_collision_control": column("v40", "intact", "collision_blocked"),
        "blocked_collision_world": column("v42", "intact", "collision_blocked"),
        "blocked_collision_world_ablated": column(
            "v42", "ablated", "collision_blocked"
        ),
        "success_control": column("v40", "intact", "success_all"),
        "success_world": column("v42", "intact", "success_all"),
        "clear_success_control": column("v40", "intact", "success_clear"),
        "clear_success_world": column("v42", "intact", "success_clear"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument(
        "--budget",
        type=int,
        help="training steps per model; required for the final mode only",
    )
    arguments = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]

    output = run(root, arguments.mode, budget=arguments.budget)
    print("Results saved to:", output)
