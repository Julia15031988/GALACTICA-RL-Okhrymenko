"""Post-hoc E1 report: policy std intervals and plots of all 10 values.

Reads the outputs of a finished evaluation and writes only to a new directory.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from galactica.evaluation.e1_statistics import SEED_COUNT, t_interval  # noqa: E402

GROUPS = ("v40", "v42")
ACTION_AXES = (0, 1)


def policy_std_intervals(config):
    """Mean and 95% t interval of the policy std over the 10 models of a group."""
    rows = []

    for group in GROUPS:
        labels = sorted(
            (label for label in config["policy_std"] if label.startswith(f"{group}-")),
            key=lambda label: int(label.rsplit("seed", 1)[1]),
        )

        if len(labels) != SEED_COUNT:
            raise ValueError(f"Expected {SEED_COUNT} models in {group}: {len(labels)}")

        for axis in ACTION_AXES:
            values = [config["policy_std"][label][axis] for label in labels]
            low, high = t_interval(values)
            rows.append(
                {
                    "group": group,
                    "axis": axis,
                    "mean": float(np.mean(values)),
                    "low": low,
                    "high": high,
                }
            )

    return rows


def _by_seed(rows, group, condition, metric):
    selected = sorted(
        (
            row
            for row in rows
            if row["group"] == group and row["condition"] == condition
        ),
        key=lambda row: int(row["training_seed"]),
    )

    return [float(row[metric]) for row in selected]


def paired_values(per_model_rows):
    """The 10 per-model values behind each plot, ordered by training seed."""
    rows = list(per_model_rows)
    values = {
        metric: {group: _by_seed(rows, group, "intact", metric) for group in GROUPS}
        for metric in ("collision_blocked", "success_all")
    }
    ablated = _by_seed(rows, "v42", "ablated", "collision_blocked")
    intact = values["collision_blocked"]["v42"]
    values["ablation_effect_v42"] = [
        a - i for a, i in zip(ablated, intact, strict=True)
    ]

    for series in (
        *values["collision_blocked"].values(),
        values["ablation_effect_v42"],
    ):
        if len(series) != SEED_COUNT:
            raise ValueError(f"Expected {SEED_COUNT} values per series.")

    return values


def _plot_pairs(path, control, world, ylabel, title):
    figure, axis = plt.subplots(figsize=(4, 5))
    seeds = range(SEED_COUNT)

    for index in seeds:
        axis.plot([0, 1], [control[index], world[index]], color="0.7", zorder=1)

    for position, series in enumerate((control, world)):
        axis.scatter([position] * SEED_COUNT, series, color="C0", zorder=2)
        axis.hlines(np.mean(series), position - 0.2, position + 0.2, color="C3")

    axis.set_xticks([0, 1], ["V4.0", "V4.2"])
    axis.set_xlim(-0.5, 1.5)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _effect_figure(effect):
    figure, axis = plt.subplots(figsize=(4, 5))
    axis.axhline(0.0, color="0.5")
    axis.scatter([0] * SEED_COUNT, effect, color="C0", zorder=2)
    axis.hlines(np.mean(effect), -0.2, 0.2, color="C3")
    axis.set_xticks([])
    axis.set_xlim(-0.5, 0.5)
    axis.set_ylabel("Ablated minus intact blocked collisions, points")
    axis.set_title("V4.2 ablation effect\n(10 models)")
    figure.tight_layout()

    return figure


def _plot_effect(path, effect):
    figure = _effect_figure(effect)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_pairs(values, output_dir):
    """Write the three plots to a new directory. Red bars mark the group means."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True)
    blocked, success = values["collision_blocked"], values["success_all"]
    paths = [
        output_dir / "collision_blocked_pairs.png",
        output_dir / "success_all_pairs.png",
        output_dir / "ablation_effect_v42.png",
    ]
    _plot_pairs(
        paths[0],
        blocked["v40"],
        blocked["v42"],
        "Collision rate, blocked scenarios, %",
        "Primary: pairs by training seed",
    )
    _plot_pairs(
        paths[1],
        success["v40"],
        success["v42"],
        "Success rate, all scenarios, %",
        "Guard: pairs by training seed",
    )
    _plot_effect(paths[2], values["ablation_effect_v42"])

    return paths


def write_report(results_dir, output_dir):
    """Write policy_std.csv and the plots; results_dir is only read."""
    results_dir, output_dir = Path(results_dir), Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(f"Report already exists: {output_dir}")

    with (results_dir / "per_model.csv").open(newline="", encoding="utf-8") as file:
        per_model = list(csv.DictReader(file))

    config = json.loads((results_dir / "config.json").read_text("utf-8"))
    std_rows = policy_std_intervals(config)
    values = paired_values(per_model)
    paths = plot_pairs(values, output_dir)
    std_path = output_dir / "policy_std.csv"

    with std_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(std_rows[0]))
        writer.writeheader()
        writer.writerows(std_rows)

    return [std_path, *paths]
