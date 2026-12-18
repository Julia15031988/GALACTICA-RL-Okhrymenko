"""Tests for the E1 report helpers, on synthetic data only."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from galactica.evaluation.e1_report import (
    _effect_figure,
    paired_values,
    plot_pairs,
    policy_std_intervals,
    write_report,
)
from galactica.evaluation.e1_statistics import t_interval

SEEDS = range(100, 110)
PNG_NAMES = {
    "collision_blocked_pairs.png",
    "success_all_pairs.png",
    "ablation_effect_v42.png",
}
PNG_MAGIC = b"\x89PNG"


def _std_config():
    policy_std = {}
    for group, base in (("v40", 0.5), ("v42", 0.3)):
        for index, seed in enumerate(SEEDS):
            policy_std[f"{group}-seed{seed}"] = [
                base + 0.01 * index,
                base * 2 - 0.02 * index * index / 9,
            ]

    return {"policy_std": policy_std}


def _model_rows(as_strings=False):
    rows = []
    for group in ("v40", "v42"):
        for index, seed in enumerate(SEEDS):
            for condition in ("intact", "ablated"):
                blocked = 10.0 * index + (5.0 if condition == "ablated" else 0.0)
                if group == "v42" and condition == "ablated":
                    blocked += index  # seed-dependent ablation effect
                if group == "v40":
                    blocked += 1.0
                rows.append(
                    {
                        "model": f"{group}-seed{seed}",
                        "group": group,
                        "training_seed": seed,
                        "condition": condition,
                        "collision_blocked": blocked,
                        "success_all": 90.0 - index,
                    }
                )
    rows.append(
        {
            "model": "reference-x",
            "group": "reference",
            "training_seed": 0,
            "condition": "intact",
            "collision_blocked": 999.0,
            "success_all": 999.0,
        }
    )
    if as_strings:
        rows = [{key: str(value) for key, value in row.items()} for row in rows]

    return rows


def test_policy_std_intervals_match_t_interval():
    config = _std_config()
    rows = policy_std_intervals(config)

    assert len(rows) == 4
    assert {(row["group"], row["axis"]) for row in rows} == {
        ("v40", 0),
        ("v40", 1),
        ("v42", 0),
        ("v42", 1),
    }
    for row in rows:
        values = [
            config["policy_std"][f"{row['group']}-seed{seed}"][row["axis"]]
            for seed in SEEDS
        ]
        low, high = t_interval(values)
        assert row["mean"] == pytest.approx(np.mean(values))
        assert row["low"] == pytest.approx(low)
        assert row["high"] == pytest.approx(high)


def test_policy_std_intervals_wrong_model_count_raises():
    config = _std_config()
    del config["policy_std"]["v42-seed109"]

    with pytest.raises(ValueError):
        policy_std_intervals(config)


@pytest.mark.parametrize("as_strings", [False, True])
def test_paired_values_order_and_ablation_effect(as_strings):
    rows = _model_rows(as_strings)
    rows.reverse()  # input order must not matter

    values = paired_values(rows)

    assert values["collision_blocked"]["v40"] == [10.0 * i + 1 for i in range(10)]
    assert values["collision_blocked"]["v42"] == [10.0 * i for i in range(10)]
    assert values["success_all"]["v42"] == [90.0 - i for i in range(10)]
    assert values["ablation_effect_v42"] == [5.0 + i for i in range(10)]
    assert all(isinstance(x, float) for x in values["ablation_effect_v42"])


def test_paired_values_ignores_reference_rows():
    values = paired_values(_model_rows())

    for group in ("v40", "v42"):
        assert len(values["collision_blocked"][group]) == 10
        assert 999.0 not in values["success_all"][group]


def test_plot_pairs_writes_three_png_files(tmp_path):
    output_dir = tmp_path / "plots"

    paths = plot_pairs(paired_values(_model_rows()), output_dir)

    assert {path.name for path in paths} == PNG_NAMES
    for path in paths:
        assert path.parent == output_dir
        assert path.read_bytes().startswith(PNG_MAGIC)


def test_ablation_effect_title_fits_inside_the_figure():
    figure = _effect_figure([60.0 + index for index in range(10)])

    try:
        figure.canvas.draw()
        title = figure.axes[0].title.get_window_extent()
        bounds = figure.bbox

        assert title.x0 >= bounds.x0
        assert title.x1 <= bounds.x1
        assert title.y0 >= bounds.y0
        assert title.y1 <= bounds.y1
    finally:
        plt.close(figure)


def test_plot_pairs_refuses_existing_directory(tmp_path):
    output_dir = tmp_path / "plots"
    output_dir.mkdir()

    with pytest.raises(FileExistsError):
        plot_pairs(paired_values(_model_rows()), output_dir)


def _write_results_dir(results_dir):
    results_dir.mkdir()
    rows = _model_rows()
    with open(results_dir / "per_model.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (results_dir / "config.json").write_text(json.dumps(_std_config()))


def test_write_report_end_to_end_leaves_results_untouched(tmp_path):
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "report"
    _write_results_dir(results_dir)
    before = {p.name: p.read_bytes() for p in results_dir.iterdir()}

    paths = write_report(results_dir, output_dir)

    assert {path.name for path in paths} == PNG_NAMES | {"policy_std.csv"}
    assert all(path.parent == output_dir and path.stat().st_size > 0 for path in paths)
    with open(output_dir / "policy_std.csv", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 4
    assert set(table[0]) == {"group", "axis", "mean", "low", "high"}
    assert {p.name: p.read_bytes() for p in results_dir.iterdir()} == before


def test_write_report_refuses_existing_output_dir(tmp_path):
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "report"
    _write_results_dir(results_dir)
    output_dir.mkdir()

    with pytest.raises(FileExistsError):
        write_report(results_dir, output_dir)
