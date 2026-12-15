"""Tests of the E1 evaluation. No model is trained.

Final evaluation seeds (60000-61999) are never used here.
"""

import csv
import json
import subprocess
from itertools import product

import numpy as np
import pytest
from stable_baselines3 import PPO

from galactica.environment.asteroid import AsteroidState
from galactica.environment.space_env_v4 import SpaceEnvV4
from galactica.environment.space_env_v42 import SpaceEnvV42
from galactica.environment.spaceship import SpaceshipState
from galactica.evaluation import e1_budget
from galactica.evaluation import e1_evaluation as e1
from galactica.evaluation import e1_statistics as stats


@pytest.fixture(autouse=True)
def forbid_training_and_open_gates(monkeypatch):
    """No training can happen here; the budget gates have their own tests."""

    def forbidden(*_args, **_kwargs):
        raise AssertionError("PPO.learn was reached.")

    monkeypatch.setattr(PPO, "learn", forbidden)
    monkeypatch.setattr(e1_budget, "require_failed_pilot", lambda *_args: None)
    monkeypatch.setattr(e1_budget, "require_approved_budget", lambda *_args: None)


DIFFERENCES = [12.0, 15.5, 9.0, 21.0, 11.0, 14.0, -2.0, 18.0, 13.5, 16.0]


def test_sign_flip_p_value_extremes():
    assert stats.sign_flip_p_value([1.0] * 10) == pytest.approx(2 / 1024)
    assert stats.sign_flip_p_value([1.0, -1.0] * 5) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "values",
    [DIFFERENCES, list(np.random.default_rng(1).normal(3.0, 8.0, 10))],
)
def test_sign_flip_interval_inverts_the_test(values):
    low, high = stats.sign_flip_interval(values)
    values = np.array(values)

    for shift in (low, (low + high) / 2, high):
        assert stats.sign_flip_p_value(values - shift) > 0.05

    for shift in (low - 1e-4, high + 1e-4):
        assert stats.sign_flip_p_value(values - shift) <= 0.05


def test_t_interval_matches_formula():
    low, high = stats.t_interval(list(range(10)))
    half = 2.2621571628 * np.std(range(10), ddof=1) / np.sqrt(10)

    assert (low, high) == pytest.approx((4.5 - half, 4.5 + half))


@pytest.mark.parametrize("values", [[1.0] * 9, [1.0] * 11, [np.nan] * 10])
def test_statistics_require_ten_finite_values(values):
    with pytest.raises(ValueError):
        stats.sign_flip_p_value(values)


def decision(reduction=15.0, ablation=8.0, success_loss=0.0, clear=90.0, spread=1.0):
    noise = spread * np.linspace(-1.0, 1.0, 10)
    control = np.full(10, 70.0)
    world = control - reduction + noise

    return stats.decide(
        blocked_collision_control=control,
        blocked_collision_world=world,
        blocked_collision_world_ablated=world + ablation,
        success_control=np.full(10, 75.0),
        success_world=np.full(10, 75.0 - success_loss),
        clear_success_control=np.full(10, clear),
        clear_success_world=np.full(10, clear),
    )


@pytest.mark.parametrize(
    ("arguments", "verdict"),
    [
        ({}, "supported"),
        ({"reduction": 10.0, "ablation": 5.0, "success_loss": 5.0}, "supported"),
        ({"clear": 79.9}, "inconclusive"),
        ({"ablation": 1.0}, "inconclusive"),
        ({"success_loss": 5.1}, "inconclusive"),
        ({"reduction": 8.0, "spread": 12.0}, "inconclusive"),
        ({"reduction": 2.0}, "rejected"),
        ({"reduction": -5.0}, "rejected"),
    ],
)
def test_decision_rules(arguments, verdict):
    assert decision(**arguments)["verdict"] == verdict


def test_outcome_classification_puts_failures_first():
    info = {"collision": True, "out_of_bounds": False, "goal_reached": True}

    assert e1.classify(info) == "collision"
    assert e1.classify({**info, "collision": False}) == "success"


@pytest.mark.parametrize("env_class", [SpaceEnvV4, SpaceEnvV42])
def test_ablation_matches_own_frame_without_asteroids(env_class):
    env = env_class(asteroid_count=3)
    observation, _ = env.reset(seed=5)
    env.spaceship.angle = 0.7
    observation = env.base_env._get_observation()

    ablated = e1.ablate_radar(env, observation)
    asteroids = env.base_env.asteroids
    env.base_env.asteroids = []
    expected = env.base_env._get_observation()
    env.base_env.asteroids = asteroids

    np.testing.assert_array_equal(ablated, expected)
    assert not np.array_equal(ablated, observation) or not asteroids
    assert env.spaceship.angle == pytest.approx(0.7)


def test_blocked_flag_and_clearance():
    env = SpaceEnvV4(asteroid_count=0)
    env.reset(seed=0)
    env.spaceship.x, env.spaceship.y = 10.0, 50.0
    env.base_env.asteroids = [AsteroidState(x=50.0, y=55.0, radius=3.0)]

    assert e1.is_direct_path_blocked(env)

    env.base_env.asteroids = [AsteroidState(x=50.0, y=70.0, radius=3.0)]

    assert not e1.is_direct_path_blocked(env)

    start = SpaceshipState(x=0.0, y=0.0, radius=3.0)
    end = SpaceshipState(x=10.0, y=0.0, radius=3.0)

    # The closest point lies between the two positions.
    assert e1.path_clearance(
        start, end, AsteroidState(x=5.0, y=8.0, radius=2.0)
    ) == pytest.approx(3.0)


def test_planner_avoids_a_blocking_asteroid():
    env = SpaceEnvV4(asteroid_count=3)
    rows = [e1.run_episode(env, e1.planner, seed) for seed in range(40)]
    blocked = [row for row in rows if row["blocked"]]

    assert blocked
    assert all(row["outcome"] == "success" for row in blocked)
    assert all(row["clipped_vx"] is None for row in rows)


def test_summary_separates_blocked_and_clear():
    def row(blocked, outcome):
        return {
            "blocked": blocked,
            "outcome": outcome,
            "steps": 10,
            "fuel_used": 2.0,
            "min_clearance": 1.0,
            "clipped_vx": 0.5,
            "clipped_vy": 0.0,
        }

    summary = e1.summarize(
        [row(True, "collision"), row(True, "success"), row(False, "timeout")]
    )

    assert summary["collision_blocked"] == pytest.approx(50.0)
    assert summary["timeout_clear"] == pytest.approx(100.0)
    assert summary["n_all"] == 3


def test_seed_sets_follow_protocol_and_do_not_overlap():
    final_training, final = e1.MODES["final"]
    pilot = e1.MODES["pilot"][1]

    assert final_training == tuple(range(100, 110))
    assert final == range(60_000, 62_000)
    assert pilot == range(70_000, 70_500)
    assert e1.MODES["pilot-repeat"][0] == (998,)
    assert not set(final) & set(pilot)


def make_pilot_tree(root, budget=501_760, mode="pilot", suffix=""):
    """Save untrained models with the pilot layout. No training happens."""
    directory = root / "models" / "e1"
    seed = e1.MODES[mode][0][0]
    manifest = {}

    for group, env_class in e1.GROUPS.items():
        relative = f"{group}/seed{seed}{suffix}/model.zip"
        model = PPO("MlpPolicy", env_class(asteroid_count=3), seed=1, device="cpu")
        # Only the stored counter is set, to imitate a finished run.
        model.num_timesteps = budget
        model.save(directory / relative)
        manifest[f"{group}/seed{seed}"] = {
            "path": relative,
            "sha256": e1.sha256(directory / relative),
        }

    (directory / f"manifest-{mode}.json").write_text(json.dumps(manifest))

    return directory, manifest


def clean(_root):
    return "abc123", ""


def test_run_saves_results_and_refuses_to_overwrite(tmp_path):
    make_pilot_tree(tmp_path)

    output = e1.run(tmp_path, "pilot", scenario_seeds=range(3), state=clean)

    with (output / "per_model.csv").open() as file:
        rows = list(csv.DictReader(file))

    # Two models in two conditions, plus two reference policies.
    assert len(rows) == 6
    config = json.loads((output / "config.json").read_text())
    manifest_path = tmp_path / "models" / "e1" / "manifest-pilot.json"
    manifest = json.loads(manifest_path.read_text())

    assert config["commit"] == "abc123"
    assert config["manifest_sha256"] == e1.sha256(manifest_path)
    assert config["models"] == {
        key: {"path": entry["path"], "sha256": entry["sha256"]}
        for key, entry in manifest.items()
    }
    assert not (output / "decision.json").exists()

    with pytest.raises(FileExistsError):
        e1.run(tmp_path, "pilot", scenario_seeds=range(3), state=clean)


def test_run_refuses_changed_model(tmp_path):
    make_pilot_tree(tmp_path)
    path = tmp_path / "models" / "e1" / "v42" / "seed999" / "model.zip"
    path.write_bytes(path.read_bytes() + b"x")

    with pytest.raises(ValueError, match="SHA-256"):
        e1.run(tmp_path, "pilot", scenario_seeds=range(3), state=clean)

    assert not (tmp_path / "results").exists()


def test_run_refuses_wrong_budget(tmp_path):
    make_pilot_tree(tmp_path, budget=500_000)

    with pytest.raises(ValueError, match="budget"):
        e1.run(tmp_path, "pilot", scenario_seeds=range(3), state=clean)


def test_run_refuses_dirty_tree(tmp_path):
    with pytest.raises(RuntimeError, match="not clean"):
        e1.run(tmp_path, "pilot", state=lambda _root: ("abc", " M file.py"))


def test_decision_inputs_are_ordered_by_training_seed():
    aggregates = [
        {
            "group": group,
            "condition": condition,
            "training_seed": seed,
            "collision_blocked": seed,
            "success_all": seed,
            "success_clear": seed,
        }
        for group in ("v40", "v42")
        for condition in ("intact", "ablated")
        for seed in (101, 100)
    ]

    inputs = e1.decision_inputs(aggregates)

    assert inputs["blocked_collision_world"] == [100, 101]


def test_secondary_intervals_handle_missing_values():
    aggregates = [
        {
            "model": f"{group}-{seed}",
            "group": group,
            "training_seed": seed,
            "condition": condition,
            "success_all": float(seed),
            "steps_successful": None if seed == 100 else 50.0,
        }
        for group in ("v40", "v42")
        for condition in ("intact", "ablated")
        for seed in range(100, 110)
    ]

    rows = e1.secondary_intervals(aggregates)
    success = next(row for row in rows if row["metric"] == "success_all")
    steps = next(row for row in rows if row["metric"] == "steps_successful")

    assert len(rows) == 8
    assert success["mean"] == pytest.approx(104.5)
    assert success["low"] < success["mean"] < success["high"]
    assert steps["mean"] is None


def brute_force_extreme(values):
    """Integer reference: sign assignments at least as extreme as observed."""
    observed = abs(sum(values))

    return sum(
        abs(sum(s * v for s, v in zip(signs, values, strict=True))) >= observed
        for signs in product((1, -1), repeat=10)
    )


@pytest.mark.parametrize("value", [0.0, 7.0, -3.0, 100.0])
def test_identical_differences(value):
    values = [value] * 10
    expected_p = 1.0 if value == 0.0 else 2 / 1024

    assert stats.sign_flip_p_value(values) == expected_p
    assert stats.sign_flip_interval(values) == pytest.approx((value, value))
    assert stats.t_interval(values) == pytest.approx((value, value))


@pytest.mark.parametrize(
    "values",
    [
        [0] * 9 + [5],
        [0] * 5 + [4] * 5,
        [100] * 5 + [-100] * 5,
        [1, 2, 4, 8, 16, 32, 64, 128, 256, -512],
        [3, 3, 3, -3, 5, 5, 0, 0, 9, 1],
    ],
)
def test_p_value_matches_integer_enumeration(values):
    assert stats.sign_flip_p_value(values) == brute_force_extreme(values) / 1024


def test_exact_significance_level_at_interval_limits():
    # Powers of two give 1023 distinct subset means, so no ties occur.
    values = np.array([2.0**power for power in range(10)])
    low, high = stats.sign_flip_interval(values)

    for limit, outward in ((low, -1e-6), (high, 1e-6)):
        inside, outside = limit - outward, limit + outward

        assert stats.sign_flip_p_value(values - limit) == 52 / 1024
        assert stats.sign_flip_p_value(values - inside) == 52 / 1024
        assert stats.sign_flip_p_value(values - outside) == 50 / 1024


@pytest.mark.parametrize(
    ("arguments", "verdict"),
    [
        ({"clear": 80.0}, "supported"),
        ({"reduction": 9.999, "spread": 0.0}, "rejected"),
        ({"reduction": 10.0, "spread": 0.0}, "supported"),
        ({"ablation": 4.999}, "inconclusive"),
        ({"success_loss": 5.001}, "inconclusive"),
        ({"reduction": 0.0, "ablation": 0.0, "spread": 0.0}, "rejected"),
    ],
)
def test_decision_thresholds(arguments, verdict):
    assert decision(**arguments)["verdict"] == verdict


@pytest.mark.parametrize(
    ("t_upper", "flip_upper", "verdict"),
    [
        (9.9, 9.9, "rejected"),
        (10.0, 9.9, "inconclusive"),
        (9.9, 10.0, "inconclusive"),
    ],
)
def test_rejection_needs_both_intervals(monkeypatch, t_upper, flip_upper, verdict):
    monkeypatch.setattr(stats, "t_interval", lambda _: (0.0, t_upper))
    monkeypatch.setattr(stats, "sign_flip_interval", lambda _: (0.0, flip_upper))

    assert decision(reduction=2.0)["verdict"] == verdict


@pytest.mark.parametrize(
    ("mode", "budget", "expected"),
    [
        ("pilot", None, 501_760),
        ("pilot-repeat", None, 1_003_520),
        ("final", 501_760, 501_760),
        ("final", 1_003_520, 1_003_520),
        ("reproduce", None, None),
    ],
)
def test_required_budget_depends_on_mode(mode, budget, expected):
    assert e1.required_budget(mode, budget) == expected


@pytest.mark.parametrize(
    ("mode", "budget"),
    [
        ("final", None),
        ("final", 500_000),
        ("pilot", 1_003_520),
        ("pilot-repeat", 501_760),
        ("reproduce", 501_760),
    ],
)
def test_wrong_budget_choice_is_refused(mode, budget):
    with pytest.raises(ValueError, match="budget"):
        e1.required_budget(mode, budget)


@pytest.mark.parametrize(
    ("mode", "wrong_budget"),
    [("pilot", 1_003_520), ("pilot-repeat", 501_760)],
)
def test_pilot_refuses_the_budget_of_the_other_pilot(tmp_path, mode, wrong_budget):
    make_pilot_tree(tmp_path, budget=wrong_budget, mode=mode)

    with pytest.raises(ValueError, match="budget"):
        e1.run(tmp_path, mode, scenario_seeds=range(2), state=clean)

    assert not (tmp_path / "results").exists()


def test_repeated_pilot_accepts_the_doubled_budget(tmp_path):
    make_pilot_tree(tmp_path, budget=1_003_520, mode="pilot-repeat")

    output = e1.run(tmp_path, "pilot-repeat", scenario_seeds=range(2), state=clean)

    config = json.loads((output / "config.json").read_text())
    assert config["training_budget"] == 1_003_520


def test_manifest_can_point_to_a_repeated_run(tmp_path):
    make_pilot_tree(tmp_path, suffix="-rerun1")

    assert len(e1.collect_models(tmp_path, "pilot", 501_760)) == 2


@pytest.mark.parametrize(
    "relative",
    [
        "../v40/seed999/model.zip",
        "v40/seed999/../../../model.zip",
        "v40/seed999-rerun1/../../v42/seed999/model.zip",
        "/v40/seed999/model.zip",
        "C:/models/model.zip",
        "v40\\seed999\\model.zip",
        "v42/seed999/model.zip",
        "v40/seed998/model.zip",
        "v40/seed9990/model.zip",
        "v40/seed999-rerun0/model.zip",
        "v40/seed999/other.zip",
        None,
    ],
)
def test_manifest_path_outside_its_directory_is_refused(tmp_path, relative):
    with pytest.raises(ValueError, match="Invalid model path"):
        e1.manifest_model_path(tmp_path, "v40", 999, relative)


def test_manifest_path_through_a_link_is_refused(tmp_path):
    directory = tmp_path / "e1"
    outside = tmp_path / "outside"
    outside.mkdir()
    (directory / "v40").mkdir(parents=True)
    link = directory / "v40" / "seed999"

    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        # Windows without symlink rights still allows directory junctions.
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
            check=True,
            capture_output=True,
        )

    with pytest.raises(ValueError, match="leaves its directory"):
        e1.manifest_model_path(directory, "v40", 999, "v40/seed999/model.zip")


def test_run_refuses_manifest_escaping_before_loading(tmp_path, monkeypatch):
    directory, manifest = make_pilot_tree(tmp_path)
    manifest["v40/seed999"]["path"] = "../../model.zip"
    (directory / "manifest-pilot.json").write_text(json.dumps(manifest))

    def fail(*_args, **_kwargs):
        raise AssertionError("A model was loaded.")

    monkeypatch.setattr(e1.PPO, "load", fail)

    with pytest.raises(ValueError, match="Invalid model path"):
        e1.run(tmp_path, "pilot", scenario_seeds=range(2), state=clean)

    assert not (tmp_path / "results").exists()
