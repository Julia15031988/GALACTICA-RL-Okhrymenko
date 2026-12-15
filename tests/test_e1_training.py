"""Tests of the E1 training script. No model is trained.

PPO.learn is replaced in every test. Expected values are literals taken from
docs/experiments/e1-v40-vs-v42-protocol.md. Final evaluation seeds
(60000-61999) are never used here.
"""

import hashlib
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.policies import ActorCriticPolicy

from experiments import train_e1
from galactica.environment.space_env_v4 import SpaceEnvV4
from galactica.environment.space_env_v42 import SpaceEnvV42
from galactica.evaluation import e1_budget
from galactica.evaluation import e1_evaluation as e1

BUDGET = 501_760
DOUBLED_BUDGET = 1_003_520
GROUP_CLASSES = [("v40", SpaceEnvV4), ("v42", SpaceEnvV42)]
HYPERPARAMETERS = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
}
INITIAL_KEYS = (
    "initial_x",
    "initial_y",
    "initial_vx",
    "initial_vy",
    "initial_angle",
)


@pytest.fixture(autouse=True)
def forbid_training(monkeypatch):
    """Make real training impossible unless a test installs its own fake."""

    def forbidden(*_args, **_kwargs):
        raise AssertionError("PPO.learn was reached without a fake.")

    monkeypatch.setattr(PPO, "learn", forbidden)


@pytest.fixture(autouse=True)
def open_budget_gates(monkeypatch):
    """The gates have their own tests (test_e1_budget.py); here they let runs pass."""
    monkeypatch.setattr(e1_budget, "require_approved_budget", lambda *_args: None)
    monkeypatch.setattr(e1_budget, "require_failed_pilot", lambda *_args: None)


def clean(_root):
    return "abc123", ""


def approve_any(_root, _budget):
    """Stands in for the final budget gate in tests that do not test it."""


def install_learn(monkeypatch, body=None, trained=None):
    """Replace PPO.learn; the fake only sets the step counter."""
    calls = []

    def learn(self, total_timesteps, callback=None, **_kwargs):
        calls.append(total_timesteps)

        if body is not None:
            body(self, total_timesteps, callback)

        self.num_timesteps = total_timesteps if trained is None else trained

        return self

    monkeypatch.setattr(PPO, "learn", learn)

    return calls


def install_train(monkeypatch, error=None):
    """Replace train_e1.train by a fake that writes a placeholder model."""
    calls = []

    def train(model_directory, log_directory, env_class, seed, budget):
        calls.append((model_directory, log_directory, env_class, seed, budget))
        path = model_directory / "model.zip"
        path.write_bytes(f"model-{len(calls)}".encode())

        if error is not None:
            raise error

        return path

    monkeypatch.setattr(train_e1, "train", train)

    return calls


def read_json(path):
    return json.loads(path.read_text("utf-8"))


def file_bytes(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def entry(commit="abc123", budget=BUDGET, group="v40"):
    return {
        "path": f"{group}/seed999/model.zip",
        "sha256": "0" * 64,
        "num_timesteps": budget,
        "commit": commit,
    }


def scenario(env):
    return [(a.x, a.y, a.radius) for a in env.base_env.asteroids]


# T1: refusal before a run is created.


@pytest.mark.parametrize(
    ("mode", "group", "seed", "state", "error", "message"),
    [
        (
            "pilot",
            "v40",
            999,
            lambda _root: ("abc123", " M file.py"),
            RuntimeError,
            "not clean",
        ),
        ("pilot", "v40", 100, clean, ValueError, "Seed 100 is not approved"),
        ("pilot", "v41", 999, clean, ValueError, "Unknown group"),
        ("debug", "v40", 999, clean, ValueError, "Unknown training mode"),
        ("reproduce", "v40", 999, clean, ValueError, "Unknown training mode"),
        ("final", "v40", 100, clean, ValueError, "needs the budget"),
    ],
    ids=[
        "dirty-tree",
        "seed-100-in-pilot",
        "unknown-group",
        "unknown-mode",
        "evaluation-only-mode",
        "final-without-budget",
    ],
)
def test_refused_request_creates_nothing(
    tmp_path, monkeypatch, mode, group, seed, state, error, message
):
    calls = install_train(monkeypatch)

    with pytest.raises(error, match=message):
        train_e1.run(tmp_path, mode, group, seed, state=state)

    assert not calls
    assert list(tmp_path.iterdir()) == []


# T2: nothing existing is overwritten.


def test_existing_model_directory_is_not_overwritten(tmp_path, monkeypatch):
    calls = install_train(monkeypatch)
    existing = tmp_path / "models" / "e1" / "v40" / "seed999"
    existing.mkdir(parents=True)
    (existing / "model.zip").write_bytes(b"earlier model")
    before = file_bytes(tmp_path)

    with pytest.raises(FileExistsError, match="Run directory already exists"):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    assert not calls
    assert file_bytes(tmp_path) == before
    assert not (tmp_path / "results").exists()


def test_existing_log_directory_is_not_overwritten(tmp_path, monkeypatch):
    calls = install_train(monkeypatch)
    existing = tmp_path / "results" / "e1" / "training" / "v40" / "seed999"
    existing.mkdir(parents=True)
    (existing / "config.json").write_bytes(b"earlier config")
    before = file_bytes(tmp_path)

    with pytest.raises(FileExistsError, match="Run directory already exists"):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    assert not calls
    assert file_bytes(tmp_path) == before
    assert not (tmp_path / "models" / "e1" / "v40").exists()


# T3: manifest safety.


def test_second_manifest_entry_keeps_the_first(tmp_path):
    path = tmp_path / "manifest-pilot.json"

    train_e1.register(path, "v40/seed999", entry())
    train_e1.register(path, "v42/seed999", entry(group="v42"))

    assert read_json(path) == {
        "v40/seed999": entry(),
        "v42/seed999": entry(group="v42"),
    }
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("key", "new_entry", "error", "message"),
    [
        ("v40/seed999", entry(), FileExistsError, "already registered"),
        ("v42/seed999", entry(commit="def456"), RuntimeError, "commit"),
        ("v42/seed999", entry(budget=DOUBLED_BUDGET), RuntimeError, "budget"),
    ],
    ids=["duplicate-key", "other-commit", "other-budget"],
)
def test_refused_registration_leaves_manifest_unchanged(
    tmp_path, key, new_entry, error, message
):
    path = tmp_path / "manifest-pilot.json"
    train_e1.register(path, "v40/seed999", entry())
    before = path.read_bytes()

    with pytest.raises(error, match=message):
        train_e1.register(path, key, new_entry)

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("earlier", "message"),
    [
        (entry(commit="def456"), "commit"),
        (entry(budget=DOUBLED_BUDGET), "budget"),
    ],
    ids=["other-commit", "other-budget"],
)
def test_run_refuses_incompatible_manifest_before_training(
    tmp_path, monkeypatch, earlier, message
):
    calls = install_train(monkeypatch)
    directory = tmp_path / "models" / "e1"
    directory.mkdir(parents=True)
    train_e1.register(directory / "manifest-pilot.json", "v40/seed999", earlier)
    before = file_bytes(tmp_path)

    with pytest.raises(RuntimeError, match=message):
        train_e1.run(tmp_path, "pilot", "v42", 999, state=clean)

    assert not calls
    assert file_bytes(tmp_path) == before
    assert not (directory / "v42").exists()
    assert not (tmp_path / "results").exists()


# T4: manifest lock.


def test_held_lock_times_out_and_is_kept(tmp_path):
    manifest = tmp_path / "manifest-pilot.json"
    lock = tmp_path / "manifest-pilot.json.lock"
    lock.write_bytes(b"other run")

    with (
        pytest.raises(TimeoutError, match="lock is held"),
        train_e1.locked(manifest, timeout=0.2),
    ):
        pytest.fail("The held lock was taken.")

    assert lock.read_bytes() == b"other run"


def test_lock_is_removed_after_use(tmp_path):
    manifest = tmp_path / "manifest-pilot.json"
    lock = tmp_path / "manifest-pilot.json.lock"

    with train_e1.locked(manifest, timeout=0.2):
        assert lock.exists()

    assert not lock.exists()


def test_lock_is_removed_after_an_error(tmp_path):
    manifest = tmp_path / "manifest-pilot.json"

    with (
        pytest.raises(KeyError),
        train_e1.locked(manifest, timeout=0.2),
    ):
        raise KeyError("inside")

    assert list(tmp_path.iterdir()) == []


def test_run_does_not_train_without_the_lock(tmp_path, monkeypatch):
    calls = install_train(monkeypatch)

    @contextmanager
    def unavailable(path, timeout=None):
        raise TimeoutError("Manifest lock is held")
        yield

    monkeypatch.setattr(train_e1, "locked", unavailable)

    with pytest.raises(TimeoutError):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    assert not calls
    assert not (tmp_path / "models" / "e1" / "v40").exists()
    assert not (tmp_path / "results").exists()


# T5: failure and rerun.


def test_failed_training_is_recorded_and_not_registered(tmp_path, monkeypatch):
    install_train(monkeypatch, error=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    logs = tmp_path / "results" / "e1" / "training" / "v40" / "seed999"
    failure = read_json(logs / "failure.json")

    assert failure["stage"] == "training"
    assert "Traceback" in failure["traceback"]
    assert "RuntimeError: boom" in failure["traceback"]
    assert not (logs / "run.json").exists()
    assert not (tmp_path / "models" / "e1" / "manifest-pilot.json").exists()


def test_rerun_uses_new_directory_and_keeps_first_attempt(tmp_path, monkeypatch):
    install_train(monkeypatch, error=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    first = file_bytes(tmp_path)
    calls = install_train(monkeypatch)

    path = train_e1.run(tmp_path, "pilot", "v40", 999, rerun=1, state=clean)

    models = tmp_path / "models" / "e1"
    logs = tmp_path / "results" / "e1" / "training" / "v40" / "seed999-rerun1"
    config = read_json(logs / "config.json")
    manifest = read_json(models / "manifest-pilot.json")
    after = file_bytes(tmp_path)

    assert path == models / "v40" / "seed999-rerun1" / "model.zip"
    assert calls[0][3] == 999
    assert config["seed"] == 999
    assert config["rerun"] == 1
    assert config["previous_attempt"] == "v40/seed999"
    assert manifest["v40/seed999"]["path"] == "v40/seed999-rerun1/model.zip"
    assert {name: after[name] for name in first} == first


def test_failed_registration_is_recorded_with_its_stage(tmp_path, monkeypatch):
    install_train(monkeypatch)

    def broken(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(train_e1, "register", broken)

    with pytest.raises(OSError, match="disk full"):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    logs = tmp_path / "results" / "e1" / "training" / "v40" / "seed999"

    assert read_json(logs / "failure.json")["stage"] == "registration"
    assert (logs / "run.json").exists()
    assert not (tmp_path / "models" / "e1" / "manifest-pilot.json").exists()


@pytest.mark.parametrize(
    ("rerun", "error", "message"),
    [
        (-1, ValueError, "negative"),
        (1, FileNotFoundError, "No earlier attempt"),
    ],
    ids=["negative", "no-earlier-attempt"],
)
def test_invalid_rerun_is_refused(tmp_path, monkeypatch, rerun, error, message):
    calls = install_train(monkeypatch)

    with pytest.raises(error, match=message):
        train_e1.run(tmp_path, "pilot", "v40", 999, rerun=rerun, state=clean)

    assert not calls
    assert file_bytes(tmp_path) == {}
    assert not (tmp_path / "models" / "e1" / "v40").exists()
    assert not (tmp_path / "results").exists()


def test_rerun_of_registered_run_is_refused(tmp_path, monkeypatch):
    calls = install_train(monkeypatch)
    train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)
    before = file_bytes(tmp_path)

    with pytest.raises(FileExistsError, match="already registered"):
        train_e1.run(tmp_path, "pilot", "v40", 999, rerun=1, state=clean)

    assert len(calls) == 1
    assert file_bytes(tmp_path) == before
    assert not (tmp_path / "models" / "e1" / "v40" / "seed999-rerun1").exists()


# T6: the outputs of real train() are accepted by the evaluator.


@pytest.mark.parametrize(
    ("mode", "seed", "budget"),
    [("pilot", 999, BUDGET), ("pilot-repeat", 998, DOUBLED_BUDGET)],
)
def test_training_outputs_are_accepted_by_evaluator(
    tmp_path, monkeypatch, mode, seed, budget
):
    calls = install_learn(monkeypatch)

    for group, _ in GROUP_CLASSES:
        train_e1.run(tmp_path, mode, group, seed, state=clean)

    models = tmp_path / "models" / "e1"
    manifest = read_json(models / f"manifest-{mode}.json")
    loaded = e1.collect_models(tmp_path, mode, budget)

    assert calls == [budget, budget]
    assert [item[1] for item in loaded] == ["v40", "v42"]
    assert [item[2] for item in loaded] == [seed, seed]
    assert loaded[0][3] is SpaceEnvV4
    assert loaded[1][3] is SpaceEnvV42
    assert set(manifest) == {f"v40/seed{seed}", f"v42/seed{seed}"}

    for (group, env_class), item in zip(GROUP_CLASSES, loaded, strict=True):
        relative = f"{group}/seed{seed}/model.zip"
        digest = hashlib.sha256((models / relative).read_bytes()).hexdigest()
        expected = {
            "path": relative,
            "sha256": digest,
            "num_timesteps": budget,
            "commit": "abc123",
        }
        logs = tmp_path / "results" / "e1" / "training" / group / f"seed{seed}"
        config = read_json(logs / "config.json")
        record = read_json(logs / "run.json")

        assert item[4].num_timesteps == budget
        assert item[4].seed == seed
        assert manifest[f"{group}/seed{seed}"] == expected
        assert {key: record[key] for key in expected} == expected
        assert record["commit_at_end"] == "abc123"
        assert record["clean_tree_at_end"] is True
        assert record["finished_at"]
        assert not (logs / "failure.json").exists()

        expected_config = {
            "mode": mode,
            "group": group,
            "seed": seed,
            "rerun": 0,
            "previous_attempt": None,
            "training_budget": budget,
            "environment": env_class.__name__,
            "environment_arguments": {"asteroid_count": 3},
            "policy": "MlpPolicy",
            "hyperparameters": HYPERPARAMETERS,
            "n_envs": 1,
            "device": "cpu",
            "source_model": None,
            "checkpoint_every": 50_000,
            "commit": "abc123",
            "clean_tree": True,
        }

        assert {key: config[key] for key in expected_config} == expected_config
        assert set(config["libraries"]) == {
            "stable-baselines3",
            "torch",
            "numpy",
            "gymnasium",
        }


# T7: wiring of train().


def make_directories(root):
    model_directory = root / "model"
    log_directory = root / "log"
    model_directory.mkdir()
    log_directory.mkdir()

    return model_directory, log_directory


@pytest.mark.parametrize(("group", "env_class"), GROUP_CLASSES)
def test_train_builds_the_protocol_model(tmp_path, monkeypatch, group, env_class):
    model_directory, log_directory = make_directories(tmp_path)

    def inspect(model, total_timesteps, callback):
        assert total_timesteps == 501_760
        assert model.num_timesteps == 0
        assert model.learning_rate == 3e-4
        assert model.n_steps == 2048
        assert model.batch_size == 64
        assert model.n_epochs == 10
        assert model.gamma == 0.99
        assert model.gae_lambda == 0.95
        assert model.clip_range(1) == 0.2
        assert model.ent_coef == 0.01
        assert model.device.type == "cpu"
        assert model.n_envs == 1
        assert model.seed == 999
        assert type(model.policy) is ActorCriticPolicy
        assert model.policy.net_arch == {"pi": [64, 64], "vf": [64, 64]}

        wrapped = model.env.envs[0].unwrapped
        assert type(wrapped) is env_class
        model.env.reset()
        assert len(wrapped.base_env.asteroids) == 3

        assert type(callback) is CheckpointCallback
        assert callback.save_freq == 50_000
        assert Path(callback.save_path) == model_directory / "checkpoints"

    calls = install_learn(monkeypatch, inspect)

    path = train_e1.train(model_directory, log_directory, env_class, 999, BUDGET)

    assert calls == [501_760]
    assert path == model_directory / "model.zip"
    assert path.is_file()


def test_train_does_not_save_after_wrong_step_count(tmp_path, monkeypatch):
    model_directory, log_directory = make_directories(tmp_path)
    install_learn(monkeypatch, trained=501_759)

    with pytest.raises(RuntimeError, match="501759"):
        train_e1.train(model_directory, log_directory, SpaceEnvV4, 999, BUDGET)

    assert not (model_directory / "model.zip").exists()


@pytest.mark.parametrize(("group", "env_class"), GROUP_CLASSES)
def test_train_logs_episode_outcomes(tmp_path, monkeypatch, group, env_class):
    model_directory, log_directory = make_directories(tmp_path)
    final_info = {}

    def play_one_episode(model, _total_timesteps, _callback):
        model.env.reset()

        for _ in range(10_000):
            _, _, dones, infos = model.env.step(np.array([[1.0, 0.0]]))

            if dones[0]:
                final_info.update(infos[0])
                break

        model.logger.record("test/marker", 1)

    install_learn(monkeypatch, play_one_episode)

    train_e1.train(model_directory, log_directory, env_class, 999, BUDGET)

    lines = (log_directory / "monitor.csv").read_text("utf-8").splitlines()
    header = lines[1].split(",")
    assert header[-3:] == ["collision", "out_of_bounds", "goal_reached"]
    assert len(lines) == 3

    row = dict(zip(header, lines[2].split(","), strict=True))

    for key in ("collision", "out_of_bounds", "goal_reached"):
        assert row[key] == str(final_info[key])

    progress = (log_directory / "progress.csv").read_text("utf-8")
    assert "test/marker" in progress


# T8: both groups see the same scenarios.


def test_v40_and_v42_generate_identical_scenarios():
    control = SpaceEnvV4(asteroid_count=3)
    world = SpaceEnvV42(asteroid_count=3)
    previous = None

    for index in range(21):
        seed = 999 if index == 0 else None
        _, control_info = control.reset(seed=seed)
        _, world_info = world.reset(seed=seed)

        current = (
            [control_info[key] for key in INITIAL_KEYS],
            scenario(control),
        )

        assert [world_info[key] for key in INITIAL_KEYS] == current[0]
        assert scenario(world) == current[1]
        assert len(current[1]) == 3
        assert current != previous

        previous = current

        # Only the V4.2 environment is stepped between resets.
        for _ in range(1 + index % 7):
            _, _, terminated, truncated, _ = world.step(
                np.array([0.8, -0.6], dtype=np.float32)
            )

            if terminated or truncated:
                break


@pytest.mark.parametrize(("group", "env_class"), GROUP_CLASSES)
def test_train_seeds_the_scenario_sequence(tmp_path, monkeypatch, group, env_class):
    model_directory, log_directory = make_directories(tmp_path)
    reference = env_class(asteroid_count=3)

    def compare_scenarios(model, _total_timesteps, _callback):
        wrapped = model.env.envs[0].unwrapped
        model.env.reset()
        reference.reset(seed=999)

        first = scenario(wrapped)
        assert wrapped.spaceship == reference.spaceship
        assert first == scenario(reference)

        for _ in range(10_000):
            _, _, dones, _ = model.env.step(np.array([[1.0, 0.0]]))

            if dones[0]:
                break

        assert dones[0]
        # The vectorized environment has already reset itself.
        reference.reset()
        assert wrapped.spaceship == reference.spaceship
        assert scenario(wrapped) == scenario(reference)
        assert scenario(wrapped) != first

    calls = install_learn(monkeypatch, compare_scenarios)

    train_e1.train(model_directory, log_directory, env_class, 999, BUDGET)

    assert calls == [501_760]


# P1-P7: provenance is checked again after training.


def make_state(*answers):
    """Return a fake Git state that gives one answer per call, in order."""
    remaining = iter(answers)
    calls = []

    def state(root):
        calls.append(root)
        answer = next(remaining)

        if isinstance(answer, BaseException):
            raise answer

        return answer

    return state, calls


def run_directories(root, name="seed999"):
    model_directory = root / "models" / "e1" / "v40" / name
    log_directory = root / "results" / "e1" / "training" / "v40" / name

    return model_directory, log_directory


def refuse_after_commit_change(root):
    state, _ = make_state(("abc123", ""), ("def456", ""))

    with pytest.raises(train_e1.ProvenanceError, match="commit changed"):
        train_e1.run(root, "pilot", "v40", 999, state=state)


def test_unchanged_provenance_registers_the_model(tmp_path, monkeypatch):
    install_train(monkeypatch)
    state, calls = make_state(("abc123", ""), ("abc123", ""))

    train_e1.run(tmp_path, "pilot", "v40", 999, state=state)

    _, logs = run_directories(tmp_path)
    record = read_json(logs / "run.json")
    manifest = read_json(tmp_path / "models" / "e1" / "manifest-pilot.json")

    assert len(calls) == 2
    assert list(manifest) == ["v40/seed999"]
    assert record["commit_at_end"] == "abc123"
    assert record["changes_at_end"] == ""
    assert record["clean_tree_at_end"] is True
    assert not (logs / "failure.json").exists()


def test_commit_change_during_training_is_refused(tmp_path, monkeypatch):
    install_train(monkeypatch)
    state, calls = make_state(("abc123", ""), ("def456", ""))

    with pytest.raises(train_e1.ProvenanceError, match="commit changed"):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=state)

    _, logs = run_directories(tmp_path)
    failure = read_json(logs / "failure.json")

    assert len(calls) == 2
    assert failure["stage"] == "provenance"
    assert failure["commit_at_start"] == "abc123"
    assert failure["commit_at_end"] == "def456"
    assert failure["clean_tree_at_start"] is True
    assert failure["clean_tree_at_end"] is True
    assert "ProvenanceError" in failure["traceback"]
    assert read_json(logs / "run.json")["commit_at_end"] == "def456"
    assert not (tmp_path / "models" / "e1" / "manifest-pilot.json").exists()


def test_dirty_tree_after_training_is_refused(tmp_path, monkeypatch):
    install_train(monkeypatch)
    state, calls = make_state(("abc123", ""), ("abc123", " M src/x.py"))

    with pytest.raises(train_e1.ProvenanceError, match="not clean"):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=state)

    _, logs = run_directories(tmp_path)
    failure = read_json(logs / "failure.json")
    record = read_json(logs / "run.json")

    assert len(calls) == 2
    assert failure["stage"] == "provenance"

    for data in (failure, record):
        assert data["clean_tree_at_end"] is False
        assert data["changes_at_end"] == " M src/x.py"

    assert not (tmp_path / "models" / "e1" / "manifest-pilot.json").exists()


def test_refused_run_keeps_all_artifacts(tmp_path, monkeypatch):
    models, logs = run_directories(tmp_path)
    before_check = {}

    def produce_artifacts(model, _total_timesteps, callback):
        checkpoints = Path(callback.save_path)
        checkpoints.mkdir(parents=True, exist_ok=True)
        (checkpoints / "checkpoint_50000_steps.zip").write_bytes(b"checkpoint")
        model.env.reset()

        for _ in range(10_000):
            _, _, dones, _ = model.env.step(np.array([[1.0, 0.0]]))

            if dones[0]:
                break

        model.logger.record("test/marker", 1)

    def state(_root):
        # The second call happens after training and before the refusal.
        if not (models / "model.zip").exists():
            return "abc123", ""

        before_check.update(file_bytes(tmp_path))

        return "def456", ""

    install_learn(monkeypatch, produce_artifacts)

    with pytest.raises(train_e1.ProvenanceError):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=state)

    after = file_bytes(tmp_path)
    model_name = "models/e1/v40/seed999"
    log_name = "results/e1/training/v40/seed999"

    assert set(before_check) == {
        f"{model_name}/model.zip",
        f"{model_name}/checkpoints/checkpoint_50000_steps.zip",
        f"{log_name}/config.json",
        f"{log_name}/monitor.csv",
        f"{log_name}/progress.csv",
    }
    assert set(after) - set(before_check) == {
        f"{log_name}/run.json",
        f"{log_name}/failure.json",
    }
    assert {name: after[name] for name in before_check} == before_check
    assert after[f"{model_name}/checkpoints/checkpoint_50000_steps.zip"] == (
        b"checkpoint"
    )
    assert len((logs / "monitor.csv").read_text("utf-8").splitlines()) == 3
    assert "test/marker" in (logs / "progress.csv").read_text("utf-8")

    digest = hashlib.sha256((models / "model.zip").read_bytes()).hexdigest()
    assert read_json(logs / "run.json")["sha256"] == digest


def test_refused_run_leaves_manifest_and_blocks_evaluation(tmp_path, monkeypatch):
    install_train(monkeypatch)
    manifest = tmp_path / "models" / "e1" / "manifest-pilot.json"
    manifest.parent.mkdir(parents=True)
    train_e1.register(manifest, "v42/seed999", entry(group="v42"))
    before = manifest.read_bytes()

    refuse_after_commit_change(tmp_path)

    assert manifest.read_bytes() == before

    with pytest.raises(ValueError, match="missing from manifest: v40/seed999"):
        e1.collect_models(tmp_path, "pilot", 501_760)


def test_same_attempt_cannot_be_repeated_after_refusal(tmp_path, monkeypatch):
    calls = install_train(monkeypatch)
    refuse_after_commit_change(tmp_path)
    before = file_bytes(tmp_path)

    with pytest.raises(FileExistsError, match="Run directory already exists"):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    assert len(calls) == 1
    assert file_bytes(tmp_path) == before


def test_rerun_after_refusal_trains_again(tmp_path, monkeypatch):
    calls = install_train(monkeypatch)
    refuse_after_commit_change(tmp_path)
    first = file_bytes(tmp_path)

    path = train_e1.run(tmp_path, "pilot", "v40", 999, rerun=1, state=clean)

    models, _ = run_directories(tmp_path, "seed999-rerun1")
    manifest = read_json(tmp_path / "models" / "e1" / "manifest-pilot.json")
    after = file_bytes(tmp_path)

    assert len(calls) == 2
    assert path == models / "model.zip"
    assert path.read_bytes() == b"model-2"
    assert manifest["v40/seed999"]["path"] == "v40/seed999-rerun1/model.zip"
    assert {name: after[name] for name in first} == first


def test_rerun_with_failed_provenance_is_not_registered(tmp_path, monkeypatch):
    calls = install_train(monkeypatch)
    refuse_after_commit_change(tmp_path)
    state, _ = make_state(("abc123", ""), ("abc123", " M src/x.py"))

    with pytest.raises(train_e1.ProvenanceError, match="not clean"):
        train_e1.run(tmp_path, "pilot", "v40", 999, rerun=1, state=state)

    _, logs = run_directories(tmp_path, "seed999-rerun1")

    assert len(calls) == 2
    assert read_json(logs / "failure.json")["stage"] == "provenance"
    assert not (tmp_path / "models" / "e1" / "manifest-pilot.json").exists()


def test_git_error_after_training_is_recorded(tmp_path, monkeypatch):
    install_train(monkeypatch)
    error = subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"])
    state, calls = make_state(("abc123", ""), error)

    with pytest.raises(subprocess.CalledProcessError):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=state)

    models, logs = run_directories(tmp_path)
    failure = read_json(logs / "failure.json")

    assert len(calls) == 2
    assert failure["stage"] == "provenance"
    assert failure["commit_at_start"] == "abc123"
    assert "commit_at_end" not in failure
    assert not (logs / "run.json").exists()
    assert not (tmp_path / "models" / "e1" / "manifest-pilot.json").exists()
    assert (models / "model.zip").read_bytes() == b"model-1"


# R1-R11: recovery of a run whose registration failed.

MANIFEST = "models/e1/manifest-pilot.json"


def broken_register(*_args, **_kwargs):
    raise OSError("disk full")


def forbid_train(monkeypatch):
    """Make any call of train() fail, so that recovery provably never trains."""

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Recovery must not train.")

    monkeypatch.setattr(train_e1, "train", forbidden)


def make_recoverable(monkeypatch, root, groups=("v40",), mode="pilot", seed=999):
    """
    Train with a mocked PPO.learn and let only the registration fail.

    Afterwards PPO.learn raises again and train() is forbidden.
    """
    with monkeypatch.context() as patch:
        install_learn(patch)
        patch.setattr(train_e1, "register", broken_register)

        for group in groups:
            with pytest.raises(OSError, match="disk full"):
                train_e1.run(root, mode, group, seed, state=clean)

    forbid_train(monkeypatch)


def recover_v40(root, **kwargs):
    return train_e1.recover(root, "pilot", "v40", 999, state=clean, **kwargs)


def edit_json(path, /, **changes):
    path.write_text(json.dumps({**read_json(path), **changes}), "utf-8")


def assert_refused(root, error, message, **kwargs):
    """Recovery of the v40 pilot run fails and writes or changes nothing."""
    before = file_bytes(root)

    with pytest.raises(error, match=message):
        recover_v40(root, **kwargs)

    assert file_bytes(root) == before


@pytest.mark.parametrize(
    ("mode", "seed", "budget"),
    [("pilot", 999, BUDGET), ("pilot-repeat", 998, DOUBLED_BUDGET)],
)
def test_recovery_registers_both_groups(tmp_path, monkeypatch, mode, seed, budget):
    make_recoverable(monkeypatch, tmp_path, ("v40", "v42"), mode, seed)
    models = tmp_path / "models" / "e1"
    manifest_name = f"models/e1/manifest-{mode}.json"
    registered = {}

    for group, _ in GROUP_CLASSES:
        logs = tmp_path / "results" / "e1" / "training" / group / f"seed{seed}"
        before = file_bytes(tmp_path)
        failed_at = read_json(logs / "failure.json")["failed_at"]

        path = train_e1.recover(tmp_path, mode, group, seed, state=clean)

        after = file_bytes(tmp_path)
        manifest = read_json(models / f"manifest-{mode}.json")
        record = read_json(logs / "recovery.json")
        added = manifest[f"{group}/seed{seed}"]
        relative = f"{group}/seed{seed}/model.zip"
        recovery_name = f"results/e1/training/{group}/seed{seed}/recovery.json"

        assert path == models / relative
        assert added == {
            "path": relative,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "num_timesteps": budget,
            "commit": "abc123",
            "recovered_at": added["recovered_at"],
        }
        assert added["recovered_at"]
        assert record["mode"] == mode
        assert record["failed_at"] == failed_at
        assert record["recovered_at"] == added["recovered_at"]
        assert set(after) - set(before) == {recovery_name, manifest_name} - set(before)
        assert all(
            after[name] == data
            for name, data in before.items()
            if name != manifest_name
        )
        assert {key: manifest[key] for key in registered} == registered
        registered = manifest

    loaded = e1.collect_models(tmp_path, mode, budget)

    assert [item[1] for item in loaded] == ["v40", "v42"]


def test_failed_training_cannot_be_recovered(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        install_train(patch, error=RuntimeError("boom"))

        with pytest.raises(RuntimeError, match="boom"):
            train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    forbid_train(monkeypatch)

    assert_refused(tmp_path, FileNotFoundError, "Recovery refused: missing")


@pytest.mark.parametrize(
    "end_state",
    [("def456", ""), ("abc123", " M src/x.py")],
    ids=["commit-changed", "dirty"],
)
def test_refused_provenance_cannot_be_recovered(tmp_path, monkeypatch, end_state):
    state, _ = make_state(("abc123", ""), end_state)

    with monkeypatch.context() as patch:
        install_train(patch)

        with pytest.raises(train_e1.ProvenanceError):
            train_e1.run(tmp_path, "pilot", "v40", 999, state=state)

    forbid_train(monkeypatch)

    assert_refused(tmp_path, ValueError, "failure.json has stage='provenance'")


def test_recovery_refuses_a_changed_model(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)
    models, _ = run_directories(tmp_path)
    data = bytearray((models / "model.zip").read_bytes())
    data[len(data) // 2] ^= 1
    (models / "model.zip").write_bytes(bytes(data))

    assert_refused(tmp_path, ValueError, "run.json has sha256")


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        (
            {"state": lambda _root: ("def456", "")},
            ValueError,
            "failure.json has commit_at_start",
        ),
        (
            {"state": lambda _root: ("abc123", " M src/x.py")},
            RuntimeError,
            "not clean",
        ),
        ({"budget": BUDGET}, ValueError, "budget cannot be chosen"),
        ({"seed": 998}, ValueError, "Seed 998 is not approved"),
        ({"rerun": -1}, ValueError, "negative"),
        ({"group": "v41"}, ValueError, "Unknown group"),
        ({"mode": "debug"}, ValueError, "Unknown training mode"),
    ],
    ids=[
        "other-commit",
        "dirty-tree",
        "budget-in-pilot",
        "seed-998-in-pilot",
        "negative-rerun",
        "unknown-group",
        "unknown-mode",
    ],
)
def test_invalid_recovery_request_writes_nothing(
    tmp_path, monkeypatch, changes, error, message
):
    make_recoverable(monkeypatch, tmp_path)
    request = {"mode": "pilot", "group": "v40", "seed": 999, "state": clean}
    before = file_bytes(tmp_path)

    with pytest.raises(error, match=message):
        train_e1.recover(tmp_path, **{**request, **changes})

    assert file_bytes(tmp_path) == before
    assert not (tmp_path / MANIFEST).exists()


@pytest.mark.parametrize(
    "missing", ["model.zip", "config.json", "run.json", "failure.json"]
)
def test_recovery_refuses_a_missing_file(tmp_path, monkeypatch, missing):
    make_recoverable(monkeypatch, tmp_path)
    models, logs = run_directories(tmp_path)
    ((models if missing == "model.zip" else logs) / missing).unlink()

    assert_refused(tmp_path, FileNotFoundError, "Recovery refused: missing")
    assert not (tmp_path / MANIFEST).exists()


@pytest.mark.parametrize("location", [0, 1], ids=["models", "results"])
def test_recovery_refuses_when_a_later_attempt_exists(tmp_path, monkeypatch, location):
    make_recoverable(monkeypatch, tmp_path)
    train_e1.register(tmp_path / MANIFEST, "v42/seed999", entry(group="v42"))
    run_directories(tmp_path, "seed999-rerun1")[location].mkdir(parents=True)

    assert_refused(tmp_path, RuntimeError, "a later attempt exists")


@pytest.mark.parametrize("location", [0, 1], ids=["models", "results"])
def test_later_attempt_appearing_before_the_write_is_refused(
    tmp_path, monkeypatch, location
):
    make_recoverable(monkeypatch, tmp_path)
    later = run_directories(tmp_path, "seed999-rerun1")[location]
    original = train_e1.locked
    entered = []

    @contextmanager
    def racing(path):
        with original(path):
            entered.append(path)
            later.mkdir(parents=True)
            yield

    monkeypatch.setattr(train_e1, "locked", racing)

    assert_refused(tmp_path, RuntimeError, "a later attempt exists")
    assert entered == [tmp_path / MANIFEST]
    assert not (tmp_path / MANIFEST).exists()


def test_second_recovery_is_refused(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)
    recover_v40(tmp_path)

    assert_refused(tmp_path, FileExistsError, "already recovered")
    assert list(read_json(tmp_path / MANIFEST)) == ["v40/seed999"]


def half_recover(monkeypatch, root):
    """Recover up to the manifest entry; writing recovery.json fails."""
    original = train_e1.write_new_json

    def failing(path, data):
        if path.name == "recovery.json":
            raise OSError("cannot write recovery")

        original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(train_e1, "write_new_json", failing)

        with pytest.raises(OSError, match="cannot write recovery"):
            recover_v40(root)


def test_recovery_completes_after_a_failed_recovery_record(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)
    original = file_bytes(tmp_path)
    half_recover(monkeypatch, tmp_path)
    before = file_bytes(tmp_path)
    _, logs = run_directories(tmp_path)
    added = read_json(tmp_path / MANIFEST)["v40/seed999"]

    assert set(before) - set(original) == {MANIFEST}
    assert {name: before[name] for name in original} == original

    recover_v40(tmp_path)

    after = file_bytes(tmp_path)
    record = read_json(logs / "recovery.json")

    assert set(after) - set(before) == {"results/e1/training/v40/seed999/recovery.json"}
    assert {name: after[name] for name in before} == before
    assert list(read_json(tmp_path / MANIFEST)) == ["v40/seed999"]
    assert record["recovered_at"] == added["recovered_at"]


def test_half_recovered_run_with_a_later_attempt_stays_as_it_is(tmp_path, monkeypatch):
    """Characterization: the entry stays registered without recovery.json."""
    make_recoverable(monkeypatch, tmp_path)
    half_recover(monkeypatch, tmp_path)
    run_directories(tmp_path, "seed999-rerun1")[0].mkdir(parents=True)

    assert_refused(tmp_path, RuntimeError, "a later attempt exists")
    assert "recovered_at" in read_json(tmp_path / MANIFEST)["v40/seed999"]


@pytest.mark.parametrize(
    ("file", "field", "value"),
    [
        ("run.json", "num_timesteps", DOUBLED_BUDGET),
        ("run.json", "path", "v42/seed999/model.zip"),
        ("run.json", "commit_at_end", "def456"),
        ("config.json", "seed", 998),
        ("config.json", "rerun", 1),
        ("config.json", "environment", "SpaceEnvV42"),
        ("config.json", "hyperparameters", {**HYPERPARAMETERS, "gamma": 0.95}),
        ("failure.json", "stage", "training"),
        ("failure.json", "clean_tree_at_end", False),
    ],
)
def test_recovery_refuses_a_contradicting_record(
    tmp_path, monkeypatch, file, field, value
):
    make_recoverable(monkeypatch, tmp_path)
    _, logs = run_directories(tmp_path)
    edit_json(logs / file, **{field: value})

    assert_refused(tmp_path, ValueError, f"{file} has {field}=")
    assert not (tmp_path / MANIFEST).exists()


@pytest.mark.parametrize(
    ("field", "value"), [("num_timesteps", 500_000), ("seed", 998)]
)
def test_recovery_checks_the_saved_model_content(tmp_path, monkeypatch, field, value):
    make_recoverable(monkeypatch, tmp_path)
    models, logs = run_directories(tmp_path)
    path = models / "model.zip"

    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}

    members["data"] = json.dumps({**json.loads(members["data"]), field: value})

    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)

    edit_json(logs / "run.json", sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    assert_refused(tmp_path, ValueError, f"model.zip has {field}={value}")
    assert not (tmp_path / MANIFEST).exists()


@pytest.mark.parametrize(
    ("key", "existing", "error", "message"),
    [
        ("v40/seed999", entry(), FileExistsError, "already registered"),
        (
            "v40/seed999",
            {**entry(), "recovered_at": "2026-12-01T00:00:00+00:00"},
            FileExistsError,
            "already registered",
        ),
        (
            "v42/seed999",
            entry(group="v42", commit="def456"),
            RuntimeError,
            "trained at commit def456",
        ),
    ],
    ids=["same-key", "same-key-recovered", "other-group-other-commit"],
)
def test_recovery_respects_existing_manifest_entries(
    tmp_path, monkeypatch, key, existing, error, message
):
    make_recoverable(monkeypatch, tmp_path)
    train_e1.register(tmp_path / MANIFEST, key, existing)

    assert_refused(tmp_path, error, message)

    _, logs = run_directories(tmp_path)
    assert not (logs / "recovery.json").exists()


@pytest.mark.parametrize(
    ("flags", "expected"),
    [(["--recover"], "recover"), ([], "run")],
    ids=["recover", "run"],
)
def test_main_dispatches_on_the_recover_flag(monkeypatch, flags, expected):
    calls = []

    def recorder(name):
        def action(*args, **kwargs):
            calls.append((name, args, kwargs))

            return Path("model.zip")

        return action

    # main() uses the real repository root, so both actions must be replaced.
    monkeypatch.setattr(train_e1, "recover", recorder("recover"))
    monkeypatch.setattr(train_e1, "run", recorder("run"))

    train_e1.main(["pilot", "--group", "v40", "--seed", "999", *flags])

    root = Path(train_e1.__file__).resolve().parents[1]
    assert calls == [
        (expected, (root, "pilot", "v40", 999), {"budget": None, "rerun": 0})
    ]


# L1-L13: run lock of a group and seed. A real Windows mutex is used unless a test
# installs a fake. Its name contains tmp_path, so the repository is never locked.

WAIT = 60.0
REPOSITORY = Path(__file__).resolve().parents[1]
# A holder process: reports its PID once it owns the lock, then waits for stdin.
HOLDER = """
import os
import sys
import threading

watchdog = threading.Timer(180, os._exit, [3])
watchdog.daemon = True
watchdog.start()

from experiments import train_e1

with train_e1.run_lock(sys.argv[1], "v40", 999):
    print("locked", os.getpid(), flush=True)
    sys.stdin.readline()
"""


def lock_is_free(root, group="v40", seed=999):
    """Try to acquire the lock from another thread and release it again."""
    outcome = []

    def attempt():
        try:
            with train_e1.run_lock(root, group, seed):
                outcome.append(True)
        except train_e1.RunLockError as error:
            if "Another training or recovery" not in str(error):
                raise

            outcome.append(False)

    thread = threading.Thread(target=attempt, daemon=True)
    thread.start()
    thread.join(WAIT)
    assert len(outcome) == 1, "The attempt to take the run lock did not finish."

    return outcome[0]


@contextmanager
def held_elsewhere(root, group="v40", seed=999):
    """Hold the lock in another thread while the block runs."""
    acquired = threading.Event()
    release = threading.Event()
    errors = []

    def hold():
        try:
            with train_e1.run_lock(root, group, seed):
                acquired.set()
                release.wait(WAIT)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()

    try:
        assert acquired.wait(WAIT), errors
        yield thread
    finally:
        release.set()
        thread.join(WAIT)

    assert not thread.is_alive()
    assert errors == []


def acquire_within(root, seconds=10.0):
    """Acquire and release in this thread, retrying until a dead owner is gone."""
    deadline = time.monotonic() + seconds

    while True:
        try:
            with train_e1.run_lock(root, "v40", 999):
                return
        except train_e1.RunLockError:
            assert time.monotonic() < deadline, "The run lock stayed unavailable."
            time.sleep(0.05)


@contextmanager
def holder_process(root, error_log):
    """Start a process that holds the lock of v40/seed999."""
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(REPOSITORY), str(REPOSITORY / "src")]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    with error_log.open("w", encoding="utf-8") as errors:
        process = subprocess.Popen(
            [sys.executable, "-c", HOLDER, str(root)],
            cwd=REPOSITORY,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
        )
        lines = queue.Queue()
        reader = threading.Thread(
            target=lambda: lines.put(process.stdout.readline()), daemon=True
        )
        reader.start()

        try:
            words = lines.get(timeout=120).split()
            assert words[:1] == ["locked"], error_log.read_text("utf-8")
            # The venv launcher is another process than the interpreter it starts.
            yield process, int(words[1])
        finally:
            if process.poll() is None:
                process.kill()

            process.wait(timeout=30)
            reader.join(30)
            process.stdin.close()
            process.stdout.close()


@pytest.mark.parametrize("rerun", [0, 1], ids=["first-attempt", "rerun"])
def test_run_is_refused_while_another_thread_holds_the_lock(
    tmp_path, monkeypatch, rerun
):
    if rerun:
        install_train(monkeypatch, error=RuntimeError("boom"))

        with pytest.raises(RuntimeError, match="boom"):
            train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    calls = install_train(monkeypatch)
    before = file_bytes(tmp_path)

    with held_elsewhere(tmp_path) as holder:
        with pytest.raises(train_e1.RunLockError, match="Another training"):
            train_e1.run(tmp_path, "pilot", "v40", 999, rerun=rerun, state=clean)

        # The holder was never asked to release, so run() did not wait for it.
        assert holder.is_alive()

    assert not calls
    assert file_bytes(tmp_path) == before


def test_recover_is_refused_while_another_thread_holds_the_lock(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)

    with held_elsewhere(tmp_path) as holder:
        assert_refused(tmp_path, train_e1.RunLockError, "Another training")
        assert holder.is_alive()


def test_lock_of_another_process_refuses_until_it_exits(tmp_path, monkeypatch):
    root = tmp_path / "root"
    calls = install_train(monkeypatch)

    with holder_process(root, tmp_path / "holder.log") as (process, _):
        with pytest.raises(train_e1.RunLockError, match="Another training"):
            train_e1.run(root, "pilot", "v40", 999, state=clean)

        assert not calls
        assert not root.exists()

        process.stdin.write("release\n")
        process.stdin.flush()

        assert process.wait(timeout=30) == 0

    train_e1.run(root, "pilot", "v40", 999, state=clean)

    assert len(calls) == 1


def test_lock_of_a_killed_process_becomes_available(tmp_path):
    root = tmp_path / "root"

    with holder_process(root, tmp_path / "holder.log") as (process, pid):
        assert not lock_is_free(root)

        os.kill(pid, signal.SIGTERM)
        process.wait(timeout=30)

        acquire_within(root)


def test_same_thread_cannot_enter_the_lock_twice(tmp_path):
    with train_e1.run_lock(tmp_path, "v40", 999):
        with (
            pytest.raises(train_e1.RunLockError, match="Another training"),
            train_e1.run_lock(tmp_path, "v40", 999),
        ):
            pytest.fail("The lock was entered twice.")

        # The refused attempt did not release the lock of the outer block.
        assert not lock_is_free(tmp_path)

    assert lock_is_free(tmp_path)


@pytest.mark.parametrize(
    ("group", "seed"),
    [("v42", 999), ("v40", 998)],
    ids=["other-group", "other-seed"],
)
def test_lock_does_not_block_another_group_or_seed(tmp_path, group, seed):
    with train_e1.run_lock(tmp_path, "v40", 999):
        assert lock_is_free(tmp_path, group, seed)

        with train_e1.run_lock(tmp_path, group, seed):
            assert not lock_is_free(tmp_path, group, seed)


@pytest.mark.parametrize(
    "error",
    [None, RuntimeError("boom"), KeyboardInterrupt()],
    ids=["success", "runtime-error", "keyboard-interrupt"],
)
def test_lock_is_released_after_run(tmp_path, monkeypatch, error):
    calls = install_train(monkeypatch, error=error)

    if error is None:
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)
    else:
        with pytest.raises(type(error)):
            train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    assert len(calls) == 1
    assert lock_is_free(tmp_path)


def test_abandoned_lock_is_acquired_with_a_warning(tmp_path):
    kernel32 = train_e1.load_kernel32()
    name = train_e1.run_lock_name(tmp_path, "v40", 999)
    handles = []
    results = []

    def abandon():
        handle = kernel32.CreateMutexW(None, False, name)
        handles.append(handle)
        results.append(kernel32.WaitForSingleObject(handle, 0))

    thread = threading.Thread(target=abandon, daemon=True)

    try:
        thread.start()
        thread.join(WAIT)

        assert not thread.is_alive()
        assert results == [0]

        # join() can return shortly before Windows has ended the thread.
        with pytest.warns(RuntimeWarning, match="without releasing"):
            acquire_within(tmp_path)

        assert lock_is_free(tmp_path)
    finally:
        for handle in handles:
            kernel32.CloseHandle(handle)


def test_lock_is_held_during_training_and_registration(tmp_path, monkeypatch):
    install_train(monkeypatch)
    free = {}

    def observe(name):
        original = getattr(train_e1, name)

        def observed(*args, **kwargs):
            free[name] = lock_is_free(tmp_path)

            return original(*args, **kwargs)

        monkeypatch.setattr(train_e1, name, observed)

    observe("train")
    observe("register")

    train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    assert free == {"train": False, "register": False}


def observe_json_write(monkeypatch, root, file_name):
    """Record whether the lock is free each time the named file is written."""
    original = train_e1.write_new_json
    free = []

    def observed(path, data):
        if path.name == file_name:
            free.append(lock_is_free(root))

        original(path, data)

    monkeypatch.setattr(train_e1, "write_new_json", observed)

    return free


def test_lock_is_held_while_the_failure_is_recorded(tmp_path, monkeypatch):
    install_train(monkeypatch, error=RuntimeError("boom"))
    free = observe_json_write(monkeypatch, tmp_path, "failure.json")

    with pytest.raises(RuntimeError, match="boom"):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    assert free == [False]


def test_lock_is_held_while_the_recovery_is_recorded(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)
    free = observe_json_write(monkeypatch, tmp_path, "recovery.json")

    recover_v40(tmp_path)

    assert free == [False]
    assert lock_is_free(tmp_path)


class FakeKernel32:
    """Stand-in for kernel32 that records every call."""

    def __init__(self, handle, wait_result):
        self.handle = handle
        self.wait_result = wait_result
        self.calls = []

    def CreateMutexW(self, _security, _owner, _name):
        self.calls.append(("CreateMutexW",))

        return self.handle

    def WaitForSingleObject(self, handle, milliseconds):
        self.calls.append(("WaitForSingleObject", handle, milliseconds))

        return self.wait_result

    def ReleaseMutex(self, handle):
        self.calls.append(("ReleaseMutex", handle))

        return True

    def CloseHandle(self, handle):
        self.calls.append(("CloseHandle", handle))

        return True


@pytest.mark.parametrize(
    ("handle", "wait_result", "message"),
    [
        (0, None, "Cannot create the run lock"),
        (None, None, "Cannot create the run lock"),
        (1234, 0xFFFFFFFF, "result 0xffffffff"),
        (1234, 0x55, "result 0x55"),
        (1234, 0x102, "Another training"),
    ],
    ids=["zero-handle", "no-handle", "wait-failed", "unknown-result", "timeout"],
)
def test_unavailable_mutex_refuses_the_run(
    tmp_path, monkeypatch, handle, wait_result, message
):
    calls = install_train(monkeypatch)
    fake = FakeKernel32(handle, wait_result)
    monkeypatch.setattr(train_e1, "load_kernel32", lambda: fake)

    with pytest.raises(train_e1.RunLockError, match=message):
        train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    expected = [("CreateMutexW",)]

    if handle:
        expected += [("WaitForSingleObject", handle, 0), ("CloseHandle", handle)]

    assert fake.calls == expected
    assert not calls
    assert list(tmp_path.iterdir()) == []


def test_load_kernel32_sets_the_signatures():
    kernel32 = train_e1.load_kernel32()

    assert kernel32.CreateMutexW.restype is wintypes.HANDLE
    assert kernel32.CreateMutexW.argtypes == (
        wintypes.LPVOID,
        wintypes.BOOL,
        wintypes.LPCWSTR,
    )
    assert kernel32.WaitForSingleObject.restype is wintypes.DWORD
    assert kernel32.WaitForSingleObject.argtypes == (wintypes.HANDLE, wintypes.DWORD)

    for function in (kernel32.ReleaseMutex, kernel32.CloseHandle):
        assert function.restype is wintypes.BOOL
        assert function.argtypes == (wintypes.HANDLE,)


@pytest.mark.parametrize(
    "variant",
    [
        lambda root: str(root).upper(),
        lambda root: str(root).lower(),
        lambda root: root / "x" / "..",
        lambda root: str(root) + os.sep,
    ],
    ids=["upper-case", "lower-case", "dot-dot", "trailing-separator"],
)
def test_lock_name_agrees_for_aliases_of_the_root(tmp_path, variant):
    root = tmp_path / "Root"
    (root / "models" / "e1").mkdir(parents=True)

    expected = train_e1.run_lock_name(root, "v40", 999)

    assert train_e1.run_lock_name(variant(root), "v40", 999) == expected


def test_lock_name_depends_on_group_and_seed_but_not_on_mode(tmp_path):
    name = train_e1.run_lock_name(tmp_path, "v40", 999)

    assert name.startswith("Global\\")
    assert train_e1.run_lock_name(tmp_path, "v42", 999) != name
    assert train_e1.run_lock_name(tmp_path, "v40", 998) != name

    for mode in ("pilot", "pilot-repeat", "final"):
        assert mode not in name


def test_lock_name_agrees_through_a_junction_of_models(tmp_path):
    target = tmp_path / "real" / "models"
    (target / "e1").mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.mkdir()
    link = alias / "models"
    created = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert created.returncode == 0, f"Cannot create a junction: {created.stderr!r}"

    try:
        assert train_e1.run_lock_name(alias, "v40", 999) == train_e1.run_lock_name(
            tmp_path / "real", "v40", 999
        )
    finally:
        # Removes the junction only, not its target.
        os.rmdir(link)


@pytest.mark.parametrize("action", ["run", "recover"])
def test_other_platforms_are_refused(tmp_path, monkeypatch, action):
    calls = install_train(monkeypatch)

    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "linux")

        with pytest.raises(train_e1.RunLockError, match="needs Windows"):
            getattr(train_e1, action)(tmp_path, "pilot", "v40", 999, state=clean)

    assert not calls
    assert list(tmp_path.iterdir()) == []


def dirty(_root):
    return "abc123", " M file.py"


@pytest.mark.parametrize(
    ("action", "changes", "error"),
    [
        ("run", {"state": dirty}, RuntimeError),
        ("run", {"mode": "debug"}, ValueError),
        ("run", {"group": "v41"}, ValueError),
        ("run", {"seed": 100}, ValueError),
        ("run", {"mode": "final", "seed": 100}, ValueError),
        ("run", {"rerun": -1}, ValueError),
        ("recover", {"state": dirty}, RuntimeError),
        ("recover", {"mode": "debug"}, ValueError),
        ("recover", {"group": "v41"}, ValueError),
        ("recover", {"seed": 100}, ValueError),
        ("recover", {"mode": "final", "seed": 100}, ValueError),
        ("recover", {"rerun": -1}, ValueError),
    ],
    ids=[
        f"{action}-{case}"
        for action in ("run", "recover")
        for case in (
            "dirty-tree",
            "unknown-mode",
            "unknown-group",
            "unapproved-seed",
            "final-without-budget",
            "negative-rerun",
        )
    ],
)
def test_refused_request_never_loads_kernel32(
    tmp_path, monkeypatch, action, changes, error
):
    loads = []

    def load():
        loads.append(True)

        return FakeKernel32(1234, 0)

    monkeypatch.setattr(train_e1, "load_kernel32", load)
    install_train(monkeypatch)
    request = {"mode": "pilot", "group": "v40", "seed": 999, "state": clean}

    with pytest.raises(error):
        getattr(train_e1, action)(tmp_path, **{**request, **changes})

    assert loads == []


def test_run_lock_is_taken_before_the_manifest_lock(tmp_path, monkeypatch):
    install_train(monkeypatch)
    original = train_e1.locked
    free = []

    @contextmanager
    def observed(path):
        free.append(lock_is_free(tmp_path))

        with original(path):
            yield

    monkeypatch.setattr(train_e1, "locked", observed)

    train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    # The check before training and the registration both use the manifest lock.
    assert free == [False, False]


# V1-V9: a repeated run must not replace an attempt that can be recovered.

FIRST = "v40/seed999"
SECOND = "v40/seed999-rerun1"


def fixed_head(_root):
    """The clean state of a commit made after the one of the first attempt."""
    return "def456", ""


def tree(root):
    """All files and directories, so that new empty directories are seen too."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


def assert_rerun_refused(
    root, monkeypatch, error, message, *, inject=None, rerun=1, **kwargs
):
    """run() refuses the repeated run, never trains and leaves everything as is."""
    forbid_train(monkeypatch)
    before = file_bytes(root), tree(root)
    request = {"mode": "pilot", "group": "v40", "seed": 999, "state": clean}

    with monkeypatch.context() as patch:
        if inject is not None:
            inject(patch)

        with pytest.raises(error, match=message) as caught:
            train_e1.run(root, **{**request, **kwargs}, rerun=rerun)

    assert (file_bytes(root), tree(root)) == before

    return caught.value


def run_rerun(root, monkeypatch, rerun=1, **kwargs):
    """Run an allowed repeated run with a fake train(); return its config.json."""
    calls = install_train(monkeypatch)
    before = file_bytes(root)
    kwargs.setdefault("state", clean)

    train_e1.run(root, "pilot", "v40", 999, rerun=rerun, **kwargs)

    after = file_bytes(root)
    _, logs = run_directories(root, f"seed999-rerun{rerun}")

    assert len(calls) == 1
    assert {name: after[name] for name in before if name != MANIFEST} == {
        name: data for name, data in before.items() if name != MANIFEST
    }

    return read_json(logs / "config.json")


def fail_attempt(monkeypatch, root, rerun=0, state=clean):
    """Make an attempt whose training fails."""
    with monkeypatch.context() as patch:
        install_train(patch, error=RuntimeError("boom"))

        with pytest.raises(RuntimeError, match="boom"):
            train_e1.run(root, "pilot", "v40", 999, rerun=rerun, state=state)


def fake_code_changes(monkeypatch, result=("src/x.py",)):
    """Replace code_changes; `result` may be an exception to raise."""
    calls = []

    def code_changes(root, old, new):
        calls.append((root, old, new))

        if isinstance(result, BaseException):
            raise result

        return list(result)

    monkeypatch.setattr(train_e1, "code_changes", code_changes)

    return calls


# V1, V2, V8: a recoverable attempt blocks the repeated run.


def test_rerun_of_a_recoverable_run_is_refused(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)

    assert_rerun_refused(tmp_path, monkeypatch, RuntimeError, "--recover")

    models, logs = run_directories(tmp_path, "seed999-rerun1")
    assert not models.exists()
    assert not logs.exists()


@pytest.mark.parametrize(
    ("first", "second"),
    [(BUDGET, DOUBLED_BUDGET), (DOUBLED_BUDGET, BUDGET)],
    ids=["base-then-doubled", "doubled-then-base"],
)
def test_other_final_budget_does_not_allow_a_rerun(
    tmp_path, monkeypatch, first, second
):
    with monkeypatch.context() as patch:
        install_learn(patch)
        patch.setattr(train_e1, "register", broken_register)

        with pytest.raises(OSError, match="disk full"):
            train_e1.run(
                tmp_path,
                "final",
                "v40",
                100,
                budget=first,
                state=clean,
                approval=approve_any,
            )

    # The approval gate has its own tests; here it is not what is being tested.
    assert_rerun_refused(
        tmp_path,
        monkeypatch,
        RuntimeError,
        "can be recovered",
        mode="final",
        seed=100,
        budget=second,
        approval=approve_any,
    )


def test_recoverable_run_at_an_old_commit_is_refused_without_code_fix(
    tmp_path, monkeypatch
):
    make_recoverable(monkeypatch, tmp_path)
    changes = fake_code_changes(monkeypatch)

    assert_rerun_refused(
        tmp_path,
        monkeypatch,
        RuntimeError,
        "Use --recover at commit abc123",
        state=fixed_head,
    )
    assert changes == []


def test_run_rejected_by_the_manifest_may_be_repeated(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)
    train_e1.register(
        tmp_path / MANIFEST, "v42/seed999", entry(commit="def456", group="v42")
    )

    config = run_rerun(tmp_path, monkeypatch, state=fixed_head)

    assert config["repeat"]["code_fix"] is None
    assert list(config["repeat"]["not_recovered"]) == [FIRST]
    assert "the manifest rejects it" in config["repeat"]["not_recovered"][FIRST]


# V3: an attempt that never reached registration may be repeated.


def test_rerun_after_failed_training_records_the_reason(tmp_path, monkeypatch):
    fail_attempt(monkeypatch, tmp_path)

    repeat = run_rerun(tmp_path, monkeypatch)["repeat"]

    assert repeat["code_fix"] is None
    assert list(repeat["not_recovered"]) == [FIRST]
    assert "missing" in repeat["not_recovered"][FIRST]
    assert repeat["not_recovered"][FIRST].endswith("run.json")


def test_rerun_after_refused_provenance_records_the_reason(tmp_path, monkeypatch):
    install_train(monkeypatch)
    refuse_after_commit_change(tmp_path)

    repeat = run_rerun(tmp_path, monkeypatch)["repeat"]

    assert repeat["code_fix"] is None
    assert list(repeat["not_recovered"]) == [FIRST]
    assert "stage='provenance'" in repeat["not_recovered"][FIRST]


def test_rerun_without_failure_record_records_the_reason(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)
    _, logs = run_directories(tmp_path)
    (logs / "failure.json").unlink()

    repeat = run_rerun(tmp_path, monkeypatch)["repeat"]

    assert repeat["code_fix"] is None
    assert list(repeat["not_recovered"]) == [FIRST]
    assert repeat["not_recovered"][FIRST].endswith("failure.json")


def test_first_attempt_records_no_repeat_decision(tmp_path, monkeypatch):
    install_train(monkeypatch)

    train_e1.run(tmp_path, "pilot", "v40", 999, state=clean)

    _, logs = run_directories(tmp_path)
    assert read_json(logs / "config.json")["repeat"] is None


# V4: confirmed damage allows the repeated run; recover() keeps its errors.


def damage_json(name, content):
    def damage(_models, logs):
        (logs / name).write_bytes(content)

    return damage


def change_model_byte(models, _logs):
    data = bytearray((models / "model.zip").read_bytes())
    data[len(data) // 2] ^= 1
    (models / "model.zip").write_bytes(bytes(data))


def replace_model(models, logs, content):
    """Replace the model and record its new SHA-256 in run.json."""
    (models / "model.zip").write_bytes(content)
    edit_json(logs / "run.json", sha256=hashlib.sha256(content).hexdigest())


def break_zip(models, logs):
    replace_model(models, logs, b"not a zip archive")


def remove_zip_data(models, logs):
    with zipfile.ZipFile(models / "model.zip", "w") as archive:
        archive.writestr("other", "content")

    replace_model(models, logs, (models / "model.zip").read_bytes())


def remove_model(models, _logs):
    (models / "model.zip").unlink()


def mismatch_record(_models, logs):
    edit_json(logs / "run.json", commit_at_end="def456")


@pytest.mark.parametrize(
    ("damage", "error", "reason"),
    [
        (damage_json("failure.json", b"{"), ValueError, "failure.json is damaged"),
        (damage_json("config.json", b"{"), ValueError, "config.json is damaged"),
        (damage_json("run.json", b"{"), ValueError, "run.json is damaged"),
        (
            damage_json("run.json", b"\xff\xfe\xff"),
            ValueError,
            "run.json is damaged",
        ),
        (damage_json("run.json", b"[]"), ValueError, "run.json is not a record"),
        (change_model_byte, ValueError, "run.json has sha256"),
        (break_zip, ValueError, "model.zip is damaged"),
        (remove_zip_data, ValueError, "model.zip is damaged"),
        (remove_model, FileNotFoundError, "missing .*model.zip"),
        (mismatch_record, ValueError, "run.json has commit_at_end='def456'"),
    ],
    ids=[
        "bad-failure-json",
        "bad-config-json",
        "bad-run-json",
        "bad-utf8",
        "not-a-record",
        "changed-model-byte",
        "broken-zip",
        "zip-without-data",
        "missing-model",
        "record-mismatch",
    ],
)
def test_confirmed_damage_allows_a_rerun(tmp_path, monkeypatch, damage, error, reason):
    make_recoverable(monkeypatch, tmp_path)
    damage(*run_directories(tmp_path))

    assert_refused(tmp_path, error, reason)

    repeat = run_rerun(tmp_path, monkeypatch)["repeat"]

    assert repeat["code_fix"] is None
    assert list(repeat["not_recovered"]) == [FIRST]
    assert re.search(reason, repeat["not_recovered"][FIRST])


# V5: an unknown state blocks the repeated run.

ATTEMPT_FILES = ["model.zip", "config.json", "run.json", "failure.json"]


def attempt_file(root, name):
    models, logs = run_directories(root)

    return (models if name == "model.zip" else logs) / name


def fail_stat(patch, target, error):
    """Make os.stat fail for one path only."""
    original = os.stat

    def stat_or_fail(path, *args, **kwargs):
        if not isinstance(path, int) and os.fspath(path) == str(target):
            raise error

        return original(path, *args, **kwargs)

    patch.setattr(os, "stat", stat_or_fail)


def fail_read(patch, method, target, error, after=0):
    """Make one Path read method fail for one path, after `after` good reads."""
    original = getattr(Path, method)
    reads = []

    def read_or_fail(path, *args, **kwargs):
        if path == target:
            reads.append(path)

            if len(reads) > after:
                raise error

        return original(path, *args, **kwargs)

    patch.setattr(Path, method, read_or_fail)


def access_denied():
    return PermissionError(13, "Access is denied")


def device_not_ready():
    return OSError(22, "The device is not ready", None, 21)


@pytest.mark.parametrize("make_error", [access_denied, device_not_ready])
@pytest.mark.parametrize("name", [*ATTEMPT_FILES, "recovery.json"])
def test_stat_error_blocks_the_rerun(tmp_path, monkeypatch, name, make_error):
    make_recoverable(monkeypatch, tmp_path)
    target = attempt_file(tmp_path, name)
    error = make_error()

    raised = assert_rerun_refused(
        tmp_path,
        monkeypatch,
        OSError,
        None,
        inject=lambda patch: fail_stat(patch, target, error),
    )

    assert raised is error


@pytest.mark.parametrize("make_error", [access_denied, device_not_ready])
@pytest.mark.parametrize("name", ATTEMPT_FILES)
def test_read_error_blocks_the_rerun(tmp_path, monkeypatch, name, make_error):
    make_recoverable(monkeypatch, tmp_path)
    target = attempt_file(tmp_path, name)
    error = make_error()

    raised = assert_rerun_refused(
        tmp_path,
        monkeypatch,
        OSError,
        None,
        inject=lambda patch: fail_read(patch, "read_bytes", target, error),
    )

    assert raised is error


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(13, "Access is denied"),
        RuntimeError("unexpected"),
        TypeError("unexpected"),
    ],
    ids=["permission-error", "runtime-error", "type-error"],
)
def test_error_while_opening_the_model_blocks_the_rerun(tmp_path, monkeypatch, error):
    make_recoverable(monkeypatch, tmp_path)

    def failing(_path):
        raise error

    raised = assert_rerun_refused(
        tmp_path,
        monkeypatch,
        type(error),
        None,
        inject=lambda patch: patch.setattr(train_e1, "saved_data", failing),
    )

    assert raised is error


@pytest.mark.parametrize("name", [*ATTEMPT_FILES, "recovery.json"])
def test_non_regular_file_blocks_the_rerun(tmp_path, monkeypatch, name):
    make_recoverable(monkeypatch, tmp_path)
    target = attempt_file(tmp_path, name)
    target.unlink(missing_ok=True)
    target.mkdir()

    assert_rerun_refused(tmp_path, monkeypatch, OSError, "Not a regular file")


def test_recovery_record_without_manifest_entry_blocks_the_rerun(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)
    attempt_file(tmp_path, "recovery.json").write_text("{}", "utf-8")

    assert_rerun_refused(
        tmp_path, monkeypatch, FileExistsError, "recovery.json but no manifest entry"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("mode", "final"), ("group", "v42"), ("seed", 998), ("rerun", 1)],
)
def test_config_of_another_run_blocks_the_rerun(tmp_path, monkeypatch, field, value):
    make_recoverable(monkeypatch, tmp_path)
    edit_json(attempt_file(tmp_path, "config.json"), **{field: value})

    raised = assert_rerun_refused(
        tmp_path, monkeypatch, ValueError, f"config.json has {field}="
    )

    assert type(raised) is ValueError


@pytest.mark.parametrize("after", [0, 1], ids=["first-read", "repeat-check"])
def test_unreadable_manifest_blocks_the_rerun(tmp_path, monkeypatch, after):
    make_recoverable(monkeypatch, tmp_path)
    (tmp_path / MANIFEST).write_text("{}", "utf-8")
    error = access_denied()

    raised = assert_rerun_refused(
        tmp_path,
        monkeypatch,
        PermissionError,
        None,
        inject=lambda patch: fail_read(
            patch, "read_text", tmp_path / MANIFEST, error, after=after
        ),
    )

    assert raised is error


def test_damaged_manifest_blocks_the_rerun(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)
    (tmp_path / MANIFEST).write_text("{", "utf-8")

    assert_rerun_refused(tmp_path, monkeypatch, json.JSONDecodeError, None)


def test_only_a_missing_manifest_is_empty(tmp_path):
    assert train_e1.read_manifest(tmp_path / "missing.json") == {}

    # Windows reports reading a directory as a permission error.
    with pytest.raises(PermissionError):
        train_e1.read_manifest(tmp_path)


# V6: an empty or skipped number cannot hide an older attempt.


@pytest.mark.parametrize("location", [0, 1], ids=["models", "results"])
def test_empty_rerun_directory_does_not_hide_a_recoverable_run(
    tmp_path, monkeypatch, location
):
    make_recoverable(monkeypatch, tmp_path)
    run_directories(tmp_path, "seed999-rerun1")[location].mkdir(parents=True)

    assert_rerun_refused(
        tmp_path,
        monkeypatch,
        RuntimeError,
        "v40/seed999 can be recovered",
        rerun=2,
    )


def test_gap_in_rerun_numbers_is_refused(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)

    assert_rerun_refused(
        tmp_path,
        monkeypatch,
        FileNotFoundError,
        "No earlier attempt exists for rerun 2",
        rerun=2,
    )


def test_empty_rerun_directory_keeps_both_reasons(tmp_path, monkeypatch):
    fail_attempt(monkeypatch, tmp_path)
    run_directories(tmp_path, "seed999-rerun1")[1].mkdir(parents=True)

    repeat = run_rerun(tmp_path, monkeypatch, rerun=2)["repeat"]

    assert set(repeat["not_recovered"]) == {FIRST, SECOND}


def test_rerun_after_a_failed_rerun_is_allowed(tmp_path, monkeypatch):
    fail_attempt(monkeypatch, tmp_path)
    fail_attempt(monkeypatch, tmp_path, rerun=1)

    config = run_rerun(tmp_path, monkeypatch, rerun=2)

    assert config["previous_attempt"] == SECOND
    assert config["repeat"]["code_fix"] is None
    # The check stops at the latest started attempt.
    assert list(config["repeat"]["not_recovered"]) == [SECOND]


# V7: --code-fix.


@pytest.mark.parametrize("recoverable", [False, True], ids=["failed", "recoverable"])
def test_code_fix_allows_a_rerun_and_is_recorded(tmp_path, monkeypatch, recoverable):
    if recoverable:
        make_recoverable(monkeypatch, tmp_path)
    else:
        fail_attempt(monkeypatch, tmp_path)

    files = ("experiments/y.py", "src/x.py")
    changes = fake_code_changes(monkeypatch, files)

    config = run_rerun(
        tmp_path, monkeypatch, state=fixed_head, code_fix="  Fixed the reward.  "
    )

    assert changes == [(tmp_path, "abc123", "def456")]
    assert config["commit"] == "def456"
    assert config["repeat"]["code_fix"] == {
        "reason": "Fixed the reward.",
        "previous_attempt": FIRST,
        "previous_commit": "abc123",
        "new_commit": "def456",
        "changed_files": list(files),
    }
    assert list(config["repeat"]["not_recovered"]) == [FIRST]

    if recoverable:
        assert config["repeat"]["not_recovered"][FIRST] == (
            "repeated because of a code fix"
        )


@pytest.mark.parametrize(
    ("reason", "rerun"),
    [("", 1), ("   \n\t", 1), ("Fixed the reward.", 0)],
    ids=["empty", "blank", "first-attempt"],
)
def test_code_fix_needs_a_reason_and_a_rerun(tmp_path, monkeypatch, reason, rerun):
    fail_attempt(monkeypatch, tmp_path)
    changes = fake_code_changes(monkeypatch)

    assert_rerun_refused(
        tmp_path,
        monkeypatch,
        ValueError,
        "needs a rerun and a non-empty reason",
        rerun=rerun,
        state=fixed_head,
        code_fix=reason,
    )
    assert changes == []


def test_code_fix_at_the_same_head_is_refused(tmp_path, monkeypatch):
    make_recoverable(monkeypatch, tmp_path)
    changes = fake_code_changes(monkeypatch)

    assert_rerun_refused(
        tmp_path,
        monkeypatch,
        ValueError,
        "HEAD that differs",
        code_fix="Fixed the reward.",
    )
    assert changes == []


def test_code_fix_without_a_code_change_is_refused(tmp_path, monkeypatch):
    """code_changes returns nothing for documentation and other histories."""
    make_recoverable(monkeypatch, tmp_path)
    changes = fake_code_changes(monkeypatch, ())

    assert_rerun_refused(
        tmp_path,
        monkeypatch,
        ValueError,
        "changes Python code",
        state=fixed_head,
        code_fix="Fixed the reward.",
    )
    assert changes == [(tmp_path, "abc123", "def456")]


def test_git_error_blocks_a_code_fix(tmp_path, monkeypatch):
    fail_attempt(monkeypatch, tmp_path)
    error = subprocess.CalledProcessError(128, ["git", "merge-base"])
    fake_code_changes(monkeypatch, error)

    raised = assert_rerun_refused(
        tmp_path,
        monkeypatch,
        subprocess.CalledProcessError,
        None,
        state=fixed_head,
        code_fix="Fixed the reward.",
    )

    assert raised is error


def test_code_fix_without_a_started_run_is_refused(tmp_path, monkeypatch):
    run_directories(tmp_path)[1].mkdir(parents=True)
    # run() creates this directory before the check.
    (tmp_path / "models" / "e1").mkdir(parents=True)
    changes = fake_code_changes(monkeypatch)

    assert_rerun_refused(
        tmp_path,
        monkeypatch,
        ValueError,
        "no earlier run was started",
        state=fixed_head,
        code_fix="Fixed the reward.",
    )
    assert changes == []


def test_code_fix_keeps_the_common_commit_rule(tmp_path, monkeypatch):
    fail_attempt(monkeypatch, tmp_path)
    train_e1.register(tmp_path / MANIFEST, "v42/seed999", entry(group="v42"))
    changes = fake_code_changes(monkeypatch)

    assert_rerun_refused(
        tmp_path,
        monkeypatch,
        RuntimeError,
        "v42/seed999 was trained at commit abc123",
        state=fixed_head,
        code_fix="Fixed the reward.",
    )
    assert changes == []


def record_actions(monkeypatch):
    """Replace recover() and run(): main() uses the real repository root."""
    calls = []

    def recorder(name):
        def action(*args, **kwargs):
            calls.append((name, args, kwargs))

            return Path("model.zip")

        return action

    monkeypatch.setattr(train_e1, "recover", recorder("recover"))
    monkeypatch.setattr(train_e1, "run", recorder("run"))

    return calls


def test_main_passes_the_code_fix_reason_to_run(monkeypatch):
    calls = record_actions(monkeypatch)

    train_e1.main(
        [
            "pilot",
            "--group",
            "v40",
            "--seed",
            "999",
            "--rerun",
            "1",
            "--code-fix",
            "Fixed the reward.",
        ]
    )

    root = Path(train_e1.__file__).resolve().parents[1]
    assert calls == [
        (
            "run",
            (root, "pilot", "v40", 999),
            {"budget": None, "rerun": 1, "code_fix": "Fixed the reward."},
        )
    ]


@pytest.mark.parametrize("reason", ["Fixed the reward.", ""], ids=["reason", "empty"])
def test_main_refuses_code_fix_with_recover(monkeypatch, capsys, reason):
    calls = record_actions(monkeypatch)
    arguments = ["pilot", "--group", "v40", "--seed", "999", "--recover"]

    with pytest.raises(SystemExit) as caught:
        train_e1.main([*arguments, "--code-fix", reason])

    assert caught.value.code == 2
    assert "--code-fix cannot be used with --recover" in capsys.readouterr().err
    assert calls == []


# V7: code_changes against a real temporary Git repository.


def git(repository, *arguments):
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.autocrlf=false",
            *arguments,
        ],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()


def commit_files(repository, *names):
    """Write new content to the files, commit them and return the hash."""
    for name in names:
        path = repository / name
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("a", encoding="utf-8") as file:
            file.write("change\n")

    git(repository, "add", "--all")
    git(repository, "commit", "--message", "change")

    return git(repository, "rev-parse", "HEAD")


@pytest.fixture
def repository(tmp_path):
    path = tmp_path / "repository"
    path.mkdir()
    git(path, "init")
    commit_files(path, "src/package/a.py", "experiments/b.py")

    return path


def test_code_changes_lists_python_files_of_code_directories(repository):
    old = git(repository, "rev-parse", "HEAD")
    commit_files(repository, "src/package/a.py", "docs/notes.md")
    new = commit_files(repository, "experiments/b.py", "tests/test_c.py", "d.py")

    assert train_e1.code_changes(repository, old, new) == [
        "experiments/b.py",
        "src/package/a.py",
    ]


def test_code_changes_ignores_other_files(repository):
    old = git(repository, "rev-parse", "HEAD")
    new = commit_files(
        repository,
        "docs/notes.md",
        "docs/example.py",
        "tests/test_c.py",
        "src/readme.md",
        "experiments/config.json",
    )

    assert train_e1.code_changes(repository, old, new) == []
    assert train_e1.code_changes(repository, new, new) == []


def test_code_changes_refuses_a_commit_that_is_not_a_descendant(repository):
    base = git(repository, "rev-parse", "HEAD")
    first = commit_files(repository, "src/package/a.py")
    git(repository, "checkout", "-b", "other", base)
    second = commit_files(repository, "experiments/b.py")

    # An earlier commit and a diverged branch.
    assert train_e1.code_changes(repository, first, base) == []
    assert train_e1.code_changes(repository, first, second) == []


def test_code_changes_raises_for_an_unknown_commit(repository):
    head = git(repository, "rev-parse", "HEAD")

    with pytest.raises(subprocess.CalledProcessError):
        train_e1.code_changes(repository, "0" * 40, head)


# V9: the check only reads and runs under the run lock, before anything is made.


@pytest.mark.parametrize("damaged", [False, True], ids=["recoverable", "damaged"])
def test_check_recoverable_writes_nothing(tmp_path, monkeypatch, damaged):
    make_recoverable(monkeypatch, tmp_path)
    models = tmp_path / "models" / "e1"
    logs = tmp_path / "results" / "e1" / "training"

    if damaged:
        change_model_byte(*run_directories(tmp_path))

    before = file_bytes(tmp_path), tree(tmp_path)
    arguments = (models, logs, "pilot", "v40", 999, 0)

    if damaged:
        with pytest.raises(train_e1.NotRecoverable, match="sha256"):
            train_e1.check_recoverable(*arguments)
    else:
        found, failure = train_e1.check_recoverable(*arguments)
        digest = hashlib.sha256((models / FIRST / "model.zip").read_bytes())

        assert found == {
            "path": f"{FIRST}/model.zip",
            "sha256": digest.hexdigest(),
            "num_timesteps": BUDGET,
            "commit": "abc123",
        }
        assert failure["stage"] == "registration"

    assert (file_bytes(tmp_path), tree(tmp_path)) == before


def test_rerun_check_holds_the_lock_and_precedes_the_directories(tmp_path, monkeypatch):
    fail_attempt(monkeypatch, tmp_path)
    original = train_e1.check_recoverable
    later = run_directories(tmp_path, "seed999-rerun1")
    observed = []

    def observe(*args, **kwargs):
        observed.append(
            (lock_is_free(tmp_path), [directory.exists() for directory in later])
        )

        return original(*args, **kwargs)

    monkeypatch.setattr(train_e1, "check_recoverable", observe)

    run_rerun(tmp_path, monkeypatch)

    assert observed == [(False, [False, False])]
