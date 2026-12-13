"""Tests of the E1 training script. No model is trained.

PPO.learn is replaced in every test. Expected values are literals taken from
docs/experiments/e1-v40-vs-v42-protocol.md. Final evaluation seeds
(60000-61999) are never used here.
"""

import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.policies import ActorCriticPolicy

from experiments import train_e1
from galactica.environment.space_env_v4 import SpaceEnvV4
from galactica.environment.space_env_v42 import SpaceEnvV42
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


def clean(_root):
    return "abc123", ""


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
