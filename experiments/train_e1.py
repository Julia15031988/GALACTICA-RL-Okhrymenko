"""
Training of one E1 run. See docs/experiments/e1-v40-vs-v42-protocol.md.

Every model is trained from scratch. Nothing existing is overwritten.

Outputs of a run `<group>/seed<seed>[-rerun<k>]`:
- models/e1/<run>/: model.zip and checkpoints/;
- results/e1/training/<run>/: config.json, monitor.csv, progress.csv, run.json
  once a model is saved, and failure.json if the run failed. A refused model has
  both files, so run.json alone does not mean that a model is valid;
- models/e1/manifest-<mode>.json: one entry per registered run.

Provenance: the Git tree must be clean before training, and after it the commit
must be unchanged and the tree still clean. Otherwise the model is kept but not
registered. Limitation: only these two moments are compared, so a temporary
change that was reverted during training is not detected. Neither are changes to
git-ignored files, such as installed packages, or a change made between the
second check and the registration.

Recovery (`--recover`) registers a run that was trained successfully but failed
while being added to the manifest. It never trains, keeps every original file
and adds recovery.json. It detects mistakes and corruption, not a deliberate
forgery of all records of a run together. It needs the training commit, so a
run made without this function, or followed by a code fix, has to be repeated.

Run lock: run() and recover() hold a Windows named mutex for the group and seed,
whatever the rerun number, so two of them cannot work on one seed at a time.
Windows removes it when its processes end, so there is no stale lock to delete.
It works on one computer only. Other platforms are refused.

Final budget: run() and recover() of the final mode need the budget approved from
the pilot results (e1_budget.py). Without a matching, committed approval record
nothing is trained or registered. run() of the pilot-repeat mode needs valid
evidence that the pilot did not pass. A technical failure never doubles the
budget and never allows a repeated pilot: the series stops (protocol section 9).

Repeating a run: `--rerun` is refused while an earlier attempt can be
recovered, and whenever that cannot be determined, for example because a file
cannot be read. `--code-fix` with a reason allows it after a commit that
changed Python code in src/ or experiments/. The reasons are recorded in
config.json of the new run.
"""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
import threading
import time
import traceback
import warnings
import zipfile
from contextlib import contextmanager
from ctypes import wintypes
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from galactica.evaluation import e1_budget
from galactica.evaluation import e1_evaluation as e1

# Modes, seeds, groups and budgets are shared with the evaluation.
TRAINING_MODES = ("pilot", "pilot-repeat", "final")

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
DEVICE = "cpu"
CHECKPOINT_EVERY = 50_000
OUTCOME_KEYS = ("collision", "out_of_bounds", "goal_reached")
LOCK_TIMEOUT = 60.0
# Results of WaitForSingleObject.
WAIT_OBJECT_0 = 0x0
WAIT_ABANDONED = 0x80
WAIT_TIMEOUT = 0x102
# Windows lets a thread acquire its own mutex again, so it is tracked here.
_thread_locks = threading.local()


class ProvenanceError(RuntimeError):
    """The code of the repository changed while a model was being trained."""


class NotRecoverable(Exception):
    """The records and files of an attempt prove that it cannot be recovered."""


class UnrecoverableValue(NotRecoverable, ValueError):
    """A record or a file holds content that recovery cannot accept."""


class UnrecoverableMissing(NotRecoverable, FileNotFoundError):
    """A file that recovery needs does not exist."""


class RunLockError(RuntimeError):
    """The run lock of a group and seed could not be acquired."""


def load_kernel32():
    """Return kernel32 with the signatures of the mutex functions."""
    if sys.platform != "win32":
        raise RunLockError("The run lock needs Windows. Nothing was started.")

    library = ctypes.WinDLL("kernel32", use_last_error=True)
    library.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    library.CreateMutexW.restype = wintypes.HANDLE
    library.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    library.WaitForSingleObject.restype = wintypes.DWORD

    for function in (library.ReleaseMutex, library.CloseHandle):
        function.argtypes = (wintypes.HANDLE,)
        function.restype = wintypes.BOOL

    return library


def run_lock_name(root, group, seed):
    """Name the lock after the model directory, so that aliases of it agree."""
    directory = os.path.normcase((Path(root) / "models" / "e1").resolve())
    digest = hashlib.sha256(directory.encode("utf-8")).hexdigest()

    return f"Global\\galactica-e1-{digest}-{group}-seed{seed}"


@contextmanager
def run_lock(root, group, seed):
    """Hold the lock of one group and seed. Never waits for it."""
    kernel32 = load_kernel32()
    name = run_lock_name(root, group, seed)
    held = _thread_locks.__dict__.setdefault("names", set())
    busy = f"Another training or recovery holds {group}/seed{seed}."

    if name in held:
        raise RunLockError(busy)

    handle = kernel32.CreateMutexW(None, False, name)

    if not handle:
        raise RunLockError(
            f"Cannot create the run lock, Windows error {ctypes.get_last_error()}."
        )

    result = None

    try:
        result = kernel32.WaitForSingleObject(handle, 0)

        if result == WAIT_TIMEOUT:
            raise RunLockError(busy)

        if result not in (WAIT_OBJECT_0, WAIT_ABANDONED):
            raise RunLockError(
                f"Waiting for the run lock failed: result {result:#x}, "
                f"Windows error {ctypes.get_last_error()}."
            )

        if result == WAIT_ABANDONED:
            warnings.warn(
                f"The previous owner of {group}/seed{seed} ended without "
                "releasing the lock. Check its run records.",
                RuntimeWarning,
                stacklevel=3,
            )

        held.add(name)
        yield
    finally:
        try:
            if result in (WAIT_OBJECT_0, WAIT_ABANDONED):
                held.discard(name)

                if not kernel32.ReleaseMutex(handle):
                    warnings.warn(
                        "The run lock was not released, Windows error "
                        f"{ctypes.get_last_error()}.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
        finally:
            kernel32.CloseHandle(handle)


def now():
    return datetime.now(UTC).isoformat()


def write_new_json(path, data):
    """Write a JSON file that must not exist yet."""
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def run_name(group, seed, rerun=0):
    suffix = f"-rerun{rerun}" if rerun else ""

    return f"{group}/seed{seed}{suffix}"


def read_manifest(path):
    # Only a missing file means "no entries". Other read errors are raised.
    try:
        content = path.read_text("utf-8")
    except FileNotFoundError:
        return {}

    return json.loads(content)


def file_exists(path):
    """
    Tell whether a file exists; raise when that cannot be determined.

    Path.is_file() returns False for some read errors, such as a drive that is
    not ready.
    """
    try:
        mode = os.stat(path).st_mode
    except FileNotFoundError:
        return False

    if not stat.S_ISREG(mode):
        raise OSError(f"Not a regular file: {path}")

    return True


def check_manifest(manifest, key, commit, budget):
    """All runs of one mode share the frozen commit and the budget."""
    if key in manifest:
        raise FileExistsError(f"A finished run is already registered: {key}")

    for name, entry in manifest.items():
        if entry.get("commit") != commit:
            raise RuntimeError(
                f"{name} was trained at commit {entry.get('commit')}, "
                f"the current commit is {commit}."
            )

        if entry.get("num_timesteps") != budget:
            raise RuntimeError(
                f"{name} has budget {entry.get('num_timesteps')}, not {budget}."
            )


@contextmanager
def locked(path, timeout=LOCK_TIMEOUT):
    """Exclusive lock file, so that parallel runs cannot lose manifest entries."""
    lock = path.with_name(path.name + ".lock")
    deadline = time.monotonic() + timeout

    while True:
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Manifest lock is held: {lock}. Remove it only if no "
                    "training run is active."
                ) from None

            time.sleep(0.1)

    try:
        yield
    finally:
        os.close(handle)
        lock.unlink(missing_ok=True)


def register(manifest_path, key, entry, precondition=None):
    """Add one entry atomically and keep all existing entries."""
    with locked(manifest_path):
        if precondition is not None:
            precondition()

        manifest = read_manifest(manifest_path)
        check_manifest(manifest, key, entry["commit"], entry["num_timesteps"])
        manifest[key] = entry
        temporary = manifest_path.with_name(f"{manifest_path.name}.{os.getpid()}.tmp")
        write_new_json(temporary, manifest)
        os.replace(temporary, manifest_path)


def check_provenance(start_commit, end_commit, end_changes):
    """Refuse a model whose code cannot be attributed to the starting commit."""
    if end_commit != start_commit:
        raise ProvenanceError(
            f"The commit changed during training: {start_commit} -> {end_commit}."
        )

    if end_changes:
        raise ProvenanceError(
            "The working tree is not clean after training:\n" + end_changes
        )


def check_rerun(directories, rerun):
    """A repeated run needs the earlier attempt, which is kept."""
    if rerun < 0:
        raise ValueError("The rerun number cannot be negative.")

    if rerun and not any(directory.exists() for directory in directories(rerun - 1)):
        raise FileNotFoundError(f"No earlier attempt exists for rerun {rerun}.")


def saved_timesteps(path):
    return saved_data(path)["num_timesteps"]


def require(record, expected, source, error=UnrecoverableValue):
    """Refuse a record that lacks an expected value or holds another one."""
    if not isinstance(record, dict):
        raise error(f"Recovery refused: {source} is not a record.")

    for name, value in expected.items():
        if name not in record or record[name] != value:
            raise error(
                f"Recovery refused: {source} has {name}={record.get(name)!r}, "
                f"expected {value!r}."
            )


def read_record(path):
    """Read a JSON record. Damaged content differs from a failed read."""
    content = path.read_bytes()

    try:
        record = json.loads(content.decode("utf-8"))
    except ValueError as error:
        raise UnrecoverableValue(
            f"Recovery refused: {path.name} is damaged: {error}"
        ) from error

    if not isinstance(record, dict):
        raise UnrecoverableValue(f"Recovery refused: {path.name} is not a record.")

    return record


def saved_data(path):
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("data"))


def check_recoverable(
    models, logs, mode, group, seed, attempt, *, commit=None, budget=None
):
    """
    Check the records and files of one attempt. Reads only, writes nothing.

    `commit` and `budget` default to the values recorded by the attempt itself.
    Returns the manifest entry and failure.json. NotRecoverable means proof that
    recovery cannot succeed; any other exception means that this is unknown.
    The manifest and later attempts are checked by the callers.
    """
    name = run_name(group, seed, attempt)
    log_directory = logs / name
    relative = f"{name}/model.zip"
    path = e1.manifest_model_path(models, group, seed, relative)
    records = {
        file: log_directory / file
        for file in ("config.json", "run.json", "failure.json")
    }

    for required in (path, *records.values()):
        if not file_exists(required):
            raise UnrecoverableMissing(f"Recovery refused: missing {required}")

    recovery_path = log_directory / "recovery.json"

    if file_exists(recovery_path):
        raise FileExistsError(f"This run was already recovered: {recovery_path}")

    failure = read_record(records["failure.json"])

    if commit is None:
        commit = failure.get("commit_at_start")

    unchanged = {
        "commit_at_end": commit,
        "clean_tree_at_end": True,
        "changes_at_end": "",
    }

    require(
        failure,
        {
            "stage": "registration",
            "commit_at_start": commit,
            "clean_tree_at_start": True,
            **unchanged,
        },
        "failure.json",
    )

    config = read_record(records["config.json"])
    # A record of another run is not proof about this one.
    require(
        config,
        {"mode": mode, "group": group, "seed": seed, "rerun": attempt},
        "config.json",
        error=ValueError,
    )

    if budget is None:
        # Only the final mode has a choice; the others have one fixed budget.
        if mode != "final":
            budget = e1.required_budget(mode)
        elif config.get("training_budget") == e1.DOUBLED_BUDGET:
            budget = e1.DOUBLED_BUDGET
        else:
            budget = e1.BASE_BUDGET

    require(
        config,
        {
            "training_budget": budget,
            "environment": e1.GROUPS[group].__name__,
            "environment_arguments": {"asteroid_count": e1.ASTEROID_COUNT},
            "policy": "MlpPolicy",
            "hyperparameters": HYPERPARAMETERS,
            "n_envs": 1,
            "device": DEVICE,
            "source_model": None,
            "commit": commit,
            "clean_tree": True,
        },
        "config.json",
    )
    record = read_record(records["run.json"])
    require(
        record,
        {"path": relative, "num_timesteps": budget, "commit": commit, **unchanged},
        "run.json",
    )

    digest = e1.sha256(path)
    require(record, {"sha256": digest}, "run.json")
    # The hash is verified first; only then is the archive opened.
    saved = {
        key: value for key, value in HYPERPARAMETERS.items() if key != "clip_range"
    }

    try:
        data = saved_data(path)
    except (zipfile.BadZipFile, KeyError, ValueError) as error:
        raise UnrecoverableValue(
            f"Recovery refused: model.zip is damaged: {error!r}"
        ) from error

    require(data, {"num_timesteps": budget, "seed": seed, **saved}, "model.zip")

    entry = {
        "path": relative,
        "sha256": digest,
        "num_timesteps": budget,
        "commit": commit,
    }

    return entry, failure


def code_changes(root, old, new):
    """Python files of src/ and experiments/ changed from `old` to its successor."""

    def git(*arguments):
        return subprocess.run(
            ["git", *arguments], cwd=root, capture_output=True, text=True
        )

    ancestor = git("merge-base", "--is-ancestor", old, new)

    if ancestor.returncode == 1:
        return []

    ancestor.check_returncode()
    changed = git("diff", "--name-only", old, new, "--", "src", "experiments")
    changed.check_returncode()

    return [name for name in changed.stdout.splitlines() if name.endswith(".py")]


def check_repeat(root, mode, group, seed, rerun, commit, code_fix):
    """
    Allow a repeated run only if no earlier attempt has to be recovered.

    Attempts are checked backwards until one that run() started, which has a
    config.json: an empty or skipped number cannot hide an older attempt.
    Returns what config.json of the new run records about this decision.
    """
    models = root / "models" / "e1"
    logs = root / "results" / "e1" / "training"
    manifest = read_manifest(models / f"manifest-{mode}.json")
    reasons = {}
    fix = None

    for attempt in reversed(range(rerun)):
        name = run_name(group, seed, attempt)
        log_directory = logs / name
        recovery_path = log_directory / "recovery.json"

        # A recovered run without a manifest entry is an inconsistent state.
        if file_exists(recovery_path):
            raise FileExistsError(
                f"Rerun refused: {name} has recovery.json but no manifest entry."
            )

        started = file_exists(log_directory / "config.json")
        previous = None
        recoverable = False

        try:
            entry, _ = check_recoverable(models, logs, mode, group, seed, attempt)
            previous = entry["commit"]

            try:
                check_manifest(
                    manifest,
                    f"{group}/seed{seed}",
                    previous,
                    entry["num_timesteps"],
                )
            except RuntimeError as error:
                reasons[name] = f"the manifest rejects it: {error}"
            else:
                recoverable = True
        except NotRecoverable as error:
            reasons[name] = str(error)

        if code_fix is not None and started and fix is None:
            if previous is None:
                previous = read_record(log_directory / "config.json").get("commit")

            if not isinstance(previous, str) or previous == commit:
                raise ValueError("--code-fix needs a HEAD that differs from the run.")

            changed = code_changes(root, previous, commit)

            if not changed:
                raise ValueError(
                    "--code-fix needs a later commit that changes Python code in "
                    "src/ or experiments/."
                )

            fix = {
                "reason": code_fix.strip(),
                "previous_attempt": name,
                "previous_commit": previous,
                "new_commit": commit,
                "changed_files": changed,
            }

        if recoverable:
            if fix is None:
                raise RuntimeError(
                    f"Rerun refused: {name} can be recovered. Use --recover at "
                    f"commit {previous}."
                )

            reasons[name] = "repeated because of a code fix"

        if started:
            break

    if code_fix is not None and fix is None:
        raise ValueError("--code-fix cannot be verified: no earlier run was started.")

    return {"not_recovered": reasons, "code_fix": fix}


def recover(
    root,
    mode,
    group,
    seed,
    *,
    budget=None,
    rerun=0,
    state=e1.git_state,
    approval=None,
):
    """
    Register a finished run whose registration failed. Never trains.

    The current commit must be the one the model was trained at. For the final
    mode the budget must be the approved one. `state` and `approval` exist for
    tests only.
    """
    root = Path(root)

    if mode not in TRAINING_MODES:
        raise ValueError(f"Unknown training mode: {mode}")

    if group not in e1.GROUPS:
        raise ValueError(f"Unknown group: {group}")

    if seed not in e1.MODES[mode][0]:
        raise ValueError(f"Seed {seed} is not approved for mode '{mode}'.")

    if rerun < 0:
        raise ValueError("The rerun number cannot be negative.")

    budget = e1.required_budget(mode, budget)
    commit, changes = state(root)

    if changes:
        raise RuntimeError("Working tree is not clean:\n" + changes)

    if mode == "final":
        (approval or e1_budget.require_approved_budget)(root, budget)

    with run_lock(root, group, seed):
        return recover_locked(root, mode, group, seed, budget, rerun, commit)


def recover_locked(root, mode, group, seed, budget, rerun, commit):
    """The part of recover() that needs the run lock."""
    models = root / "models" / "e1"
    logs = root / "results" / "e1" / "training"
    name = run_name(group, seed, rerun)
    log_directory = logs / name
    later = run_name(group, seed, rerun + 1)

    def refuse_later_attempt():
        # Choosing between two attempts of one seed would be model selection.
        if (models / later).exists() or (logs / later).exists():
            raise RuntimeError(f"Recovery refused: a later attempt exists: {later}")

    refuse_later_attempt()

    entry, failure = check_recoverable(
        models, logs, mode, group, seed, rerun, commit=commit, budget=budget
    )
    path = models / entry["path"]
    recovery_path = log_directory / "recovery.json"
    manifest_path = models / f"manifest-{mode}.json"
    key = f"{group}/seed{seed}"
    registered = read_manifest(manifest_path).get(key, {})
    recovered_at = registered.get("recovered_at")

    # An earlier recovery added this exact entry but failed to write its record.
    if recovered_at is None or registered != {**entry, "recovered_at": recovered_at}:
        recovered_at = now()
        register(
            manifest_path,
            key,
            {**entry, "recovered_at": recovered_at},
            precondition=refuse_later_attempt,
        )

    write_new_json(
        recovery_path,
        {
            **entry,
            "recovered_at": recovered_at,
            "mode": mode,
            "failed_at": failure.get("failed_at"),
        },
    )

    return path


def train(model_directory, log_directory, env_class, seed, budget):
    """Train one model from scratch, save it and check its step counter."""
    env = Monitor(
        env_class(asteroid_count=e1.ASTEROID_COUNT),
        filename=str(log_directory / "monitor.csv"),
        info_keywords=OUTCOME_KEYS,
    )

    try:
        model = PPO(
            "MlpPolicy",
            env,
            seed=seed,
            device=DEVICE,
            verbose=1,
            **HYPERPARAMETERS,
        )
        model.set_logger(configure(str(log_directory), ["stdout", "csv"]))

        try:
            model.learn(
                total_timesteps=budget,
                callback=CheckpointCallback(
                    save_freq=CHECKPOINT_EVERY,
                    save_path=str(model_directory / "checkpoints"),
                    name_prefix="checkpoint",
                ),
            )
            # The metrics of the last update are not dumped by learn().
            model.logger.dump(step=model.num_timesteps)
        finally:
            model.logger.close()

        if model.num_timesteps != budget:
            raise RuntimeError(
                f"Trained {model.num_timesteps} steps instead of {budget}."
            )

        path = model_directory / "model.zip"
        model.save(path)
    finally:
        env.close()

    if saved_timesteps(path) != budget:
        raise RuntimeError(f"The saved step counter differs from {budget}: {path}")

    return path


def run(
    root,
    mode,
    group,
    seed,
    *,
    budget=None,
    rerun=0,
    code_fix=None,
    state=e1.git_state,
    approval=None,
):
    """
    Train one run of a mode and register its model.

    The final mode needs the budget approved from the pilot results and the
    pilot-repeat mode needs a pilot that did not pass
    (galactica.evaluation.e1_budget). `state` and `approval` exist for tests
    only.
    """
    root = Path(root)

    if mode not in TRAINING_MODES:
        raise ValueError(f"Unknown training mode: {mode}")

    if group not in e1.GROUPS:
        raise ValueError(f"Unknown group: {group}")

    seeds = e1.MODES[mode][0]

    if seed not in seeds:
        raise ValueError(f"Seed {seed} is not approved for mode '{mode}': {seeds}")

    if rerun < 0:
        raise ValueError("The rerun number cannot be negative.")

    if code_fix is not None and (not rerun or not code_fix.strip()):
        raise ValueError("--code-fix needs a rerun and a non-empty reason.")

    budget = e1.required_budget(mode, budget)
    commit, changes = state(root)

    if changes:
        raise RuntimeError("Working tree is not clean:\n" + changes)

    if mode in e1_budget.GATED_MODES:
        (approval or e1_budget.gate_for(mode))(root, budget)

    with run_lock(root, group, seed):
        return run_locked(
            root, mode, group, seed, budget, rerun, commit, code_fix, state
        )


def run_locked(root, mode, group, seed, budget, rerun, commit, code_fix, state):
    """The part of run() that needs the run lock."""
    models = root / "models" / "e1"
    logs = root / "results" / "e1" / "training"
    manifest_path = models / f"manifest-{mode}.json"
    key = f"{group}/seed{seed}"

    def directories(attempt):
        name = run_name(group, seed, attempt)

        return models / name, logs / name

    # Locking here reports a stale lock before hours of training, not after.
    models.mkdir(parents=True, exist_ok=True)

    with locked(manifest_path):
        check_manifest(read_manifest(manifest_path), key, commit, budget)

    check_rerun(directories, rerun)
    model_directory, log_directory = directories(rerun)

    for directory in (model_directory, log_directory):
        if directory.exists():
            raise FileExistsError(f"Run directory already exists: {directory}")

    relative = f"{run_name(group, seed, rerun)}/model.zip"
    # Refuses links that would lead the model outside its directory.
    e1.manifest_model_path(models, group, seed, relative)
    repeat = (
        check_repeat(root, mode, group, seed, rerun, commit, code_fix)
        if rerun
        else None
    )

    model_directory.mkdir(parents=True)
    log_directory.mkdir(parents=True)

    env_class = e1.GROUPS[group]
    config = {
        "mode": mode,
        "group": group,
        "seed": seed,
        "rerun": rerun,
        "previous_attempt": run_name(group, seed, rerun - 1) if rerun else None,
        "repeat": repeat,
        "training_budget": budget,
        "environment": env_class.__name__,
        "environment_arguments": {"asteroid_count": e1.ASTEROID_COUNT},
        "policy": "MlpPolicy",
        "hyperparameters": HYPERPARAMETERS,
        "n_envs": 1,
        "device": DEVICE,
        "source_model": None,
        "checkpoint_every": CHECKPOINT_EVERY,
        "commit": commit,
        "clean_tree": True,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "libraries": {
            name: version(name)
            for name in ("stable-baselines3", "torch", "numpy", "gymnasium")
        },
        "started_at": now(),
    }

    stage = "training"
    end_state = {}

    try:
        write_new_json(log_directory / "config.json", config)
        path = train(model_directory, log_directory, env_class, seed, budget)
        entry = {
            "path": relative,
            "sha256": e1.sha256(path),
            "num_timesteps": budget,
            "commit": commit,
        }
        stage = "provenance"
        final_commit, final_changes = state(root)
        end_state = {
            "commit_at_end": final_commit,
            "clean_tree_at_end": not final_changes,
            "changes_at_end": final_changes,
        }
        # Written before the check, so a refused model keeps its SHA-256.
        write_new_json(
            log_directory / "run.json",
            {**entry, "finished_at": now(), **end_state},
        )
        check_provenance(commit, final_commit, final_changes)
        stage = "registration"
        register(manifest_path, key, entry)
    except BaseException:
        # Interrupted and failed runs are kept and recorded.
        write_new_json(
            log_directory / "failure.json",
            {
                "failed_at": now(),
                "stage": stage,
                "commit_at_start": commit,
                "clean_tree_at_start": True,
                **end_state,
                "traceback": traceback.format_exc(),
            },
        )
        raise

    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train one E1 model from scratch. Starts real training."
    )
    parser.add_argument("mode", choices=TRAINING_MODES)
    parser.add_argument("--group", choices=e1.GROUPS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--budget",
        type=int,
        help="training steps; required for the final mode only",
    )
    parser.add_argument(
        "--rerun",
        type=int,
        default=0,
        help="number of a repeated run after a failure",
    )
    parser.add_argument(
        "--recover",
        action="store_true",
        help="register a trained run after a manifest error; never trains",
    )
    parser.add_argument(
        "--code-fix",
        help="reason to repeat a run after a commit that fixed the code",
    )
    arguments = parser.parse_args(argv)

    if arguments.recover and arguments.code_fix is not None:
        parser.error("--code-fix cannot be used with --recover")

    extra = {}

    if arguments.code_fix is not None:
        extra["code_fix"] = arguments.code_fix

    root = Path(__file__).resolve().parents[1]

    action = recover if arguments.recover else run
    path = action(
        root,
        arguments.mode,
        arguments.group,
        arguments.seed,
        budget=arguments.budget,
        rerun=arguments.rerun,
        **extra,
    )
    done = "Model registered:" if arguments.recover else "Model saved to:"
    print(done, path)


if __name__ == "__main__":
    main()
