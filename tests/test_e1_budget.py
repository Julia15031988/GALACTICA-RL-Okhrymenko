"""Tests of the E1 final budget gate. No model is trained or evaluated.

The pilot evidence is synthetic and lives in tmp_path: tiny untrained PPO models
with a set step counter, a manifest and hand-made evaluation CSV files.
"""

import contextlib
import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from stable_baselines3 import PPO

from experiments import train_e1
from galactica.evaluation import e1_budget
from galactica.evaluation import e1_evaluation as e1

BASE = 501_760
DOUBLED = 1_003_520
N = 500
RECORD = e1_budget.APPROVAL_PATH
PASS, FAIL = 400, 399  # of 500 clear scenarios: exactly 80% and just below
EPISODE_COLUMNS = (
    "model group training_seed condition scenario_seed blocked outcome steps "
    "fuel_used min_clearance clipped_vx clipped_vy"
).split()
SUMMARY_COLUMNS = (
    "model group training_seed condition n_all n_clear success_clear"
).split()


@pytest.fixture(autouse=True)
def forbid_training(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("PPO.learn was reached.")

    monkeypatch.setattr(PPO, "learn", forbidden)


@pytest.fixture(scope="module")
def blobs(tmp_path_factory):
    """Bytes of tiny untrained models per (group, budget); saved only once."""
    directory = tmp_path_factory.mktemp("blobs")
    result = {}

    for budget in (BASE, DOUBLED):
        for group, env_class in e1.GROUPS.items():
            model = PPO("MlpPolicy", env_class(asteroid_count=3), seed=1, device="cpu")
            model.num_timesteps = budget
            path = directory / f"{group}-{budget}.zip"
            model.save(path)
            result[group, budget] = path.read_bytes()

    return result


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_pilot(root, blobs, mode, successes, n_clear=N):
    """Write the manifest, models and evaluation files of one pilot mode."""
    seed = e1.MODES[mode][0][0]
    budget = e1.PILOT_BUDGETS[mode]
    models = root / "models" / "e1"
    output = root / "results" / "e1" / "evaluation" / mode
    output.mkdir(parents=True)
    manifest, episodes, summary = {}, [], []

    for group in e1.GROUPS:
        relative = f"{group}/seed{seed}/model.zip"
        (models / relative).parent.mkdir(parents=True)
        (models / relative).write_bytes(blobs[group, budget])
        manifest[f"{group}/seed{seed}"] = {
            "path": relative,
            "sha256": e1.sha256(models / relative),
            "num_timesteps": budget,
        }
        label = f"{group}-seed{seed}"

        for condition in ("intact", "ablated", "reference"):
            for index, scenario in enumerate(e1.MODES[mode][1]):
                blocked = index >= n_clear
                won = not blocked and index < successes[group]
                outcome = "success" if won else "collision"
                episodes.append(
                    dict.fromkeys(EPISODE_COLUMNS, 0)
                    | {
                        "model": label,
                        "group": group,
                        "training_seed": seed,
                        "condition": condition,
                        "scenario_seed": scenario,
                        "blocked": blocked,
                        "outcome": outcome,
                    }
                )

            rate = 100.0 * successes[group] / n_clear if n_clear else float("nan")
            summary.append(
                {
                    "model": label,
                    "group": group,
                    "training_seed": seed,
                    "condition": condition,
                    "n_all": N,
                    "n_clear": n_clear,
                    "success_clear": rate,
                }
            )

    (models / f"manifest-{mode}.json").write_text(json.dumps(manifest))
    config = {
        "mode": mode,
        "training_budget": budget,
        "commit": "abc123",
        "manifest_sha256": e1.sha256(models / f"manifest-{mode}.json"),
        "models": {
            key: {"path": entry["path"], "sha256": entry["sha256"]}
            for key, entry in manifest.items()
        },
        "scenario_seeds": [70_000, 70_499, N],
    }
    (output / "config.json").write_text(json.dumps(config))
    write_csv(output / "episodes.csv", EPISODE_COLUMNS, episodes)
    write_csv(output / "per_model.csv", SUMMARY_COLUMNS, summary)


def build(root, blobs, pilot=(PASS, PASS), repeat=None, n_clear=N):
    """Pilot evidence with the given clear successes of (v40, v42)."""
    write_pilot(root, blobs, "pilot", dict(zip(e1.GROUPS, pilot, strict=True)), n_clear)

    if repeat is not None:
        write_pilot(
            root, blobs, "pilot-repeat", dict(zip(e1.GROUPS, repeat, strict=True))
        )


def approve(root):
    (root / RECORD).parent.mkdir(parents=True, exist_ok=True)

    return e1_budget.propose(root)


def snapshot(root):
    return sorted(
        (
            path.relative_to(root).as_posix(),
            None if path.is_dir() else path.read_bytes(),
        )
        for path in root.rglob("*")
    )


def assert_blocked(root, budget=None, match=None):
    """The gate refuses, and it leaves the tree exactly as it was."""
    before = snapshot(root)

    with pytest.raises(e1_budget.BudgetBlocked, match=match):
        if budget is None:
            e1_budget.budget_record(root)
        else:
            e1_budget.require_approved_budget(root, budget)

    assert snapshot(root) == before


# Positive cases.


@pytest.mark.parametrize(
    ("pilot", "repeat", "budget"),
    [
        ((PASS, PASS), None, BASE),
        ((N, N), None, BASE),
        ((FAIL, PASS), (PASS, PASS), DOUBLED),
        ((PASS, FAIL), (PASS, PASS), DOUBLED),
        ((FAIL, FAIL), (N, PASS), DOUBLED),
    ],
)
def test_budget_follows_pilot_results(tmp_path, blobs, pilot, repeat, budget):
    build(tmp_path, blobs, pilot, repeat)
    before = snapshot(tmp_path)

    record = e1_budget.budget_record(tmp_path)

    assert record["approved_budget"] == budget
    assert [item["mode"] for item in record["evidence"]] == (
        ["pilot"] if repeat is None else ["pilot", "pilot-repeat"]
    )
    assert e1_budget.budget_record(tmp_path) == record
    assert snapshot(tmp_path) == before


def test_threshold_uses_clear_scenarios_only(tmp_path, blobs):
    # 80 of 100 clear scenarios pass; the 400 blocked ones do not count.
    build(tmp_path, blobs, (80, 80), n_clear=100)

    assert e1_budget.budget_record(tmp_path)["approved_budget"] == BASE


def test_just_below_threshold_with_few_clear_scenarios_fails(tmp_path, blobs):
    build(tmp_path, blobs, (80, 79), n_clear=100)

    assert_blocked(tmp_path, match="repeated pilot")


def test_record_is_written_once_and_accepts_the_right_budget(tmp_path, blobs):
    build(tmp_path, blobs)
    path = approve(tmp_path)
    before = snapshot(tmp_path)

    assert path == tmp_path / RECORD
    e1_budget.require_approved_budget(tmp_path, BASE)
    e1_budget.require_approved_budget(tmp_path, BASE)
    assert snapshot(tmp_path) == before

    with pytest.raises(FileExistsError):
        e1_budget.propose(tmp_path)

    assert snapshot(tmp_path) == before


def test_repeat_record_accepts_only_the_doubled_budget(tmp_path, blobs):
    build(tmp_path, blobs, (FAIL, PASS), (PASS, PASS))
    approve(tmp_path)

    e1_budget.require_approved_budget(tmp_path, DOUBLED)
    assert_blocked(tmp_path, BASE, "not the approved budget")


# Negative cases about the evidence.


def drop(*parts):
    return lambda root: (root.joinpath(*parts)).unlink()


def edit_summary(change):
    def edit(root):
        path = root / "results/e1/evaluation/pilot/per_model.csv"
        rows = read_rows(path)
        change(rows)
        write_csv(path, SUMMARY_COLUMNS, rows)

    return edit


def edit_episodes(change):
    def edit(root):
        path = root / "results/e1/evaluation/pilot/episodes.csv"
        rows = read_rows(path)
        change(rows)
        write_csv(path, EPISODE_COLUMNS, rows)

    return edit


def edit_json(relative, change):
    def edit(root):
        path = root / relative
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data))

    return edit


def only_v40(rows):
    return [row for row in rows if row["group"] == "v40"]


def intact(rows, group="v40"):
    return [r for r in rows if r["group"] == group and r["condition"] == "intact"]


def replace_text(relative, old, new):
    def edit(root):
        path = root / relative
        path.write_text(path.read_text().replace(old, new, 1))

    return edit


EVALUATION = "results/e1/evaluation/pilot"
MANIFEST = "models/e1/manifest-pilot.json"
MODEL = "models/e1/v40/seed999/model.zip"


def rewrite_manifest(change):
    return edit_json(MANIFEST, change)


def damage_per_model(rows):
    rows[0]["success_clear"] = "nan"


def drop_group(rows):
    rows[:] = [row for row in rows if row["group"] != "v42"]


def duplicate_seed(rows):
    intact(rows)[1]["scenario_seed"] = intact(rows)[0]["scenario_seed"]


def keep_three(rows):
    rows[:] = [
        r for r in rows if r["group"] == "v42" or int(r["scenario_seed"]) < 70_003
    ]


def shift_seed(rows):
    intact(rows)[0]["scenario_seed"] = "60000"


def remove_all_clear(rows):
    for row in intact(rows):
        row["blocked"] = "True"


def mark_clear_summary(rows):
    for row in rows:
        row["n_clear"] = "0"
        row["success_clear"] = "nan"


BROKEN_EVIDENCE = {
    "no manifest": drop("models", "e1", "manifest-pilot.json"),
    "no config": drop(EVALUATION, "config.json"),
    "no episodes": drop(EVALUATION, "episodes.csv"),
    "no per_model": drop(EVALUATION, "per_model.csv"),
    "no model": drop(MODEL),
    "model changed": lambda root: (root / MODEL).write_bytes(b"other"),
    "manifest has no v42": rewrite_manifest(lambda m: m.pop("v42/seed999")),
    "manifest steps wrong": rewrite_manifest(
        lambda m: m["v40/seed999"].update(num_timesteps=DOUBLED)
    ),
    "manifest steps float": rewrite_manifest(
        lambda m: m["v40/seed999"].update(num_timesteps=float(BASE))
    ),
    "manifest steps missing": rewrite_manifest(
        lambda m: m["v40/seed999"].pop("num_timesteps")
    ),
    "manifest path outside": rewrite_manifest(
        lambda m: m["v40/seed999"].update(path="../v40/seed999/model.zip")
    ),
    "manifest damaged": lambda root: (root / MANIFEST).write_text("{"),
    "manifest nan": replace_text(MANIFEST, f"{BASE}", "NaN"),
    "manifest duplicate key": lambda root: (root / MANIFEST).write_text(
        '{"v40/seed999": {}, "v40/seed999": {}}'
    ),
    "manifest not an object": lambda root: (root / MANIFEST).write_text("[]"),
    "config wrong mode": edit_json(
        f"{EVALUATION}/config.json", lambda c: c.update(mode="final")
    ),
    "config wrong budget": edit_json(
        f"{EVALUATION}/config.json", lambda c: c.update(training_budget=DOUBLED)
    ),
    "config wrong seeds": edit_json(
        f"{EVALUATION}/config.json", lambda c: c.update(scenario_seeds=[0, 499, N])
    ),
    "config bool budget": edit_json(
        f"{EVALUATION}/config.json", lambda c: c.update(training_budget=True)
    ),
    "config models differ": edit_json(
        f"{EVALUATION}/config.json",
        lambda c: c["models"]["v40/seed999"].update(sha256="0" * 64),
    ),
    "config models missing": edit_json(
        f"{EVALUATION}/config.json", lambda c: c.pop("models")
    ),
    "config manifest hash differs": edit_json(
        f"{EVALUATION}/config.json", lambda c: c.update(manifest_sha256="0" * 64)
    ),
    "config damaged": lambda root: (root / EVALUATION / "config.json").write_text("x"),
    "per_model nan": edit_summary(damage_per_model),
    "per_model differs": edit_summary(
        lambda rows: rows[0].update(success_clear="100.0")
    ),
    "per_model n_clear differs": edit_summary(
        lambda rows: rows[0].update(n_clear="499")
    ),
    "per_model group missing": edit_summary(drop_group),
    "per_model duplicate intact": edit_summary(lambda rows: rows.append(rows[0])),
    "episodes group missing": edit_episodes(drop_group),
    "episodes duplicate seed": edit_episodes(duplicate_seed),
    "episodes 3 episodes": edit_episodes(keep_three),
    "episodes wrong seed": edit_episodes(shift_seed),
    "episodes bad outcome": edit_episodes(
        lambda rows: intact(rows)[0].update(outcome="landed")
    ),
    "episodes bad blocked": edit_episodes(
        lambda rows: intact(rows)[0].update(blocked="yes")
    ),
    "episodes no clear scenario": edit_episodes(remove_all_clear),
}


@pytest.mark.parametrize("damage", BROKEN_EVIDENCE.values(), ids=BROKEN_EVIDENCE)
def test_damaged_pilot_evidence_blocks(tmp_path, blobs, damage):
    build(tmp_path, blobs)
    damage(tmp_path)

    assert_blocked(tmp_path)
    assert_blocked(tmp_path, BASE)


def test_no_clear_scenario_blocks_even_with_consistent_summary(tmp_path, blobs):
    build(tmp_path, blobs, n_clear=0)

    assert_blocked(tmp_path, match="no clear scenarios")


def test_missing_evidence_directory_blocks(tmp_path):
    assert_blocked(tmp_path)
    assert_blocked(tmp_path, BASE)


def test_missing_evaluation_directory_blocks(tmp_path, blobs):
    build(tmp_path, blobs)
    for name in e1_budget.EVALUATION_FILES:
        (tmp_path / EVALUATION / name).unlink()
    (tmp_path / EVALUATION).rmdir()

    assert_blocked(tmp_path)


@pytest.mark.parametrize("failing", [(0,), (1,)])
def test_technical_failure_never_doubles_the_budget(tmp_path, blobs, failing):
    # A damaged pilot of one group must not look like "the pilot failed".
    build(tmp_path, blobs, (FAIL, PASS), (PASS, PASS))
    edit_summary(drop_group)(tmp_path)

    with pytest.raises(e1_budget.BudgetBlocked, match="damaged or contradictory"):
        e1_budget.budget_record(tmp_path)


# Negative cases about the repeated pilot.


def test_only_the_repeat_exists_blocks(tmp_path, blobs):
    write_pilot(tmp_path, blobs, "pilot-repeat", {"v40": PASS, "v42": PASS})

    assert_blocked(tmp_path)


@pytest.mark.parametrize("pilot", [(FAIL, PASS), (FAIL, FAIL)])
def test_failed_pilot_without_repeat_blocks(tmp_path, blobs, pilot):
    build(tmp_path, blobs, pilot)

    assert_blocked(tmp_path, match="repeated pilot")


@pytest.mark.parametrize("repeat", [(FAIL, PASS), (PASS, FAIL), (FAIL, FAIL)])
def test_failed_repeat_blocks(tmp_path, blobs, repeat):
    build(tmp_path, blobs, (FAIL, FAIL), repeat)

    assert_blocked(tmp_path, match="failed too")


def test_failed_pilot_with_damaged_repeat_blocks(tmp_path, blobs):
    build(tmp_path, blobs, (FAIL, PASS), (PASS, PASS))
    (tmp_path / "results/e1/evaluation/pilot-repeat/per_model.csv").unlink()

    assert_blocked(tmp_path)


TRACES = {
    "manifest": ("models/e1/manifest-pilot-repeat.json", "file"),
    "evaluation": ("results/e1/evaluation/pilot-repeat", "dir"),
    "model": ("models/e1/v40/seed998", "dir"),
    "log": ("results/e1/training/v42/seed998", "dir"),
}


@pytest.mark.parametrize("trace", TRACES.values(), ids=TRACES)
def test_passed_pilot_with_repeat_traces_blocks(tmp_path, blobs, trace):
    build(tmp_path, blobs)
    relative, kind = trace
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir() if kind == "dir" else path.write_text("{}")

    assert_blocked(tmp_path, match="must not exist")


# Negative cases about the approval record.


def test_missing_record_blocks(tmp_path, blobs):
    build(tmp_path, blobs)

    assert_blocked(tmp_path, BASE, "missing or damaged")


@pytest.mark.parametrize("content", ["", "{", "[]", '{"schema": NaN}'])
def test_damaged_record_blocks(tmp_path, blobs, content):
    build(tmp_path, blobs)
    approve(tmp_path)
    (tmp_path / RECORD).write_text(content)

    assert_blocked(tmp_path, BASE)


def edit_record(change):
    def edit(root):
        edit_json(RECORD.as_posix(), change)(root)

    return edit


RECORD_EDITS = {
    "budget doubled": lambda r: r.update(approved_budget=DOUBLED),
    "extra key": lambda r: r.update(note="ok"),
    "schema": lambda r: r.update(schema="e1-final-budget/2"),
    "evidence hash": lambda r: r["evidence"][0]["files"].update(
        **{"per_model.csv": "0" * 64}
    ),
    "evidence passed": lambda r: r["evidence"][0].update(passed=False),
    "evidence removed": lambda r: r["evidence"].clear(),
}


@pytest.mark.parametrize("change", RECORD_EDITS.values(), ids=RECORD_EDITS)
def test_edited_record_blocks(tmp_path, blobs, change):
    build(tmp_path, blobs)
    approve(tmp_path)
    edit_record(change)(tmp_path)

    assert_blocked(tmp_path, BASE, "does not match")


@pytest.mark.parametrize("name", ["per_model.csv", "episodes.csv", "config.json"])
def test_changed_evaluation_file_makes_record_stale(tmp_path, blobs, name):
    build(tmp_path, blobs)
    approve(tmp_path)
    path = tmp_path / EVALUATION / name
    path.write_bytes(path.read_bytes() + b"\n")  # still parses, but another hash

    assert_blocked(tmp_path, BASE, "does not match")


def test_changed_manifest_or_model_makes_record_stale(tmp_path, blobs):
    build(tmp_path, blobs)
    approve(tmp_path)
    path = tmp_path / MANIFEST
    path.write_text(path.read_text() + "\n")

    # The evaluation recorded the old manifest hash, so the evidence is refused.
    assert_blocked(tmp_path, BASE, "differ from the manifest")


def test_record_of_a_pass_does_not_survive_a_later_repeat_trace(tmp_path, blobs):
    build(tmp_path, blobs)
    approve(tmp_path)
    (tmp_path / "models/e1/manifest-pilot-repeat.json").write_text("{}")

    assert_blocked(tmp_path, BASE, "must not exist")


@pytest.mark.parametrize(
    "budget", [DOUBLED, 0, None, float(BASE), True, str(BASE), BASE - 1]
)
def test_other_budget_than_approved_blocks(tmp_path, blobs, budget):
    build(tmp_path, blobs)
    approve(tmp_path)

    before = snapshot(tmp_path)
    with pytest.raises(e1_budget.BudgetBlocked):
        e1_budget.require_approved_budget(tmp_path, budget)
    assert snapshot(tmp_path) == before


def test_unrelated_record_for_failed_pilot_cannot_approve(tmp_path, blobs):
    build(tmp_path, blobs, (FAIL, PASS))
    (tmp_path / RECORD).parent.mkdir(parents=True)
    (tmp_path / RECORD).write_text(
        json.dumps(
            {"schema": e1_budget.SCHEMA, "approved_budget": BASE, "evidence": []}
        )
    )

    assert_blocked(tmp_path, BASE, "repeated pilot")


# Integration with the callers.


def approved(calls, error=None):
    def approval(root, budget):
        calls.append((root, budget))

        if error is not None:
            raise error

    return approval


@pytest.fixture
def no_lock(monkeypatch):
    """Fail if the run lock (kernel32) is touched."""
    loads = []
    monkeypatch.setattr(train_e1, "load_kernel32", lambda: loads.append(1))

    return loads


def clean(_root):
    return "abc123", ""


@pytest.mark.parametrize("action", ["run", "recover"])
def test_final_training_without_record_is_blocked_first(
    tmp_path, monkeypatch, no_lock, action
):
    monkeypatch.setattr(train_e1, "train", lambda *a, **k: pytest.fail("trained"))
    before = snapshot(tmp_path)

    with pytest.raises(e1_budget.BudgetBlocked):
        getattr(train_e1, action)(
            tmp_path, "final", "v40", 100, budget=BASE, state=clean
        )

    assert snapshot(tmp_path) == before
    assert no_lock == []


@pytest.mark.parametrize("action", ["run", "recover"])
def test_final_training_calls_the_gate_with_root_and_budget(
    tmp_path, monkeypatch, no_lock, action
):
    calls = []
    stop = RuntimeError("stop after the gate")

    with pytest.raises(RuntimeError, match="stop after the gate"):
        getattr(train_e1, action)(
            tmp_path,
            "final",
            "v40",
            100,
            budget=DOUBLED,
            state=clean,
            approval=approved(calls, stop),
        )

    assert calls == [(tmp_path, DOUBLED)]
    assert no_lock == []


@pytest.mark.parametrize(
    ("action", "mode", "seed"),
    [
        ("run", "pilot", 999),
        ("recover", "pilot", 999),
        ("recover", "pilot-repeat", 998),
    ],
)
def test_training_never_calls_a_gate_where_none_applies(
    tmp_path, monkeypatch, action, mode, seed
):
    calls = []
    monkeypatch.setattr(train_e1, "train", lambda *a, **k: pytest.fail("trained"))

    # The request fails later for its own reasons; only the gate matters here.
    with contextlib.suppress(BaseException):
        getattr(train_e1, action)(
            tmp_path,
            mode,
            "v40",
            seed,
            state=clean,
            approval=approved(calls),
        )

    assert calls == []


def test_final_evaluation_without_record_is_blocked_before_results(tmp_path, blobs):
    build(tmp_path, blobs)
    before = snapshot(tmp_path)

    with pytest.raises(e1_budget.BudgetBlocked):
        e1.run(tmp_path, "final", budget=BASE, state=clean)

    assert snapshot(tmp_path) == before
    assert not (tmp_path / "results/e1/evaluation/final").exists()


def test_final_evaluation_calls_the_gate_with_root_and_budget(tmp_path):
    calls = []

    with pytest.raises(Exception) as caught:
        e1.run(
            tmp_path,
            "final",
            budget=DOUBLED,
            state=clean,
            approval=approved(calls, RuntimeError("stop")),
        )

    assert str(caught.value) == "stop"
    assert calls == [(tmp_path, DOUBLED)]


def test_pilot_evaluation_never_calls_the_gate(tmp_path):
    calls = []

    with pytest.raises(OSError):  # no models: fails after the (skipped) gate
        e1.run(tmp_path, "pilot", state=clean, approval=approved(calls))

    assert calls == []


# The repeated pilot is allowed only after a valid pilot that did not pass.


def test_repeated_pilot_is_allowed_after_a_failed_pilot(tmp_path, blobs):
    build(tmp_path, blobs, pilot=(FAIL, PASS))

    e1_budget.require_failed_pilot(tmp_path)


def test_repeated_pilot_is_refused_after_a_passed_pilot(tmp_path, blobs):
    build(tmp_path, blobs)

    with pytest.raises(e1_budget.BudgetBlocked, match="pilot passed"):
        e1_budget.require_failed_pilot(tmp_path)


def test_repeated_pilot_is_refused_without_a_pilot(tmp_path):
    with pytest.raises(e1_budget.BudgetBlocked):
        e1_budget.require_failed_pilot(tmp_path)


@pytest.mark.parametrize("damage", BROKEN_EVIDENCE.values(), ids=BROKEN_EVIDENCE)
def test_repeated_pilot_is_refused_when_the_pilot_evidence_is_damaged(
    tmp_path, blobs, damage
):
    build(tmp_path, blobs, pilot=(FAIL, PASS))
    damage(tmp_path)
    before = snapshot(tmp_path)

    with pytest.raises(e1_budget.BudgetBlocked):
        e1_budget.require_failed_pilot(tmp_path)

    assert snapshot(tmp_path) == before


def test_repeated_pilot_training_is_refused_before_anything_is_created(
    tmp_path, blobs, monkeypatch, no_lock
):
    build(tmp_path, blobs)
    monkeypatch.setattr(train_e1, "train", lambda *a, **k: pytest.fail("trained"))
    before = snapshot(tmp_path)

    with pytest.raises(e1_budget.BudgetBlocked):
        train_e1.run(tmp_path, "pilot-repeat", "v40", 998, state=clean)

    assert snapshot(tmp_path) == before
    assert no_lock == []


def test_repeated_pilot_training_calls_the_gate_with_root_and_budget(tmp_path, no_lock):
    calls = []

    with pytest.raises(RuntimeError, match="stop"):
        train_e1.run(
            tmp_path,
            "pilot-repeat",
            "v40",
            998,
            state=clean,
            approval=approved(calls, RuntimeError("stop")),
        )

    assert calls == [(tmp_path, DOUBLED)]
    assert no_lock == []


def test_repeated_pilot_evaluation_is_refused_before_results(tmp_path, blobs):
    build(tmp_path, blobs)
    before = snapshot(tmp_path)

    with pytest.raises(e1_budget.BudgetBlocked):
        e1.run(tmp_path, "pilot-repeat", state=clean)

    assert snapshot(tmp_path) == before


def test_repeated_pilot_evaluation_calls_the_gate_with_root_and_budget(tmp_path):
    calls = []

    with pytest.raises(RuntimeError, match="stop"):
        e1.run(
            tmp_path,
            "pilot-repeat",
            state=clean,
            approval=approved(calls, RuntimeError("stop")),
        )

    assert calls == [(tmp_path, DOUBLED)]


def test_new_approval_record_is_visible_to_git(tmp_path):
    """The record must show up as untracked, not vanish through .gitignore."""
    repository = Path(__file__).resolve().parents[1]
    shutil.copy(repository / ".gitignore", tmp_path / ".gitignore")
    path = tmp_path / RECORD
    path.parent.mkdir(parents=True)
    path.write_text("{}")

    def git(*arguments):
        return subprocess.run(
            ["git", *arguments], cwd=tmp_path, capture_output=True, text=True
        )

    if git("init").returncode != 0:
        pytest.skip("git is not available")

    status = git("status", "--porcelain", "--untracked-files=all").stdout

    assert f"?? {RECORD.as_posix()}" in status
    assert git("check-ignore", RECORD.as_posix()).returncode == 1


def test_real_evaluation_output_is_accepted_by_the_gate(tmp_path, blobs, monkeypatch):
    """Format guard: the files written by e1.run are what the gate reads."""
    seed = 999
    directory = tmp_path / "models" / "e1"
    manifest = {}

    for group in e1.GROUPS:
        relative = f"{group}/seed{seed}/model.zip"
        (directory / relative).parent.mkdir(parents=True)
        (directory / relative).write_bytes(blobs[group, BASE])
        manifest[f"{group}/seed{seed}"] = {
            "path": relative,
            "sha256": e1.sha256(directory / relative),
            "num_timesteps": BASE,
        }

    (directory / "manifest-pilot.json").write_text(json.dumps(manifest))

    def fake_episode(_env, _policy, scenario_seed):
        blocked = scenario_seed % 4 == 0

        return {
            "scenario_seed": scenario_seed,
            "blocked": blocked,
            "outcome": "collision" if blocked else "success",
            "steps": 10,
            "fuel_used": 1.0,
            "min_clearance": 1.0,
            "clipped_vx": None,
            "clipped_vy": None,
        }

    monkeypatch.setattr(e1, "run_episode", fake_episode)
    e1.run(tmp_path, "pilot", state=clean)

    evidence = e1_budget.pilot_evidence(tmp_path, "pilot")

    assert evidence["passed"]
    assert evidence["clear"]["v40"] == {"successes": 375, "n": 375, "passed": True}
    assert e1_budget.budget_record(tmp_path)["approved_budget"] == BASE
