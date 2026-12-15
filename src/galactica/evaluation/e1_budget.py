"""
Approval of the E1 final training budget. Reads only; never trains.

The budget is not chosen: it follows from the pilot evaluation (protocol
section 4). The pilot passes when `success_clear` of the intact condition is at
least 80% in each group separately.

- both groups pass the pilot: 501 760 steps;
- at least one group fails: the pilot is repeated once (seed 998, 1 003 520
  steps); if both groups pass there, 1 003 520 steps;
- the repeat fails, evidence is missing, damaged or contradictory: no budget.

The approval record `docs/experiments/e1-data/e1-final-budget.json` is created
by `experiments/propose_e1_budget.py` and committed by the project owner. It
binds the decision to the SHA-256 of the pilot manifest, the models and the
evaluation files. The gate recomputes the whole record from the files on disk
and accepts the budget only if the committed record is identical, so editing the
record by hand cannot change the budget. The clean-tree check of the callers
guarantees that the record is committed.

The evaluation writes the manifest hash and the path and SHA-256 of every model it
loaded into its `config.json`. The gate requires them to equal the registered
models, so the evaluated models are identified by the evaluation itself.

The repeated pilot is allowed only after a valid pilot that did not pass
(`require_failed_pilot`). Missing or damaged pilot evidence blocks it as well.
"""

import csv
import json
import os
import zipfile
from pathlib import Path

from galactica.evaluation import e1_evaluation as e1
from galactica.evaluation.e1_statistics import MINIMUM_CLEAR_SUCCESS

SCHEMA = "e1-final-budget/1"
APPROVAL_PATH = Path("docs/experiments/e1-data/e1-final-budget.json")
EVALUATION_FILES = ("config.json", "episodes.csv", "per_model.csv")
OUTCOMES = ("success", "collision", "out_of_bounds", "timeout")
REPEAT_SEED = e1.MODES["pilot-repeat"][0][0]


class BudgetBlocked(RuntimeError):
    """The final budget is not approved; nothing must be trained or evaluated."""


def _no_constant(name):
    raise ValueError(f"{name} is not allowed in JSON")


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]

    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key in JSON")

    return dict(pairs)


def read_json(path):
    """Read a JSON object without NaN, Infinity or duplicate keys."""
    record = json.loads(
        path.read_text("utf-8"),
        parse_constant=_no_constant,
        object_pairs_hook=_no_duplicates,
    )

    if not isinstance(record, dict):
        raise ValueError(f"{path.name} is not a record")

    return record


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def is_int(value):
    return type(value) is int


def model_evidence(directory, group, seed, entry, budget):
    """Check one registered pilot model and return its path and SHA-256."""
    path = e1.manifest_model_path(directory, group, seed, entry["path"])

    if not path.is_file() or e1.sha256(path) != entry["sha256"]:
        raise ValueError(f"The model of {group}/seed{seed} does not match its hash")

    with zipfile.ZipFile(path) as archive:
        saved = json.loads(archive.read("data"))["num_timesteps"]

    if not is_int(entry["num_timesteps"]) or entry["num_timesteps"] != budget:
        raise ValueError(f"The manifest budget of {group}/seed{seed} is not {budget}")

    if saved != budget:
        raise ValueError(
            f"The saved step counter of {group}/seed{seed} is not {budget}"
        )

    return {"path": entry["path"], "sha256": entry["sha256"]}


def clear_success(rows, summary, group, seed, scenario_seeds):
    """Count the successes in clear scenarios of one group; verify the summary."""
    label = f"{group}-seed{seed}"
    mine = [
        row for row in rows if row["model"] == label and row["condition"] == "intact"
    ]

    # A row of this model that names another group or seed is a contradiction.
    if any(row["group"] != group or row["training_seed"] != str(seed) for row in mine):
        raise ValueError(f"{label}: episodes.csv has rows of another group or seed")

    if sorted(int(row["scenario_seed"]) for row in mine) != list(scenario_seeds):
        raise ValueError(f"{label}: the scenario seeds are not the pilot seeds")

    if any(row["blocked"] not in ("True", "False") for row in mine):
        raise ValueError(f"{label}: invalid blocked flag")

    if any(row["outcome"] not in OUTCOMES for row in mine):
        raise ValueError(f"{label}: invalid outcome")

    clear = [row for row in mine if row["blocked"] == "False"]
    successes = sum(row["outcome"] == "success" for row in clear)

    if not clear:
        raise ValueError(f"{label}: no clear scenarios")

    matching = [
        row for row in summary if row["model"] == label and row["condition"] == "intact"
    ]

    if len(matching) != 1:
        raise ValueError(f"{label}: per_model.csv needs exactly one intact row")

    row = matching[0]

    if row["group"] != group or row["training_seed"] != str(seed):
        raise ValueError(f"{label}: per_model.csv names another group or seed")

    if (
        int(row["n_all"]) != len(scenario_seeds)
        or int(row["n_clear"]) != len(clear)
        or float(row["success_clear"]) != 100.0 * successes / len(clear)
    ):
        raise ValueError(f"{label}: per_model.csv differs from episodes.csv")

    return {
        "successes": successes,
        "n": len(clear),
        "passed": 100 * successes >= MINIMUM_CLEAR_SUCCESS * len(clear),
    }


def pilot_evidence(root, mode):
    """Everything the budget decision needs from one pilot mode."""
    seed = e1.MODES[mode][0][0]
    budget = e1.PILOT_BUDGETS[mode]
    scenario_seeds = e1.MODES[mode][1]
    directory = root / "models" / "e1"
    manifest_path = directory / f"manifest-{mode}.json"
    evaluation = root / "results" / "e1" / "evaluation" / mode

    try:
        manifest = read_json(manifest_path)
        models = {}

        for group in e1.GROUPS:
            entry = manifest[f"{group}/seed{seed}"]
            models[group] = model_evidence(directory, group, seed, entry, budget)

        config = read_json(evaluation / "config.json")
        expected = [min(scenario_seeds), max(scenario_seeds), len(scenario_seeds)]

        if (
            config["mode"] != mode
            or not is_int(config["training_budget"])
            or config["training_budget"] != budget
            or config["scenario_seeds"] != expected
            or not all(is_int(value) for value in config["scenario_seeds"])
            or not isinstance(config["commit"], str)
        ):
            raise ValueError("config.json of the evaluation does not match the mode")

        # The evaluation recorded which models it loaded: they must be these.
        manifest_sha256 = e1.sha256(manifest_path)
        recorded = {f"{group}/seed{seed}": models[group] for group in e1.GROUPS}

        if config["models"] != recorded or config["manifest_sha256"] != manifest_sha256:
            raise ValueError(
                "The models recorded by the evaluation differ from the manifest"
            )

        rows = read_csv(evaluation / "episodes.csv")
        summary = read_csv(evaluation / "per_model.csv")
        clear = {
            group: clear_success(rows, summary, group, seed, scenario_seeds)
            for group in e1.GROUPS
        }
        files = {name: e1.sha256(evaluation / name) for name in EVALUATION_FILES}

        return {
            "mode": mode,
            "training_seed": seed,
            "training_budget": budget,
            "evaluation_commit": config["commit"],
            "manifest_sha256": manifest_sha256,
            "models": models,
            "files": files,
            "clear": clear,
            "passed": all(value["passed"] for value in clear.values()),
        }
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        csv.Error,
        zipfile.BadZipFile,
    ) as error:
        raise BudgetBlocked(
            f"The {mode} evidence is missing, damaged or contradictory: {error!r}"
        ) from error


def has_repeat_traces(root):
    """Any trace of the repeated pilot: manifest, evaluation, model or log."""
    models = root / "models" / "e1"
    logs = root / "results" / "e1" / "training"
    evaluation = root / "results" / "e1" / "evaluation" / "pilot-repeat"
    pattern = f"*/seed{REPEAT_SEED}*"

    def present(path):
        # Path.exists() hides some read errors, such as a drive that is not ready.
        try:
            os.stat(path)
        except FileNotFoundError:
            return False

        return True

    try:
        return (
            present(models / "manifest-pilot-repeat.json")
            or present(evaluation)
            or any(models.glob(pattern))
            or any(logs.glob(pattern))
        )
    except OSError as error:
        raise BudgetBlocked(
            f"Cannot tell whether a repeated pilot exists: {error!r}"
        ) from error


def budget_record(root):
    """Decide the final budget from the evidence; the record to be approved."""
    root = Path(root)
    pilot = pilot_evidence(root, "pilot")
    repeated = has_repeat_traces(root)

    if pilot["passed"]:
        if repeated:
            raise BudgetBlocked(
                "The pilot passed, so a repeated pilot must not exist. "
                "Resolve this with the project owner."
            )

        budget, evidence = e1.BASE_BUDGET, [pilot]
    else:
        if not repeated:
            raise BudgetBlocked(
                "The pilot did not reach 80% clear success in both groups: "
                "the repeated pilot (seed 998, doubled budget) is required."
            )

        repeat = pilot_evidence(root, "pilot-repeat")

        if not repeat["passed"]:
            raise BudgetBlocked(
                "The repeated pilot failed too. The experiment stops and the "
                "protocol must be revised."
            )

        budget, evidence = e1.DOUBLED_BUDGET, [pilot, repeat]

    return {"schema": SCHEMA, "approved_budget": budget, "evidence": evidence}


def require_approved_budget(root, budget):
    """Refuse a final budget that the pilot results and the record do not give."""
    root = Path(root)
    record = budget_record(root)
    path = root / APPROVAL_PATH

    try:
        approved = read_json(path)
    except (OSError, ValueError) as error:
        raise BudgetBlocked(
            f"The approval record is missing or damaged ({error!r}). Create it with "
            "experiments/propose_e1_budget.py, review and commit it."
        ) from error

    if approved != record:
        raise BudgetBlocked(
            f"{APPROVAL_PATH} does not match the pilot evidence on disk."
        )

    if not is_int(budget) or budget != record["approved_budget"]:
        raise BudgetBlocked(
            f"Budget {budget!r} is not the approved budget {record['approved_budget']}."
        )


def require_failed_pilot(root, _budget=None):
    """
    Allow the repeated pilot only after a valid pilot that did not pass.

    Uses the same evidence check as the budget decision. Damaged, missing or
    contradictory pilot evidence blocks, so a technical failure never leads to
    a repeated pilot.
    """
    if pilot_evidence(Path(root), "pilot")["passed"]:
        raise BudgetBlocked(
            "The pilot passed: a repeated pilot is not allowed (protocol section 4)."
        )


# Training and evaluation modes that need a check, and the check itself.
GATED_MODES = ("pilot-repeat", "final")


def gate_for(mode):
    """Return the check of a gated mode. Looked up by name when it is called."""
    return require_failed_pilot if mode == "pilot-repeat" else require_approved_budget


def propose(root):
    """Write the approval record for review. Never overwrites."""
    root = Path(root)
    record = budget_record(root)
    path = root / APPROVAL_PATH

    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(record, file, indent=2)
        file.write("\n")

    return path
