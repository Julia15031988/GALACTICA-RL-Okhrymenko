# E1: unfinished tasks

Gaps between the [E1 protocol](e1-v40-vs-v42-protocol.md) and the evaluation
pipeline, found on 2026-12-09. The decision rules are implemented; these items
are not.

| # | Protocol requirement | Current state | Needed before |
|---|---|---|---|
| 3 | intervals for secondary metrics (section 7) | policy standard deviation is only in `config.json`, without an interval | final evaluation |
| 4 | all 10 values are plotted (section 7) | no plot is produced | experiment record |
| 5 | verify the 32 existing model checksums; keep configs, manifests and the per-model table in `docs/experiments/e1-data/` (sections 9, 10) | checksums verified by hand before and after the pilot (2026-12-15); tracked copies of the pilot configs, manifest and per-model table are not made yet | experiment record |

## Also open

- The training script is `experiments/train_e1.py`. The pilot was trained and
  evaluated on 2026-12-15 (record: [2026-12-15-e1-pilot.md](2026-12-15-e1-pilot.md)).
  No main run exists.
- A repeated run uses the directory `seed<seed>-rerun<k>`.
- Local backups exist in `E:\GALACTICA_BACKUP\` (three, 2026-12-15), but `E:` is a
  partition of the same SSD. The independent backup of protocol section 10 is **not
  fulfilled**; the deviation is approved for the pilot only (protocol section 12) and
  the independent copy must exist before the final series.

## Registration recovery

Implemented in `experiments/train_e1.py`. `--recover` registers a finished model
whose registration failed (`failure.json` has stage `registration`). It does not
repeat the training.

- Tests R1-R11 pass. They replace `PPO.learn` with a mock.
- The normal registration worked in both real pilot runs; the recovery path itself
  was not exercised on a real run.
- It needs the training commit and a clean working tree.

## Training run lock

`run()` and `recover()` hold a Windows named mutex per group and seed, whatever
the rerun number. It works on one computer only; other platforms are refused.
Both real pilot trainings held it without error; contention between two real
runs was not exercised.

## Recoverable run protection

`--rerun` is refused while an earlier attempt can be recovered or its state is
unknown; `--code-fix` is the only exception (protocol section 9, "Repeating a
run").

- `tests/test_e1_training.py` has 204 passing tests (2026-12-13, checkpoint
  tests excluded). Access errors are simulated, and a full `run()` with a real
  Git repository is not tested. The repeat and code-fix paths were not exercised
  on a real run.
- Not enforced by the script: the written justification of a code fix, rejection
  of cosmetic changes, and stopping a series after a defect.
- No procedure exists for continuing a stopped series; it needs a separate
  approval.
- Accepted limitation: a `rerun<k+1>` directory without `config.json` blocks
  recovery of attempt `k`.

## Final budget validation

Implemented in `src/galactica/evaluation/e1_budget.py`; rules in protocol
sections 4 and 9. Verified on the real pilot results (2026-12-15): both groups
passed, the approval record for 501 760 steps was created and checked with the
gate.

- `final`: `train_e1.py` (`run`, `recover`, `--rerun`) and `evaluate_e1.py` check
  the committed approval record before the run lock and before any file is
  written. `pilot-repeat`: training and evaluation need a valid pilot that did
  not pass. Recovery of a trained repeat is not gated.
- `experiments/propose_e1_budget.py` writes
  `docs/experiments/e1-data/e1-final-budget.json` (never overwrites). The
  project owner reviews and commits it after the pilot evaluation and before the
  first main run. The check recomputes it from disk, so editing it changes
  nothing.
- The evaluation `config.json` now records the manifest hash and the path and
  SHA-256 of every model it loaded; the check requires them to equal the
  registered models.
- Technical failure or defective evaluation: the series stops, all artifacts are
  kept and the owner decides separately (protocol section 9). No automatic
  repeat of an evaluation.
- Not enforced: the order of events for traces made without the gate (by
  `--recover` of a repeated pilot or by older code), renamed evaluation
  directories, and a consistent forgery of all pilot files.
- The approval record `docs/experiments/e1-data/e1-final-budget.json` exists and is
  committed. It must stay unchanged; the main series uses 501 760 steps per model.
- Tests: `tests/test_e1_budget.py`. The training and evaluation tests open the
  gates by an autouse fixture, and every test file that can reach training forbids
  `PPO.learn` by an autouse fixture.

## Before the main series

- Independent backup of `models/e1/` and `results/e1/` on another physical device or
  external storage, in a new dated directory, with a SHA-256 check (protocol section 10).
- Items 3 and 4 of the table above (secondary-metric intervals, plot of all values)
  are needed before the final evaluation and the experiment record.
- Separate permission for the main runs (20 models, training seeds 100-109, 501 760
  steps each). All of them must run at one commit with a clean tree.
- Pilot models and results stay excluded from the analysis.
