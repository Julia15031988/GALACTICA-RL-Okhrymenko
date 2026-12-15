# E1: unfinished tasks

Gaps between the [E1 protocol](e1-v40-vs-v42-protocol.md) and the evaluation
pipeline, found on 2026-12-09. The decision rules are implemented; these items
are not.

| # | Protocol requirement | Current state | Needed before |
|---|---|---|---|
| 3 | intervals for secondary metrics (section 7) | policy standard deviation is only in `config.json`, without an interval | final evaluation |
| 4 | all 10 values are plotted (section 7) | no plot is produced | experiment record |
| 5 | verify the 32 existing model checksums; keep configs, manifests and the per-model table in `docs/experiments/e1-data/` (sections 9, 10) | done by hand | pilot |

## Also open

- The training script is `experiments/train_e1.py`. No training has been run.
- A repeated run uses the directory `seed<seed>-rerun<k>`.
- Backup locations are not chosen (protocol section 10).

## Registration recovery

Implemented in `experiments/train_e1.py`. `--recover` registers a finished model
whose registration failed (`failure.json` has stage `registration`). It does not
repeat the training.

- Tests R1-R11 pass. They replace `PPO.learn` with a mock.
- Not yet verified on a real training run.
- It needs the training commit and a clean working tree.

## Training run lock

`run()` and `recover()` hold a Windows named mutex per group and seed, whatever
the rerun number. It works on one computer only; other platforms are refused.
Not yet verified on a real training run.

## Recoverable run protection

`--rerun` is refused while an earlier attempt can be recovered or its state is
unknown; `--code-fix` is the only exception (protocol section 9, "Repeating a
run").

- `tests/test_e1_training.py` has 204 passing tests (2026-12-13, checkpoint
  tests excluded). Access errors are simulated, and a full `run()` with a real
  Git repository is not tested. Not yet verified on a real training run.
- Not enforced by the script: the written justification of a code fix, rejection
  of cosmetic changes, and stopping a series after a defect.
- No procedure exists for continuing a stopped series; it needs a separate
  approval.
- Accepted limitation: a `rerun<k+1>` directory without `config.json` blocks
  recovery of attempt `k`.

## Final budget validation

Implemented in `src/galactica/evaluation/e1_budget.py`; rules in protocol
sections 4 and 9. Not yet verified on real pilot results.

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
- The approval record does not exist yet. It cannot be created before the pilot.
- Tests: `tests/test_e1_budget.py`. The training and evaluation tests open the
  gates by an autouse fixture, and every test file that can reach training forbids
  `PPO.learn` by an autouse fixture.
