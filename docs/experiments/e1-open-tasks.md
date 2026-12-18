# E1: unfinished tasks

Gaps between the [E1 protocol](e1-v40-vs-v42-protocol.md) and the evaluation
pipeline, found on 2026-12-09. The decision rules are implemented; these items
are not.

| # | Protocol requirement | Current state | Needed before |
|---|---|---|---|
| 3 | intervals for secondary metrics (section 7) | policy standard deviation is only in `config.json`, without an interval | final evaluation |
| 4 | all 10 values are plotted (section 7) | no plot is produced | experiment record |
| 5 | verify the 32 existing model checksums; keep configs, manifests and the per-model table in `docs/experiments/e1-data/` (sections 9, 10) | checksums verified by hand before and after the pilot and after the main training (2026-12-16); tracked copies now exist in `e1-data/` (`manifest-pilot.json`, `manifest-final.json`, `training-configs/<group>-<seed dir>.json` for all 23 training configs, and `copies-sha256.md` with source paths and hashes); the per-model aggregate table still needs the final evaluation | experiment record |

Learning curves (protocol section 6, secondary metrics) are a **deferred** task:
not implemented. The requirement stays in the protocol.

## Also open

- The training script is `experiments/train_e1.py`. The pilot was trained and
  evaluated on 2026-12-15 (record: [2026-12-15-e1-pilot.md](2026-12-15-e1-pilot.md)).
  The main series was trained on 2026-12-16: 20 of 20 models registered at commit
  `9ddbad7` (record:
  [2026-12-16-e1-main-training.md](2026-12-16-e1-main-training.md)). The final
  evaluation has not been run.
- A repeated run uses the directory `seed<seed>-rerun<k>`.
- Local backups exist in `E:\GALACTICA_BACKUP\`; the latest is
  `2026-12-16_1926_after-final-training` (408 files, SHA-256 checked). `E:` is a
  partition of the same SSD, so the independent backup of protocol section 10 is
  **not fulfilled**. The deviations are approved for the pilot, for the main
  series training and, on 2026-12-18, for the final evaluation (protocol
  section 12).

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

## Before and after the final evaluation

The main series training is complete. Remaining, in order:

1. ~~Independent backup~~ Done as a deviation (2026-12-18): the project owner
   allowed the final evaluation to rely on the local backup on `E:` (same SSD as
   the project) and accepted the risk of losing both copies together. Protocol
   section 10 is **not fulfilled**; this decision covers the final evaluation only.
   The backup `2026-12-16_1926_after-final-training` is current: its 408 files match
   `SHA256SUMS.txt` and the 350 files of `models/e1/` and `results/e1/` are
   identical to it (checked 2026-12-18). Take a new local backup after the final
   evaluation.
2. Item 3 of the table above: intervals for the secondary metrics.
3. Item 4: plots of all 10 values (protocol section 7).

   Items 2 and 3 are implemented as `experiments/report_e1.py` and
   `src/galactica/evaluation/e1_report.py`, a post-hoc report that reads the final
   evaluation outputs. `tests/test_e1_report.py` has 9 passing tests (2026-12-18)
   on synthetic data. It has not been run on real final evaluation output, so
   items 3 and 4 stay open until it is.
4. Final evaluation on seeds 60000-61999, once, with separate permission. It
   needs a clean tree; `src/` and `experiments/` should be unchanged since
   `9ddbad7`, or the difference must be recorded.
5. Statistical analysis by protocol sections 7 and 8.
6. Final scientific report, with the tracked files of item 5.

Pilot models and results stay excluded from the analysis. The interrupted attempt
of v42 seed 106 is kept and is not a registered model.
