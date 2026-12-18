# E1: unfinished tasks

**Status (2026-12-18): E1 is complete.** Training, the final evaluation, the
post-hoc report and the [final report](2026-12-18-e1-final-report.md) exist. The
only requirement of the [E1 protocol](e1-v40-vs-v42-protocol.md) that is not
fulfilled is deferred: learning curves.

## Closed items

| # | Protocol requirement | Closed by |
|---|---|---|
| 3 | intervals for secondary metrics (section 7) | `experiments/report_e1.py`: `policy_std.csv` (10-model intervals) and `secondary.csv` of the evaluation; tracked in `e1-data/final/` |
| 4 | all 10 values are plotted (section 7) | three plots in `e1-data/final/figures/`, each with 10 values per series; the ablation plot title was fixed and the original kept |
| 5 | verify the 32 existing model checksums; keep configs, manifests and the per-model table in `docs/experiments/e1-data/` (sections 9, 10) | checksums verified by hand before and after the pilot, after the main training and before the final evaluation; tracked copies of manifests, 23 training configs, evaluation config, `per_model.csv`, `secondary.csv`, `decision.json`, `copies-sha256.md` and `final/raw-data-sha256.md`; the per-model table of all 20 models is section 8.4 of the final report |

## Deferred

- **Learning curves** (protocol section 6, secondary metrics): not implemented.
  The requirement stays in the protocol. The checkpoints (every 50 000 steps) of
  all registered runs exist and are the data source; they are diagnostic only.

## Also open

- The training script is `experiments/train_e1.py`; the evaluation script is
  `experiments/evaluate_e1.py`. The pilot was trained and evaluated on
  2026-12-15 ([record](2026-12-15-e1-pilot.md)). The main series was trained on
  2026-12-16: 20 of 20 models registered at commit `9ddbad7` ([record](2026-12-16-e1-main-training.md)).
  The final evaluation was run once on 2026-12-18 at commit `f499461` (84 000
  episodes, exit code 0); decision **H1 supported**.
- A repeated run uses the directory `seed<seed>-rerun<k>`.
- Local backups exist in `E:\GALACTICA_BACKUP\`: `2026-12-16_1926_after-final-training`
  (408 files), `2026-12-18_after-final-evaluation` (444 files) and the final backup
  `2026-12-18_final-after-documentation` made after the documentation was committed. All SHA-256 checked. `E:` is a
  partition of the same SSD, so the independent backup of protocol section 10 is
  **not fulfilled**. The deviation is approved for the pilot, the main series
  training, the final evaluation and, on 2026-12-18, the analysis and the final
  report (protocol section 12). Raw data not tracked by Git: model weights,
  checkpoints and `results/e1/evaluation/final/episodes.csv`.
- Any follow-up experiment (hypotheses in section 10 of the final report, E2)
  needs a new protocol and approval. None is started.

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

## Before and after the final evaluation (done)

All steps were completed on 2026-12-18: backup (with the recorded deviation),
intervals and plots, the final evaluation on seeds 60000-61999 (once, with
separate permission), the statistical analysis by protocol sections 7 and 8 and
the [final report](2026-12-18-e1-final-report.md).

Pilot models and results stay excluded from the analysis. The interrupted attempt
of v42 seed 106 is kept and is not a registered model.
