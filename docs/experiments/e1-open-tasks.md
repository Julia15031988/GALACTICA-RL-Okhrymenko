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

- Tests R1-R11 pass; `tests/test_e1_training.py` has 83 passing tests
  (2026-12-13, checkpoint tests excluded). They replace `PPO.learn` with a mock.
- Not yet verified on a real training run.
- It needs the training commit and a clean working tree.

## Training run lock

`run()` and `recover()` hold a Windows named mutex per group and seed, whatever
the rerun number. It works on one computer only; other platforms are refused.
`tests/test_e1_training.py` has 125 passing tests (2026-12-13, checkpoint tests
excluded). Not yet verified on a real training run.

## Training script: known gaps

| Gap | Current behavior | Needed before |
|---|---|---|
| Approved `final` budget | `--budget` is not checked against the pilot outcome; the first registered run fixes it | first main run |
