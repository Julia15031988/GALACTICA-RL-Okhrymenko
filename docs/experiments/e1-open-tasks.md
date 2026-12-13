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
- The protocol header still lists the evaluation and training scripts as not
  implemented.

## Training script: known gaps

| Gap | Current behavior | Needed before |
|---|---|---|
| Registering a finished model after a manifest error | no recovery command; `failure.json` has stage `registration`, the run must be repeated | pilot |
| Parallel rerun | `--rerun` does not detect that the earlier attempt is still running; check by hand | main runs |
| Approved `final` budget | `--budget` is not checked against the pilot outcome; the first registered run fixes it | first main run |
