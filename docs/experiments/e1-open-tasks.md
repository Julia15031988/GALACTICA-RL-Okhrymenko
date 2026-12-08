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

- The training script does not exist. It must write
  `models/e1/manifest-<mode>.json`, mapping `<group>/seed<seed>` to `path`
  (relative to `models/e1/`) and `sha256`.
- A repeated run uses the directory `seed<seed>-rerun<k>`.
- Backup locations are not chosen (protocol section 10).
- The protocol header still lists the evaluation script as not implemented.
