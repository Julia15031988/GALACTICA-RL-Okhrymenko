# E1 final evaluation: checksums of raw data and tracked copies

Made on 2026-12-18 after the final evaluation (`evaluate_e1.py final --budget 501760`,
code commit `f4994612ea80393e123eac3a63b849911fbbac45`). Hashes were computed
with `sha256sum` on the files in `results/e1/`.

## Raw data (not tracked by Git)

`results/` is git-ignored. These files are kept in the local backups of
`E:\GALACTICA_BACKUP\` (see the [report](../../2026-12-18-e1-final-report.md),
section 11).

| File | Rows / size | SHA-256 |
|---|---|---|
| `results/e1/evaluation/final/episodes.csv` | 84 000 episodes, 9 468 527 bytes | `ca0f36b37bab562adbb7cfca60d2956e4b076cf6a3bfbc3206907b88fd77d465` |
| `models/e1/manifest-final.json` | 20 models | `36b09d772c873e6d6c4062f92ce0695861fd7f474f14c533dee32d476ac67f2d` |

The SHA-256 of each of the 20 model files is in `manifest-final.json` (tracked
copy: [`../manifest-final.json`](../manifest-final.json)). The evaluation
`config.json` records the path and SHA-256 of every model it loaded; all 20 equal
the manifest.

## Tracked copies in this directory

Each copy is byte-identical to its source (the hash of the copy was compared with
the hash of the source on 2026-12-18).

| Copy | Source | SHA-256 |
|---|---|---|
| `decision.json` | `results/e1/evaluation/final/decision.json` | `c7221fb91aa6b7b04a58463fd6ad4b528c7095aed8c1b60e73eb573b52d03205` |
| `evaluation-config.json` | `results/e1/evaluation/final/config.json` | `db73a9a058eae98be4248c21d2fd80c857d55f1ae0de8462ecf155ee6a658bfe` |
| `per_model.csv` | `results/e1/evaluation/final/per_model.csv` | `826353e8fd2c6174d012bab29f5de652e79a24be8c4aa351c67e9143469b1d31` |
| `secondary.csv` | `results/e1/evaluation/final/secondary.csv` | `eff1241e908eb02467cd774c7ca4c9184bdf8adde29a5d2d7dafdc8ea904eb76` |
| `policy_std.csv` | `results/e1/report/policy_std.csv` and `results/e1/report-v2/policy_std.csv` (identical) | `3d8552dc8b503de206ca4cb887cd6cd77da12669cfeb56a9fbea20a6d75f41ad` |
| `figures/collision_blocked_pairs.png` | `results/e1/report/` and `report-v2/` (identical) | `ce8beb3849a6bc8123af46a9360754cbb62e21f0db5d75d65d0dca738fcfc5c9` |
| `figures/success_all_pairs.png` | `results/e1/report/` and `report-v2/` (identical) | `e735a1c02045c87f4783d4e23a6c44c8920fc181280e7737699e168d52300a70` |
| `figures/ablation_effect_v42.png` | `results/e1/report-v2/ablation_effect_v42.png` (title fixed) | `565159fea1d50fc816d3fe519eab3f26401f1a5adb626dbed1eaa010e17754e4` |
| `figures/ablation_effect_v42_original-clipped-title.png` | `results/e1/report/ablation_effect_v42.png` (original, title cut off) | `667234ff9b342c38007c31d5e56944abf14b6eeb9695ea503d3b4a46fd75974c` |

`results/e1/report/` is the original report output and was not changed.
`results/e1/report-v2/` was written by `write_report` into a new directory after
the title of the ablation plot was fixed; only `ablation_effect_v42.png` differs
from the original.
