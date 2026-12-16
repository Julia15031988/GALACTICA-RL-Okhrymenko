# E1 main series: training record (2026-12-16)

- **Experiment:** E1, ship-frame (V4.0) versus world-frame (V4.2) radar, see
  [the protocol](e1-v40-vs-v42-protocol.md).
- **Stage:** main series training, **complete**: 20 of 20 models registered.
  **No final evaluation has been run.**
- **Status of the results:** training and integrity record only. It contains no
  performance figures, no comparison of the groups and no statement about H1.
- **Code base:** commit `9ddbad702012e09e7d030bda17335bc0c9a33db9` (`9ddbad7`,
  branch `develop`), frozen for all 20 runs, clean tree.
- **Purpose of E1** (protocol section 1): does a world-frame radar help PPO avoid
  static asteroids?

All times are local; the `config.json` and `run.json` files store UTC (local time
is UTC+2). The values below were read from the run directories, the manifest and
the model files.

## 1. Setup

| | Control (v40) | Experimental (v42) |
|---|---|---|
| Environment | `SpaceEnvV4(asteroid_count=3)` | `SpaceEnvV42(asteroid_count=3)` |
| Radar rays | ship frame | world frame |

The radar frame is the only changed factor (protocol section 2).

| | |
|---|---|
| Policy | PPO `MlpPolicy`, default network, one environment, CPU |
| Hyperparameters | learning rate 3e-4, `n_steps` 2048, batch size 64, 10 epochs, gamma 0.99, GAE lambda 0.95, clip range 0.2, entropy coefficient 0.01 |
| Budget | 501 760 steps per model (245 rollouts), approved record `e1-data/e1-final-budget.json` |
| Seeds | training seeds 100-109, each in both groups: 10 pairs |
| Total budget of the registered models | 10 035 200 steps |
| Source model | none (all trained from scratch) |
| Checkpoints | every 50 000 steps, 10 per run, 200 for the registered models (diagnostic only) |
| Software | Python 3.12.3, stable-baselines3 2.9.0, torch 2.14.1 (10 threads), numpy 2.5.4, gymnasium 1.4.0 |
| Platform | `Windows-11-10.0.26200-SP0` |
| Command | `train_e1.py final --group <g> --seed <s> --budget 501760` (v42 seed 106: also `--rerun 1`) |

The hyperparameters, library versions, platform and thread count recorded in the
`config.json` files are the same for all runs, including the interrupted one.
Runs were sequential.

## 2. Registered models

Duration is from `started_at` in `config.json` to `finished_at` in `run.json`.

| Seed | Group | Start | Min | Model | SHA-256 |
|---|---|---|---|---|---|
| 100 | v40 | 09:05 | 9.7 | `models/e1/v40/seed100/model.zip` | `1326e4bee9075630449f906a29fe15d4228e2681047f2a7a6276702198f39b83` |
| 100 | v42 | 09:15 | 10.8 | `models/e1/v42/seed100/model.zip` | `81d5e42255289b2a7c86832a22a70db9ae19f3eafaa4266332ead8dcff6ff478` |
| 101 | v40 | 09:26 | 8.8 | `models/e1/v40/seed101/model.zip` | `5c7b1fd0abb71a1981afc505991de788ad7ad48f62658d0159c8c0b621ca8e96` |
| 101 | v42 | 09:35 | 9.9 | `models/e1/v42/seed101/model.zip` | `5c1cb57ee800c651b648d31a55c949c684775bc7595ed98361c88b21aabb17f2` |
| 102 | v40 | 09:45 | 10.9 | `models/e1/v40/seed102/model.zip` | `40427a17e2f8d1f0f5a21a0dda7addcd6cf1354c83d0ccc828b6ef761f9f7a53` |
| 102 | v42 | 09:56 | 11.9 | `models/e1/v42/seed102/model.zip` | `2d72d343dad8505f28f2e5f8b147892cfa876860b2d930f077ad3ac7165e0549` |
| 103 | v40 | 10:08 | 8.9 | `models/e1/v40/seed103/model.zip` | `fcc8aae56481c7a0d617b47d2f5e2275ca80c1cc0cf8b1cd4552c88806ada549` |
| 103 | v42 | 10:17 | 11.0 | `models/e1/v42/seed103/model.zip` | `2fbbab379f54e2cbbcdfeab2ed71fc28b55e981809fdd620f232de745881b4db` |
| 104 | v40 | 10:28 | 11.7 | `models/e1/v40/seed104/model.zip` | `08ee2554d08f6b2c8e705e9362fb3030cb95162e3310ec2294b77fcc215073b8` |
| 104 | v42 | 10:40 | 11.1 | `models/e1/v42/seed104/model.zip` | `55f9158e4a355c2e4a03d678a1967024a724117e9686a7c7bd4b6c89f0491936` |
| 105 | v40 | 10:51 | 9.2 | `models/e1/v40/seed105/model.zip` | `5b4c47260ea9cde8768b3ac26dd293e579ea655a31f24cd70478108630ab4384` |
| 105 | v42 | 11:01 | 9.9 | `models/e1/v42/seed105/model.zip` | `271e8a27b72da8d6c1a4ca0c11a9f07fa727d87e379516027524e0edc62b67d5` |
| 106 | v40 | 11:11 | 8.5 | `models/e1/v40/seed106/model.zip` | `8a13ffcdca65617ae279b1649e4bb75e028cd32d214a1600bc3976f5eba9a5d5` |
| 106 | v42 | 18:14 | 9.4 | `models/e1/v42/seed106-rerun1/model.zip` | `e64e88dec9b3d543833626caae7b2a6161bc80c9a733f6e63f4a4643f6925e00` |
| 107 | v40 | 18:24 | 9.2 | `models/e1/v40/seed107/model.zip` | `26ade2e6c755b02ae656cf27fec0471959941a61d35b4e4b23d815f7c7c4e4dd` |
| 107 | v42 | 18:33 | 10.6 | `models/e1/v42/seed107/model.zip` | `eed0e6319231f42b1fe803277ee3b401b97e120857b70271d1db858af6d842b4` |
| 108 | v40 | 18:46 | 8.5 | `models/e1/v40/seed108/model.zip` | `596b23088d33310c779cc60957b88fe305e5a830a117161e3731bc8183845675` |
| 108 | v42 | 18:55 | 9.7 | `models/e1/v42/seed108/model.zip` | `6baa39de6281509ed4ee0ae4407fd8aa199191cb97a3d525313434d129170509` |
| 109 | v40 | 19:05 | 9.6 | `models/e1/v40/seed109/model.zip` | `fc48d0be50c499b09a5a131a85449f588c74332a276ad13b11f22de37be3970d` |
| 109 | v42 | 19:15 | 10.6 | `models/e1/v42/seed109/model.zip` | `e2979b12bc61d303ec9d012000921bfa6efca4bb6ecd22748163bfbd228e75e5` |

Sum of the 20 durations: **11 975 s (199.6 min)**. The interrupted attempt of
section 4 is not included.

## 3. Final checks

Made after the last run, on 2026-12-16.

| Check | Result |
|---|---|
| Registered entries / unique model SHA-256 | 20 / 20 |
| Seeds | 100-109 present in both groups |
| Model file, `run.json` and manifest SHA-256 agree | all 20 |
| Budget in manifest, `config.json`, `run.json` | 501 760 for all 20 |
| Commit in manifest and `config.json` | `9ddbad7` for all 20 |
| Hyperparameters | identical for all 20 |
| Checkpoints | 10 per registered run |
| `failure.json` in registered runs | none |
| Git tree, manifest locks, training processes | clean, none, none |

- `models/e1/manifest-final.json` SHA-256:
  `36b09d772c873e6d6c4062f92ce0695861fd7f474f14c533dee32d476ac67f2d`. Its first 13
  entries are unchanged from the partial backup of 11:29 (manifest SHA-256 then
  `2bf1c0fc8fda49456411bf6610fba0831441728b15b68481972e1d1d9296b4ce`).
- The **32 earlier models** match `e1-data/model-checksums-2026-12-13.csv`.

The step count stored inside each `model.zip` was checked by the training script
before registration; it was not read again afterwards.

## 4. Interrupted run v42 seed 106

**Confirmed by records**

- The first attempt started at 11:20 in `v42/seed106`. Its last logged step is
  473 088 of 501 760.
- The log of the Claude Code session that started it holds the notification that
  the background task "Train E1 final model v42 seed 106" was stopped because the
  system was running low on memory. Claude Code, not the training script, stopped
  the process.
- Kept: `config.json`, the training logs and 9 checkpoints (12 files). They match
  the partial backup of 11:29 byte for byte. There is no `model.zip`, `run.json`
  or `failure.json`. The run is not in the manifest.
- The Windows log shows AC power connected from 10:23:45 until 12:34:21, so the
  interruption did not happen during a power outage.

**Not established:** what used the memory. No memory measurements of that time
were kept.

**Recovery and rerun**

- Recovery was impossible: protocol section 9 requires `model.zip`, `run.json`
  and `failure.json`. The `repeat` field of the new `config.json` records
  `model.zip` as the missing file that was found.
- The owner approved `--rerun 1` from scratch. It ran in `v42/seed106-rerun1` at
  18:14 with the same seed, budget, hyperparameters and commit, and was
  registered. No seed was replaced and no checkpoint was used. No code fix was
  involved.

## 5. Power supply

From the Windows `Kernel-Power` log (event 105, change of power source):

| Without AC power | Relation to training |
|---|---|
| 10:11:21 - 10:12:12 | during the seed 103 runs, on battery |
| 10:13:13 - 10:16:03 | during the seed 103 runs, on battery |
| 10:20:02 - 10:23:45 | during the seed 103 runs, on battery |
| 12:34:21 - 18:11:56 | no training running |

The three short outages caused no failure: both seed 103 models were trained and
registered. No change of power source was logged during the evening session.

## 6. Other technical incidents

None of these changed a model, a result file or the manifest.

- **Wrong process count in the first evening monitor.** A quoting error made it
  report `procs=0` while training was running. The monitor was restarted with a
  corrected count.
- **Wrong manifest check.** The first check of the v42 seed 106 rerun reported
  `manifest_match=False` because it expected the manifest path without the group
  directory. The entry was correct.
- **Interrupted verification command.** The command that verified v42 seed 107
  was interrupted unintentionally (reported by the owner) after its training had
  ended with exit code 0. It was run again and all checks passed.

The Claude Code protection that stopped the morning run was not disabled.

## 7. Backups and deviation

| Directory in `E:\GALACTICA_BACKUP\` | Made | Files with SHA-256 |
|---|---|---|
| `2026-12-16_0006_pre-final-training` | before the main series | 95 |
| `2026-12-16_1129_main-series-partial-13of20` | after the interruption | 303 |
| `2026-12-16_1926_after-final-training` | after model 20 | 408 |

The final copy holds `models/`, `results/` and `docs/` as they were at 19:26, so
it does not contain this record. All 408 files were compared with their sources
by SHA-256, with no mismatch.

`E:` and `C:` are partitions of the **same physical SSD**. These copies do not
protect against a disk failure, theft or loss of the computer. The requirement of
protocol section 10 (two copies, at least one on another physical device or
external storage) is **not fulfilled**. The owner approved this deviation for the
main series training only (protocol section 12, 2026-12-16). It does **not** cover
the final evaluation or the analysis.

## 8. Limitations

- Successful training shows nothing about collision avoidance; that needs the
  final evaluation.
- The exit codes of the 7 evening runs were observed directly. For the 13 morning
  runs the evidence used here is the run records, the manifest and the absence of
  `failure.json`.
- The series was trained in two sessions of one day, at one commit, on one
  computer.
