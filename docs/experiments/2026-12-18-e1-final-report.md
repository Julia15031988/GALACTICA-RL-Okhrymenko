# E1 final report: ship-frame (V4.0) versus world-frame (V4.2) radar

- **Experiment:** E1, protocol [e1-v40-vs-v42-protocol.md](e1-v40-vs-v42-protocol.md)
  (approved 2026-12-09).
- **Status:** **complete.** Training (20 models), final evaluation (84 000
  episodes) and the post-hoc report are done.
- **Decision by the protocol (section 8): H1 SUPPORTED.**
- **Date of the final evaluation:** 2026-12-18.
- **Training commit:** `9ddbad702012e09e7d030bda17335bc0c9a33db9` (`9ddbad7`).
  **Evaluation commit:** `f4994612ea80393e123eac3a63b849911fbbac45` (`f499461`).
- **Related records:** [pilot](2026-12-15-e1-pilot.md),
  [main training](2026-12-16-e1-main-training.md),
  [unfinished tasks](e1-open-tasks.md), tracked data in
  [`e1-data/final/`](e1-data/final/).

Evidence labels used below (as in the project rules):

| Label | Meaning here |
|---|---|
| **Verified** | produced by the saved pipeline (`evaluate_e1.py`, `e1_statistics.py`, `e1_report.py`) from the raw data, with commit, seeds and checksums recorded, and read back from the output files |
| **Reported** | taken from a record, checked by an ad hoc command or by a subagent, or recomputed with an inline script that is not saved; its reproducibility is not currently ensured by a saved script |
| **Hypothesis** | untested explanation; a way to test it is given |
| **Planned** | not run |

## 1. Summary

With identical training (PPO, 501 760 steps, three static asteroids, 10 training
seeds per group, trained from scratch), the world-frame radar (V4.2) collided
far less than the ship-frame radar (V4.0) in scenarios where the direct path to
the goal is blocked, and this advantage was lost when asteroids were removed
from the radar of V4.2 (its blocked collision rate then exceeded that of V4.0).

| Quantity (evaluation seeds 60000-61999) | Result | Status |
|---|---|---|
| Blocked-scenario collision rate, V4.0 / V4.2 (mean of 10 models) | 71.3% / 7.4% | Verified |
| Mean reduction V4.0 - V4.2 | **63.93 points**, 95% t interval [60.13; 67.73], sign-flip interval [60.23; 67.80], p = 0.00195 | Verified |
| Mean ablation effect of V4.2 | **69.64 points**, p = 0.00195 | Verified |
| Guard: overall success V4.0 / V4.2 | 74.6% / 97.4% (V4.2 higher by 22.8 points) | Verified |
| Validity: clear-scenario success V4.0 / V4.2 | 89.0% / 99.0% (both at least 80%) | Verified |

The result holds for this setup only (section 12). It shows that V4.2 policies
collide much less and that their performance depends on the readings of the
radar; the ablation is also a shift of the input distribution and was tested
formally for V4.2 only. It does not show why the frame matters and does not
show a general advantage.

## 2. Question, hypothesis and decision rules

**Question.** Does a world-frame radar help PPO avoid static asteroids?

**H1** (protocol section 1): with identical training, V4.2 collides less than
V4.0 in scenarios where the direct path to the goal is blocked, and this
advantage depends on asteroid information in the radar.

Motivation (Reported): an earlier evaluation of single models (seeds
50000-50999, [record](2026-12-08-asteroid-avoidance-v32-v40-v41.md)) found no
significant collision reduction from asteroid radar information. Those seeds are
not reused in E1.

**Decision rules, fixed before training** (protocol section 8):

- Validity first: mean success in clear scenarios must be at least 80% in both
  groups, otherwise the result is inconclusive.
- **H1 supported** only if all hold: (1) mean reduction of blocked collisions at
  least 10 points with p < 0.05; (2) mean V4.2 ablation effect at least 5 points
  with p < 0.05; (3) V4.2 mean overall success is not more than 5 points below
  V4.0 (point estimate).
- H1 rejected if the upper limits of both 95% intervals of the reduction are
  below 10 points; otherwise inconclusive.

## 3. Design

| Element | Specification |
|---|---|
| Control (`v40`) | `SpaceEnvV4(asteroid_count=3)`, ship-frame radar rays |
| Experimental (`v42`) | `SpaceEnvV42(asteroid_count=3)`, world-frame radar rays |
| Changed factor | radar coordinate frame only; physics, controller, reward, spaces and field generation are identical |
| Training | both groups from scratch; 10 training seeds (100-109), each used in both groups, so 10 pairs |
| Evaluation | the same 2000 scenarios (seeds 60000-61999) for every model, `deterministic=True`, evaluated once after all 20 models existed |
| Blocked scenario | the swept ship disk on the straight segment from start to goal hits an asteroid: 471 of 2000 (23.55%); the other 1529 are clear. The set is identical for all models and conditions |
| Radar ablation | radar readings replaced by a scan of the same state without asteroids, walls kept, in the model's own frame; physics keeps the asteroids |
| Ablation effect | blocked collision rate with ablation minus without; positive means asteroid information reduces collisions |
| Reference policies | go-to-goal and the planner, same seeds; they set the scale and are not part of the test |
| Unit of analysis | the trained model (n = 10 per group), not the episode |
| Primary metric | collision rate in blocked scenarios, one value per model |
| Guard metric | success rate over all scenarios |
| Primary test | differences V4.0 - V4.2 paired by training seed; exact two-sided sign-flip permutation test of the mean (1024 assignments), alpha 0.05; 95% t interval (df = 9) and the 95% interval obtained by inverting the sign-flip test |
| Ablation test | the same test on the 10 V4.2 ablation effects against zero |
| Secondary metrics | descriptive intervals only, no significance claims |

The pilot models (seed 999) and pilot results are excluded from the analysis.

## 4. Configuration

| | Value |
|---|---|
| Algorithm | PPO, `MlpPolicy` (default network), one environment, CPU |
| Hyperparameters | learning rate 3e-4, `n_steps` 2048, batch size 64, 10 epochs, gamma 0.99, GAE lambda 0.95, clip range 0.2, entropy coefficient 0.01 |
| Budget | 245 rollouts = **501 760 steps** per model; total 10 035 200 steps for the 20 models |
| Source model | none |
| Software (training and evaluation) | Python 3.12.3, stable-baselines3 2.9.0, torch 2.14.1, numpy 2.5.4, gymnasium 1.4.0 |
| Platform (training) | Windows-11-10.0.26200-SP0, 10 torch threads |
| Training seeds | 100-109 in both groups (v42 seed 106 is the rerun, section 6) |
| Evaluation seeds | 60000-61999 (2000 scenarios) |
| Training command | `train_e1.py final --group <g> --seed <s> --budget 501760` |
| Evaluation command | `.venv\Scripts\python.exe experiments/evaluate_e1.py final --budget 501760` |
| Report command | `.venv\Scripts\python.exe experiments/report_e1.py` |

The full evaluation configuration, including the SHA-256 and path of every model
it loaded, is in [`e1-data/final/evaluation-config.json`](e1-data/final/evaluation-config.json);
the training configurations are in [`e1-data/training-configs/`](e1-data/training-configs/).

## 5. Pilot and budget

One model per group (seed 999) was trained and evaluated on seeds 70000-70499
(500 scenarios) to check the pipeline and whether the basic task is learned
([record](2026-12-15-e1-pilot.md), Reported). Clear-scenario success in the
intact condition was 85.89% (v40) and 98.74% (v42), so both groups passed the
80% criterion and the budget stayed at 501 760 steps (approval record
[`e1-data/e1-final-budget.json`](e1-data/e1-final-budget.json)). The pilot
difference between the models was not used for any decision.

## 6. Training

All 20 models were trained on 2026-12-16 at commit `9ddbad7` with a clean tree
([record](2026-12-16-e1-main-training.md), Reported; the 20 model checksums were
compared with the manifest again before the final evaluation by an ad hoc command,
Reported). Each run took 8.5-11.9 minutes; the 20
durations sum to 199.6 minutes. Registered models and their SHA-256 are listed in
that record and in [`e1-data/manifest-final.json`](e1-data/manifest-final.json)
(SHA-256 `36b09d77…7f2d`).

**Interrupted run.** The first attempt of v42 seed 106 was stopped by Claude Code
at step 473 088 because the system was low on memory. It could not be recovered
and was repeated from scratch (`--rerun 1`, approved by the owner) with the same
seed, budget, hyperparameters and commit. The interrupted attempt is kept and is
not a registered model; the analysis uses `v42/seed106-rerun1`. What used the
memory is not established.

## 7. Final evaluation

- **Run:** 2026-12-18, one run, exit code 0, 42 jobs (20 models x 2 conditions,
  plus 2 reference policies), 84 000 episodes. The duration was not recorded by
  the script; it was about 30 minutes by the monitoring log (Reported).
- **Code at evaluation:** commit `f499461`. Compared with the training commit
  `9ddbad7`, `src/`, `experiments/` and `tests/` differ only by three files added
  for the post-hoc report (`e1_report.py`, `report_e1.py`, `test_e1_report.py`);
  `evaluate_e1.py` does not import them (protocol section 12, record of
  2026-12-18).
- **Integrity checks (Reported: ad hoc commands run in the session of 2026-12-18,
  not saved as a script):**
  - 84 000 rows = 42 combinations x 2000; evaluation seeds 60000-61999; no
    duplicate (model, condition, seed);
  - the only empty fields are `training_seed` and `clipped_vx/vy` of the two
    reference policies;
  - `per_model.csv` has 10 models (seeds 100-109) in each of v40/v42 for intact
    and ablated, and 2 reference rows;
  - the evaluation `config.json` records the manifest hash and the path and
    SHA-256 of all 20 models, equal to the manifest;
  - `deterministic=True` is set in the evaluation code.
- **Outcome counts over all 84 000 episodes:** success 68 215, collision 15 290,
  out of bounds 407, timeout 88.
- **Statistical recomputation (Reported):** `experiment-analyst` recomputed the differences,
  means, p-values, t interval, guard and validity by hand from `per_model.csv`
  and found agreement with `decision.json`; the sign-flip interval limits were
  then recomputed in the session by full enumeration (1023 subset means, 1024
  sign assignments) with an inline script that is not saved (Reported):
  [60.2265; 67.7990] and p = 0.001953125 for the reduction, which equal
  `decision.json`.
- **Raw data checksums:** [`e1-data/final/raw-data-sha256.md`](e1-data/final/raw-data-sha256.md).

## 8. Results

All values are percentages unless stated; groups are means over 10 models
(Verified, from `per_model.csv`, `secondary.csv`, `decision.json`).

### 8.1 Primary comparison (blocked scenarios, intact radar)

Collision rate, mean over 10 models, with the descriptive interval of
`secondary.csv`:

| Group | Collision rate, blocked | Success, blocked |
|---|---|---|
| V4.0 | 71.30 [67.01; 75.58] | 27.73 |
| V4.2 | 7.37 [6.39; 8.34] | 92.19 |

All four outcomes in blocked scenarios, intact radar (mean over 10 models;
the intervals are t intervals across the 10 models, see section 8.6):

| Group | Success | Collision | Out of bounds | Timeout |
|---|---|---|---|---|
| V4.0 | 27.73 | 71.30 | 0.79 [0.43; 1.14] | 0.19 [-0.05; 0.43] |
| V4.2 | 92.19 | 7.37 | 0.42 [0.18; 0.67] | 0.02 [-0.03; 0.07] |

Paired differences V4.0 - V4.2 by training seed (points):

| Seed | 100 | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 109 |
|---|---|---|---|---|---|---|---|---|---|---|
| Difference | 56.90 | 57.32 | 64.33 | 61.57 | 74.31 | 68.37 | 66.88 | 60.72 | 62.42 | 66.45 |

- Mean reduction **63.93** points; 95% t interval [60.13; 67.73]; 95% sign-flip
  interval [60.23; 67.80]; exact two-sided sign-flip p = 2/1024 = 0.00195.
- All 10 differences are positive and between 56.9 and 74.3, so the smallest
  possible p of the test (2/1024) was reached. With n = 10 the p-value cannot go
  lower; the size of the effect is better read from the intervals.
- All 10 pairs are plotted: [`collision_blocked_pairs.png`](e1-data/final/figures/collision_blocked_pairs.png).

![Primary: blocked collision rate by training seed](e1-data/final/figures/collision_blocked_pairs.png)

### 8.2 Ablation

Ablation effect of V4.2 by training seed (ablated minus intact blocked collision
rate, points): 73.89, 72.40, 68.37, 70.91, 74.10, 63.48, 72.61, 63.27, 73.25,
64.12 (seeds 100-109). Mean **69.64**, p = 0.00195 (all 10 values positive).
The 95% sign-flip interval of the mean is [66.33; 73.04] (inline recomputation,
Reported); a t interval was not computed.

| Group | Blocked collisions, intact | Blocked collisions, ablated | Effect |
|---|---|---|---|
| V4.0 | 71.30 | 72.19 | +0.89 (derived from the group means; per-seed signs are mixed, from -3.6 to +4.5) |
| V4.2 | 7.37 | 77.01 | **+69.64** |

The V4.0 value is descriptive: the protocol tests only the V4.2 effect.

![V4.2 ablation effect, 10 models](e1-data/final/figures/ablation_effect_v42.png)

The first version of this plot had its title cut off at the right edge
(figure width 3 inches). The title is now on two lines and the figure is 4 inches
wide; the data are unchanged. The original is kept as
[`ablation_effect_v42_original-clipped-title.png`](e1-data/final/figures/ablation_effect_v42_original-clipped-title.png).

### 8.3 Guard and validity

| Group | Success, all scenarios | Success, clear scenarios | Collision, all | Out of bounds, all | Timeout, all |
|---|---|---|---|---|---|
| V4.0 | 74.60 [73.31; 75.88] | 89.03 [87.39; 90.68] | 23.74 | 1.26 | 0.41 |
| V4.2 | 97.39 [97.14; 97.64] | 98.99 [98.73; 99.25] | 2.35 | 0.25 | 0.02 |

Ablated radar (mean over 10 models): V4.0 success 75.35 overall and 90.10 in
clear scenarios; V4.2 success 76.09 overall and 92.50 in clear scenarios. Collision
rate in clear scenarios (intact): V4.0 9.09 [7.89; 10.30], V4.2 0.80 [0.60; 1.01];
ablated: V4.0 9.37, V4.2 7.46.

`decision.json`: `success_loss` = -22.795 (mean overall success V4.0 minus V4.2,
negative means V4.2 is higher); `clear_success_control` 89.03,
`clear_success_world` 98.99.

![Guard: overall success by training seed](e1-data/final/figures/success_all_pairs.png)

### 8.4 Results of all 20 models

Intact and ablated blocked collision rate, ablation effect, overall and clear
success, out-of-bounds and timeout rates (all %). Source:
[`per_model.csv`](e1-data/final/per_model.csv). Model v42 seed 106 is the rerun
(`seed106-rerun1`). Values are rounded to one decimal by Python formatting of
binary floats, so exact ties may round either way; use `per_model.csv` for the
unrounded values.

| Seed | Group | Blocked coll. intact | Blocked coll. ablated | Ablation effect | Success all | Success clear | OOB all | Timeout all | Model SHA-256 (first 12) |
|---|---|---|---|---|---|---|---|---|---|
| 100 | v40 | 62.4 | 58.8 | -3.6 | 77.2 | 89.5 | 0.7 | 0.0 | `1326e4bee907` |
| 100 | v42 | 5.5 | 79.4 | +73.9 | 97.6 | 98.8 | 0.7 | 0.0 | `81d5e4225528` |
| 101 | v40 | 63.3 | 63.3 | +0.0 | 75.2 | 87.6 | 0.8 | 0.1 | `5c7b1fd0abb7` |
| 101 | v42 | 5.9 | 78.3 | +72.4 | 97.5 | 98.6 | 0.1 | 0.0 | `5c1cb57ee800` |
| 102 | v40 | 70.7 | 75.2 | +4.5 | 74.3 | 88.6 | 1.6 | 0.2 | `40427a17e2f8` |
| 102 | v42 | 6.4 | 74.7 | +68.4 | 97.2 | 98.4 | 0.6 | 0.1 | `2d72d343dad8` |
| 103 | v40 | 67.9 | 66.5 | -1.5 | 72.5 | 85.4 | 0.8 | 2.6 | `fcc8aae56481` |
| 103 | v42 | 6.4 | 77.3 | +70.9 | 98.2 | 99.7 | 0.0 | 0.0 | `2fbbab379f54` |
| 104 | v40 | 81.1 | 82.0 | +0.8 | 71.3 | 87.6 | 2.5 | 0.7 | `08ee2554d08f` |
| 104 | v42 | 6.8 | 80.9 | +74.1 | 97.3 | 98.9 | 0.2 | 0.1 | `55f9158e4a35` |
| 105 | v40 | 76.2 | 76.0 | -0.2 | 75.9 | 92.2 | 1.1 | 0.1 | `5b4c47260ea9` |
| 105 | v42 | 7.9 | 71.3 | +63.5 | 97.4 | 99.1 | 0.1 | 0.0 | `271e8a27b72d` |
| 106 | v40 | 75.8 | 79.0 | +3.2 | 74.8 | 90.6 | 0.6 | 0.3 | `8a13ffcdca65` |
| 106 | v42 | 8.9 | 81.5 | +72.6 | 97.0 | 99.0 | 0.1 | 0.0 | `e64e88dec9b3` |
| 107 | v40 | 69.2 | 71.5 | +2.3 | 74.0 | 88.0 | 1.9 | 0.1 | `26ade2e6c755` |
| 107 | v42 | 8.5 | 71.8 | +63.3 | 97.3 | 99.1 | 0.0 | 0.0 | `eed0e6319231` |
| 108 | v40 | 70.3 | 69.9 | -0.4 | 74.0 | 87.9 | 2.1 | 0.0 | `596b23088d33` |
| 108 | v42 | 7.9 | 81.1 | +73.2 | 97.2 | 99.1 | 0.4 | 0.0 | `6baa39de6281` |
| 109 | v40 | 76.0 | 79.8 | +3.8 | 76.6 | 92.9 | 0.6 | 0.1 | `fc48d0be50c4` |
| 109 | v42 | 9.6 | 73.7 | +64.1 | 97.1 | 99.3 | 0.2 | 0.0 | `e2979b12bc61` |

### 8.5 Reference policies (same 2000 scenarios, intact)

| Policy | Blocked collisions | Success, all | Success, clear | Steps (successful) | Fuel (successful) |
|---|---|---|---|---|---|
| go-to-goal | 91.5 | 76.4 | 97.3 | 28.5 | 9.1 |
| planner | 0.0 | 100.0 | 100.0 | 41.5 | 10.5 |

Steps and fuel of the reference policies are given for completeness. They were
not compared with the models: whether the reference policies use the same control
interface, so that the units are comparable, was not checked. The planner shows
that the task can be solved without collisions; V4.2 (97.4%
overall success) does not reach it. These policies are not part of the test.

### 8.6 Secondary metrics (descriptive, no significance claims)

Means over 10 models with 95% t intervals across the 10 models (df = 9) from
[`secondary.csv`](e1-data/final/secondary.csv). They describe the variation
between trained models, not the noise within a model, and for rare outcomes the
lower limit can fall below 0 (for example timeout V4.0: -0.17). The intervals
shown in sections 8.1 and 8.3 are of the same kind.

| Metric (intact) | V4.0 | V4.2 |
|---|---|---|
| Steps, successful episodes | 24.31 [23.83; 24.78] | 23.02 [22.70; 23.34] |
| Fuel, successful episodes | 31.35 [29.24; 33.46] | 31.22 [29.76; 32.68] |
| Mean minimum clearance | 7.95 [7.86; 8.05] | 10.92 [10.81; 11.04] |
| Action clipping (vx / vy): share of steps where the raw action mean exceeds 1.0 in absolute value, a fraction not a percentage | 0.67 / 0.12 | 0.73 / 0.17 |

Steps and fuel are taken over successful episodes only. V4.0 has few successful
blocked episodes, so comparing these two columns between groups is biased by
selection and is not used for any claim. Units of fuel and clearance follow the
environment and are not converted here.

Policy standard deviation of the action distribution (mean over 10 models, 95% t
interval, [`policy_std.csv`](e1-data/final/policy_std.csv)); axis 0 is `vx`,
axis 1 is `vy`:

| Group | Axis 0 | Axis 1 |
|---|---|---|
| V4.0 | 0.871 [0.817; 0.926] | 0.984 [0.892; 1.077] |
| V4.2 | 0.899 [0.789; 1.009] | 0.813 [0.682; 0.944] |

## 9. Decision on H1: SUPPORTED

| Rule (protocol section 8) | Required | Observed | Met |
|---|---|---|---|
| Validity: clear-scenario success in both groups | at least 80% | 89.03% / 98.99% | yes |
| 1. Mean reduction of blocked collisions | at least 10 points, p < 0.05 | 63.93 points, p = 0.00195 | yes |
| 2. Mean V4.2 ablation effect | at least 5 points, p < 0.05 | 69.64 points, p = 0.00195 | yes |
| 3. V4.2 overall success not more than 5 points below V4.0 | difference at most 5 | V4.2 is 22.8 points higher | yes |

All conditions hold together, so by the protocol H1 is **supported** for this
setup (verdict `supported`, reason "all conditions hold",
[`decision.json`](e1-data/final/decision.json)). The 10-point threshold was
exceeded by a wide margin: the smallest paired reduction is 56.9 points.

## 10. Interpretation and unverified hypotheses

**Interpretation (follows from the data, not a separate test):**

- V4.2 policies depend on the radar readings of asteroids: removing them raises
  blocked collisions from 7.4% to 77.0%. This is above the V4.0 level (71.3%) but
  14.5 points below the go-to-goal policy (91.5%).
- V4.0 policies barely change under ablation (+0.89 points on average, mixed
  signs). V4.0 still collides 20 points less than go-to-goal in blocked scenarios
  (71.3% against 91.5%), so it does something better than going straight; the
  data do not say whether that uses asteroid readings. That V4.0 ignores them is
  hypothesis 2, not a result.
- The gap is not limited to blocked scenarios: in clear scenarios V4.0 collides
  in 9.09% of the episodes against 0.80% for V4.2 (`collision_clear`), so part of
  the difference is general avoidance and control quality.

**Hypotheses (not tested; how to test or reject them):**

1. *The gap is caused by slower learning of V4.0 at this budget, not by a
   permanent limit of the ship-frame radar.* The budgets of the groups are equal
   in E1, so this is not tested. Test: a new protocol with the same two groups
   and at least twice the budget (new seeds). Rejected if the blocked-collision
   gap stays at 10 points or more at the larger budget; supported if V4.0 closes
   most of it. The checkpoints (every 50 000 steps, diagnostic only) allow a first
   look at learning curves without new training.
2. *V4.0 policies do not use asteroid rays at all.* The ablation effect near zero
   is consistent with this but does not prove it. Test: perturb single ray groups
   (per-sector ablation) on the same models, or measure the sensitivity of the
   policy output to asteroid rays.
3. *The reason is the heading-dependent rotation of ship-frame readings against
   world-frame actions* (the known pitfall in `CLAUDE.md`). Test: a ship-frame
   variant with action rotation, as a new environment version.
4. *The result transfers to more asteroids, other budgets or hyperparameters.*
   Test: new experiments; none are approved.

## 11. Deviations, backups and reproducibility

- **Backup deviation.** The independent backup of protocol section 10 (a copy on
  another physical device) is **not fulfilled**. All backups are local, in
  `E:\GALACTICA_BACKUP\`, on the same physical SSD as `C:`. The owner approved
  this deviation for the pilot (2026-12-15), the main series (2026-12-16), the
  final evaluation (2026-12-18) and, on 2026-12-18, for the analysis and this
  report. The risk of losing the models, results and the report data together is
  accepted. Backups: `2026-12-16_1926_after-final-training` (408 files),
  `2026-12-18_after-final-evaluation` (444 files, SHA-256 checked, made before
  this report) and the final backup `2026-12-18_final-after-documentation`, made after this
  documentation was committed (its `BACKUP-NOTE.txt` records the commit; protocol
  section 12 and [`e1-open-tasks.md`](e1-open-tasks.md)). Earlier
  backups were not changed.
- **Rerun of v42 seed 106:** section 6; allowed by protocol sections 3 and 9.
- **Code difference between training and evaluation:** section 7; additions only,
  no effect on the evaluated policies or the evaluation.
- **Fix of the ablation plot title:** the report code (`_effect_figure` in
  `src/galactica/evaluation/e1_report.py`) was changed after the first report
  for a layout defect only (title cut off). A regression test checks that the
  title fits into the figure. No result, statistic or other plot changed; the new
  output is in `results/e1/report-v2/` and the original in `results/e1/report/`.
- **Not tracked by Git:** model weights, checkpoints and `episodes.csv`
  (9.5 MB, 84 000 rows). Their SHA-256 are in
  [`e1-data/final/raw-data-sha256.md`](e1-data/final/raw-data-sha256.md) and the
  manifest.

**Reproduction.** Check out the commit that contains the fix of `_effect_figure` (the commit
"Fix the title of the E1 ablation plot" in `git log`; the plots of commit
`f499461` have the cut-off title), restore `models/e1/` and verify the
checksums against `manifest-final.json`, then run the evaluation and report
commands of section 4. The evaluation refuses to overwrite an existing
`results/e1/evaluation/final/`; run it in a clean copy of the results tree.
Library versions are listed in section 4.

## 12. Limitations

- **One setup.** Three static asteroids, one budget (501 760 steps), one set of
  hyperparameters, one computer. The conclusion is for this setup only.
- **10 training seeds per group.** Power was not computed; normality and symmetry
  cannot be checked reliably with 10 values; the smallest possible p is 2/1024.
  The paired differences are consistent (56.9-74.3), but this does not give
  generalization to other seeds or settings.
- **Group quality differs beyond the blocked case.** V4.0 reaches 89.0% success
  in clear scenarios, below the go-to-goal policy (97.3%), so the gap between the
  groups is not only about avoiding asteroids on a blocked path; part of it may
  reflect how well each group learned in this budget (hypothesis 1).
- **The ablation is a shift of the input distribution.** It shows dependence on
  asteroid rays, not the quality of avoidance. The ablated V4.2 also loses
  clear-scenario success (98.99% to 92.50%), so the models receive an input they
  did not see in training.
- **Gap in clear scenarios.** V4.0 also collides more in clear scenarios (9.09%
  against 0.80%), which complicates reading the blocked-scenario gap as avoidance
  of asteroids on a blocked path alone.
- **Deterministic evaluation.** Models were trained with a stochastic policy
  (standard deviation 0.8-1.0 of the action distribution) and evaluated with
  `deterministic=True`; the raw action mean exceeds the clip limit of 1.0 in
  67-73% of the steps for vx (table 8.6). This difference between training and
  evaluation conditions was not studied. Clipping broken down by outcome was not
  computed.
- **Within-model noise.** About 471 blocked scenarios per model; this noise is
  part of the between-model variation and is not modelled separately.
- **Selection in steps and fuel.** Taken over successful episodes only.
- **The radar does not account for the ship width** (known pitfall); this applies
  to both groups.
- **The planner is not matched.** V4.2 (97.4%) does not reach it (100%).
- **Rerun** of v42 seed 106 after an interrupted run; the cause of the memory
  shortage is not established. The rerun values are within the range of the other
  V4.2 models (blocked collisions 8.9% against 5.5-9.6%).
- **Learning curves** (protocol section 6) are not produced; deferred.
- **Backups** are not independent (section 11).
- **Statistical recomputation** of the sign-flip interval limits and of the
  ablation interval used an inline script that is not saved; the values equal
  those of the saved pipeline for the reduction.

## 13. Open tasks

- Learning curves (protocol section 6, secondary metrics): **deferred**, not
  implemented; the requirement stays in the protocol.
- Any follow-up (hypotheses of section 10, E2) needs a new protocol, a new pilot
  and approval. None is started.
