# E1 protocol: ship-frame versus world-frame radar (V4.0 vs V4.2)

- **Status:** Planned. Protocol approved by the project owner on 2026-12-09.
- **Drafted:** 2026-12-09
- **Not approved by this:** training. The pilot and the main runs each need a
  separate permission. No results exist.
- **Code base at drafting:** commit `8114227`. A final commit is frozen before
  training.
- **Implementation (2026-12-13):** `experiments/train_e1.py` and
  `experiments/evaluate_e1.py` exist. No real E1 training or evaluation has been
  run. Remaining gaps are listed in [e1-open-tasks.md](e1-open-tasks.md).

## 1. Question and hypothesis

Does a world-frame radar help PPO avoid static asteroids?

**H1:** with identical training, V4.2 collides less than V4.0 in scenarios
where the direct path to the goal is blocked, and this advantage depends on
asteroid information in the radar.

## 2. Groups

| | Control | Experimental |
|---|---|---|
| Environment | `SpaceEnvV4(asteroid_count=3)` | `SpaceEnvV42(asteroid_count=3)` |
| Radar rays | ship frame | world frame |

The radar frame is the only changed factor. Physics, controller, reward,
spaces and field generation are identical. Both groups are trained **from
scratch**; no existing model is loaded.

## 3. Training

- PPO `MlpPolicy`, default network; learning rate 3e-4, `n_steps` 2048,
  batch size 64, 10 epochs, gamma 0.99, GAE lambda 0.95, clip range 0.2,
  entropy coefficient 0.01; one environment; `device="cpu"`.
- Only the final model of each run is evaluated. No checkpoint selection.
- All runs are reported. A crashed run is repeated from the start with the
  same seed, in a new directory, and the failure is recorded. No seed is
  replaced.
- Exceptions: a run that can be recovered is registered without repeating the
  training (section 9, "Registration recovery") and may be repeated only after
  a code fix (section 9, "Repeating a run").

### Budget

Stable-Baselines3 collects complete rollouts until the requested number of
steps is reached. With one environment a rollout is `n_steps` = 2048 steps.
A request of 500 000 steps would therefore run 245 rollouts.

- Budget per run: **245 rollouts = 501 760 environment steps**.
- The script requests `total_timesteps=501760` and checks that the saved
  `num_timesteps` equals it.

### Seeds

| Purpose | Training seeds | Evaluation seeds |
|---|---|---|
| Pilot | 999 (998 for a repeated pilot) | 70000-70499 (500 scenarios) |
| Main experiment | 100-109, each used in both groups | 60000-61999 (2000 scenarios) |

- Final evaluation seeds 60000-61999 are not used for any pilot, debugging or
  script test. They are used once, after all 20 models exist.
- Seeds 50000-50999 are not reused: that evaluation motivated H1.
- Pilot models and results are excluded from the analysis.

## 4. Pilot and amendment rules

One run per group (seed 999), then evaluation on the pilot evaluation seeds.
The pilot checks the pipeline, run time and whether the basic task is learned.

**May change after the pilot:**
- fixes of defects in the training or evaluation scripts, with a test;
- logging, storage and run scheduling;
- the budget, only by this rule: if mean success in clear scenarios is below
  80% in either group, the budget of **both** groups is doubled to 490
  rollouts (1 003 520 steps) and the pilot is repeated once with seed 998. If
  it still fails, the experiment stops and the protocol is revised.

**How the budget rule is applied (amendment of 2026-12-15, section 12).** The
rule above is unchanged; this fixes how it is read and enforced:

- The pilot has one model per group, so "mean success in clear scenarios" is
  `success_clear` of that model in the **intact** condition (not ablated),
  taken from the pilot evaluation. Each group is checked separately; the groups
  are never pooled or compared.
- 80.0% passes; "below 80%" fails. A pilot passes only if both groups pass: the
  budget is then 501 760.
- If at least one group fails, the repeated pilot (seed 998, 1 003 520 steps,
  the same evaluation seeds) is required and is judged by the same rule in both
  groups. If both pass, the budget is 1 003 520. If it fails, the experiment
  stops.
- The repeated pilot may be trained and evaluated only after a complete, valid
  pilot evaluation that did not pass. A technical failure is not a pilot that
  did not pass: it never doubles the budget and never allows the repeat.
- No minimum number of clear scenarios is added. Zero clear scenarios, missing,
  invalid or contradictory data block the decision.
- The decision is enforced by code (section 9, "Final budget validation").

**May not change because of pilot results:** hypothesis, groups, environment
code, reward, hyperparameters, main seeds, metrics, ablation, statistical
method and decision thresholds. The difference between the two pilot models is
not used for any decision.

**Procedure.** Every change is written in section 12 with date, reason, the
pilot evidence and the affected sections, approved by the user and committed
**before the first main run**. A change that would be forbidden above requires
a new protocol version, a new pilot and unused seeds.

After the first main run starts, sections 1-10 are frozen. A defect found later
that affects results invalidates all runs of both groups; they are kept,
marked Invalid, and the reason is recorded.

## 5. Evaluation

The same 2000 scenarios for every model, `deterministic=True`.

**Blocked scenario:** the swept ship disk on the straight segment from start to
goal hits an asteroid. About 23% in the earlier evaluation (Reported).

### Radar ablation

Radar readings are replaced by a scan of the same state **without asteroids,
walls kept**, **in the model's own frame** (ship heading for V4.0, angle 0 for
V4.2). Physics keeps the asteroids.

Ablation effect of a model = blocked collision rate with ablation minus
blocked collision rate without it. A positive value means the asteroid
information reduces collisions.

### Reference policies

go-to-goal and the planner described in
[the 2026-12-08 record](2026-12-08-asteroid-avoidance-v32-v40-v41.md), on the
same seeds. They set the scale and are not part of the hypothesis test.

## 6. Metrics

**Primary:** collision rate in blocked scenarios, one value per trained model.

**Guard:** success rate over all scenarios.

**Secondary (descriptive):** success, collision, out-of-bounds and timeout
rates, overall and by blocked/clear; steps and fuel in successful episodes;
minimum clearance; action clipping rate; policy standard deviation; learning
curves.

## 7. Statistics

- The unit of analysis is the **trained model** (n = 10 per group), not the
  episode.
- Primary comparison: differences `V4.0 - V4.2` paired by training seed, exact
  two-sided sign-flip permutation test of the mean difference (1024
  assignments), alpha 0.05.
- Report the mean difference, its 95% t interval (df = 9) and all 10 pairs.
- Also report the 95% interval obtained by inverting the sign-flip test
  (defined below).
- Ablation effect of V4.2: the same test on its 10 values against zero.
- Secondary metrics: intervals only, no significance claims.

### Sign-flip interval

The interval contains every shift `m` for which the two-sided sign-flip test
of the values `d_i - m` gives p > 0.05, where `d_i` are the 10 paired
differences.

It is computed exactly, without a grid search or random sampling:

1. take the mean of every non-empty subset of the 10 differences (1023 values);
2. sort them;
3. the lower limit is the 25th smallest value and the upper limit is the 25th
   largest value.

The limits are included. 25 is the smallest count `k` with
`(1 + k) / 1024 > 0.025`. The coverage under the symmetry assumption is at
least 1 - 50/1024 = 95.1% for continuous data.

### Assumptions

- Training runs with different seeds are independent.
- Sign-flip test: under the null hypothesis each paired difference is
  symmetric around zero, so its sign is exchangeable.
- t interval: the mean of the 10 differences is approximately normally
  distributed.
- Pairing shares the seed and therefore the initial weights, but trajectories
  diverge. Pairs may be weakly correlated; this affects precision, not the
  validity of the paired test.

### Limits with 10 training seeds

- Normality and symmetry cannot be checked reliably with 10 values.
- Rates are bounded and training can be bimodal (some seeds fail to learn), so
  the t interval may have less than 95% coverage. All 10 values are plotted.
- The smallest possible two-sided p-value is 2/1024.
- Statistical power was not computed: the variation between seeds is unknown.
  Effects below the target size can easily be missed.
- Evaluation noise within a model (about 460 blocked scenarios) is part of the
  variation between models and is not modelled separately.

## 8. Decision rules (fixed before training)

**Validity check first.** If either group has mean success below 80% in clear
scenarios, the basic task was not learned and the result is **inconclusive**.

**H1 supported** only if all hold:
1. mean reduction of blocked collisions is at least **10 points**, p < 0.05;
2. mean V4.2 ablation effect is at least **5 points**, p < 0.05;
3. V4.2 mean overall success is not more than 5 points below V4.0 (point
   estimate, not a test).

**H1 rejected** (for this setup) if the upper limits of **both** 95% intervals
of the reduction are below 10 points: an effect of the target size is
excluded.

**Otherwise inconclusive.** A non-significant difference alone does not reject
H1 and does not show that there is no effect.

If condition 1 holds but 2 fails, report that V4.2 performs differently but
the gain is not shown to come from asteroid information.

All conditions must hold together for support, so no multiplicity correction
is applied to them.

## 9. Model protection

- Outputs only under `models/e1/<group>/seed<seed>/`, or
  `seed<seed>-rerun<k>/` for a repeated run.
- The training script stops if that directory exists; it has no overwrite
  option. Existing models are never written.
- Checkpoints every 50 000 steps (diagnostics only).
- SHA-256 of every final model is written to a manifest and checked before
  evaluation.
- The checksums of the 32 existing models are verified before and after.

### Provenance

- **Before training** the working tree must be clean (`git status --porcelain`
  is empty) and the current commit is recorded. Otherwise nothing is trained.
- **After training** the commit must be unchanged and the tree still clean.
- Training is also refused if the run is already registered, if a registered run
  of the same mode has another commit or budget, or if a run directory exists.
  Therefore HEAD does not change between the runs of one mode.

### Registration

A model is registered only by an entry in `models/e1/manifest-<mode>.json`
(path, SHA-256, step count, commit). A model file or `run.json` alone does not
make a model valid. A failed run is not registered:

| `stage` in `failure.json` | Failure |
|---|---|
| `training` | training, saving, step-count check or hashing failed |
| `provenance` | the commit changed, the tree is not clean, or this could not be checked or recorded |
| `registration` | the manifest entry could not be added |

Nothing of a failed run is deleted or overwritten: model, checkpoints, logs,
`config.json`, `run.json` and `failure.json` are kept and the run is reported.
A killed process or a power loss may leave no `failure.json`.

### Registration recovery

`train_e1.py <mode> --group <g> --seed <s> [--rerun <k>] [--budget <b>] --recover`
registers an existing model. It never trains. All conditions must hold:

1. The mode, group and seed are approved; `--budget` is given for `final` only.
2. The tree is clean and HEAD equals the training commit.
3. No later attempt (`rerun<k+1>`) exists. Any directory of that name in
   `models/e1/` or `results/e1/training/` counts, even an empty one.
4. `model.zip`, `config.json`, `run.json` and `failure.json` exist and
   `recovery.json` does not.
5. `failure.json` has stage `registration` and records a clean, unchanged commit
   before and after training.
6. `config.json` matches the request and the protocol: mode, group, seed, rerun,
   budget, environment and its arguments, policy, hyperparameters, one
   environment, CPU, no source model, commit, clean tree.
7. `run.json` matches the model path, budget, commit and end state.
8. The SHA-256 of `model.zip` equals the one in `run.json`. Only then is the
   archive opened: step count, seed and hyperparameters (except clip range) must
   match.
9. Either the manifest accepts a new entry (the run is not registered and the
   other runs have the same commit and budget), or it already holds the entry of
   an earlier, partial recovery: it has `recovered_at`, its path, SHA-256, step
   count and commit all match, and `recovery.json` is missing. Then only
   `recovery.json` is written and the manifest is not changed. Conditions 1-8
   apply in both cases. An entry without `recovered_at` is refused.

Recovery adds a manifest entry with `recovered_at` and writes `recovery.json`;
no other record of the run is changed. If only writing `recovery.json` failed,
running the command again completes it without a second entry. Recovered runs
are named in the experiment record.

A run that meets these conditions is recovered, not repeated. The only
exception is a code fix (see "Repeating a run").

### Repeating a run

`--rerun <k>` starts attempt `k`. It needs attempt `k-1`, and all the rules of
"Provenance" still apply. Earlier attempts are checked from `k-1` backwards,
up to the first one with a `config.json`, so an empty directory cannot hide an
older attempt. The check reads only and uses the same function as recovery, at
the commit and budget recorded by the attempt.

Damage to the records of one attempt and damage to the manifest are different
cases. The records of an attempt describe that run only, so confirmed damage
proves that it cannot be recovered. The manifest describes all runs of a mode,
so a damaged or unreadable manifest proves nothing and blocks every repeat. A
missing manifest counts as empty.

- **Refused:** the manifest is damaged or cannot be read; an earlier attempt can
  be recovered and no code fix is given; it has `recovery.json` but no manifest
  entry; or its state cannot be determined (read or access error,
  `config.json` of another run, unexpected error).
- **Allowed:** recovery is proven impossible: a required file of the attempt is
  missing, its record or `model.zip` is damaged or does not match, the failure
  was not at the registration stage, or an intact manifest rejects the entry.

#### Code fix

`--code-fix "<reason>"` allows repeating a run that could be recovered. Before
the command is run, the experiment record states:

1. the concrete defect;
2. its effect on the experiment;
3. why it justifies training again.

`<reason>` names that defect. A cosmetic change (comments, formatting, renaming
without a change of behaviour) is not a valid reason.

The script requires a non-empty reason and a HEAD that is a later commit than
the one of the nearest started attempt and changes at least one `.py` file in
`src/` or `experiments/`. Documentation changes do not count. The script cannot
check the three points above or tell a cosmetic change from a fix. The option
overrides no other rule.

#### Defect found during a series

If a defect that affects the experiment is found after at least one model of a
mode is registered, the series of that mode is stopped. No run of the mode is
trained, repeated or recovered until the project owner approves how to proceed.
Nothing is deleted. The script does not enforce this.

### Run lock

Training and recovery of one group and seed hold the same Windows named mutex
for their whole duration, so they cannot run at the same time. The system
releases it if the process dies. Other platforms are refused.

### Final budget validation

The budget of the final series is not chosen. `src/galactica/evaluation/e1_budget.py`
derives it from the pilot evaluation (section 4) and checks it:

- `train_e1.py` (`run`, `recover`, so also `--rerun`) and `evaluate_e1.py` refuse
  the `final` mode unless `docs/experiments/e1-data/e1-final-budget.json` exists
  and equals the record recomputed from disk, and `--budget` equals its budget.
  The check runs before the run lock and before anything is written.
- The record is created by `experiments/propose_e1_budget.py` (never overwrites),
  reviewed and **committed by the project owner after the pilot evaluation and
  before the first main run**. The clean-tree rule guarantees that it is
  committed. Editing the record cannot change the budget: it is recomputed.
- The record binds the decision to SHA-256 values: the pilot manifest, the model
  of each group, and `config.json`, `episodes.csv`, `per_model.csv` of the
  evaluation. The evaluation writes the manifest hash and the path and SHA-256 of
  every model it loaded into its own `config.json`; the check requires them to
  equal the registered models. Success counts are recomputed from `episodes.csv`
  and must equal `per_model.csv`.
- Everything must be consistent: both groups present, training seed 999 (998),
  budget of the manifest and of the saved model, evaluation seeds exactly
  70000-70499 without repeats, 500 episodes per model, no clear-scenario count
  of zero. Traces of a repeated pilot (manifest, models, logs, evaluation, seed
  998) while the pilot passed block the final series.
- `train_e1.py pilot-repeat` and `evaluate_e1.py pilot-repeat` are refused unless
  the pilot evidence is valid and the pilot did not pass. Recovery of a trained
  repeat is not gated.

#### Technical failure or defective pilot evaluation

If a pilot or repeated-pilot run or evaluation fails technically, or the
evaluation is found to be defective (for example a script defect, or a run that
stopped midway), the series is **stopped**:

1. nothing is deleted, renamed or overwritten; all models, logs, evaluation
   directories and records are kept;
2. no final run is started and no budget is approved;
3. the project owner decides separately how to continue, and the decision is
   recorded in section 12 before any further run.

There is no automatic repetition of an evaluation. An evaluation directory that
already exists blocks a new evaluation of that mode by design.

### Limits of recovery

- It detects mistakes and corruption, not a consistent forgery of all records.
- A run without `failure.json` cannot be recovered and is repeated.
- It works only at the training commit. If the failure needs a code fix, the run
  is repeated with `--code-fix`. The common commit of a mode still applies (see
  "Provenance"), so this works only while no run of the mode is registered.
- Provenance compares only the state before and after training. A temporary
  change that was reverted, or a change to Git-ignored files such as installed
  packages, is not detected.
- Library and platform versions are recorded but not verified by recovery.
- The run lock covers one Windows computer. It does not protect a folder shared
  between computers.
- A manifest that was deleted, or edited so that it stays valid, is not
  necessarily detected.
- If attempt `k` can be recovered and a directory of `k+1` exists without a
  `config.json` (created by hand or by an early crash), `--rerun` requires
  recovery and recovery refuses the later attempt. Only a code fix allows a new
  run; if other runs of the mode are registered, the seed stays blocked until
  the protocol is amended. Nothing is deleted to get around this.

## 10. Logs, results and backup

In `results/e1/` (git-ignored), never overwritten:
- per run: `config.json` (commit, clean tree, hyperparameters, seed, library
  versions), Monitor CSV with outcome fields, SB3 CSV log;
- per run, when applicable: `run.json`, `failure.json`, `recovery.json`;
- `config.json` of a repeated run records under `repeat` why earlier attempts
  were not recovered and, for a code fix, the reason, the previous attempt, both
  commits and the changed files;
- evaluation: one row per model, scenario seed and condition.

Tracked in Git under `docs/experiments/e1-data/`: configs, model manifest and
per-model aggregate table.

Training and evaluation stop if the working tree is not clean.

### Backup outside Git

Raw results and models are not in Git, so they are copied outside the
repository:

- two copies, at least one on a different physical device or external storage;
- after the pilot, after training and after evaluation, each in a new dated
  directory; no copy is overwritten;
- contents: all of `results/e1/` and `models/e1/`, plus a SHA-256 manifest of
  every file, checked after copying;
- the date and location label of each backup are recorded in the experiment
  record.

The backup locations are **not chosen yet**; they must be set before the pilot.

## 11. Limitations

- Applies to 3 static asteroids, this budget and these hyperparameters.
- Heading-dependent thrust and the radar's neglect of ship width remain in
  both groups.
- The control is a new V4.0 trained from scratch, not the existing V4.0 model.

## 12. Amendments

- **2026-12-09, before any training.** Approved by the project owner:
  the budget doubling rule (section 4) and the requirement that both intervals
  exclude the target effect for rejection (section 8). Added the definition of
  the sign-flip interval (section 7). No pilot evidence involved.
- **2026-12-13, before any training.** Approved by the project owner:
  documentation of provenance, registration and registration recovery, the
  exception to repeating a failed run and the rule that a recoverable run is
  recovered (sections 3, 9 and 10), and the implementation status in the header.
  No pilot evidence involved. Hypothesis, groups, hyperparameters, seeds,
  budget, metrics, statistics and decision rules are unchanged.
- **2026-12-13, before any training.** Approved by the project owner: rules for
  repeating a run, the code-fix exception and its documentation, stopping a
  series after a defect, and the run lock (sections 3, 9 and 10). No pilot
  evidence involved. Hypothesis, groups, hyperparameters, seeds, budget,
  metrics, statistics and decision rules are unchanged.
- **2026-12-15, before any training.** Approved by the project owner: how the
  budget rule of section 4 is read and enforced (intact condition, one model per
  group, 80.0% passes, no minimum of clear scenarios, a repeated pilot only after
  a valid pilot that did not pass, a technical failure never doubles the
  budget), the final budget validation with its approval record and the
  procedure for a technical failure or a defective evaluation (sections 4 and 9).
  No pilot evidence involved. Hypothesis, groups, hyperparameters, seeds,
  budgets, metrics, statistics and decision rules are unchanged.
- **2026-12-15, before any training.** Deviation from section 10 ("Backup
  outside Git"), approved by the project owner **for the pilot stage only**. The
  pilot starts with one verified local copy,
  `E:\GALACTICA_BACKUP\2026-12-15_pre-pilot` (59 files of `models/`, `results/`
  and `docs/`, SHA-256 of every file checked after copying; created before any
  E1 model existed). `E:` and `C:` are two partitions of the same physical SSD,
  so this copy does not protect against a failure of the disk, theft or loss of
  the computer. The requirement of two copies, at least one on a different
  physical device or external storage, is **not fulfilled**. The owner accepts
  the risk of losing the pilot data for this stage. The independent backup is to
  be made before the final series; backups after the pilot training and after
  the pilot evaluation are still to be made in new dated directories. No pilot
  evidence involved. Hypothesis, groups, hyperparameters, seeds, budgets,
  metrics, statistics and decision rules are unchanged.
- **2026-12-16, before any main run.** Deviation from section 10 ("Backup outside
  Git"), approved by the project owner **for the main series of E1** (training of
  the 20 models), in the same form as the pilot deviation of 2026-12-15. All
  backups of GALACTICA-RL are kept locally in `E:\GALACTICA_BACKUP\`, each in its own
  subdirectory named with the date and time, never overwriting an earlier copy, with
  SHA-256 checked after copying. No cloud storage (OneDrive) is used. `E:` and `C:`
  are two partitions of the same physical SSD, so these copies do not protect
  against a failure of the disk, theft or loss of the computer. The requirement of
  two copies, at least one on a different physical device or external storage, is
  **not fulfilled**, and the owner accepts the risk of losing the data of the main
  series. This record covers the main series only; a deviation for the final
  evaluation or the analysis, if wanted, needs its own decision. No pilot evidence
  involved. Hypothesis, groups, hyperparameters, seeds, budgets, metrics,
  statistics and decision rules are unchanged.
- **2026-12-16, execution record of the main series.** All 20 models were
  trained and registered at commit `9ddbad7`
  ([record](2026-12-16-e1-main-training.md)). One deviation from a planned single
  pass: the first attempt of v42 seed 106 was stopped by Claude Code because of low
  system memory; it could not be recovered and was repeated from scratch
  (`--rerun 1`, approved by the project owner) with the same seed, budget,
  hyperparameters and commit, as sections 3 and 9 provide. The attempt is kept. The
  backup deviation above applied: the final local copy is
  `E:\GALACTICA_BACKUP\2026-12-16_1926_after-final-training` on the same physical
  SSD. No final evaluation has been run. This entry changes no rule; the status
  lines in the header describe the state before training.
- **2026-12-18, before the final evaluation.** Deviation from section 10 ("Backup
  outside Git"), approved by the project owner **for the final evaluation of E1**
  (84 000 episodes, seeds 60000-61999), in the same form as the deviations of
  2026-12-15 and 2026-12-16. The owner is aware that the backup is kept on the same
  physical SSD (`E:` and `C:` are partitions of one disk) and accepts the risk of
  losing the models, results and the evaluation output together. The requirement of
  a copy on a different physical device or external storage is **not fulfilled**.
  The current local copy is
  `E:\GALACTICA_BACKUP\2026-12-16_1926_after-final-training`: its 408 files match
  `SHA256SUMS.txt` and the 350 files of `models/e1/` and `results/e1/` were
  identical to it on 2026-12-18. A new dated local copy is to be made after the
  evaluation. This record covers the final evaluation only; the analysis and the
  report need their own decision if wanted. No evidence from any evaluation is
  involved. Hypothesis, groups, hyperparameters, seeds, budgets, metrics,
  statistics and decision rules are unchanged.
- **2026-12-18, difference of the code from the training commit.** Before the final
  evaluation, `src/` and `experiments/` differ from commit `9ddbad7` (the training
  commit of all 20 models) only by files added in commit `ff2a33f`:
  `src/galactica/evaluation/e1_report.py`, `experiments/report_e1.py` and
  `tests/test_e1_report.py`. They form a post-hoc report that reads evaluation
  outputs; `evaluate_e1.py` does not import them. No existing file of `src/`,
  `experiments/` or `tests/` and no dependency file changed since `9ddbad7`
  (checked with `git diff 9ddbad7 HEAD`). This entry changes no rule.
- **2026-12-18, execution record of the final evaluation.** The final evaluation
  was run once (`evaluate_e1.py final --budget 501760`, commit `f499461`, exit code
  0): 20 models x 2 conditions and 2 reference policies on seeds 60000-61999,
  84 000 episodes. The decision by section 8 is **H1 supported**
  ([report](2026-12-18-e1-final-report.md)). The post-hoc report
  (`report_e1.py`) was run after it. The title of the ablation plot was cut off;
  the report code was corrected (layout only, with a regression test) and the plots
  were written to a new directory, keeping the original. This entry changes no rule,
  method, threshold or result. The status lines in the header describe the state
  before training.
- **2026-12-18, backup deviation for the analysis and the final report.**
  The deviation from section 10 ("Backup outside Git") recorded above is extended
  by the project owner to the **analysis and the final report of E1**, in the same
  form: local copies in `E:\GALACTICA_BACKUP\` on the same physical SSD as `C:`,
  never overwriting an earlier copy, SHA-256 checked, no cloud storage. The
  requirement of a copy on another physical device or external storage remains
  **not fulfilled** and the owner accepts the risk. This covers the final backup
  made after the documentation of E1; any further stage needs its own decision.
