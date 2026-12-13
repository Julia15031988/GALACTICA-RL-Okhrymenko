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
- One exception: a run whose training finished and passed the provenance check,
  but whose registration failed, may be registered without repeating the
  training (section 9, "Registration recovery").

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
3. No later attempt (`rerun<k+1>`) exists.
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

A run that meets these conditions is recovered, not repeated.

### Limits of recovery

- It detects mistakes and corruption, not a consistent forgery of all records.
- A run without `failure.json` cannot be recovered and is repeated.
- It works only at the training commit. If the failure needs a code fix, the run
  is repeated; the common commit of a mode then applies (see "Provenance").
- Provenance compares only the state before and after training. A temporary
  change that was reverted, or a change to Git-ignored files such as installed
  packages, is not detected.
- Library and platform versions are recorded but not verified by recovery.
- Recovery must not run while a rerun of the same seed is being started.

## 10. Logs, results and backup

In `results/e1/` (git-ignored), never overwritten:
- per run: `config.json` (commit, clean tree, hyperparameters, seed, library
  versions), Monitor CSV with outcome fields, SB3 CSV log;
- per run, when applicable: `run.json`, `failure.json`, `recovery.json`;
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
