# Asteroid avoidance: V3.2-A, V4.0 and V4.1

- **Record id:** EXP-2026-12-08-asteroid-avoidance
- **Analysis date:** 2026-12-08
- **Type:** evaluation of existing models, no training
- **Result status:** Verified for the values reproduced by a saved script on
  2026-12-09; Reported for the rest (see
  [Reproduction](#reproduction-2026-12-09))

## Question

Do the V3.2-A, V4.0 and V4.1 policies use radar information to avoid static
asteroids?

## Summary

Negative result. The evaluation did not establish a statistically significant
collision reduction attributable to asteroid radar information in any of the
three models. Absence of statistical significance does not establish absence
of an effect. Each version is represented by one model from one training seed,
so this is not a general claim about the method.

## Models

SHA-256 and metadata below were read from the archives on 2026-12-09.

| Model | File in `models/` | Timesteps | Training setup (from training script) |
|---|---|---|---|
| V3.2-A | `ppo_v32_shaping_300k.zip` | 301 056 | from scratch, `SpaceEnvV32Random`, no asteroids |
| V4.0 | `ppo_v4_static_3asteroids.zip` | 401 408 | fine-tuned from V3.2-A, `SpaceEnvV4`, 3 asteroids |
| V4.1 | `ppo_v41_danger_3asteroids.zip` | 501 760 | fine-tuned from V4.0, `SpaceEnvV41`, 3 asteroids, danger distance 10, scale 0.01 |

- V3.2-A: `d885df8a2ddc087fea8e0f7584c6f10ea9be66e351bd30cff4dcfe30b9bdae5a`
- V4.0: `12d952bf25c4ce43589f75a18eb6ab4d6c65d4d2136e9d8d5d57ac20616b3274`
- V4.1: `ff3ac37991bbca4bcd7aea434062d89f0896a08ae9d1b66462eeaec0a0ac3d73`

PPO (`MlpPolicy`), all models: training seed 42, learning rate 3e-4,
`n_steps` 2048, batch size 64, 10 epochs, gamma 0.99, GAE lambda 0.95,
entropy coefficient 0.01.

`system_info.txt` in each archive records the library versions at the time the
model was saved: Python 3.12.3, Stable-Baselines3 2.9.0, PyTorch 2.14.1+cpu,
NumPy 2.5.4, Gymnasium 1.4.0, Cloudpickle 3.1.2, Windows 11.

Git commit at training time: unknown. Training logs: not recorded.

## Evaluation setup

- Environment: `SpaceEnvV4(asteroid_count=3)` for all models (81 observations,
  2 actions). V4.1 differs only by a reward term, so outcomes are comparable.
- Evaluation seeds 50000-50999 (1000 episodes), `deterministic=True`.
- Code commit: `2084aca`.
- Library versions at evaluation: Python 3.12.3, Stable-Baselines3 2.9.0,
  PyTorch 2.14.1, NumPy 2.5.4, Gymnasium 1.4.0.

### Controls and conditions

- **Radar ablation:** observation indices 7-78 replaced by a scan of the same
  state with no asteroids (walls kept). Physics keeps the asteroids.
- **Direct path blocked:** the swept ship disk on the straight segment from the
  start position to the goal (90, 50) hits an asteroid (229 of 1000 episodes).
- **go-to-goal:** desired velocity `0.2 * (goal - position)`, norm limited
  to 3, divided by 5. Ignores asteroids.
- **planner:** uses true asteroid positions. 8-connected grid search (step 1)
  with clearance `ship radius + margin`, first margin of 3, 2, 1, 0.5 that
  gives a path, ending within 2 of the goal. Target is 4 path points ahead of
  the nearest one; near the path end `0.2 * (goal - position)`. Speed limited
  to `min(2, 0.2 * distance to goal + 0.3)`, divided by 5. Used only to show
  that scenarios are solvable.

## Results

Status: outcome rates, steps and fuel are **Verified**. Wilson intervals,
McNemar tests and action clipping shares are **Reported**.

Percent of 1000 episodes, 95% Wilson interval in brackets. Steps and fuel are
means over successful episodes only.

| Policy | Success | Collision | Out of bounds | Timeout | Steps | Fuel used |
|---|---|---|---|---|---|---|
| V3.2-A | 69.9 [67.0-72.7] | 25.5 [22.9-28.3] | 0.2 | 4.4 | 21.0 | 21.05 |
| V3.2-A ablated | 75.4 [72.6-78.0] | 24.5 [21.9-27.3] | 0.1 | 0.0 | 20.4 | 18.47 |
| V4.0 | 72.5 [69.7-75.2] | 24.1 [21.6-26.8] | 0.3 | 3.1 | 21.5 | 22.04 |
| V4.0 ablated | 74.0 [71.2-76.6] | 24.7 [22.1-27.5] | 0.1 | 1.2 | 21.0 | 18.90 |
| V4.1 | 68.0 [65.0-70.8] | 25.3 [22.7-28.1] | 0.3 | 6.4 | 22.0 | 22.33 |
| V4.1 ablated | 71.4 [68.5-74.1] | 26.6 [24.0-29.4] | 0.1 | 1.9 | 21.2 | 18.86 |
| go-to-goal | 77.9 [75.2-80.4] | 22.1 [19.6-24.8] | 0.0 | 0.0 | 28.5 | 9.27 |
| planner | 100 [99.6-100] | 0.0 [0.0-0.4] | 0.0 | 0.0 | 41.6 | 10.60 |

By direct path (blocked n=229, clear n=771):

| Policy | Success, blocked | Collision, blocked | Success, clear | Collision, clear |
|---|---|---|---|---|
| V3.2-A | 15.7 | 81.7 | 86.0 | 8.8 |
| V3.2-A ablated | 20.1 | 79.9 | 91.8 | 8.0 |
| V4.0 | 23.1 | 74.7 | 87.2 | 9.1 |
| V4.0 ablated | 21.8 | 78.2 | 89.5 | 8.8 |
| V4.1 | 20.1 | 78.6 | 82.2 | 9.5 |
| V4.1 ablated | 17.9 | 82.1 | 87.3 | 10.1 |
| go-to-goal | 10.9 | 89.1 | 97.8 | 2.2 |
| planner | 100 | 0.0 | 100 | 0.0 |

Paired exact McNemar tests on the same seeds (p-values):

| Comparison | Success | Collision |
|---|---|---|
| V3.2-A vs V4.0 | 0.017 | 0.15 |
| V4.0 vs V4.1 | 4.5e-5 | 0.16 |
| V3.2-A vs V4.1 | 0.14 | 0.92 |
| V3.2-A vs ablated | 1.1e-10 | 0.15 |
| V4.0 vs ablated | 0.13 | 0.51 |
| V4.1 vs ablated | 7.7e-4 | 0.053 |
| V3.2-A vs go-to-goal | 1.3e-11 | 0.0019 |
| V4.0 vs go-to-goal | 1.4e-5 | 0.093 |
| V4.1 vs go-to-goal | 1.5e-13 | 0.0055 |

18 tests were run without correction. With a Bonferroni threshold of 0.0028,
the V3.2-A vs V4.0 success difference is not significant.

Action statistics:

- Raw policy mean for `vx` was outside [-1, 1] in 65-72% of steps in
  successful episodes and 86-91% in collision episodes.
- Policy standard deviation `[vx, vy]` (Verified): V3.2-A [0.46, 0.29], V4.0
  [0.54, 0.37], V4.1 [0.65, 0.43]. Two values were corrected on 2026-12-09,
  see [Corrections](#corrections).

## Interpretation (Reported)

- The evaluation did not establish a statistically significant collision
  reduction attributable to asteroid radar information. Absence of statistical
  significance does not establish absence of an effect.
- All three models succeed less often than go-to-goal. They collide less often
  than go-to-goal when the path is blocked, but ablated models do similarly.
- V4.0 is not clearly better than V3.2-A. V4.1 succeeds less often than V4.0,
  with more timeouts and no significant change in collisions.
- The planner solved all 1000 scenarios, so failures are not explained by
  unsolvable fields.

## Hypotheses

The rejection criteria below are preliminary. They become binding only when a
separate protocol for the experiment (E1 for H1) is approved.

| Hypothesis | Test | Preliminary rejection criterion |
|---|---|---|
| H1: the ship-frame radar with world-frame actions hinders learning | train V4.0 and V4.2 from scratch, equal budgets, several seeds | V4.2 does not reduce collisions on blocked paths, or its radar ablation does not make results worse |
| H2: blocked paths are too rare in training (23% in evaluation) | vary the share of blocked scenarios | no reduction in collisions on blocked paths |
| H3: collision penalty -1 is too small | change only the penalty | no reduction without more timeouts |
| H4: higher policy standard deviation reflects entropy pressure without new useful behavior | vary only `ent_coef` | standard deviation does not respond |

No experiment testing these has been run. `SpaceEnvV42` exists (commit
`7c84179`) but has not been trained or evaluated. The H1 criterion above was
superseded on 2026-12-09 by the approved
[E1 protocol](e1-v40-vs-v42-protocol.md).

## Limitations

- One model and one training seed per version. Intervals reflect evaluation
  scenarios only.
- Only 3 static asteroids were tested.
- V4.0 and V4.1 had different total budgets, and there is no control that was
  fine-tuned for the same extra steps without the danger penalty.
- Learning curves cannot be assessed: no training logs exist.
- Discounted returns were not measured.

## Reproducibility

As written on 2026-12-08 (superseded by the reproduction below):

The evaluation, go-to-goal and planner code ran in memory and was not saved,
so reproducibility is not currently ensured. Saving the evaluation script and
its per-episode output in the repository would be needed to ensure it. The
descriptions above are meant to allow reimplementation; this has not been
checked.

## Code changes after this result

Commits `b75d559` (field generation retry), `93d11a7` (observation bounds) and
`7c84179` (V4.2) changed `src/` afterwards. Checks made with those fixes found
unchanged behavior on scenarios without retry and unchanged reward, flags and
physical state (Reported). The numbers above were not rerun.

## Reproduction (2026-12-09)

- Command: `.venv\Scripts\python.exe experiments/evaluate_e1.py reproduce`
- Commit: `f64cd5e`, clean working tree.
- Same three models (SHA-256 checked), seeds 50000-50999,
  `deterministic=True`, same library versions.
- Raw output, local only (git-ignored), in `results/e1/evaluation/reproduce/`:
  - `episodes.csv`: `4a69566bbe582be5e53741b487ced5a8e82da9ccd867a33c89e5c8ef12fd456e`
  - `per_model.csv`: `0d6f0b02c78cf07ac84b080e5440f6dc132fb9ab1f4dd59f6b87cf7423d54c1d`
  - `config.json`: `eb8323af4d90cd8be2cc83275588f7f44cbadf75207d81072a3633a908f17399`

| Values | Outcome | Status |
|---|---|---|
| success, collision, out of bounds, timeout, steps, fuel | match | Verified |
| blocked and clear split (229 blocked) | match | Verified |
| policy standard deviation | 4 of 6 match, 2 corrected | Verified |
| Wilson intervals, McNemar p-values, `vx` clipping shares | match when recomputed from `episodes.csv` | Reported: that code was not saved |

The interpretation depends on the McNemar tests and stays Reported.
Reproduction does not add training seeds: each version is still one model.

## Corrections

| Date | Value | Previously | Now | Reason |
|---|---|---|---|---|
| 2026-12-09 | V3.2-A policy std, `vx` | 0.47 | 0.46 (0.4647) | rounding error in manual transcription |
| 2026-12-09 | V4.0 policy std, `vy` | 0.38 | 0.37 (0.3746) | rounding error in manual transcription |

The corrections do not change the conclusions.
