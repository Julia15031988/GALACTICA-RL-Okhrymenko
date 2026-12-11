---
name: rl-experiment-analyzer
description: Analyze GALACTICA-RL PPO experiments without training or editing code. Use when asked to evaluate or compare models, review training metrics, reward shaping, action clipping, radar sensitivity or obstacle avoidance, or check methodology and reproducibility.
argument-hint: "[models, versions or question to analyze]"
---

# RL Experiment Analyzer

Analyze the GALACTICA-RL experiment described in: $ARGUMENTS

If no target is given, ask which models or versions to analyze.
Follow CLAUDE.md. Report in Ukrainian.

## Hard limits

- Never call `learn()` or run `experiments/train_*.py`.
- Never create, edit, delete or rename project files, models or results.
- Never install dependencies, commit or push.
- Run analysis code from stdin with `.venv`, with
  `PYTHONDONTWRITEBYTECODE=1` and `PYTHONPATH=src`; for tests add
  `-p no:cacheprovider`.
- Read an experiment script before running it. Do not run it if it writes
  files or opens plot windows; reproduce the computation in memory instead.
- If a check needs a file or a code change, describe it and ask first.

## Workflow

1. **Scope.** State the question, models, environment classes and metrics.
2. **Provenance.** For each model record the file, SHA-256, `num_timesteps`,
   seed and PPO hyperparameters (the `data` entry of the zip), the training
   script, source model and training environment. Mark what is unknown.
3. **Read the code** of the environments and scripts involved. Do not rely on
   docstrings, file names or earlier reports.
4. **Run the checks** below that are relevant to the question.
5. **Report** in the format at the end.

## Checks

### Training metrics
- Use only logs that exist (`results/**/monitor.csv`, saved output).
  If there are none, say that learning curves cannot be assessed.
- Look at episode return and length trends, and plateaus.
- Do not compare returns across different reward functions.

### Model performance
- Same evaluation seeds, episode count, environment config and
  `deterministic` setting for all models. Default: seeds 50000-50999.
- Report success, collision, out-of-bounds and timeout separately, plus
  steps and fuel used (state whether for successful episodes only).
- Give a 95% Wilson interval for each rate. For two models on the same seeds,
  compare paired outcomes (McNemar).
- Evaluation intervals do not measure variation between training seeds.

### Reward shaping
- Derive the reward from code, term by term, including parent classes.
- For potential-based shaping check: same gamma as PPO, terminal potential,
  truncation handling. Nonzero terminal potential breaks policy invariance.
- Judge shaping by discounted return, not by one step's reward.
- List non-potential terms and how an agent could exploit them.
- Compare the magnitudes of progress, shaping, penalties and bonuses.

### Action clipping
- Compare the raw policy mean with the action space bounds.
- Report the share of steps with each component clipped, split by outcome,
  and the policy standard deviation.
- In hierarchical environments also check engine command saturation in
  `VelocityController`.

### Radar sensitivity and obstacle avoidance
- Main ablation: replace radar readings with a scan of the same state with
  no asteroids, keeping walls. Physics keeps the asteroids.
- Do not use "all rays = 1.0" as an empty field: it also removes walls.
- Report outcomes with and without the ablation on the same seeds.
- Split episodes by whether the straight path to the goal is blocked.
- Compare with a simple go-to-goal baseline that ignores obstacles.
- Check coordinate frames of observations and actions.
- A change in action under perturbed input shows sensitivity, not avoidance.

### Reproducibility
- Training and evaluation seeds, number of training seeds.
- Equal timestep budgets and a control run for each changed factor.
- Library versions, commit hash, uncommitted changes.
- Git-ignored models and results, overwrite risk, relative paths.
- Evaluation scenarios that the agent could not solve physically.

## Evidence labels

- **Verified**: reproduced in this session; cite `file:line` or the exact run.
- **Reported**: taken from an earlier document or log, not reproduced.
- **Hypothesis**: plausible explanation not yet tested; say how to test it.

Never fill in missing numbers. A failed or skipped check is reported as such.

## Report format

1. Short answer to the question.
2. Setup: models, environments, seeds, episodes.
3. Results table with intervals.
4. Findings, ordered by severity, each with its evidence label.
5. Recommended controlled experiments. For each: hypothesis, the single
   factor changed, control, seeds, timestep budget, metric, and what result
   would reject the hypothesis. State whether it needs training or code
   changes, and therefore approval.
6. Limitations of this analysis.
