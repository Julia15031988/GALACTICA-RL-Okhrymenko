# GALACTICA-RL

Autonomous space navigation through deep reinforcement learning.

## Goal

Study autonomous navigation of a spacecraft through an asteroid field in a
2D simulation:

- avoid collisions;
- minimize fuel consumption and navigation time;
- compare agents under controlled experimental conditions.

This is a research project. Obstacle avoidance has **not** been achieved yet,
see [Current status](#current-status).

## Technology stack

Python 3.12, PyTorch, Stable-Baselines3 (PPO), Gymnasium, NumPy, Matplotlib,
pytest, Ruff. Version ranges are in [`pyproject.toml`](pyproject.toml).

## Architecture

```
src/galactica/
  environment/    physics, radar, collisions, path validation, environments
  agents/         random, heuristic and PPO agents
  evaluation/     metrics and agent comparison
  visualization/  plots
experiments/      training, evaluation and diagnostic scripts
tests/            automated tests
docs/             research documentation
models/, results/ local artifacts, not stored in Git
```

From V3 on, control is hierarchical: PPO outputs a desired velocity in the
world frame, and `VelocityController` turns it into engine commands for the
maneuvering physics of `SpaceEnvV2`.

## Environment versions

| Version | Class | Main change | Added in |
|---|---|---|---|
| V1 | `SpaceEnv` | 25 observations, steering and thrust, 16-ray radar | initial commits |
| V2 | `SpaceEnvV2` | 81 observations, 72-ray radar, 3 engine actions | `5998d40` |
| V3 | `SpaceEnvHierarchical` | 2 actions: desired velocity | `f0ae446` |
| V3.1 | `SpaceEnvHierarchicalRandom` | randomized initial state | `f0ae446` |
| V3.2-A | `SpaceEnvV32`, `SpaceEnvV32Random` | potential-based reward shaping | `f0ae446` |
| V4.0 | `SpaceEnvV4` | static asteroids, navigable fields | `2084aca` |
| V4.1 | `SpaceEnvV41` | penalty for approaching asteroids | `2084aca` |
| V4.2 | `SpaceEnvV42` | V4.0 with a world-frame radar | `7c84179` |

V4.2 extends V4.0, not V4.1.

Defect fixes applied to existing versions:

- `b75d559`: asteroid field generation retries only after a failed placement.
- `93d11a7`: terminal observations stay inside the observation space.

Known limitations:

- Up to V4.1 the radar rotates with the ship, while actions are world-frame.
- Longitudinal and lateral thrust differ, so the response depends on heading.
- The radar does not account for the width of the ship.

## Current status

**Asteroid avoidance.** In an evaluation of one V3.2-A, one V4.0 and one V4.1
model, no statistically significant collision reduction attributable to
asteroid radar information was established. Absence of statistical
significance does not establish absence of an effect. Outcome rates were
reproduced with a saved script (*Verified*); the significance analysis is
*Reported*. See the
[experiment record](docs/experiments/2026-12-08-asteroid-avoidance-v32-v40-v41.md).

**E1: V4.0 vs V4.2 (complete, H1 supported).** Ten V4.0 and ten V4.2 models
were trained from scratch (501 760 steps each, seeds 100-109) and evaluated once
on 2000 shared scenarios (seeds 60000-61999). In scenarios where the direct path
to the goal is blocked, V4.2 collided in 7.4% of the episodes and V4.0 in 71.3%
(mean reduction 63.9 points, 95% t interval [60.1; 67.7], exact sign-flip
p = 0.002); removing asteroids from the V4.2 radar raised its blocked collisions
by 69.6 points. By the pre-registered decision rules H1 is **supported** for this
setup (three static asteroids, one budget, 10 seeds per group). Why the frame
matters is a hypothesis that is not tested here. See the
[E1 final report](docs/experiments/2026-12-18-e1-final-report.md). Learning
curves are a deferred task.

**V4.2.** Implemented, covered by tests and evaluated in E1.

V4.2 has the same observation and action spaces as V4.0, so older policies
load without an error. Their radar inputs mean something else: do not
evaluate or fine-tune them in V4.2.

## Getting started

Commands are for Windows and are run from the repository root.

```
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Scripts that call `learn(progress_bar=True)` also need `tqdm` and `rich`,
which are not listed in `pyproject.toml`.

### Tests and lint

```
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check src tests experiments
```

Trained models are not stored in Git. Checkpoint tests are skipped when the
files are absent. To require them:

```
.venv\Scripts\python.exe -m pytest -m checkpoint --require-checkpoints
```

Use `--models-dir=<path>` (with `=`) for models stored elsewhere. Ruff
currently reports known style issues in older files.

### Running experiments

```
.venv\Scripts\python.exe experiments/evaluate_v4.py
```

This evaluates the V4.0 model and needs the local file
`models/ppo_v4_static_3asteroids.zip`.

`experiments/train_*.py` starts training and writes to `models/`. The existing
training scripts **overwrite** their output files: back up models first.

## Claude Code Skills

Project skills in `.claude/skills/`:

| Skill | Purpose |
|---|---|
| `rl-environment-reviewer` | review correctness of the simulation code |
| `rl-experiment-analyzer` | evaluate and compare trained models without training |
| `research-documenter` | record architecture, experiments, results and decisions |

Project rules for Claude Code are in [`CLAUDE.md`](CLAUDE.md).

## Reproducibility rules

- Compare models on identical evaluation seeds, episode count and environment
  configuration.
- Compare training variants with equal timestep budgets and a control.
- Do not claim an improvement from a single training seed.
- Report success, collision, out-of-bounds and timeout separately, plus steps
  and fuel.
- Record commit, configuration, seeds, library versions, source model, model
  SHA-256 and training logs.
- Never overwrite models or results; keep negative results.
- Label statements as Verified, Reported, Hypothesis or Planned.

## Documentation

- [E1 final report: V4.0 vs V4.2](docs/experiments/2026-12-18-e1-final-report.md)
  (H1 supported)
- [E1 protocol: V4.0 vs V4.2](docs/experiments/e1-v40-vs-v42-protocol.md)
- [E1 pilot record](docs/experiments/2026-12-15-e1-pilot.md) and
  [E1 main training record](docs/experiments/2026-12-16-e1-main-training.md)
- [E1 tracked data](docs/experiments/e1-data/final/) (decision, configuration,
  tables, plots, checksums)
- [Asteroid avoidance, V3.2-A / V4.0 / V4.1](docs/experiments/2026-12-08-asteroid-avoidance-v32-v40-v41.md)
- [Random agent baseline](docs/random_agent_baseline.md)
- [Environment specification](docs/environment_specification.md) (V1 only,
  outdated)

## E1 status

E1 is **complete**: training (2026-12-16) and the single final evaluation
(2026-12-18) are done and recorded. Decision: H1 supported. Open items (learning
curves, deferred) are in
[E1 unfinished tasks](docs/experiments/e1-open-tasks.md). No next experiment is
approved or planned.
