# GALACTICA-RL

## Project Overview
Research on autonomous 2D spacecraft navigation in asteroid fields with PPO.
Objectives: avoid collisions, minimize fuel and time, compare agents under
controlled conditions.
Stack: Python 3.12, Stable Baselines3, Gymnasium (versions: pyproject.toml).

## Commands
Run from the repository root with the project .venv.
- Tests: `.venv\Scripts\python.exe -m pytest` (collects `tests/` only)
- Real checkpoints (skipped when absent):
  `.venv\Scripts\python.exe -m pytest -m checkpoint --require-checkpoints`
  Use `--models-dir=<path>` (with `=`) for models outside `models/`.
- Lint: `.venv\Scripts\python.exe -m ruff check src tests experiments`
- Script: `.venv\Scripts\python.exe experiments/<name>.py`
- `experiments/train_*.py` starts training and writes to `models/`.

## Architecture
- `src/galactica/environment/`: physics, radar, collisions, environments.
- `experiments/`: training, evaluation, diagnostics.
- `tests/`, `docs/`, `models/`, `results/`.

Environment line:
- `SpaceEnv` (V1): 25 obs, 2 actions.
- `SpaceEnvV2`: 81 obs, 72-ray radar, 3 engine actions.
- `SpaceEnvHierarchical` (V3): wraps V2; PPO outputs desired world-frame
  velocity, `VelocityController` drives the engines.
- V3.1 (random start) -> V3.2 (PBRS) -> V4.0 (static asteroids)
  -> V4.1 (danger penalty).
- V4.2 (`SpaceEnvV42`): V4.0 with a world-frame radar. It extends V4.0, not
  V4.1. Not yet trained or evaluated.

Pitfalls:
- Radar rays are in the ship frame up to V4.1 and in the world frame in
  V4.2. Actions are in the world frame.
- V4.2 spaces equal V4.0 spaces, so SB3 loads old policies without error.
  Their radar inputs mean something else: never evaluate or fine-tune them
  in V4.2. Compare V4.0 and V4.2 by training both from scratch.
- Thrust is asymmetric (longitudinal 1.0, lateral 0.6), so the response to
  an action depends on heading. The controller limits desired speed, not
  actual speed.
- The radar does not account for the ship's width.
- Radar also detects walls, so "all rays = 1.0" is not an empty field.
- V3.2 and V4 treat terminal potential differently.
- `docs/environment_specification.md` covers V1 only and is outdated.

## Coding Conventions
- Code, comments, docstrings in English; PEP 8; line length 88.
- Clear names, simple solutions.
- Add tests in `tests/` for new behavior.
- `test_v40_control_characterization.py` records current behavior; a failure
  means comparability changed. `test_maneuvering_invariants.py` states
  physical invariants; a failure means a bug.
- Only `AsteroidPlacementError` may trigger asteroid field retries.
- `SpaceEnvV2` limits position and goal observations to the observation
  space. This affects all V2-based versions; never clip the physical state.

## Research Rules
- Do not change physics, rewards, radar, observation or action spaces
  without explicit approval.
- A behavior change is a new environment version, not an edit of an old one.
  A defect fix in an existing version needs explicit approval as an
  exception, with regression tests.
- Never fabricate results. Separate verified facts from hypotheses.
- Never mix GALACTICA-RL with other research projects.

## Experiment Reproducibility
- Compare models on identical evaluation seeds, episode count and env config.
- Compare training variants with equal timestep budgets; include a control.
- Do not claim an improvement from a single training seed.
- Report success, collision, out-of-bounds and timeout separately, plus
  steps and fuel.
- Check obstacle use with an ablation that removes asteroids from the radar
  but keeps walls.
- Record for every run: commit hash, config, seeds, library versions, source
  model, Monitor log.

## Model Checkpoint Protection
- `models/` and `results/` are git-ignored: Git cannot restore them.
- Never overwrite, delete or rename a model, checkpoint or result file.
- New runs use new file names; training scripts must stop if the output
  already exists.
- Evaluation must not modify models.

## AI Collaboration Rules
- Communicate in Ukrainian.
- Work on one task at a time. Explain the change and wait for approval
  before modifying files.
- Ask before: training, installing dependencies, deleting or renaming,
  committing, pushing.
- Do not touch unrelated parts of the project.
- Check the staged diff before every commit.
