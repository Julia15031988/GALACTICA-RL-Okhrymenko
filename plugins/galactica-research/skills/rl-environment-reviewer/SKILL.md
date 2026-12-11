---
name: rl-environment-reviewer
description: Review the correctness and architecture of GALACTICA-RL simulation code without editing it - environment inheritance, physics, VelocityController, radar geometry, coordinate frames, collisions, path validation, observation and action spaces, Gymnasium API, reward and termination implementation, test coverage. Use for code review of environments. For evaluating or comparing trained models use rl-experiment-analyzer.
argument-hint: "[environment version, component or file to review]"
---

# RL Environment Reviewer

Review the GALACTICA-RL simulation code described in: $ARGUMENTS

If no target is given, ask which version, component or files to review.
Follow CLAUDE.md. Report in Ukrainian.

## Scope

This skill answers "does the simulation do what it is meant to do?".

Out of scope, use `rl-experiment-analyzer`: model performance, statistics,
training metrics, policy action clipping, radar ablation, effect of reward
design on learning, experiment design. If a finding needs such evidence,
state the question to pass on and do not run the evaluation here.

## Hard limits

- Never call `learn()` or run `experiments/train_*.py`.
- Never create, edit, delete or rename project files.
- Never install dependencies, commit or push.
- Run probes from stdin with `.venv`, with `PYTHONDONTWRITEBYTECODE=1` and
  `PYTHONPATH=src`; run tests with `-p no:cacheprovider`, lint with
  `ruff check --no-cache`.
- Never propose editing an existing environment version in place when the
  change alters behavior: propose a new version.

## Workflow

1. State the target and list the files it depends on, including parents.
2. Read them fully. Treat docstrings, docs and test names as claims to check.
3. Establish intended behavior from code, tests and docs. Where they
   disagree, report the disagreement instead of picking one silently.
4. Run the existing tests, then targeted in-memory probes.
5. Report in the format below.

## Checklist (apply what is relevant)

### Inheritance and version compatibility
- Draw the inheritance and composition tree.
- Find bypassed or partly overridden `reset`/`step`, duplicated logic,
  parent state computed before a child changes it, ignored constructor args.
- Check that a change in a shared module cannot silently alter an older
  version, and which saved models depend on the same spaces.

### Physics and movement
- Check integration order, units, `dt`, angle handling, fuel accounting and
  depletion, in-place mutation versus returned copies.
- Probe symmetry: mirrored or rotated inputs give mirrored or rotated motion.

### VelocityController
- Verify the world-to-ship transform at several headings.
- Check that assumed gains and accelerations match the physics module.
- Find saturation: per-axis clipping that changes the thrust direction,
  asymmetric authority between longitudinal and lateral axes, unreachable
  desired velocities, stopping distance from maximum speed.

### Radar
- Compare readings with hand-computed geometry: ahead, behind, tangent,
  overlap, walls, corners, out of range, outside the field.
- Check the ray-from-center approximation against the ship's finite radius,
  and gaps between rays at maximum range.

### Coordinate frames
- Tabulate the frame, units and normalization of every observation element
  and action.
- Check angle wrapping and whether the policy has the information needed to
  convert between frames.

### Collisions and path validation
- Check swept collision, tangency, zero-length motion, boundary checks along
  the path, and goal crossing between steps.
- Check that the path validator's clearance, grid and connectivity agree
  with collision rules, and that it ignores or models dynamics.
- Check that generation failures raise what the caller catches.

### Observation and action spaces, Gymnasium API
- Check shapes, dtypes and bounds on reachable states, including terminal
  ones.
- Run `check_env` on each environment under review.
- Check seeding (same seed, same episode), reset info, `terminated` versus
  `truncated`, input validation, and behavior after episode end.

### Reward and termination implementation
- Compare each term in code with its documented formula.
- Check priority when several events happen in one step, terminal and
  truncation handling, and the values in `info`.

### Tests
- Map each behavior above to the test that covers it.
- Find tests that cannot fail, depend on git-ignored files, rely on one
  seed, or check shapes only.

## Findings

Label every finding:
- **Verified defect**: reproduced by a probe or test; give `file:line`,
  input, expected and actual result.
- **Design limitation**: confirmed in code, but possibly intentional.
- **Hypothesis**: not reproduced; give the probe that would settle it.

Do not call something a defect only because it differs from a preference.

## Recommendations

For each: the smallest isolated change, files touched, test to add first,
effect on existing models and result comparability, and whether it needs a
new environment version and approval. One concern per change. No unrelated
refactoring.

## Report format

1. Short verdict.
2. Reviewed files and commit.
3. Findings by severity.
4. Test coverage gaps.
5. Recommended changes in suggested order.
6. What was not checked.
