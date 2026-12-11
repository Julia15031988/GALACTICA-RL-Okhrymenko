---
name: research-documenter
description: Write and maintain GALACTICA-RL research documentation - README.md, architecture and environment version history, experiment records (configs, seeds, library versions, commits, model SHA-256), result tables, defects and limitations, negative results, research hypotheses, experiment plans and design decisions. Use to record or organize knowledge. For producing new model metrics use rl-experiment-analyzer; for reviewing simulation code use rl-environment-reviewer.
argument-hint: "[what to document or which document to update]"
---

# Research Documenter

Document the GALACTICA-RL topic described in: $ARGUMENTS

If no target is given, ask what to document and for which readers.
Follow CLAUDE.md. Talk to the user in Ukrainian. Write documentation in the
language of the document being edited; for a new document ask first.

## Scope

This skill records and organizes existing evidence. It does not create it.

- No model evaluation, statistics or ablations: `rl-experiment-analyzer`.
- No code review or defect hunting: `rl-environment-reviewer`.
- If a needed number or fact is missing, write "not recorded" or "not
  measured" and say which skill or experiment could provide it.

Allowed for provenance only: reading files, `git log`/`show`, file SHA-256,
the `data` entry of a model zip, installed library versions. Read model
archives with `zipfile` and `json`; never unpickle them.

## Hard limits

- Never change source code, tests, models or raw results.
- Never train, evaluate, install dependencies, commit or push.
- Never create or edit a document before the user approves the shown draft or
  diff. Approval covers only that change.
- `results/` and `models/` are git-ignored. Do not place documentation there;
  use `docs/` and `README.md`.

## Evidence status

Give every result and claim exactly one status:

| Status | Meaning | Required |
|---|---|---|
| Verified | reproduced and traceable | command or script, commit, seeds, date |
| Reported | taken from a document, log or earlier session, not rerun | source |
| Hypothesis | untested explanation or expectation | how to test and reject it |
| Planned | experiment not yet run | protocol; no result fields filled |

- A Verified result from an earlier session is Reported until its source is
  recorded in the repository.
- A result that depends on code or a script that was not saved is Reported.
  State that its reproducibility is not currently ensured, and what would
  need to be saved to ensure it. This does not mean it cannot be reproduced.
- One training seed never supports a general claim; say so next to it.

## History rules

- Never delete or rewrite a historical result. If it is wrong or outdated,
  keep it, mark it "Superseded" or "Invalid", and link the correction and
  reason.
- Record negative, null and failed experiments with the same detail as
  successful ones.
- Do not merge results obtained with different environments, rewards, seeds
  or episode counts into one table without separate columns that show it.
- State whether code changed after a result was produced and whether that
  affects comparability.

## Documents

Propose files only when there is content for them:

- `README.md`: purpose, setup, tests, version overview, current status, links.
- `docs/architecture.md`: components, inheritance, coordinate frames, version
  history with commits.
- `docs/experiments/<date>-<name>.md`: one record per experiment.
- `docs/known_issues.md`: defects (with fix commit and regression test) and
  limitations.
- `docs/decisions/<number>-<name>.md`: context, options, decision, reason,
  consequences, who approved.

Check existing documents first; extend them instead of duplicating. Label
outdated ones rather than silently replacing them.

## Experiment record

- Id, date, status, research question and hypothesis.
- Environment class and configuration; reward; observation and action spaces.
- Algorithm and hyperparameters; timestep budget; source model if fine-tuned.
- Training seeds and evaluation seeds, listed separately; episode count;
  deterministic setting.
- Git commit and uncommitted changes; library versions.
- Model files with SHA-256; location of raw logs.
- Results table: success, collision, out-of-bounds, timeout, steps, fuel,
  with intervals if they were computed.
- Interpretation, limitations, follow-up.

Write "unknown" for anything that cannot be established. Do not infer
training-time versions or commits from the current environment.

## Experiment plan

Hypothesis, single changed factor, control, training and evaluation seeds,
timestep budget, primary metric, rejection criterion fixed before running,
expected cost, and required approvals. Do not edit these after results
exist; append an amendment with its date and reason.

## Workflow

1. Read the relevant documents, code and history.
2. List the facts to be recorded, each with status and source.
3. Report contradictions between sources instead of choosing silently.
4. Show the full new file or the diff, and wait for approval.
5. After writing, check links, numbers against sources, and `git status`.
