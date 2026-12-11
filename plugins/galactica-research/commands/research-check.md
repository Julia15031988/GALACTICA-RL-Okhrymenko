---
description: Read-only check of GALACTICA-RL scientific evidence, reproducibility and comparability of existing experiments, using experiment-analyst and code-reviewer, plus environment-reviewer when version semantics require it.
argument-hint: "<topic | docs/experiments/<file>.md | results path | model names> [--deep]"
allowed-tools: Agent, Read, Grep, Glob, Bash(git status:*), Bash(git log:*), Bash(git rev-parse:*)
disable-model-invocation: true
---

# /research-check

Read-only check of what the existing experimental evidence supports. It
answers: are the conditions comparable, are the seeds, configs and evaluation
protocol sound and recorded, do the stated conclusions follow from the data,
and what evidence is missing?

Target: `$ARGUMENTS`

You are the orchestrator. Subagents cannot call each other and have no way to
run commands, so you collect the inventory, pass exact targets and questions,
and merge the reports. Follow `CLAUDE.md`; it is binding. Never fabricate
results; keep verified facts and hypotheses apart.

## Execution mode

Parse the arguments first. `--deep` selects **Deep** mode. `--quick`, or no mode
flag, selects **Quick** mode (the default). Remove the flag before reading the
rest as the target. If both flags appear, stop and ask. State the mode at the
top of the reply and keep it to the end. The flag is plain text that you parse;
it is not a Claude Code option.

The mode changes only how much is read and how many agents and rounds run. It
never changes the hard limits, the evidence labels, the rule that numbers need
a source, or the scientific safeguards of `CLAUDE.md`.

**Deep**: every stage below exactly as written.

**Quick** (default):

- Stay inside the target and the files directly related to it: the documents,
  results, configs and scripts it names, and the code those scripts import. No
  repository-wide exploration; the inventory uses only the `Glob` and `Grep`
  calls stage 0 asks for, aimed at the target's names.
- Never read `.venv` or the internals of third-party libraries (Stable
  Baselines3, Gymnasium, PyTorch, NumPy). If a conclusion depends on them,
  list it as an unresolved question.
- Read each file at most once. Pass paths and quoted lines to the agents
  instead of re-reading.
- Start `experiment-analyst` and `code-reviewer` in the same turn. Do not
  invoke any agent twice: stage 3 is skipped, and stage 2 runs at most once.
- Report unresolved questions instead of expanding the investigation.
- Report concisely and in priority order: the verdict-relevant facts and
  risks first, then the rest as a short list. Keep the agents' labels, the
  `path:line` or field, and the source agent.

Append this to every agent prompt in Quick mode, verbatim: "Quick mode: read
only the files named here and files directly related to them; no
repository-wide search; do not read `.venv` or third-party library internals;
read each file once, large files in parts; be concise and prioritized, most
important first; put anything you could not settle in a short list of open
questions and tasks instead of investigating further."

## Agent roster

Use exactly these three agents and no others. Change names only here.

| Role | Agent identifier |
|---|---|
| Validity of comparisons and conclusions | `galactica-research:experiment-analyst` |
| Reproducibility of the code behind the evidence | `galactica-research:code-reviewer` |
| Simulation semantics and version comparability | `galactica-research:environment-reviewer` |

This command ships in the `galactica-research` plugin, so its agents are
addressed by the full identifiers above. Below, the short names
`experiment-analyst`, `code-reviewer` and `environment-reviewer` mean those
identifiers. Namespacing has not yet been confirmed in a live session: if an
identifier is rejected, stop and report it. Do not fall back to another name.
The skills `rl-experiment-analyzer` and `rl-environment-reviewer` are preloaded
by their agents. Do not invoke any skill yourself.

## Hard limits

- Read-only. Never create, edit, delete, rename or move any file. This includes
  `models/`, `results/`, `docs/`, `experiments/`, `src/`, `tests/` and
  `.claude/`.
- Never train, evaluate, run tests, Ruff, experiment scripts, diagnostic
  scripts, probes or analysis code, and never run checkpoint tests. Computing a
  confidence interval or a statistical test is analysis code: it is proposed
  as a task, not run.
- Never open or hash model files (`.zip`, checkpoints). You may list their
  names with `Glob` to record existence only. A SHA-256 needs execution and is
  a task.
- Never use `test-writer`, never invoke `research-documenter`, and never write
  documentation. Recording findings in `docs/` is a separate step that needs
  the user's approval.
- Only `git status`, `git log` and `git rev-parse` are allowed. Never pass
  `--output` or any option that writes a file or runs an external program.
  Never change git state.
- Do not mix GALACTICA-RL with other research projects. Do not touch unrelated
  parts of the project.
- Do not invent or estimate a metric, interval, p-value or conclusion. A number
  may appear in your report only if an agent or you read it in a file, and it
  must carry its source (`path:line` or field).

## Stage 0: scope and inventory (you, sequential)

1. **Target.** If `$ARGUMENTS`, without the mode flag, is empty or does not
   identify an experiment,
   document, result path, set of models or question, stop. Say what you need
   and ask. Do not guess a target and do not widen it. For an E1 question the
   reference is `docs/experiments/e1-v40-vs-v42-protocol.md`; also read
   `docs/experiments/e1-open-tasks.md` and name both in the instructions to the
   agents.
2. **Commit and working tree, as two separate facts.**
   `git rev-parse HEAD` for the commit. `git status --short` for the working
   tree state. If the tree is not clean, say that results produced from a dirty
   tree are not tied to the commit hash alone.
3. **Inventory** (names only, by `Glob` and `Read`):
   - documents in `docs/experiments/` and `docs/` that mention the target;
   - result and log files under `results/` that belong to the target (CSV,
     JSON, `monitor.csv`, manifests, configs);
   - model files under `models/` that the target names. Record existence only;
   - scripts in `experiments/` named by the documents or results, or found by
     `Grep` for the model, result or experiment name (training, evaluation,
     comparison and diagnostic scripts that produced the evidence).
   For each item write how you found it. Mark anything you could not locate as
   "not found". Do not read results beyond what you need to name them.
4. **Present the scope** to the user before stage 1: target, commit, working
   tree state, and the lists above. Do not wait for a reply. If the inventory
   is empty, stop and say so instead of reviewing nothing.

## Stage 1: independent reviews (parallel)

Start `experiment-analyst` and `code-reviewer` in the same turn. They must not
depend on each other. Do not start `environment-reviewer` yet.

**`experiment-analyst`** receives:
- the target, the commit hash, and the working tree state labeled "reported by
  caller, not verified by me";
- the inventory: documents, results, logs, configs and scripts to read, and
  the model names (existence only);
- the E1 protocol path when it applies;
- the instruction to use its own evidence labels, to read large files in
  parts, to give `path:line` or field for every number, and to write tasks for
  anything that needs execution.

**`code-reviewer`** receives:
- the same target, commit and working tree state;
- the list of scripts and configs that produced the evidence. This is a
  review of existing code, not of a change, so there is no diff;
- the scope of questions: seeds and their propagation, identical evaluation
  seeds, episode count, config and `deterministic` setting across compared
  models, records written per run (commit, config, seeds, library versions,
  source model, Monitor log), artifact overwrite protection in training
  scripts, support for the ablation that removes asteroids from the radar but
  keeps walls, and any path that loads a policy into an environment version
  whose observation meaning differs;
- the instruction not to judge whether results prove a claim, and to hand off
  physics, radar, frame and reward questions instead of answering them.

**Wait for both agents to finish and return their reports before any further
step.**

## Stage 2: environment semantics (conditional, sequential)

Decide from the stage 1 reports and the target. In Quick mode run
`environment-reviewer` at most once, and only if the first or the third
condition below holds. If only the second holds, do not run it: list the
unresolved comparability question in the report and recommend `--deep`. Run
`environment-reviewer` only if at least one of these holds:

- either report contains a hand-off question about physics, radar, frames,
  observation or action spaces, rewards, termination or version inheritance;
- the compared variants differ in environment version, radar frame, reward
  terms or any simulation setting, and the reports do not already establish
  that the difference is understood;
- `experiment-analyst` marks comparability as "cannot be decided" because of a
  simulation question.

If none holds, do not run it. State in the report which condition was checked
and why it did not apply.

When it runs, give it only the specific questions from stage 1, with the files
and `path:line` they refer to, labeled "reported by caller". Do not ask for a
general review. Pass the commit hash. Remind it that V4.2 extends V4.0, not
V4.1, and that old policies must not be evaluated in V4.2.

## Stage 3: dependent analysis (conditional, sequential)

Deep mode only. In Quick mode skip this stage: if stage 2 ran, report its
findings as returned, state that their effect on comparability was not
re-assessed by `experiment-analyst`, and recommend `--deep`.

Only if stage 2 ran and returned findings, run `experiment-analyst` once more.
Give it:

- the `environment-reviewer` findings exactly as returned (status, location,
  description, consequences), labeled "reported by environment-reviewer";
- the stage 1 conclusions it must re-assess, quoted from its own report.

Ask it only to judge the effect on comparability: confounder, not a
confounder, or cannot be decided. If `environment-reviewer` returned a
question for `code-reviewer`, you may run `code-reviewer` once more with that
question. No further rounds. Anything still open stays an open question.

## Stage 4: final report (you)

Write in Ukrainian. Keep code identifiers, paths, metric names and quoted text
unchanged. Do not rewrite the agents' findings: merge, order and attribute them
and keep each agent's own labels. Do not turn "read in the source" into
"reproduced". Nothing was reproduced.

Before writing, spot-check the findings that carry the most weight (up to
five): `Read` the cited `path:line` and confirm that it says what the agent
quoted. If it does not, say so and downgrade the finding to "reported, not
confirmed by the orchestrator". Mark confirmed ones "checked by orchestrator
by reading". In Quick mode spot-check at most three findings, those the main
conclusions depend on.

In Quick mode add the line "Режим: Quick" at the top, keep sections 4, 5, 6 and
8 short, and in section 11 name what Quick mode did not examine (stage 3,
a skipped `environment-reviewer`, files beyond the target and its direct
neighbours, library internals).

Sections:

1. **Обсяг**: target, commit, working tree state (two separate lines), the
   inventory, and what was not found.
2. **Які агенти запускались**: stages run, and for `environment-reviewer` and
   stage 3 either what triggered them or why they were not needed.
3. **Факти, підтверджені джерелом**: only what an agent or you read in a
   primary file (log, config, manifest, code, raw result), each with `path:line`
   or field and the agent that reported it. Say these were read, not
   reproduced.
4. **Потенційні ризики**: threats to validity that depend on conditions nobody
   checked, with the condition stated.
5. **Припущення та гіпотези**: interpretations, assumptions and untested
   hypotheses, each with the reasoning and the test that would reject it.
6. **Відсутні докази**: what the claims would need but the repository does not
   contain: missing seeds, intervals, controls, ablation, run records, extra
   training seeds, "not available" values.
7. **Придатність висновків**: for each claim in the target, one of: supported
   by the data read, not supported, cannot be decided. Give the reason. Never
   write that a variant "is better" from one training seed; write what that run
   showed and what extra training seeds would be needed.
8. **Розбіжності між агентами**: where reports disagree, show both positions.
   Do not pick a side.
9. **Обчислення й експерименти, що потребують окремого дозволу**: a numbered
   list merged from the agents' "Not executed" sections. For each: ID, which
   conclusion it would support or reject, the exact command or analysis code,
   inputs (models, seeds, episode count, config, `deterministic`), the expected
   output form, and whether it needs training, new files, a new environment
   version or a defect fix. Mark every item "not approved, not executed".
   Training, evaluation, SHA-256 of models, statistical analysis code and any
   write to `docs/`, `models/` or `results/` need the user's explicit approval.
10. **Питання до користувача**: open questions, including any needed decision.
11. **Що не перевірено**: honestly, including that nothing was executed or
    reproduced, that models were not opened, and that the working tree state
    and commit come from git as reported by you.

Do not write a verdict about the project or the publication. You propose, the
user decides. Do not propose or perform a commit, and do not modify anything.
