---
description: Read-only review of GALACTICA-RL code changes for regression risk and reproducibility, using code-reviewer and, when relevant, environment-reviewer.
argument-hint: "[staged | unstaged | untracked | local | <rev-range> | <commit>] [-- <paths>] [--deep]"
allowed-tools: Agent, Read, Grep, Glob, Bash(git status:*), Bash(git diff:*), Bash(git log:*), Bash(git show:*), Bash(git rev-parse:*)
disable-model-invocation: true
---

# /review-changes

Read-only review of code changes before a commit, or of a past change. It
answers one question: could this change break reproducibility, alter old
results silently, or break comparability between environment versions?

Arguments: `$ARGUMENTS`

You are the orchestrator. Subagents cannot call each other and have no `Bash`,
so you collect the evidence and pass it on. Follow `CLAUDE.md`; it is binding.

## Execution mode

Parse the arguments first. `--deep` selects **Deep** mode. `--quick`, or no mode
flag, selects **Quick** mode (the default). Remove the flag before reading the
rest as the scope; a flag alone means "no argument", so the default scope
applies. If both flags appear, stop and ask. State the mode at the top of the
reply and keep it to the end. The flag is plain text that you parse; it is not
a Claude Code option.

The mode changes only how much is read and how many agents and rounds run. It
never changes the hard limits, the evidence labels or the scientific safeguards
of `CLAUDE.md`.

**Deep**: every stage below exactly as written.

**Quick** (default):

- Stay inside the requested scope and the files directly related to it:
  imports, direct callers, direct base or derived classes. No repository-wide
  exploration. The only `Grep` calls are the ones the stages ask for, and only
  over `tests/` and `src/galactica/environment/`.
- Never read `.venv` or the internals of third-party libraries (Stable
  Baselines3, Gymnasium, PyTorch, NumPy). If a conclusion depends on them,
  list it as an unresolved question.
- Read each file at most once. Pass paths and quoted lines to the agents
  instead of re-reading.
- Start independent agents in the same turn. Do not invoke any agent twice.
  Skip stage 2 (the hand-off round).
- Report unresolved questions instead of expanding the investigation.
- Report concisely: all important findings, then medium findings in a few
  lines each, then low findings as a short list. Keep the status labels, the
  `path:line` and the source agent.

Append this to every agent prompt in Quick mode, verbatim: "Quick mode: read
only the files named here and files directly related to them; no
repository-wide search; do not read `.venv` or third-party library internals;
read each file once; be concise and prioritized, most severe first; put
anything you could not settle in a short list of open questions instead of
investigating further."

## Agent roster

Use exactly these two agents and no others. Change names only here.

| Role | Agent identifier |
|---|---|
| General code and reproducibility review | `galactica-research:code-reviewer` |
| Simulation semantics review | `galactica-research:environment-reviewer` |

This command ships in the `galactica-research` plugin, so its agents are
addressed by the full identifiers above. Below, the short names
`code-reviewer` and `environment-reviewer` mean those identifiers. Namespacing
has not yet been confirmed in a live session: if an identifier is rejected,
stop and report it. Do not fall back to another name.

## Hard limits

- Read-only. Never create, edit, delete or rename any file.
- Never run tests, Ruff, scripts, training, evaluation or checkpoint tests.
  Checks that need execution are listed in the report as "not executed".
- Never use `test-writer`, `experiment-analyst` or any other agent.
- Never stage, commit, push, stash, checkout, reset or otherwise change git
  state. Only the git commands listed in `allowed-tools` are allowed.
- Never pass `--output`, `--ext-diff`, `--textconv` or any option that writes
  a file or runs an external program to a git command.
- Do not open model files in `models/` or result files in `results/`.
- Do not review or fix anything the user did not scope. Do not touch unrelated
  parts of the project.

## Stage 0: choose and record the scope (you, sequential)

The scope is exactly one of the modes below. The four change kinds are never
mixed unless the user asked for `local`, and then each is reported separately.

| Argument | Scope | Evidence you collect |
|---|---|---|
| `staged` (default when no argument) | index versus HEAD | `git diff --cached --stat`, `git diff --cached` |
| `unstaged` | working tree versus index, tracked files only | `git diff --stat`, `git diff` |
| `untracked` | new files not known to git | `git status --short --untracked-files=all`, then `Read` each file |
| `local` | staged, unstaged and untracked, as three labeled sections | all of the above |
| `<rev-range>` or `<commit>` | history, for example `HEAD~3..HEAD` or one hash | `git log --oneline <range>`, `git diff --stat <range>`, `git diff <range>` (or `git show <commit>`) |

An optional `-- <paths>` suffix limits any mode to those paths.

Always also collect: `git rev-parse HEAD`, the current branch
(`git rev-parse --abbrev-ref HEAD`) and `git status --short`. The status
output is shown to the user so the whole working tree state is visible, even
for the parts outside the chosen scope.

Rules for the scope:

1. **Never switch scope silently.** If the chosen scope is empty (for example
   nothing is staged), stop. Report that it is empty, show `git status --short`,
   and ask which scope the user wants. Do not fall back to another one.
2. If the argument is unclear or matches nothing, stop and ask. Do not guess.
3. State the chosen scope at the top of your reply, before any review, and
   keep it unchanged until the end.
4. If staged and unstaged changes touch the same file, say so. The review of
   one is not a review of the other.
5. Renamed, deleted and binary files appear in the stat. Name them in the
   report. Do not claim to have reviewed a deleted file's content beyond the
   diff.
6. If a diff is very large (over about 2000 lines), pass the `--stat` plus the
   list of files instead and tell the agents to `Read` the files. Tell the user
   that you did so.

Classify every changed path:

- **Environment-relevant**: anything under `src/galactica/environment/`; tests
  that exercise the environments or controller (for example
  `tests/test_environment.py`, `tests/test_collisions.py`,
  `tests/test_env_compatibility.py`, `tests/test_maneuvering_invariants.py`,
  `tests/test_v40_control_characterization.py`, and any other `tests/` file you
  find that imports from `galactica.environment`; use `Grep` to check).
- **Other**: everything else (`experiments/`, other `src/galactica/` code,
  `docs/`, configs).

## Stage 1: review (parallel)

Start both agents in the same turn when both apply.

**`code-reviewer`** always runs. Give it:

- the scope label and the label "reported by caller, not verified by me" for
  every diff you paste;
- the commit hash, branch and `git status --short` output;
- the full diff (or stat plus file list, see rule 6) and the list of untracked
  files with their paths;
- the classification, and the instruction to open real files, not only the
  diff;
- the reminder that V4.2 extends V4.0, not V4.1, and that a behavior change
  must be a new version.

**`environment-reviewer`** runs only when at least one changed path is
environment-relevant. Give it:

- the scope label, the commit hash and the "reported by caller" label;
- only the environment-relevant part of the diff and the untracked files in
  that area;
- the list of versions that inherit the changed class or helper, if you can
  establish it by `Grep` over `src/galactica/environment/`. Mark it as your
  reading, not a verified fact;
- the instruction to report in the same evidence categories as `code-reviewer`.

If no path is environment-relevant, do not start `environment-reviewer`. Say
so in the report.

## Stage 2: one hand-off round (sequential, at most once)

Deep mode only. In Quick mode skip this stage: every question that an agent
wrote for the other agent goes into the report as an open question, with a
recommendation to rerun with `--deep`.

- If `code-reviewer` wrote a question for `environment-reviewer`, and that
  agent did not run in stage 1, run it once now with exactly that question and
  the code it refers to. This is read-only, so it needs no approval.
- If `environment-reviewer` returned a question for `code-reviewer`, run
  `code-reviewer` once more with that question.
- No further rounds. Leave anything that remains as an open question in the
  report.
- Questions about statistics, model comparisons or whether results support a
  claim are not answered here. Recommend `/research-check` for them.
- A missing test is not written here. Recommend `/quality-check` for tests.

## Stage 3: final report (you)

Write the report in Ukrainian. Keep code identifiers, paths and quoted code
unchanged. Do not rewrite the agents' findings. Merge, order and attribute
them.

In Quick mode add the line "Режим: Quick" at the top and keep sections 4 to 6
short. In section 7 name what Quick mode did not examine (the skipped hand-off
round, files outside the diff and its direct neighbours, library internals)
and recommend `--deep` where that matters.

1. **Обсяг і стан**: chosen scope (as the user gave it), branch, commit, the
   `git status --short` output, which files were in scope and which parts of
   the working tree were outside it. State clearly that staged, unstaged,
   untracked and historical changes were not mixed.
2. **Які агенти запускались**: `code-reviewer`, `environment-reviewer` (or why
   it was skipped), any stage 2 round.
3. **Знахідки за серйозністю** (important, medium, low): for each keep the
   agent's status label (Підтверджена проблема, Потенційний ризик,
   Припущення), `path:line`, description, recommendation, and the source
   agent. Merge duplicates and name both sources. If the agents disagree,
   show both positions. Do not pick a side.
4. **Вплив на успадковані версії та порівнянність**: which environment
   versions and saved models could be affected, and whether old and new results
   remain comparable. Write "не визначено" where the agents could not tell.
5. **Не виконано**: every check that needs execution, with the exact command,
   the expected result and what each outcome means. Typical items:
   `.venv\Scripts\python.exe -m ruff check src tests experiments` and
   `.venv\Scripts\python.exe -m pytest -m "not checkpoint"`. Say that running
   them needs the user's approval (see `/quality-check`).
6. **Відкриті питання**: for the user, and recommended follow-ups
   (`/research-check`, `/quality-check`).
7. **Що не перевірено**: honestly, including that nothing was executed and
   that diffs were collected by you, not verified by the agents.

Do not write a verdict such as "safe to merge". You propose, the user decides.
Do not propose or perform a commit. Do not modify anything.
