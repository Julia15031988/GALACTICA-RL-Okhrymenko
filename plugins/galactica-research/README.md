# galactica-research

Claude Code plugin for the GALACTICA-RL research workflow: read-only
reviewers, a guarded test-writer, documentation skills and orchestration
commands. Version 0.1.0. Follow `CLAUDE.md` of the repository; it is binding
for every component.

## Components

| Kind | Name | Purpose |
|---|---|---|
| Agent | `galactica-research:code-reviewer` | Read-only review of code and changes: reproducibility, regression risk, artifact overwrite protection. |
| Agent | `galactica-research:environment-reviewer` | Read-only review of simulation semantics (physics, radar, frames, spaces). Preloads `rl-environment-reviewer`. |
| Agent | `galactica-research:experiment-analyst` | Read-only assessment of experiment evidence and comparability. Preloads `rl-experiment-analyzer`. |
| Agent | `galactica-research:test-writer` | Writes and runs targeted pytest tests; writes only under `tests/`. |
| Skill | `research-documenter` | Research documentation and experiment records. |
| Skill | `rl-environment-reviewer` | Checklist for environment review. |
| Skill | `rl-experiment-analyzer` | Checklist for experiment analysis. |
| Command | `/galactica-research:review-changes` | Read-only review of a diff or commit. |
| Command | `/galactica-research:quality-check` | Review, test-coverage analysis, test plan; tests are written only after approval. |
| Command | `/galactica-research:research-check` | Read-only check of existing experimental evidence. |
| Hook | `PreToolUse` (`hooks/test-writer-guard.ps1`) | Blocks writes by `test-writer` outside `tests/`; fail-closed (`onFailure: block`). |
| Hook | `PostToolUse` (`hooks/format-py.ps1`) | Runs `ruff format` on the Python file just edited. |

The commands are not user-invocable by the model (`disable-model-invocation`);
type them yourself.

## Installation (project scope)

The repository declares a local marketplace and enables the plugin for
everyone who opens the project:

- `.claude-plugin/marketplace.json` (repository root): marketplace
  `galactica-local`, one plugin, source `./plugins/galactica-research`.
- `.claude/settings.json`: `extraKnownMarketplaces.galactica-local`
  (source `directory`, path `.`) and
  `enabledPlugins."galactica-research@galactica-local": true`.

A normal session started in the repository root needs no `--plugin-dir`. If
Claude Code asks to trust the marketplace or install the plugin, accept it.

Manual commands (verified on Claude Code 2.1.345):

```text
claude plugin marketplace add ./ --scope project
claude plugin install galactica-research@galactica-local --scope project
claude plugin list
claude plugin details galactica-research
claude plugin validate .
claude plugin validate plugins/galactica-research
```

Note: `marketplace add .` is rejected; use `./`. The CLI writes an absolute
path into `settings.json`; it was replaced by `.` by hand so the setting is
portable (see limitations).

## Avoid duplicate activation

- Do not start Claude Code with `--plugin-dir plugins/galactica-research`
  while the plugin is enabled in project settings. Both would load the same
  components.
- Do not restore the old `.claude/agents`, `.claude/commands`,
  `.claude/hooks` or `.claude/skills` while the plugin is enabled. They were
  removed in the migration; the plugin is their only copy.
- The plugin is declared at project scope only. Do not also install it at user
  or local scope.

## Update

The marketplace source is a directory, and `claude plugin list` reports the
plugin as read from `plugins/galactica-research` itself, so edits to the files
are what the plugin runs. Restart the session to apply them. When the
components change in a way that matters for comparability, raise `version` in
`.claude-plugin/plugin.json` and in `.claude-plugin/marketplace.json`, then:

```text
claude plugin marketplace update galactica-local
claude plugin update galactica-research@galactica-local
```

Update only through reviewed changes. Prompts of the reviewers define how
evidence is judged; a silent prompt change affects every later review.

## Rollback

1. Disable without removing:
   `claude plugin disable galactica-research@galactica-local --scope project`
2. Remove:
   `claude plugin uninstall galactica-research@galactica-local`, then delete
   the two entries from `.claude/settings.json`.
3. Return to the pre-migration layout only after step 1 or 2, to avoid
   duplicates. The old project-local files are in git history (for example
   the commit before the migration: `git show <commit>:.claude/agents/...`).
   Their hooks need the old `hooks` block of `.claude/settings.json`, which
   is also in history.

Personal settings in `.claude/settings.local.json` (git-ignored) are not part
of the plugin and are not touched by any of these steps.

## Quick and Deep usage

All three commands default to **Quick**. `--deep` selects **Deep**; `--quick`
is accepted and means the default; both together stop and ask. The flag is
text parsed by the command, not a Claude Code option, and it is never an
approval.

- Quick: stays inside the scope and directly related files, starts
  independent agents in one turn, skips the hand-off round, reports open
  questions instead of widening the search.
- Deep: runs every stage, including the hand-off round.

```text
/galactica-research:review-changes staged
/galactica-research:review-changes ec5cca0
/galactica-research:review-changes HEAD~3..HEAD --deep
/galactica-research:quality-check staged
/galactica-research:research-check docs/experiments/<file>.md
```

Modes change only how much is read, never the hard limits, the approval
gates or the scientific safeguards of `CLAUDE.md`. Commands never run
training or evaluation; tests are written only after explicit approval.

## Verified behavior

Established in live sessions with the plugin loaded as
`galactica-research@inline` (before the project-scope install), plus
CLI output after it:

- The agent list shows four `galactica-research:` agents; the skill list shows
  three skills. `claude plugin details` lists 4 agents, 6 skills-type entries
  (3 skills and 3 commands), 2 hooks.
- `claude plugin validate` passes for the marketplace and for the plugin.
- `PreToolUse` guard: a `Write` by `test-writer` to a repository-root file was
  rejected by the hook with `test-writer-guard: blocked - only files under
  tests/ may be written`, and the file was not created.
- `Write` and `Edit` by `test-writer` to a new file under `tests/` were
  allowed; `PostToolUse` reformatted the file after each call (checked by
  reading the file, without invoking Ruff by hand). It formats only; it does
  not apply lint fixes such as `E401`.
- The preloaded skills were reported present by `environment-reviewer` and
  `experiment-analyst` (agent-reported, not independently observed).
- `/galactica-research:review-changes ec5cca0` ran in Quick mode with
  `code-reviewer` only.
- After the install, `claude plugin list` shows the plugin enabled at project
  scope.
- A fresh Claude Code session started without `--plugin-dir` shows
  `galactica-research` under Project, sourced from `galactica-local`. This
  confirms startup loading from project settings only; components were not
  exercised in that session.

## Remaining verification limitations

- Agents, skills, commands and hooks have not been exercised in a session
  started without `--plugin-dir`; those live checks ran in a session that
  loaded the plugin inline. Only the startup listing was observed there.
- The relative marketplace path `.` is resolved against the repository root
  when the CLI runs there. Behavior when Claude Code is started from a
  subdirectory, or on another machine or clone, is not verified. The CLI
  itself writes an absolute path, which is machine-specific.
- Duplicate activation when `--plugin-dir` and project scope are combined was
  not tested.
- `claude plugin update` and the rollback steps were not executed.
- The `PostToolUse` hook was checked on `.py` files under `tests/` only.
- Hook command lines use PowerShell; the plugin is verified on Windows only.
- Skill and agent behavior is defined by prompts; no evaluation of review
  quality has been run.
- `claude plugin validate --profile directory` reports a missing `LICENSE` and
  `author`. They are not needed for local use and were not invented.
