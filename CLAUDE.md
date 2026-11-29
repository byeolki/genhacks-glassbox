# Glassbox: agent guide

GenHacks 2026 entry, hard deadline **2026-12-26 17:00 ET (2026-12-27 07:00 KST)**. Read `docs/context/contest-overview.md`, `docs/context/idea-decision.md`, and `docs/design/glassbox-design.md` before any work. The design is the source of truth; propose changes through the conductor instead of deviating.

## Layout

- `ml/`: Python. Dataset generation, activation extraction, probe training, benchmark evaluation.
- `agent/`: Python (+ web UI later). Agent runtime on a local model, MCP tools, live detection hook, localization, repair, demo UI.

## Roles

Paseo project GenHacks Glassbox has four workspaces, each with one standing session:

| Workspace | Session | Checkout | Owns |
|-|-|-|-|
| aside | `aside` (provider aside, `role=owner-liaison`) | main checkout | talks to the user, research, plans |
| conductor | `conductor` (`role=conductor`) | main checkout | task splits, merges, status |
| ml | `glassbox-ml` (`role=worker`, `area=ml`) | worktree, branch `work/ml` | `ml/` |
| agent | `glassbox-agent` (`role=worker`, `area=agent`) | worktree, branch `work/agent` | `agent/` |

- All user decisions arrive through Aside. The conductor reports back to Aside.
- The conductor splits approved plans into tasks, sends them to the workers with `paseo send`, tracks them, and reports back. It does not write feature code itself, except trivial fixes while merging.
- Workers implement only inside their own area, write `docs/reports/<slug>.md`, and commit locally on their branch. They never push or merge. Before starting a task they rebase on the latest `main`.
- Shared interfaces between `ml/` and `agent/` (activation hook API, probe file format) are defined in the plan first; the conductor sequences tasks so one side does not block on the other.
- Repo-wide files (README, CLAUDE.md, .gitignore, `docs/context/`) change on `main` through the conductor.
- Extra short-lived workers for parallel tasks get their own worktree on `agent/<slug>` and are archived when merged.
- All glassbox agents run in `bypassPermissions` mode (owner's decision, 2026-11-28). Workers (standing and extra) use `--mode bypassPermissions --thinking medium`; the conductor uses `high`. Bypass does not relax the hard rules above.

## Conductor workflow (Paseo CLI)

Use `paseo` (inside Paseo it targets the local daemon). Project, workspace, and agent ids are in `docs/context/paseo.md`. Add `--label project=glassbox` to every run.

```bash
paseo send <worker-agent-id> --no-wait "<task prompt>"
paseo ls -a -g --label project=glassbox --json   # monitor
paseo wait <agent-id> --timeout 300 --json
```

- Every task prompt includes: goal, touched paths, acceptance criteria, background-safe verification commands, and "commit on your branch, do not push, do not merge".
- After a worker is idle: read its report and diff, re-run its verification, then merge with `git merge --no-ff work/<area>` into `main`. If it fails, `paseo send` fixes to the same worker.
- Never approve a pending permission on the user's behalf; report it to Aside.
- Status for Aside goes in `docs/reports/status.md` (what is merged, what is running, blockers). Keep it current.

## Hard rules

- Never submit the Devpost entry, publish the demo video, send email, or contact the organizers. Only the user does that.
- Never push to `origin`, open a PR, or force-push unless Aside relays the user's explicit instruction.
- Long CPU jobs (over about 10 minutes on 0.6B) run on the home server through `scripts/freeride.sh`; read `docs/context/home-server.md` first and follow its rules.
- Qwen3-4B never runs on the Mac (owner decision). All 4B work runs on the rented vast.ai RTX 5090 through `scripts/vast.sh`; read `docs/context/vast.md` first, keep within its budget, and destroy the instance when 4B work is done.
- Never rent additional GPUs (vast.ai or any cloud) or start any paid API usage beyond the configured keys. Aside asks the user first; record approved GPU runs in `docs/reports/status.md`.
- Never commit `.env`, tokens, model weights, or activation dumps. Read keys from environment variables only. Trained probe files in `ml/probes/` (under 100 KB each) are the one exception and are committed.
- `.env` exists only in the main checkout: `/Users/byeolki/Documents/Competitions/genhacks/glassbox/.env`. Worktrees load it from that absolute path (e.g. `set -a; source <path>; set +a`). Never print key values.
- New-project rule: write all code fresh in this repo. Never copy code from the builder's earlier projects.
- Every new library, model, dataset, or AI tool gets a row in `docs/context/built-with.md` in the same commit.
- Deadline first: a working end-to-end demo beats extra features. Cut scope rather than slip.

## ML conventions

- Local development and tests must run on the Mac (CPU/MPS) with a tiny model (e.g. a sub-1B instruct model) so verification is fast and free. Larger-model runs are explicit, approved experiments.
- Seed every experiment. Write metrics to `ml/results/<experiment>/metrics.json` or `agent/results/<experiment>/metrics.json` with the config that produced them; never report a number that is not reproducible from a committed config.
- Report attack success rate and benign task utility together. Test attack families and external data never influence any training or selection choice.
- Raw downloads go in `data/raw/`, cached activations in `activations/` (both gitignored).

## Code style

- Code, comments, commits, and docs in English. Chat with Aside may be Korean.
- Comments explain why, never what. No commented-out code, no bare TODO.
- Match the existing patterns and the formatter/linter config. Keep diffs minimal and focused on one task.
- Descriptive names, small single-purpose functions, early returns, no magic numbers, full type hints, no silent `except`.
- Validate external input (tool outputs, datasets, API responses) at the boundary. Add deterministic tests for behavior changes.
- Conventional commit messages (`feat:`, `fix:`, `exp:`, `data:`, `docs:`, `chore:`).
