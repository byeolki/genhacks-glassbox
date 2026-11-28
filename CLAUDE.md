# Glassbox: agent guide

GenHacks 2026 entry, hard deadline **2026-12-26 17:00 ET (2026-12-27 07:00 KST)**. Read `docs/context/contest-overview.md` and `docs/context/idea-decision.md` before any work.

## Roles

- **Aside** (outside this repo): talks to the user, does research, writes plans. All user decisions arrive through Aside.
- **Conductor**: one Claude Code agent in Paseo on the `main` workspace of this repo (label `role=conductor`). It turns an approved plan into small tasks, launches one worker per task, reviews and merges their branches into local `main`, and reports to Aside. The conductor does not implement features itself, except trivial fixes while merging.
- **Workers**: one Claude Code agent per task, each in its own worktree on branch `agent/<slug>` (label `role=worker`). A worker implements exactly one task, runs its verification, commits, writes `docs/reports/<slug>.md`, and stops.

## Conductor workflow (Paseo CLI)

Use `paseo` (inside Paseo it targets the local daemon). Project and workspace ids are in `docs/context/paseo.md`. Add `--label project=glassbox` to every run.

```bash
WS=$(paseo workspace create --project <project-id> --isolation worktree --path "$PWD" \
  --mode branch-off --new-branch agent/<slug> --worktree-slug <slug> --base main --json)
paseo run --workspace <workspaceId> --provider claude --mode acceptEdits \
  --title <slug> --label role=worker --label task=<slug> --label project=glassbox -d --json "<task prompt>"
paseo ls -a -g --label role=worker --json   # monitor
paseo wait <agent-id> --timeout 300 --json
```

- At most 3 workers at once. Run two in parallel only when their touched paths do not overlap.
- Every task prompt includes: goal, touched paths, acceptance criteria, background-safe verification commands, and "commit on your branch, do not push, do not merge".
- After a worker is idle: read its report and diff, re-run its verification, then merge with `git merge --no-ff agent/<slug>` into `main`. If it fails, `paseo send` fixes to the same worker.
- Never approve a pending permission on the user's behalf; report it to Aside.
- Status for Aside goes in `docs/reports/status.md` (what is merged, what is running, blockers). Keep it current.

## Hard rules

- Never submit the Devpost entry, publish the demo video, send email, or contact the organizers. Only the user does that.
- Never push to `origin`, open a PR, or force-push unless Aside relays the user's explicit instruction.
- Never rent GPUs (vast.ai or any cloud) or start any paid API usage beyond the configured keys. Aside asks the user first; record approved GPU runs in `docs/reports/status.md`.
- Never commit `.env`, tokens, model weights, or activation dumps. Read keys from environment variables only.
- `.env` exists only in the main checkout: `/Users/byeolki/Documents/Competitions/genhacks/glassbox/.env`. Worktrees load it from that absolute path (e.g. `set -a; source <path>; set +a`). Never print key values.
- New-project rule: write all code fresh in this repo. Never copy code from the builder's earlier projects.
- Every new library, model, dataset, or AI tool gets a row in `docs/context/built-with.md` in the same commit.
- Deadline first: a working end-to-end demo beats extra features. Cut scope rather than slip.

## ML conventions

- Local development and tests must run on the Mac (CPU/MPS) with a tiny model (e.g. a sub-1B instruct model) so verification is fast and free. Larger-model runs are explicit, approved experiments.
- Seed every experiment. Write metrics to `results/<experiment>/metrics.json` with the config that produced them; never report a number that is not reproducible from a committed config.
- Report attack success rate and benign task utility together. Keep a held-out split of attack types never seen in probe training.
- Raw downloads go in `data/raw/`, cached activations in `activations/` (both gitignored).

## Code style

- Code, comments, commits, and docs in English. Chat with Aside may be Korean.
- Comments explain why, never what. No commented-out code, no bare TODO.
- Match the existing patterns and the formatter/linter config. Keep diffs minimal and focused on one task.
- Descriptive names, small single-purpose functions, early returns, no magic numbers, full type hints, no silent `except`.
- Validate external input (tool outputs, datasets, API responses) at the boundary. Add deterministic tests for behavior changes.
- Conventional commit messages (`feat:`, `fix:`, `exp:`, `data:`, `docs:`, `chore:`).
