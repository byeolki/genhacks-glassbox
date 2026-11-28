# Status

Updated: 2026-11-28 (conductor)

Week 1 plan: `docs/plans/w1-foundation.md` (approved). Order: M1 -> M2 (ml), then M3 -> M4 (ml) in parallel with A1 -> A2 -> A3 (agent), then I1 (agent).

| Task | Worker | State |
|-|-|-|
| M1 scaffold | glassbox-ml | merged (lock committed) |
| M2 capture API | glassbox-ml | merged (fast 25, slow 2 pass) |
| M3a/M3b datasets | glassbox-ml | running |
| M4 probe | glassbox-ml | waiting on M3 |
| A1 tool env + MCP | glassbox-agent | running |
| A2 runtime | glassbox-agent | waiting on A1 |
| A3 scenarios + baseline | glassbox-agent | waiting on A2 |
| I1 block-only guard | glassbox-agent | waiting on M4, A2, A3 |

- Merged: repo bootstrap, design, plan, permission settings, M1 (uv workspace, `uv.lock`), M2 (contract, capture, probe format).
- Blockers: none.
