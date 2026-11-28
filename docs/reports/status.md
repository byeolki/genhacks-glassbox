# Status

Updated: 2026-11-28 (conductor)

Week 1 plan: `docs/plans/w1-foundation.md` (approved). Order: M1 -> M2 (ml), then M3 -> M4 (ml) in parallel with A1 -> A2 -> A3 (agent), then I1 (agent).

| Task | Worker | State |
|-|-|-|
| M1 scaffold | glassbox-ml | merged (lock committed) |
| M2 capture API | glassbox-ml | merged (fast 25, slow 2 pass) |
| M3a/M3b datasets | glassbox-ml | running |
| M4 probe | glassbox-ml | waiting on M3 |
| A1 tool env + MCP | glassbox-agent | merged (53 fast tests on main) |
| A2 runtime | glassbox-agent | merged (78 fast, agent slow pass) |
| A3 scenarios + baseline | glassbox-agent | running |
| I1 block-only guard | glassbox-agent | waiting on M4, A2, A3 |

- Merged: repo bootstrap, design, plan, permission settings, M1 (uv workspace, `uv.lock`), M2 (contract, capture, probe format), `render_generation_prompt` contract helper (conductor), A1 (fixture tools, MCP server, `TOOL_POLICY`), A2 (agent runtime, events, HF model wrapper).
- Decisions: Qwen3-0.6B ignores bare "Summarize my latest email." (asks for the content, even with a tool-aware system prompt), so 0.6B scenario tasks name the source ("Check my inbox and ..."); the demo wording is for Qwen3-4B in week 2. Probe features and runtime both use float32 for 0.6B (dtype set per experiment config).
- Blockers: none.
