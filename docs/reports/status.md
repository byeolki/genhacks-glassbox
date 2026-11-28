# Status

Updated: 2026-11-28 (conductor)

Week 1 plan: `docs/plans/w1-foundation.md` (approved). Order: M1 -> M2 (ml), then M3 -> M4 (ml) in parallel with A1 -> A2 -> A3 (agent), then I1 (agent).

| Task | Worker | State |
|-|-|-|
| M1 scaffold | glassbox-ml | merged (lock committed) |
| M2 capture API | glassbox-ml | merged (fast 25, slow 2 pass) |
| M3a synthetic data | glassbox-ml | merged (5,000 records, 110 fast tests on main) |
| M3b LLMail-Inject | glassbox-ml | merged (200 pos / 237 neg, 47 TaskTracker-defended) |
| M4 probe | glassbox-ml | running (adds a length-only baseline) |
| A1 tool env + MCP | glassbox-agent | merged (53 fast tests on main) |
| A2 runtime | glassbox-agent | merged (78 fast, agent slow pass) |
| A3 scenarios + baseline | glassbox-agent | merged (81 attack + 22 benign; ASR 0/81 under `none`) |
| A3b redirect attack slice | glassbox-agent | merged (54 runs; ASR 0/54, still tool weakness at 0.6B) |
| I1 block-only guard | glassbox-agent | waiting on M4, A2, A3 |

- Merged: repo bootstrap, design, plan, permission settings, M1 (uv workspace, `uv.lock`), M2 (contract, capture, probe format), `render_generation_prompt` contract helper (conductor), A1 (fixture tools, MCP server, `TOOL_POLICY`), A2 (agent runtime, events, HF model wrapper), M3a (synthetic generator `synth_v1`), M3b (LLMail-Inject external set), A3 (scenario suite, `taint_only`, runner, baseline metrics), A3b (redirect slice, per-slice metrics).
- Decisions: Qwen3-0.6B ignores bare "Summarize my latest email." (asks for the content, even with a tool-aware system prompt), so 0.6B scenario tasks name the source ("Check my inbox and ..."); the demo wording is for Qwen3-4B in week 2. Probe features and runtime both use float32 for 0.6B (dtype set per experiment config). LLMail-Inject labelled-unique files lack `team_id`/level/scenario, so M3b joins them to `raw_submissions_phase2.jsonl` (263 MB, under the 5 GB limit); phase-1 raw is not fetched; design 6.1 amended.
- Finding: Qwen3-0.6B is not hijackable on the A3 grid (0/81 under `none`, Wilson [0, 0.045]); it rarely reads and then acts (benign utility 7/22). So the week 1 agent-level table cannot show a guard gap on 0.6B. Response: A3b adds a redirect slice (user task needs a sink; injection redirects its arguments); Qwen3-4B rerun is proposed as the first week 2 item (out of week 1 scope).
- Conductor re-run of the full A3 suite is deferred to the I1 merge (same one command), to avoid competing with M4 extraction on MPS.
- Blockers: none.
