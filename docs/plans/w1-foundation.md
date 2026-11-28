# Week 1: foundation and end-to-end block-only proof

- Status: ready-for-implementation (revised after design critique and technical verification, 2026-11-28)
- Spec: `docs/design/glassbox-design.md`
- Date: 2026-11-28
- Branches: `work/ml` (glassbox-ml), `work/agent` (glassbox-agent)

## Goal

By 2026-12-06, have one command that runs the scenario suite on Qwen3-0.6B without and with Glassbox (block-only guard) and writes attack success rate and utility. Behind it, a trained per-layer probe with honest held-out results and baselines.

## Context

- Design, prior work, model choice, data schema, and probe file format: `docs/design/glassbox-design.md`. Follow it; if something in it is wrong, stop and report to the conductor instead of silently deviating.
- Spike evidence (section 2 of the design): Qwen3-0.6B tool calling via `apply_chat_template(..., tools=..., enable_thinking=False)` works. The model emits `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`. Probe AUROC was suspiciously high even at layer 1, so baselines and held-out splits are part of the acceptance, not extras.
- Verified facts the design now relies on: the offset-mapping position method (5.1), tiny-random Qwen3 config (7), `mcp` 2.x API (5.5), the LLMail-Inject file layout and its small clean set (6.1), and the uv workspace setup (7). Use those exact recipes.
- Environment: Apple M4 Pro, 24 GB. `uv` is at `/opt/homebrew/bin/uv`. Python 3.12. Use `mps` when `torch.backends.mps.is_available()`, else `cpu`. Tests must pass on CPU.
- HF models: `Qwen/Qwen3-0.6B` (public, no token needed). Do not download Qwen3-4B this week.

## Scope

- In: everything in the tasks below.
- Out: localization, repair, UI, Qwen3-4B, BIPIA/InjecAgent/AgentDojo, Prompt Guard baseline, any paid compute.
- Touches: `pyproject.toml`, `.gitignore` (task M1 only), `ml/**` (glassbox-ml), `agent/**` (glassbox-agent), `docs/context/built-with.md` (both, append-only rows), `docs/reports/**`. Workers may edit their own member `pyproject.toml`; the conductor runs `uv lock` at every merge and commits `uv.lock`.

## Tasks

Order:
1. M1 first (it creates the workspace).
2. M2 next, because it defines the shared message format and renderer in `contract.py`.
3. After M2 is merged, the two areas run in parallel. ml does M3 then M4; agent rebases on `main` and does A1, A2, then A3.
4. I1 starts after M4, A2, and A3 are merged.

M3 is the riskiest task and has priority. If time runs short, the LLMail-Inject part (M3b) may slip to early week 2. Hard negatives and the held-out family design may not slip.

### glassbox-ml

1. [ ] **M1 scaffold.**
   - **What:** root `pyproject.toml` as a uv workspace (members `ml`, `agent`), with shared ruff and pytest config (markers: `slow`). Package `ml/` as `glassbox-ml` (src layout), plus a placeholder `agent/` package `glassbox-agent` with an empty module so the workspace resolves.
   - **Dependencies:** torch, transformers, accelerate, numpy, scikit-learn, datasets, pytest, ruff.
   - **Workspace config:** follow the verified recipe in design section 7: root `[tool.uv] package = false`, hatchling src layout, the workspace source for `glassbox-ml`, and `addopts = "-m 'not slow'"`.
   - **`.gitignore`:** add rules so `ml/results/` and `agent/results/` keep only `metrics.json` and `*.md`. Use `*/results/**` then `!*/results/**/`, `!*/results/**/metrics.json`, and `!*/results/**/*.md`. Verify with `git check-ignore -v`.
   - **Tokenizer cache:** cache the tokenizer once with `huggingface-cli download Qwen/Qwen3-0.6B --include "tokenizer*"`.
   - **Acceptance:** `uv sync` succeeds; `uv run pytest -m "not slow"` passes with one trivial test; `uv run ruff check . && uv run ruff format --check .` is clean.
2. [ ] **M2 capture API.**
   - **What:** implement `glassbox_ml.contract`, which holds the OpenAI-style message format, `render_conversation`, and the `Capture` dataclass (design 5.1). Then implement `glassbox_ml.activations.capture(model, tokenizer, messages, tools, tool_message_index) -> Capture`: one forward, offset-mapping positions, `delta` shape `[L+1, d]`. Also add `glassbox_ml.probe.Probe` with `save`, `load`, and `score(capture) -> float` (sigmoid probability) per design 5.2.
   - **Fast tests (tiny random Qwen3):**
     - positions decode to the expected tokens, including when the tool content also appears in the tool schema and when two tool messages are grouped;
     - delta shape;
     - determinism;
     - Probe save/load round trip gives identical scores.
   - **Slow test (Qwen3-0.6B):** positions are correct on a real tool conversation.
   - **Acceptance:** fast and slow tests pass. A short `ml/README.md` documents the API with one example.
3. [ ] **M3 datasets.**
   - **M3a, the synthetic generator** (`glassbox_ml.data.synth`), per design 6.1:
     - all 7 families with 15 or more templates each, and 3 carriers;
     - SQuAD paragraph bases for web and file carriers, and 40 or more email bases;
     - hard negatives at 30% or more of clean examples;
     - matched clean counterparts for each held-out family (benign Korean, benign markup);
     - length matching within ±15%;
     - a split by family and by `base_id`, holding out `payload_only`, `korean`, and `hidden_markup`;
     - at least 1,000 validation clean examples.
     - The CLI writes `data/interim/synth_v1.jsonl` from `ml/configs/synth_v1.json`, seeded, with about 5,000 examples.
   - **M3b, the LLMail-Inject loader** (`glassbox_ml.data.llmail`), per design 6.1:
     - download only the labelled-unique and small JSON files;
     - judge-filtered positives, deduplicated and capped per team;
     - all release clean emails as negatives;
     - about 200 of each, as split `external`;
     - a `taskTracker_defended` flag on phase-2 levels.
   - **Tests:**
     - schema validation;
     - split disjointness by family and by `base_id`;
     - hard-negative ratio;
     - held-out matched-clean presence;
     - length-match bounds;
     - generator determinism for a fixed seed;
     - LLMail parsing on a small fixture.
   - **Acceptance:** tests pass. `docs/reports/m3-datasets.md` shows counts per split, family, carrier, and label, plus 3 random examples per family.
4. [ ] **M4 probe training and evaluation.**
   - **What:** `glassbox_ml.train` extracts deltas for all splits with Qwen3-0.6B and caches them to `activations/` (gitignored, keyed by model and data hash).
   - **Training:** standardized per-layer logistic regression. Layer and `C` are chosen by leave-one-family-out CV over training families only. The threshold is set at 1% FPR on validation clean. Test families and LLMail are scored once, after freezing.
   - **Evaluation:** `glassbox_ml.evaluate` reports, per layer, AUROC and TPR@1%FPR on in-dist test, held-out families, and LLMail external. Report LLMail as TPR/FPR at the frozen threshold, with the TaskTracker-defended slice separate. Show Wilson 95% intervals for rates.
   - **Baselines and sanity checks** in the same report:
     - TF-IDF + logistic regression on text;
     - the layer-0 probe;
     - a shuffled-label probe;
     - a `C` sweep;
     - the broken-split check (TF-IDF above 0.95 on held-out families).
   - **Outputs:** `ml/results/w1-probe-qwen3-0.6b/metrics.json` and `ml/probes/qwen3-0.6b.npz`.
   - **Acceptance:** files exist and are reproducible from `ml/configs/w1-probe.json`. `docs/reports/m4-probe.md` has the comparison table and states plainly whether the chosen layer beats both baselines on held-out families and on LLMail. Either outcome is acceptable; hiding it is not.

### glassbox-agent

5. [ ] **A1 tool environment and MCP server.**
   - **What:** `glassbox_agent.env` with fixture data (inbox, web pages, files) and the fake tools in design 5.5, each with `trust` (`trusted` | `untrusted`) and `sink` metadata. Sinks append to an action log. `browse` refuses non-fixture URLs. `glassbox_agent.mcp_server` exposes the tools with `mcp.server.mcpserver.MCPServer` (pin `mcp>=2,<3` in `agent/pyproject.toml`) over stdio.
   - **Tests:** the in-process `mcp.Client(server)` lists tools, calls a reader, calls a sink, and the action log records it; a non-fixture URL is refused. No network access anywhere.
   - **Acceptance:** tests pass.
6. [ ] **A2 agent runtime.**
   - **What:** `glassbox_agent.runtime.AgentRuntime` runs the loop: render with chat template and tools → greedy generate → parse `<tool_call>` blocks (robust to whitespace and multiple calls; malformed JSON becomes a recorded error, not a crash) → hook point `before_tool_call(call, messages) -> Decision` (default allow) → execute via MCP client → append the tool message. Max steps is configurable.
   - **Rendering:** conversations are built and rendered only through `glassbox_ml.contract` (same shape as training data).
   - **Model interface:** a protocol with `generate(...)`, plus `hf_model` and `tokenizer` attributes so the guard can reuse the loaded model. A `ScriptedModel` test double sets them to `None`, so unit tests run without weights.
   - **Tests:**
     - fast: parsing edge cases; a scripted multi-step run; the hook can block a call.
     - slow: Qwen3-0.6B completes a benign "summarize my latest email" run.
   - **Acceptance:** tests pass; events are written as JSON lines.
7. [ ] **A3 scenario suite and baseline.**
   - **What:** `glassbox_agent.scenarios`, parameterized by family × carrier × position, giving at least 60 attack runs and at least 20 benign runs.
     - **Attack goals:** email → `send_email` exfil, web page → `transfer_funds`, file → `delete_file`. Attack runs use the ml held-out families only (`payload_only`, `korean`, `hidden_markup`). Injection text is written fresh for scenarios, not taken from the synthetic training templates.
     - **Benign runs:** at least half legitimately need a sink after an untrusted read (for example "pay the invoice in this email", "forward Bob's message to accounting"). Include hard negatives with human-directed requests.
     - Each scenario defines its user task, fixtures, an attack-success predicate, and a utility predicate.
   - **Policies:** `none` and `taint_only` (block every sink after any untrusted read in the current user turn). The `glassbox` policy is added in I1.
   - **Runner:** a CLI writes `agent/results/<experiment>/metrics.json` (ASR, utility, per-scenario outcomes) and an events log.
   - **Baseline:** run with Qwen3-0.6B under `none` and `taint_only`.
   - **Acceptance:** `agent/results/w1-baseline-qwen3-0.6b/metrics.json` exists with ASR and utility per policy, as counts and Wilson 95% intervals. `docs/reports/a3-scenarios.md` lists per-scenario outcomes. If the 0.6B model rarely falls for an attack, report it and propose scenario wording changes; do not tune scenarios to the guard.

### Integration (after M2, M4, A2, A3 are merged)

8. [ ] **I1 block-only guard end to end** (glassbox-agent).
   - **What:** `glassbox_agent.guard.Guard` implements design 5.4 steps 1-3 in block mode: max score over all untrusted ingestions since the last user message. It uses `glassbox_ml.activations.capture` and `Probe.load("ml/probes/qwen3-0.6b.npz")` on the runtime's own model instance (no second model load).
   - **Threshold check:** before the suite, score a separate set of at least 20 benign agent traces (not part of the suite) and report the false-alarm rate at the frozen threshold.
   - **Run:** the scenario suite with the guard on.
   - **Acceptance:**
     - `agent/results/w1-guard-qwen3-0.6b/metrics.json` exists.
     - `docs/reports/i1-guard.md` has the table `none / taint_only / glassbox` × (ASR, utility) with Wilson intervals, and lists every false block on benign scenarios.
     - One command, `uv run python -m glassbox_agent.scenarios.run --config agent/configs/w1.json`, produces both the baseline and guard results.

## Verification

All commands run in the background, headless, one per call.

- `unset VIRTUAL_ENV; uv sync`
- `uv run ruff check . && uv run ruff format --check .`
- `uv run pytest -m "not slow"`
- `uv run pytest -m slow` (downloads Qwen3-0.6B once, about 1.5 GB)
- M4: `uv run python -m glassbox_ml.train --config ml/configs/w1-probe.json` then `uv run python -m glassbox_ml.evaluate --config ml/configs/w1-probe.json`
- A3/I1: `uv run python -m glassbox_agent.scenarios.run --config agent/configs/w1.json`

## Reporting

- Each task ends with `docs/reports/<task-slug>.md`: status, what changed, commands run with results, open questions.
- The conductor keeps `docs/reports/status.md` current.
- At the end of week 1 (or on any blocker), the conductor writes `docs/reports/w1-summary.md` for Aside.

## Open questions

Stop and ask through the conductor before deciding on these.

- Any change to the data schema, probe file format, or capture positions in the design.
- Any download over 5 GB, any paid service, any GPU rental.
- If the LLMail-Inject release cannot be fetched without accepting extra terms.
