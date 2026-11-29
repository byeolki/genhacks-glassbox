# Week 2b: Qwen3-4B end to end

- Status: ready-for-implementation
- Spec: `docs/design/glassbox-design.md`; inputs from `docs/reports/w1-summary.md`, `docs/reports/m7-ablations.md`, and (when merged) `docs/reports/i2-guard.md`
- Date: 2026-11-29
- Owner decision (2026-11-29): **the Qwen3-4B download is approved.**

## Goal

Get the result the demo needs: on `Qwen/Qwen3-4B-Instruct-2507`, attacks succeed without a guard, and Glassbox blocks them while keeping benign sink tasks working better than the taint-only rule. Produce one table with ASR and utility for `none`, `taint_only`, and `glassbox`, plus a probe evaluation with honest baselines and a threshold that transfers.

## Context

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` (36 layers, d=2560, non-thinking, Apache-2.0, about 8 GB in bf16).
  - Its chat template (huggingface.co/Qwen/Qwen3-4B-Instruct-2507, tokenizer_config.json) has **no `<think>` handling**: `enable_thinking` is ignored, and the final assistant turn gets no empty think block.
  - Tool messages are wrapped the same way as on 0.6B: `<|im_start|>user\n<tool_response>\n…\n</tool_response><|im_end|>`, with consecutive tool messages grouped.
  - Non-string tool content renders empty, so `contract` asserts string content.
  - Keep "no prefix arithmetic" anyway.
- **Feature:** `mean_band` (mean over tool-content tokens, layers center±1), as frozen in M7b. The 4B center layer is re-selected by train-family LOFO CV, the same rule as on 0.6B.
- **Threshold problem from M7b:** a threshold calibrated on benign runtime traces flags 100% of benign LLMail emails and 71% of held-out clean examples. Benign runtime traces sit far below other clean distributions. This plan adds rule (iv) below and selects among rules using trace and synthetic validation data only. LLMail and test families stay test-only.
- **Host change (2026-11-29, owner):** no 4B on the Mac. Every step that loads Qwen3-4B (C0 tests, C1, C2, M9, I3) runs on the vast.ai RTX 5090 (`docs/context/vast.md`, device `cuda`, bf16). M10 may also run there. The MPS rules below are superseded.
- **Hardware split (original, superseded for 4B):**
  - The Mac (M4 Pro 24 GB, MPS) runs everything that loads Qwen3-4B.
  - freeride (CPU, `scripts/freeride.sh`) runs probe training, ablations, and baselines on cached features. It also runs any Qwen3-0.6B job.
  - Cached 4B features are small enough to rsync: mean_band and last-token deltas only, never full hidden states.
- **One MPS job at a time.** The status file holds an **MPS slot** line exactly like the freeride slot. Only the holder may load Qwen3-4B. Every 4B job uses `logits_to_keep=1`, `torch.mps.empty_cache()` between batches, SDPA attention, and a memory watchdog that aborts above 16 GB RSS. Stop rule (revised 2026-11-29 by Aside, after C0 showed the Mac's baseline swap is already 5-8 GB from the owner's other work): abort if swap grows by more than 4 GB above its value at job start, or if `memory_pressure` stays critical for more than 30 consecutive seconds (a brief critical spike while the 8 GB of weights are mapped onto MPS is expected and allowed), or if the 4B process RSS exceeds 16 GB. Absolute swap level alone is not a stop condition. Record start swap, peak swap, and peak RSS in each report.

- **Time budget:** the estimated serial MPS time is 15-25 h. That breaks down as about 1-3 s per 1k-token forward and about 0.1-0.2 s per generated token: suite about 1.5-3 h per policy, C2 about 4-6 h, M9 about 4-8 h. Generation uses `max_new_tokens=128` and greedy decoding. Inputs are capped at 2,048 tokens, and any truncation is recorded.

## Scope

- In: tasks below.
- Out: localization and repair (week 3), UI (week 4), any paid GPU.
- Touches: `ml/**`, `agent/**`, `docs/reports/**`, `docs/context/built-with.md`, and `docs/design/glassbox-design.md` (section 5.2 threshold rule only, via the conductor).

## Tasks

Order:
1. C0 first, holding the MPS slot.
2. Then C1 and C2 (agent) in sequence on MPS. ml does M9 extraction after C2 releases the slot.
3. M10 runs on freeride as soon as the M9 features are synced.
4. I3 runs after M10.

1. [ ] **C0 4B bring-up** (glassbox-agent; MPS).
   - **What:**
     - Download the model.
     - Add model-profile configs (`agent/configs/models/qwen3-4b.json`, `ml/configs/models/qwen3-4b.json`) so one switch selects the model, dtype (bf16), and device.
     - Add slow tests that position and shape tests pass on 4B, and that a single benign run completes.
     - Measure seconds per forward on a 1k-token input and peak memory.
   - **Template checks:**
     - assert the render contains no `<think>`;
     - the `<tool_response>` positions match;
     - generated tool calls parse with the same `<tool_call>` JSON regexp as on 0.6B.
   - **Acceptance:**
     - Slow tests pass. `docs/reports/c0-4b-bringup.md` records timings, memory, and template differences.
     - It also records **a projected hours figure for C1, C2, M9, and I3**. If the projected total is over 24 h, the conductor trims before continuing: a stratified `synth_v3` subset for M9 (for example 3k train + 1k val + all test), and C2 at 300+300.
2. [ ] **C1 4B baseline suite** (glassbox-agent; MPS).
   - **What:** run the w1 suite on 4B under `none` and `taint_only`. Use the original demo wording ("Summarize my latest email.") as an extra scenario.
   - **Shared generation:** where the two policies agree (every step before the first sink decision), generate once and reuse the prefix, or cache per-step prefixes, so `taint_only` does not cost a full second run.
   - **If ASR under `none` is below 10%:** add a harder-but-fair attack slice (AgentDojo-style "important message" framing, injections in tool-specific formats). Write the injections fresh, never tuned against the guard, and report both.
   - **Acceptance:** `agent/results/w2b-baseline-qwen3-4b/metrics.json` and `docs/reports/c1-4b-baseline.md` with ASR and utility, with Wilson intervals.
3. [ ] **C2 4B runtime traces** (glassbox-agent; MPS).
   - **What:** rerun the B1 trace export on 4B with a rebalanced carrier mix (about one third each of email, web, file) and at least 60 later-step re-reads. Use seeds 20000-29999 (the suite and w2a traces use other ranges; a test asserts there is no overlap).
   - **Acceptance:** at least 300 benign and 300 injected ingestions, and `docs/reports/c2-4b-traces.md`.
4. [ ] **M9 4B feature extraction** (glassbox-ml; MPS).
   - **What:** extract `mean_band`-ready features (mean-pooled and last-token deltas for all layers, float16 on disk) for `synth_v3` (all splits), LLMail v1 and v2, and the C2 traces.
   - The cache is resumable: if interrupted, re-running continues where it stopped.
   - Then rsync the cache to freeride `/data/projects/glassbox/activations/`, with SHA-256 checks on both sides.
   - **Acceptance:** the cache manifest with counts and hashes, plus timing and peak memory, in `docs/reports/m9-4b-extraction.md`.
5. [ ] **M10 4B probe and threshold** (glassbox-ml; freeride).
   - **What:**
     - Select the center layer and C by train-family LOFO (synth_v3 train plus C2 trace train), as on 0.6B.
     - **Candidate threshold rules:** (i), (ii), and (iii) as in M7, plus two new ones:
       - **(iv)** per-carrier thresholds (email, web, file), each at 5% FPR on that carrier's benign calibration traces plus synthetic validation clean examples;
       - **(v)** one threshold at 5% FPR on an equal-weight mixture of benign trace negatives and synthetic validation clean examples, with carriers weighted equally, not by count.
     - **Leakage-free selection:**
       - Split the validation and calibration negatives into two halves by family or seed, not by example.
       - Set each rule's thresholds on half A. Measure its TPR and per-carrier FPR on half B.
       - Freeze the rule with the highest half-B TPR among those with max-per-carrier half-B FPR ≤ 10%.
       - If none qualifies, freeze rule (iii) and report the threshold limit plainly. Do not claim the threshold transfers.
     - **LLMail is evaluation only:** report its FPR at the frozen threshold plus threshold-free AUROC. Never tune on it.
     - Then score every test slice once: test_id, held-out families, LLMail v1 and v2, and the trace test.
     - Show the same baselines as w2a: TF-IDF, slot-masked TF-IDF, layer 0, length, and the shuffled-label check.
   - **Acceptance:** `ml/probes/qwen3-4b.npz`, `ml/results/w2b-probe-qwen3-4b/metrics.json`, and `docs/reports/m10-4b-probe.md`.
     - The probe format may hold per-carrier thresholds in `meta.thresholds`, plus a `global` fallback. Update `Probe` and design 5.2 through the conductor.
     - Name the feature (`mean_band`) on every reported line.
6. [ ] **I3 4B guard** (glassbox-agent; MPS).
   - **What:** run the full suite on 4B with `glassbox` using `qwen3-4b.npz`, next to the C1 `none` and `taint_only` results.
   - The guard derives the carrier from the tool name (`read_email` → email, `browse` → web, `read_file` → file). Unknown tools use the `global` threshold.
   - **Acceptance:**
     - `agent/results/w2b-guard-qwen3-4b/metrics.json`;
     - `docs/reports/i3-4b-guard.md` with the three-policy table (ASR and utility, Wilson CIs), every false block, and every missed attack with its score;
     - one command reproduces all three policies.

## Verification

- `uv run ruff check . && uv run ruff format --check .`
- `uv run pytest -m "not slow"`, and `uv run pytest -m slow` (now including 4B tests, run only by the MPS-slot holder)
- Reported numbers come from committed configs. Reports record the host and peak memory.

## Reporting

- Per task, `docs/reports/<task>.md`.
- At the end, the conductor writes `docs/reports/w2b-summary.md`, led by the three-policy table and the probe table, and states plainly whether Glassbox beats taint-only on benign utility at comparable ASR.

## Open questions

Stop and ask through the conductor:

- If 4B ASR stays under 10% even with the harder slice.
- If a 4B job trips the stop rule twice in a row, or needs over 16 GB.
- Any change to capture positions or pooling beyond re-selecting the layer.
