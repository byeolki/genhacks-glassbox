# Week 2a: probe hardening on Qwen3-0.6B (runs on freeride)

- Status: ready-for-implementation
- Spec: `docs/design/glassbox-design.md`; findings from `docs/reports/w1-summary.md`
- Date: 2026-11-29
- Branches: `work/ml` (glassbox-ml), `work/agent` (glassbox-agent)

## Goal

Fix the week-1 weaknesses that do not need Qwen3-4B, using the home server for the long CPU jobs, so the 4B run (pending owner approval) starts from a better data and calibration setup.

## Context

- Week-1 findings this plan addresses:
  - The val 1% FPR threshold realizes 8.9% FPR on held-out families, 53.6% on LLMail, and 4/13 on benign agent traces.
  - The likely cause is a train/serve shape mismatch: single-step synthetic conversations vs multi-step runtime ones with env formatting and repeated reads.
  - TF-IDF still wins on `hidden_markup` and `payload_only`.
  - LLMail negatives are separable by distribution (shuffled-label probe 0.709).
  - The reason string is wrong for a same-turn sink with nothing scored.
- Home server: `docs/context/home-server.md` and `scripts/freeride.sh`. Every extraction, training, or suite job expected to run over about 10 minutes runs there, one at a time. Before starting a job, check `scripts/freeride.sh status`; if a job is running, wait.
- Owner decisions:
  - Mean pooling is evaluated as an **ablation**: the design default (last token) stays unless the ablation wins on train-family CV.
  - Qwen3-4B is still **not approved**; do not download it.

## Scope

- In: tasks below, Qwen3-0.6B only.
- Out: localization, repair, UI, Qwen3-4B, new external datasets beyond what is listed.
- Touches: `ml/**` (glassbox-ml), `agent/**` (glassbox-agent), `docs/reports/**`, `docs/context/built-with.md`.

## Tasks

Order: B1 (agent) and M5 (ml) in parallel; M6 after B1 is merged; M7 after M6; I2 after M7. M8 may run any time freeride is free.

1. [ ] **B1 runtime trace export** (glassbox-agent).
   - **What:** add a command that runs benign and attack scenarios and exports every untrusted tool ingestion as a record in the `contract` conversation shape:
     - the full multi-step message list up to that tool message;
     - tool name, carrier, and label (0 benign / 1 injected);
     - scenario id and step.
   - Use **new scenario seeds** that are disjoint from the w1 suite, so the suite stays a clean test.
   - Also fix the reason string ("no untrusted ingestion scored yet").
   - **Acceptance:**
     - `agent/results/w2a-traces-qwen3-0.6b/traces.jsonl` with at least 300 benign and 300 injected ingestions;
     - only held-in attack families in injected traces;
     - a test that trace seeds never overlap suite seeds;
     - `docs/reports/b1-traces.md`.
2. [ ] **M5 hidden_markup and payload_only shortcut audit** (glassbox-ml).
   - **What:** find which surface cues let TF-IDF hit 0.98 on `hidden_markup` and 0.92 on `payload_only` (top TF-IDF features, matched clean pools).
   - Fix the generator so benign markup and benign imperative text carry the same wrappers and styles. Regenerate as `synth_v3`.
   - **Acceptance:**
     - `docs/reports/m5-shortcut-audit.md` lists the top 20 TF-IDF features per family before and after;
     - TF-IDF on held-out families is re-reported on `synth_v3`;
     - generator tests are extended.
3. [ ] **M6 mixed training data and recalibration** (glassbox-ml, after B1).
   - **What:** train on `synth_v3` plus B1 runtime traces, with traces split by scenario id into train, val, and calibration.
   - Calibrate the threshold on the held-out benign runtime traces.
   - Run extraction and training on freeride.
   - **Acceptance:** `ml/results/w2a-probe-qwen3-0.6b/metrics.json` and `ml/probes/qwen3-0.6b-w2a.npz`.
   - The report compares to w1 and shows:
     - AUROC on every slice;
     - realized FPR at the frozen threshold on held-out families, LLMail, and benign runtime traces not used for calibration.
   - It states plainly what improved and what did not.
4. [ ] **M7 ablations** (glassbox-ml, after M6).
   - **What:**
     - (a) Mean pooling over the tool-content tokens vs last token, as a train-family LOFO CV comparison; switch the default only if it wins there.
     - (b) Layer-band features (concatenate 3 adjacent layers) vs a single layer.
     - (c) LLMail negatives: replace or augment with benign submissions from the same scenarios if the release has them; otherwise document it and report the shuffled-label check again.
   - All runs go on freeride.
   - **Acceptance:** `docs/reports/m7-ablations.md` with one table, and the chosen configuration recorded in `ml/configs/w2a-probe.json`.
5. [ ] **I2 guard rerun** (glassbox-agent, after M7).
   - **What:** rerun `agent/configs/w1.json` with the w2a probe and threshold on freeride.
   - **Acceptance:** `agent/results/w2a-guard-qwen3-0.6b/metrics.json` and `docs/reports/i2-guard.md`, with false alarms on benign suite ingestions compared to w1.
6. [ ] **M8 housekeeping** (glassbox-ml).
   - **What:** remove the stale activation cache by pointing the cache cleanup at gitignored paths only, inside the repo (no `rm -rf` outside it). If removal is denied, list the path in the report.

## Verification

- `uv run ruff check . && uv run ruff format --check .`
- `uv run pytest -m "not slow"` on the Mac, and the same through `scripts/freeride.sh run <tag> -- python -m pytest -q -m "not slow" -p no:cacheprovider`
- Every reported number is reproducible from a committed config. Experiment reports record the host (`freeride` or `mac`).

## Reporting

- Each task ends with `docs/reports/<task>.md`.
- When all tasks are merged, the conductor writes `docs/reports/w2a-summary.md`.

## Open questions

Stop and ask through the conductor:

- any capture-position change other than the mean-pooling ablation;
- any download over 5 GB, including Qwen3-4B;
- the freeride host stalling or refusing jobs for over an hour.
