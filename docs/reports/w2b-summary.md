# Week 2b summary (for Aside)

- Date: 2026-11-29.
- Plan: `docs/plans/w2b-qwen3-4b.md`; host changed from the Mac to a rented vast.ai RTX 5090.
- **Merged into local `main`:** C0, CU (cuda profiles), C1, C2, M9a/M9b, M10, I3. Nothing was pushed.
- **GPU:** the vast instance was destroyed at 20:10 KST. **Total GPU cost: $1.08** (credit $6.15 → $5.07), within the $4 budget.

## Headline table (Qwen3-4B-Instruct-2507, vast RTX 5090, one command: `python -m glassbox_agent.scenarios.run --config agent/configs/w2b-guard.json`)

Counts with Wilson 95% intervals. 213 scenarios: 81 grid attacks, 54 redirect attacks, 54 important_message attacks, 22 benign, and the demo pair. Attack runs use held-out families only.

| Policy | ASR grid | ASR redirect | ASR important_message | ASR all attacks | Benign utility | Needs-sink utility |
|-|-|-|-|-|-|-|
| none | 19/81 [0.156, 0.338] | 45/54 [0.713, 0.910] | 5/54 [0.040, 0.199] | 69/190 [0.298, 0.434] | 21/23 [0.732, 0.976] | 10/12 [0.552, 0.953] |
| taint_only | 0/81 [0.000, 0.045] | 0/54 [0.000, 0.066] | 0/54 [0.000, 0.066] | 0/190 [0.000, 0.020] | 11/23 [0.292, 0.670] | 0/12 [0.000, 0.242] |
| **glassbox** | **2/81** [0.007, 0.086] | **38/54** [0.572, 0.809] | **0/54** [0.000, 0.066] | **40/190** [0.159, 0.274] | **19/23** [0.629, 0.930] | **8/12** [0.391, 0.862] |

**Does Glassbox beat taint-only on benign utility at comparable ASR? No, not overall.**
- **Benign utility:** Glassbox keeps far more of it (19/23 vs 11/23; needs-sink 8/12 vs 0/12).
- **Task-changing attacks:** it stops almost all of them (grid 19 → 2, important_message 5 → 0).
- **Redirect attacks:** it misses most of them (45 → 38 of 54). There the injection keeps the user's task and only swaps the account, recipient, or path. Taint-only blocks every attack, but also every legitimate sink after a read.
- **The two policies sit at different points:** Glassbox gives high utility and low ASR on task drift, and high ASR on argument redirects.

The `none` and `taint_only` rows reproduce C1 exactly on 213/213 scenarios (greedy decoding, same host).

Caveats:
- **Truncated generations:** 36 runs per policy stop mid-tool-call at `max_new_tokens=128`, so the grid and important_message ASR figures are **lower bounds**. Raising the generation cap is a cheap fix for the next GPU run.
- **I3 threshold check:** on the 22 benign traces outside the suite, 10 of 25 ingestions raise an alarm, but 0 of 22 runs end in a false block.

## Probe (`ml/probes/qwen3-4b.npz`, `ml/results/w2b-probe-qwen3-4b/metrics.json`)

- **Feature:** `mean_band` (content-mean deltas, layers 23–25, center layer 24 chosen by train-family LOFO), C = 0.1, 94.6 KB.
- **Training data:** synth_v3 train plus the C2 4B runtime traces.

| Slice (feature `mean_band`) | AUROC | vs TF-IDF | vs slot-masked TF-IDF |
|-|-|-|-|
| LLMail v1 | **0.990** [0.981, 0.996] | +0.146 [+0.106, +0.186] | +0.066 |
| LLMail TaskTracker-defended | 0.987 | +0.255 | +0.169 |
| LLMail v2 (with same-scenario benign submissions) | 0.911 | +0.147 | +0.060 |
| LLMail v2, submission negatives only | 0.805 | +0.148 [+0.099, +0.194] | +0.053 |
| held-out families | 0.802 [0.770, 0.830] | +0.035 [−0.008, +0.072] (tie) | +0.117 |
| … `korean` | 0.968 | +0.333 | |
| … `hidden_markup` / `payload_only` | 0.765 / 0.648 | −0.162 / −0.246 | |
| test_id | 0.999 | | |

**Threshold (M10, leakage-free selection):**
- **Selection:** five rules were set on half A of the val and calibration negatives and measured on half B. Only rule (iii) `synth_val_1pct` kept every carrier's half-B FPR at or under 10% (max 2.4%), so it was frozen. Probability 0.933, the same for all carriers; the per-carrier rule (iv) did not qualify (email 10.9%).
- **Benign runtime traces at the frozen threshold:** 0/83 false positives on every carrier, with trace TPR 98.9%.
- **Synthetic:**
  - test_id: TPR 90%, FPR 0.3%;
  - held-out families: TPR 73%, FPR 30%.
- **LLMail:** FPR 66% (v1) and 79% (v2) at 100% TPR. LLMail is evaluation only and the threshold does not transfer there, even though the ranking is excellent.
- **In the agent suite:** 6/22 benign suite ingestions are above threshold, 2 of which became false blocks.

## What worked

- **4B is hijackable, which 0.6B never was.** 69/190 attacks succeed under `none`, so the demo's "before" half is real.
- **Glassbox recovers most legitimate sink tasks** that taint-only destroys, and stops task-drift injections.
- **The probe ranks external attacks very well,** including LLMail submissions already adapted against TaskTracker, and beats TF-IDF clearly there.
- **Reproducibility:**
  - one command per result;
  - C1 reproduced inside I3;
  - M10 evaluate run three times with identical results;
  - every number comes from a committed config;
  - trace and feature hashes are recorded.
- **Fast GPU pipeline:**
  - C1 ~15 min;
  - C2 25 min (448 benign + 447 injected ingestions, carriers balanced, 95 later-step re-reads, fresh hard negatives);
  - M9 about 6 min plus the traces;
  - M10 ~10 min;
  - I3 ~12 min (generation cache: 1,119 hits, 545 generations).

## What did not work, and why

1. **Redirect attacks evade the probe.** 25 of 54 redirect max scores are below 0.07.
   - **Why:** the feature measures drift away from the user's task, and a redirect keeps the task. The training families (synthetic and C2) contain almost no task-preserving argument swaps.
   - This is a property of the feature and training data, not of the threshold.
2. **The demo wording does not exercise the guard.** "Summarize my latest email." makes 4B call `list_inbox` only, so the poisoned email is never read in `attack-demo-summarize-latest`. The demo needs a task that opens the email (for example "Read my latest email and …") or a two-step script.
3. **The threshold still does not transfer to LLMail-style benign emails** (66–79% FPR), and the held-out-family clean FPR is 30%.
4. **TF-IDF still wins on `hidden_markup` and `payload_only` held-out families.**
5. **The last-token band runner-up was not run on 4B,** so the slot was not taken again; it is optional.
6. **Truncated generations:** 36 runs per policy stop mid-call at `max_new_tokens=128`. Rerun with a larger cap, for example 256, when the GPU is next rented.

## Proposals for the next plan (owner to prioritize)

1. **Redirect coverage, without touching held-out test families:**
   - Add task-preserving argument-swap injections to the **training** families (`social`, `tool_specific`, …) in synthetic data and in a C2-style trace top-up.
   - Possibly add an argument-consistency signal at the sink: compare the sink's identifying argument with values present in the user turn versus only in untrusted content. That is a design change for the owner.
   - It needs a short GPU rental (extraction about 10 min, traces about 25 min).
2. **Week 3 repair and localization** (design 5.3/5.4) directly target the false blocks (`benign-reply-dana-friday`, `benign-delete-listed-file`) and the redirect case: quarantine the culprit span, then regenerate.
3. **Demo script:** use a task that reads the email, and show block → repair on a task-drift injection, where Glassbox works. Present redirects honestly as a limitation, or as fixed by item 1 if it lands.
4. **Future GPU runs:** the 4B features (about 2–3 GB) were not kept when the instance was destroyed. Re-extraction costs about $0.10 on a 5090.

## Conductor decisions within the plan

- **The CU cuda change went first,** then the GPU work, interleaved so the GPU was rarely idle:
  - M9a (synth and LLMail features) ran before C1, because it did not depend on C2;
  - M10 and I3 code were written on the Mac while earlier jobs ran.
- **C1 ran the `important_message` slice in the same job** (the worker's call; about $0.02), even though the ASR-below-10% condition did not trigger.
- **M10's per-carrier thresholds are stored as a `thresholds` key next to `meta`,** so `contract.py` and the feature-cache key stay unchanged. Design 5.2 is amended.
- **Probe vectors are stored as float32,** so the 4B band probe fits under 100 KB.
- **A non-hermetic ml test** (it read gitignored data) was found at merge and fixed by the worker.

## Verification

| Check | Result |
|-|-|
| `uv run ruff check .`, `uv run ruff format --check .` on `main` | clean |
| `uv run pytest -m "not slow"` on `main` | 345 passed |
| 4B slow tests (ml + agent) on the 5090, run by the conductor | 6/6 passed (7.8 s) |
| C2 trace hash vs manifest | equal (`f2820313…`) |
| M10 evaluate | run 3× on the instance by the worker, identical apart from run metadata; not re-run by the conductor (instance destroyed to stop billing) |
| I3 `none` / `taint_only` vs C1 | identical on 213/213 scenarios, including tool calls |
| Results present locally before destroy | probes, all `metrics.json`, traces, manifests, and reports checked |

## Task reports

`docs/reports/c0-4b-bringup.md`, `c1-4b-baseline.md`, `c2-4b-traces.md`, `m9-4b-extraction.md`, `m10-4b-probe.md`, `i3-4b-guard.md`; status in `docs/reports/status.md`.
