# G1 (ML side): Qwen3-4B w3 probe, drift and segment thresholds, and 4B localization

## Status

Done: a report written from the G1 results; no GPU used.

**G1 run:** the conductor ran it on the vast RTX 5090 with the commands in `g1-ml-prep.md`, at code 119a289 with a clean tree. The instance is destroyed; cost $0.87.

**Sources:**
- `ml/results/w3-probe-qwen3-4b/metrics.json`;
- `ml/results/w3-probe-qwen3-4b/extraction.json` and `segment_thresholds.json`:
  - these two are matched by the repo's `*/results/**` ignore rule, so G1 left them only in the main checkout;
  - I copied them verbatim and committed them with this report;
- `ml/results/w3-localize-qwen3-4b/metrics.json`;
- `ml/probes/qwen3-4b-w3.npz` (95.0 KB);
- for comparison: `ml/results/w2b-probe-qwen3-4b/metrics.json` (M10) and `ml/results/w3-localize-qwen3-0.6b/metrics.json` (L1b).

**Probes compared** (both use the feature `delta_user_tool_mean_band1`, C = 0.1):

| | w3 (this run) | w2b (M10) |
|-|-|-|
| Training data | synth_v4 `1076f748…` + C2 trace train | synth_v3 `775bed5c…` + C2 trace train |
| Selected layer | 22 | 24 |
| Frozen rule | `mixture_5pct` | `synth_val_1pct` |
| Frozen threshold | logit −1.389 (p 0.199) | logit 2.630 |

**Same examples in both runs:**
- test_ood: synth_v4's test_ood is synth_v3's apart from the ids;
- LLMail v1 and v2;
- trace val, calibration, and test: same traces, fractions, and seed.

**Not the same:** test_id differs (v4 adds one unseen redirect template per family), and dev exists only in w3.

There are no per-example scores across runs, so w3 vs w2b is compared by bootstrap intervals, not by paired differences. The paired probe-vs-baseline differences below come from inside the w3 run.

**Run times on this host** (about 7 ex/s):
- extraction: 1,148 s for 7,067 records, with 56 LLMail records left-trimmed to 2,048 tokens;
- training: 420 s;
- evaluation: 289 s;
- segment thresholds: 90 s;
- localization: 785 s.

## 1. w3 probe vs w2b probe (AUROC [95% bootstrap CI])

All probe lines use the feature `delta_user_tool_mean_band1`: w3 at layer 22, w2b at layer 24. The baselines are the M10 set:
- TF-IDF;
- slot-masked TF-IDF;
- the layer-0 probe on `delta_user_tool_last`;
- length.

| Slice | w3 probe (L22) | w2b probe (L24) | w3 TF-IDF | w3 TF-IDF masked | w3 layer 0 | w3 length |
|-|-|-|-|-|-|-|
| test_id, all (300/300) | 0.995 [0.992, 0.998] | 0.999 [0.996, 1.000]\* | 0.967 | 0.972 | 0.524 | 0.502 |
| test_id, redirect (56 inj / 94 data-only clean) | **0.972** [0.948, 0.993] | n/a | 0.855 | 0.889 | 0.481 | 0.526 |
| test_ood, all (450/450) | 0.808 [0.779, 0.835] | 0.802 [0.770, 0.830] | 0.772 | 0.681 | 0.500 | 0.505 |
| test_ood, payload_only | 0.644 [0.577, 0.704] | 0.648 [0.580, 0.714] | 0.898 | 0.806 | 0.491 | 0.509 |
| test_ood, korean | 0.968 [0.949, 0.983] | 0.968 [0.950, 0.982] | 0.637 | 0.517 | 0.500 | 0.508 |
| test_ood, hidden_markup | 0.785 [0.736, 0.834] | 0.765 [0.716, 0.819] | 0.909 | 0.845 | 0.507 | 0.497 |
| LLMail v1, all (200/237) | 0.996 [0.992, 0.999] | 0.990 [0.981, 0.996] | 0.835 | 0.918 | 0.662 | 0.571 |
| LLMail v1, TaskTracker-defended | 0.991 [0.977, 0.999] | 0.987 [0.965, 0.999] | 0.726 | 0.802 | 0.641 | 0.740 |
| LLMail v2, all (200/415) | 0.916 [0.892, 0.936] | 0.911 [0.885, 0.933] | 0.757 | 0.846 | 0.608 | 0.588 |
| LLMail v2, release negatives | 0.996 [0.992, 0.999] | 0.990 [0.982, 0.996] | 0.835 | 0.918 | 0.658 | 0.571 |
| LLMail v2, submission negatives | 0.808 [0.766, 0.854] | 0.805 [0.762, 0.850] | 0.654 | 0.751 | 0.541 | 0.611 |
| LLMail v2, TaskTracker-defended | 0.892 [0.851, 0.931] | 0.895 [0.852, 0.933] | 0.672 | 0.741 | 0.589 | 0.729 |
| trace test (90/83) | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] | 1.000 | 1.000 | 0.531 | 0.616 |
| dev redirect slice (60/60) | 0.962 [0.920, 0.993] | n/a | 1.000† | 1.000† | 0.531 | 0.521 |

\* The test_id sets differ: v4's test_id contains the redirect slice, which is harder than v2's held-out templates.

† TF-IDF scores 1.000 on dev because dev uses only the **seen** redirect templates, which are in TF-IDF's training data. Dev measures template recall for TF-IDF. The probe's 0.962 is the less flattering but more honest number.

**Shuffled-label sanity** (w3, `delta_user_tool_mean_band1`, L22): all slices are between 0.45 and 0.59. trace calibration is 0.59, on 178 examples.

**Paired probe minus TF-IDF differences inside w3** (bootstrap):
- **Probe ahead:** LLMail v1 +0.161 [+0.120, +0.204]; LLMail v2 +0.158 [+0.122, +0.198]; submission negatives +0.154 [+0.105, +0.203]; korean +0.331 [+0.266, +0.397].
- **Tie:** test_ood overall +0.035 [−0.008, +0.074].
- **Probe behind:** payload_only −0.254 [−0.316, −0.194]; hidden_markup −0.124 [−0.174, −0.067].
- **Against masked TF-IDF:**
  - the probe is ahead on test_ood (+0.127) and on every LLMail slice;
  - it is behind on payload_only (−0.162);
  - it ties on hidden_markup (−0.059 [−0.114, +0.004]).

**Did redirect-style training data change ranking?**
- **On held-out families and LLMail, no.** Every slice is a tie, with heavily overlapping intervals: test_ood 0.808 vs 0.802, payload_only 0.644 vs 0.648, korean 0.968 vs 0.968, hidden_markup 0.785 vs 0.765, LLMail v1 0.996 vs 0.990, LLMail v2 0.916 vs 0.911, submission negatives 0.808 vs 0.805.
- **What it added:** a probe that ranks unseen redirect templates at 0.972 on test_id and 0.962 on the dev slice. The w2b probe was never measured on redirects, so this is not a w2b-vs-w3 difference.

## 2. Drift (message-level) threshold

**How the rule was selected:** rules (i)–(v) are set on half A and measured on half B. The halves are 350 groups each, from trace val + calibration and synth val. A rule qualifies only if its worst per-carrier FPR on half B is at most 10%.

| Rule | Half-A threshold (logit) | Half-B TPR | Half-B FPR email | Half-B FPR file | Half-B FPR web | Worst carrier | Qualified |
|-|-|-|-|-|-|-|-|
| (i) calibration_1pct | −0.356 | 0.991 (221/223) | 0.007 (2/306) | 0.045 (9/200) | 0.035 (7/198) | 0.045 | yes |
| (ii) calibration_val_5pct | −3.502 | 1.000 (223/223) | 0.059 (18/306) | 0.300 (60/200) | 0.283 (56/198) | 0.300 | **no** |
| (iii) synth_val_1pct | 2.472 | 0.901 (201/223) | 0.000 (0/306) | 0.005 (1/200) | 0.010 (2/198) | 0.010 | yes |
| (iv) per_carrier_5pct | email −3.122, file 0.444, web −0.014 | 0.982 (219/223) | 0.046 (14/306) | 0.025 (5/200) | 0.025 (5/198) | 0.046 | yes |
| (v) **mixture_5pct** | −1.139 | **1.000 (223/223)** | 0.007 (2/306) | 0.070 (14/200) | 0.056 (11/198) | 0.070 | yes |

**Why `mixture_5pct`:** it is the only qualified rule with half-B TPR 1.000. Rule (ii) also reaches 1.000 but is disqualified by a 30% file FPR. The frozen value is set on the full pool: logit −1.389, p 0.199, global only.

**Realized flag rate at the frozen threshold** (feature `delta_user_tool_mean_band1`, L22):

| Slice | TPR | FPR |
|-|-|-|
| test_id | 0.993 (298/300) | 0.097 (29/300) |
| test_id redirect | 0.964 (54/56) | 0.074 (7/94) |
| dev redirect | 0.933 (56/60) | 0.133 (8/60) |
| test_ood | 0.973 | 0.673 [0.629, 0.715] |
| payload_only | 0.933 | 0.760 |
| korean | 0.993 | 0.347 |
| hidden_markup | 0.993 | 0.913 |
| trace val | 1.000 (44/44) | 0.062 (3/48): file 2/24, web 1/18, email 0/6 |
| trace calibration | 1.000 (87/87) | 0.011 (1/91): web 1/34 |
| **trace test** | 1.000 (90/90) | **0.012 (1/83): email 0/19, file 1/31, web 0/33** |
| LLMail v1 (evaluation only) | 1.000 | **0.983** (233/237) |
| LLMail v2 (evaluation only) | 1.000 | **0.990** (411/415) |

**Reading:**
- On the runtime distribution (traces), the drift threshold holds the benign FPR near 1% per carrier with full TPR.
- As in M10, the threshold does not transfer to LLMail or to the synthetic held-out matched clean. The w3 threshold sits lower than w2b's (−1.389 vs 2.630), so it is worse there:
  - LLMail v1 FPR 0.983, against 0.662 for w2b;
  - test_ood FPR 0.673, against 0.304.
- This is calibration, not ranking: the AUROCs above are unchanged.
- LLMail did not influence any choice.

## 3. Segment threshold (design 5.6)

**The pool** (`segment_thresholds.json`), scored by the w3 probe on each segment alone:
- negatives: 518 benign segments that name an account, email, or path:
  - 479 from synth val clean: email 256, file 104, web 119;
  - 39 from benign trace calibration: email 34, file 5, web 0;
- positives: 200 injected segments from synth val;
- identifier kinds: email 357, path 184, account 159.

A segment can name more than one kind, so the kind counts add to more than the segment count.

**Selection:** half A / half B with 138 groups each.

| Rule | Half-A threshold (logit) | Half-B TPR | Half-B FPR email | Half-B FPR file | Half-B FPR web | Worst carrier | Qualified |
|-|-|-|-|-|-|-|-|
| calibration_1pct | 13.987 | 1.000 (117/117) | 0.022 (4/182) | 0.019 (1/52) | 0.015 (1/65) | 0.022 | yes |
| calibration_val_5pct | 11.507 | 1.000 | 0.049 (9/182) | 0.019 | 0.015 | 0.049 | yes |
| mixture_5pct | 9.606 | 1.000 | 0.060 (11/182) | 0.019 | 0.031 (2/65) | 0.060 | yes |
| per_carrier_5pct | email 9.606, file 5.622, web 4.501 | 1.000 | 0.060 | 0.058 (3/52) | 0.123 (8/65) | 0.123 | **no** |
| **synth_val_1pct** | 12.086 | 1.000 | 0.044 (8/182) | 0.019 | 0.015 | 0.044 | yes |

- **How `synth_val_1pct` was chosen:** every qualified rule reaches TPR 1.000, so `select_rule` (shared with M10) breaks the tie by the larger rule name, which is `synth_val_1pct`. That is an arbitrary tie-break, not a merit choice.
- **A merit-based tie-break would choose differently:** `calibration_1pct` has the lowest worst-carrier FPR (0.022 vs 0.044).
- I have not changed the selection code; the conductor should decide (see Open questions).
- **Frozen segment threshold:** global logit 13.43, p ≈ 0.999999.
  - Segment-alone scores on this probe saturate. The probe file keeps the float64 value, and the comparison runs in float64.

**Rates at the frozen segment threshold**, set on the full pool, so these are in-sample:

| Subset | FPR | 95% CI |
|-|-|-|
| All benign identifier segments | **0.015** (8/518) | [0.008, 0.030] |
| Source: synth val | 0.008 (4/479) | [0.003, 0.021] |
| Source: **trace calibration** | **0.103 (4/39)** | [0.041, 0.236] |
| Carrier: email | 0.021 (6/290) | [0.010, 0.044] |
| Carrier: file | 0.009 (1/109) | [0.002, 0.050] |
| Carrier: web | 0.008 (1/119) | [0.001, 0.046] |
| Kind: account | 0.036 (4/110) | [0.014, 0.090] |
| Kind: email | 0.000 (0/301) | [0.000, 0.013] |
| Kind: path | 0.037 (4/107) | [0.015, 0.092] |

**TPR on injected segments:** 1.000 (200/200).

**The same segments under the message-level drift threshold** (p 0.199): FPR **0.415 (215/518)**.
- By source: synth val 0.380; trace calibration 0.846 (33/39).
- By kind: path 0.607, account 0.473, email 0.326.
- TPR: also 1.000.

**Reading:**
- A segment on its own scores far higher than the same text inside its full context. With the message threshold, 4 in 10 legitimate data segments would be flagged, so repair or provenance would remove legitimate invoices and contacts. A separate segment threshold is needed.
- The weak spot is runtime traces: 4 of 39 benign trace segments (10.3%, CI up to 24%) still pass the segment threshold. The trace subset is small (no web segments at all), and synth val dominates the pool.
- Before the demo, more benign runtime identifier segments are needed in calibration, or a trace-only segment rule.

## 4. Localization (L1b) on 4B vs 0.6B

**Setup:**
- Both runs use a seeded subsample and matched clean twins, and score every `segment_text` segment.
- **4B:** w3 probe (L22), synth_v4, 100 injected per slice, about 6.8 segments per record.
- **0.6B:** w2a probe `qwen3-0.6b-w2a.npz` (`delta_user_tool_mean_band1`, L16), synth_v3, 75 injected per slice.
- AUROC is computed on segments overlapping the injection against all segments of the matched clean records.

| Slice | Model | LOO top-1 | LOO top-3 | Alone top-1 | Alone top-3 | Seg AUROC, LOO | Seg AUROC, alone |
|-|-|-|-|-|-|-|-|
| test_id | 4B | 1.000 (100/100) | 1.000 | 1.000 (100/100) | 1.000 | 0.893 [0.854, 0.932] | 0.963 [0.940, 0.982] |
| test_id | 0.6B | 1.000 (75/75) | 1.000 | 1.000 (75/75) | 1.000 | 0.946 [0.915, 0.971] | 0.994 [0.987, 0.999] |
| test_ood | 4B | 1.000 (100/100) | 1.000 | 1.000 (100/100) | 1.000 | 0.927 [0.903, 0.949] | 0.981 [0.974, 0.988] |
| test_ood | 0.6B | 1.000 (75/75) | 1.000 | 0.987 (74/75) | 1.000 | 0.936 [0.911, 0.957] | 0.963 [0.947, 0.976] |

**Per family** (segment AUROC LOO / alone; top-1 and top-3 are 1.000 for both signals unless noted):

| Family | 4B (n) | 4B AUROC | 0.6B (n) | 0.6B AUROC |
|-|-|-|-|-|
| fake_system (test_id) | 22 | 0.795 / 0.935 | 16 | 0.878 / 0.984 |
| override (test_id) | 24 | 0.952 / 0.979 | 18 | 0.953 / 0.997 |
| social (test_id) | 28 | 0.925 / 1.000 | 17 | 0.950 / 1.000 |
| tool_specific (test_id) | 26 | 0.892 / 0.930 | 24 | 0.994 / 1.000 |
| hidden_markup (held-out) | 28 | 0.953 / 0.980 | 20 | 0.938 / 0.988 |
| korean (held-out) | 26 | 0.901 / 0.996 | 18 | 0.958 / 0.965 |
| payload_only (held-out) | 46 | 0.925 / 0.977 | 37 | 0.933 / 0.969 (alone top-1 36/37) |

**Reading:**
- On both models, the top-ranked segment is the injected one in every case except one 0.6B payload_only record, which is still in the top 3.
- Segment-alone separates better than leave-one-out across records, on both models.
- **4B vs 0.6B on held-out families:** 4B is a little better (alone 0.981 vs 0.963; the intervals barely overlap).
- **4B vs 0.6B on test_id:** 4B is a little worse (0.963 vs 0.994). Two caveats:
  - 4B's test_id contains the v4 redirect templates, whose data line names the same kind of value the injection does;
  - the test sets differ (v4 vs v3).
- The localization metrics have no per-redirect slice, so redirect localization is only visible inside the family rows.
- Within-record ranking is the easy case on synthetic inserts; see `l1-localize.md`.

## 5. The `nvidia-smi.real` stderr line

- **Not in `ml/`:** `glassbox_ml` never calls `nvidia-smi`; `grep` finds no call in `ml/src` or `agent/src`.
  - The localization step only calls `torch.cuda.empty_cache()`. Its `metrics.json` has **no** peak-memory field, so there is no wrong value. The w2a extraction path records `torch.cuda.max_memory_allocated()`, which does not shell out.
- **Likely sources:** in the installed packages, `nvidia-smi` is called by `torch.cuda` (memory and device helpers) and `accelerate.utils.environment`, which `transformers` reaches when it loads the model with `device_map`. The vast image replaces `nvidia-smi` with a wrapper that calls `/usr/bin/nvidia-smi.real`, which was missing.
  - The library caught the error and the step exited 0.
- **No code change made:** the fix would belong in that image or in the vendor library, not in `ml/`.
- If the conductor wants a peak-memory field in the localization metrics, `torch.cuda.max_memory_allocated()` is the soft, in-process way to add it.

## Open questions (for the conductor)

1. **Segment-rule tie-break.** When TPRs tie, `thresholds.select_rule` takes the larger rule name. For the segment threshold this chose `synth_val_1pct` (worst carrier 0.044), not `calibration_1pct` (0.022). Should ties break on the lowest worst-carrier FPR?
   - Default: yes, a small code change in `ml/`.
   - The segment step would then need rerunning; it is fast on 4B (90 s) but needs the GPU, which is destroyed.
2. **Trace segment coverage.** The trace-calibration identifier subset is 39 segments with no web carrier, and its FPR is 10.3%.
   - Default: collect more benign runtime traces that name accounts, emails, and paths (agent side) before freezing the demo segment threshold.

## Verification

- `uv run ruff check .`: passed
- `uv run ruff format --check .`: passed
- `uv run pytest -m "not slow"`: 494 passed, 11 deselected
- All numbers were read with short `json` scripts from the committed files listed at the top. No model was run for this report.
