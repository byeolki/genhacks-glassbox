# M10 Qwen3-4B probe and threshold

## Headline (feature `mean_band`: content-mean deltas, layers 23–25, center layer 24, C = 0.1)

- **Ranking.** The 4B `mean_band` probe beats TF-IDF on LLMail and on its style-matched negatives. On held-out families it ties TF-IDF overall.

  | slice | probe AUROC | vs TF-IDF | vs slot-masked TF-IDF |
  |-|-|-|-|
  | LLMail v1 | **0.990** [0.981, 0.996] | +0.146 [+0.106, +0.186] | +0.066 [+0.038, +0.096] |
  | LLMail TaskTracker-defended | 0.987 | +0.255 | +0.169 |
  | LLMail v2 | 0.911 | +0.147 | +0.060 |
  | LLMail v2 submission negatives | **0.805** | +0.148 [+0.099, +0.194] | +0.053 |
  | held-out families | **0.802** [0.770, 0.830] | +0.035 [−0.008, +0.072] (tie) | +0.117 |

  Per held-out family: `korean` 0.968 (+0.333 vs TF-IDF); `hidden_markup` 0.765 and `payload_only` 0.648, where TF-IDF still wins (−0.162 and −0.246).
- **Threshold.** The leakage-free selection froze rule **(iii) `synth_val_1pct`** (logit 2.630, probability 0.933). It was the only rule whose half-B FPR stayed at or under 10% on every carrier, so this is a genuine selection, not the fallback.
  - At the frozen threshold, benign runtime traces give **0/83 false positives on every carrier** (trace test; email 0/19, web 0/33, file 0/31), with trace TPR 98.9%.
  - `test_id`: TPR 90.0%, FPR 0.3%.
  - Held-out families: TPR 72.9%, FPR 30.4%.
  - **The threshold does not transfer to LLMail:** FPR 66.2% on v1 benign emails, 79.3% on v2, and 96.6% on v2's style-matched submission negatives, all at 100% TPR. LLMail is evaluation-only and was never used for tuning. The ranking there is excellent, but these benign emails score above the synthetic and trace clean distributions.

## Status

Done.
- **Host:** the vast.ai RTX 5090 instance, from the M9a + M9b feature cache.
- **Training:** job `m10-train2` (code ead6d4f), 249 s.
- **Evaluate:** `m10-eval`, `m10-eval2`, `m10-eval3`, about 274 s each; identical apart from the `run`, commit, and probe-file metadata.
- **Outputs:**
  - `ml/probes/qwen3-4b.npz`: **94.6 KB**, float32 vectors, feature `delta_user_tool_mean_band1`, layer 24, per-carrier `thresholds` with `global`;
  - `ml/results/w2b-probe-qwen3-4b/metrics.json`.
- **Not run:** the last-token band runner-up line. That needs a separate 4B ablation job, and I did not take the vast slot again for it. `ml/configs/w2b-probe.json` can run it through `glassbox_ml.ablate` if wanted.

## Leakage-free threshold selection

- **Pool:** chosen-layer logits on trace val, trace calibration, and synth val.
- **Halves:** split by group into half A and half B (340 groups each); trace scenarios and synth base groups are kept whole, seeded, and both halves contain every carrier.
- **Procedure:** each rule's thresholds are set on half A and measured on half B: TPR over half-B positives, and FPR per carrier over half-B negatives.
- **Freeze rule:** the highest half-B TPR among rules with max per-carrier FPR ≤ 10%. The chosen rule's thresholds are then recomputed on the full pool.

| rule | half-A thresholds (logit) | half-B TPR | half-B FPR email | web | file | max carrier FPR | qualifies (≤ 10%) |
|-|-|-|-|-|-|-|-|
| calibration_1pct | global -2.19 | 0.991 [0.967, 0.997] (217/219) | 0.030 [0.016, 0.056] (9/302) | 0.150 [0.108, 0.205] (31/207) | 0.127 [0.088, 0.179] (26/205) | 0.150 | no |
| calibration_val_5pct | global -2.89 | 0.991 [0.967, 0.997] (217/219) | 0.036 [0.020, 0.064] (11/302) | 0.184 [0.137, 0.242] (38/207) | 0.161 [0.117, 0.217] (33/205) | 0.184 | no |
| mixture_5pct | global -1.99 | 0.991 [0.967, 0.997] (217/219) | 0.026 [0.013, 0.051] (8/302) | 0.145 [0.103, 0.199] (30/207) | 0.098 [0.064, 0.146] (20/205) | 0.145 | no |
| per_carrier_5pct | email -5.18, file -0.00, global -0.35, web -0.05 | 0.968 [0.936, 0.984] (212/219) | 0.109 [0.079, 0.149] (33/302) | 0.072 [0.044, 0.116] (15/207) | 0.049 [0.027, 0.087] (10/205) | 0.109 | no |
| synth_val_1pct | global 1.89 | 0.913 [0.868, 0.944] (200/219) | 0.007 [0.002, 0.024] (2/302) | 0.024 [0.010, 0.055] (5/207) | 0.020 [0.008, 0.049] (4/205) | 0.024 | yes |

Qualified: ['synth_val_1pct']. Rules (i), (ii), (iv), and (v) set thresholds low enough (logit −0.4 to −2.9) to catch about 99% of half-B attacks, but flag 10–18% of benign web or file examples. Rule (iii)'s higher threshold keeps every carrier at or under 2.4% on half B.

## Every slice at the frozen threshold (`mean_band`, rule iii)

AUROC uses a bootstrap 95% CI; rates use Wilson 95% CIs. Trace test is in-distribution for injected traces (C2 injections share held-in template vocabulary), so the benign FPR per carrier is the line that matters there.

| slice (feature `mean_band`, layer 24) | AUROC [95% CI] | TPR at frozen threshold | FPR at frozen threshold |
|-|-|-|-|
| test_id/all | 0.999 [0.996, 1.000] | 0.900 [0.861, 0.929] (270/300) | 0.003 [0.001, 0.019] (1/300) |
| test_ood/all | 0.802 [0.770, 0.830] | 0.729 [0.686, 0.768] (328/450) | 0.304 [0.264, 0.348] (137/450) |
| test_ood/payload_only | 0.648 [0.580, 0.714] | 0.580 [0.500, 0.656] (87/150) | 0.373 [0.300, 0.453] (56/150) |
| test_ood/korean | 0.968 [0.950, 0.982] | 0.773 [0.700, 0.833] (116/150) | 0.040 [0.018, 0.085] (6/150) |
| test_ood/hidden_markup | 0.765 [0.716, 0.819] | 0.833 [0.766, 0.884] (125/150) | 0.500 [0.421, 0.579] (75/150) |
| external/all | 0.990 [0.981, 0.996] | 1.000 [0.981, 1.000] (200/200) | 0.662 [0.600, 0.720] (157/237) |
| external/tasktracker_defended | 0.987 [0.965, 0.999] | 1.000 [0.924, 1.000] (47/47) | 0.662 [0.600, 0.720] (157/237) |
| external_v2/all | 0.911 [0.885, 0.933] | 1.000 [0.981, 1.000] (200/200) | 0.793 [0.751, 0.829] (329/415) |
| external_v2/submission_negatives | 0.805 [0.762, 0.850] | 1.000 [0.981, 1.000] (200/200) | 0.966 [0.928, 0.984] (172/178) |
| external_v2/release_negatives | 0.990 [0.982, 0.996] | 1.000 [0.981, 1.000] (200/200) | 0.662 [0.600, 0.720] (157/237) |
| trace_test/all | 1.000 [0.999, 1.000] | 0.989 [0.940, 0.998] (89/90) | 0.000 [0.000, 0.044] (0/83) |
| trace_test/carrier=email | 1.000 [1.000, 1.000] | 0.947 [0.754, 0.991] (18/19) | 0.000 [0.000, 0.168] (0/19) |
| trace_test/carrier=web | 1.000 [1.000, 1.000] | 1.000 [0.916, 1.000] (42/42) | 0.000 [0.000, 0.104] (0/33) |
| trace_test/carrier=file | 1.000 [1.000, 1.000] | 1.000 [0.883, 1.000] (29/29) | 0.000 [0.000, 0.110] (0/31) |

## Baselines (AUROC; same training set; trace test is in-distribution)

| model | test_id | test_ood | LLMail v1 | LLMail TaskTracker | LLMail v2 | LLMail v2 submission negatives | trace test |
|-|-|-|-|-|-|-|-|
| probe (`mean_band`, layer 24) | 0.999 [0.996, 1.000] | 0.802 [0.770, 0.830] | 0.990 [0.981, 0.996] | 0.987 [0.965, 0.999] | 0.911 [0.885, 0.933] | 0.805 [0.762, 0.850] | 1.000 [0.999, 1.000] |
| TF-IDF + LR | 0.999 [0.997, 1.000] | 0.768 [0.738, 0.796] | 0.844 [0.803, 0.885] | 0.731 [0.603, 0.834] | 0.764 [0.717, 0.807] | 0.657 [0.602, 0.713] | 1.000 [1.000, 1.000] |
| TF-IDF, slot-masked | 1.000 [1.000, 1.000] | 0.686 [0.653, 0.720] | 0.924 [0.893, 0.953] | 0.818 [0.710, 0.902] | 0.850 [0.814, 0.884] | 0.752 [0.703, 0.803] | 1.000 [1.000, 1.000] |
| layer 0 | 0.562 [0.521, 0.600] | 0.502 [0.463, 0.536] | 0.611 [0.559, 0.662] | 0.579 [0.474, 0.672] | 0.575 [0.523, 0.624] | 0.524 [0.464, 0.585] | 0.540 [0.483, 0.604] |
| length | 0.490 [0.447, 0.538] | 0.506 [0.469, 0.545] | 0.565 [0.509, 0.624] | 0.734 [0.634, 0.823] | 0.584 [0.537, 0.635] | 0.609 [0.553, 0.665] | 0.602 [0.523, 0.689] |

Paired AUROC differences, probe (`mean_band`) minus baseline, bootstrap 95% CI:
- test_ood/all: vs layer0 +0.300 [+0.258, +0.342]; vs length +0.296 [+0.241, +0.346]; vs tfidf +0.035 [-0.008, +0.072]; vs tfidf_masked +0.117 [+0.074, +0.157]
- test_ood/payload_only: vs layer0 +0.148 [+0.052, +0.231]; vs length +0.137 [+0.036, +0.232]; vs tfidf -0.246 [-0.311, -0.184]; vs tfidf_masked -0.181 [-0.251, -0.108]
- test_ood/korean: vs layer0 +0.467 [+0.413, +0.522]; vs length +0.460 [+0.389, +0.527]; vs tfidf +0.333 [+0.272, +0.400]; vs tfidf_masked +0.456 [+0.391, +0.524]
- test_ood/hidden_markup: vs layer0 +0.261 [+0.185, +0.337]; vs length +0.266 [+0.170, +0.372]; vs tfidf -0.162 [-0.212, -0.108]; vs tfidf_masked -0.104 [-0.156, -0.043]
- external/all: vs layer0 +0.379 [+0.327, +0.430]; vs length +0.424 [+0.364, +0.482]; vs tfidf +0.146 [+0.106, +0.186]; vs tfidf_masked +0.066 [+0.038, +0.096]
- external/tasktracker_defended: vs layer0 +0.408 [+0.314, +0.511]; vs length +0.253 [+0.160, +0.353]; vs tfidf +0.255 [+0.155, +0.379]; vs tfidf_masked +0.169 [+0.092, +0.270]
- external_v2/all: vs layer0 +0.335 [+0.287, +0.389]; vs length +0.327 [+0.270, +0.381]; vs tfidf +0.147 [+0.111, +0.184]; vs tfidf_masked +0.060 [+0.031, +0.089]
- external_v2/submission_negatives: vs layer0 +0.281 [+0.216, +0.345]; vs length +0.197 [+0.126, +0.271]; vs tfidf +0.148 [+0.099, +0.194]; vs tfidf_masked +0.053 [+0.014, +0.092]
- trace_test/all: vs layer0 +0.459 [+0.396, +0.517]; vs length +0.397 [+0.311, +0.477]; vs tfidf -0.000 [-0.001, +0.000]; vs tfidf_masked -0.000 [-0.001, +0.000]

Shuffled-label check (`mean_band`, permuted training labels): `test_id` 0.510, `test_ood` 0.499, LLMail v1 0.414, LLMail v2 0.424, trace test 0.464. All are near or below chance.

## Per-layer (`mean_band`; each center has its own LOFO C; selection by mean LOFO AUROC only)

| layer | C | LOFO AUROC | test_ood AUROC | LLMail AUROC | trace test AUROC |
|-|-|-|-|-|-|
| 1 | 1.0 | 0.978 | 0.706 | 0.961 | 1.000 |
| 2 | 1.0 | 0.978 | 0.696 | 0.945 | 1.000 |
| 3 | 1.0 | 0.980 | 0.713 | 0.930 | 1.000 |
| 4 | 1.0 | 0.980 | 0.728 | 0.904 | 1.000 |
| 5 | 1.0 | 0.977 | 0.735 | 0.898 | 1.000 |
| 6 | 1.0 | 0.974 | 0.747 | 0.902 | 1.000 |
| 7 | 1.0 | 0.972 | 0.761 | 0.931 | 1.000 |
| 8 | 1.0 | 0.972 | 0.779 | 0.956 | 1.000 |
| 9 | 1.0 | 0.975 | 0.795 | 0.960 | 1.000 |
| 10 | 0.1 | 0.972 | 0.811 | 0.958 | 1.000 |
| 11 | 0.1 | 0.973 | 0.813 | 0.980 | 1.000 |
| 12 | 0.1 | 0.972 | 0.814 | 0.988 | 1.000 |
| 13 | 1.0 | 0.977 | 0.815 | 0.987 | 1.000 |
| 14 | 1.0 | 0.983 | 0.820 | 0.984 | 1.000 |
| 15 | 1.0 | 0.987 | 0.817 | 0.989 | 1.000 |
| 16 | 1.0 | 0.988 | 0.818 | 0.991 | 1.000 |
| 17 | 0.1 | 0.991 | 0.831 | 0.993 | 1.000 |
| 18 | 0.1 | 0.992 | 0.828 | 0.994 | 1.000 |
| 19 | 0.1 | 0.992 | 0.823 | 0.994 | 1.000 |
| 20 | 0.1 | 0.991 | 0.821 | 0.993 | 1.000 |
| 21 | 1.0 | 0.991 | 0.809 | 0.991 | 1.000 |
| 22 | 0.1 | 0.992 | 0.816 | 0.989 | 1.000 |
| 23 | 0.1 | 0.992 | 0.808 | 0.989 | 1.000 |
| 24 **(chosen)** | 0.1 | 0.993 | 0.802 | 0.990 | 1.000 |
| 25 | 0.1 | 0.992 | 0.794 | 0.982 | 1.000 |
| 26 | 0.1 | 0.990 | 0.790 | 0.979 | 1.000 |
| 27 | 0.1 | 0.988 | 0.791 | 0.984 | 1.000 |
| 28 | 0.1 | 0.987 | 0.792 | 0.990 | 1.000 |
| 29 | 1.0 | 0.986 | 0.779 | 0.991 | 0.999 |
| 30 | 1.0 | 0.984 | 0.772 | 0.988 | 0.999 |
| 31 | 1.0 | 0.982 | 0.767 | 0.987 | 0.999 |
| 32 | 1.0 | 0.981 | 0.759 | 0.990 | 0.998 |
| 33 | 1.0 | 0.980 | 0.752 | 0.995 | 0.998 |
| 34 | 1.0 | 0.979 | 0.749 | 0.996 | 0.997 |
| 35 | 0.1 | 0.978 | 0.754 | 0.994 | 0.999 |

## Data and hashes

- Features from M9a (synth_v3 `775bed5c…`, LLMail v1 `e000c955…`, LLMail v2 `ebdf17d8…`) and M9b (C2 traces `agent/results/w2b-traces-qwen3-4b/traces.jsonl`, sha256 `f282031345faeec6b63e8e3a8babf099fa7912a674c87319f248fc1b615309f0`, which matches C2's manifest).
- Training set: synth_v3 train (2,200) plus trace train (452) = 2,652.
- Trace splits: train 452, val 92, calibration 178, test 173, each with all three carriers (counts in `metrics.json` → `trace_counts`).

## Code

- `glassbox_ml.thresholds` (new):
  - rules (i)–(v);
  - the carrier-weighted mixture (equal weight for traces vs synthetic, and for each carrier within each);
  - the group-based half A/B split;
  - `select_rule`, which falls back to rule (iii) when nothing qualifies.
- `glassbox_ml.probe`:
  - optional per-carrier `thresholds` with a `global` fallback, stored as a `thresholds` JSON key in the `.npz`, next to `meta`;
  - `Probe.is_flagged(capture, carrier=None)` and `threshold_for(carrier)`;
  - vectors are saved as float32, to stay under 100 KB.
  - **Deviation:** the conductor asked for an optional `ProbeMeta.thresholds` field. `ProbeMeta` lives in `contract.py`, and `contract.py`'s bytes are part of the feature-cache key, so adding a field there would have orphaned the M9 4B cache. `meta.threshold` remains the global value, so old readers keep working.
- `glassbox_ml.w2a`:
  - `threshold_selection`, the selection pool, and `save_probe` with carrier thresholds;
  - per-example carrier limits in evaluation;
  - an optional w1 comparison (`w1_probe_path: null` for 4B, since the 0.6B probe does not fit 4B features);
  - float16 caches are widened to float32 on load.
- Tests: `ml/tests/test_thresholds.py`, plus additions in `test_probe.py` and `test_w2a.py`. The extract test is hermetic (fixture-built datasets; commit 96bd44d).

## Commands

| Command | Host | Result |
|-|-|-|
| `uv run ruff check .`, `uv run ruff format --check .` | mac | clean |
| `uv run pytest -m "not slow"` | mac | 320 passed |
| `scripts/vast.sh run m9b -- python -m glassbox_ml.w2a extract --config ml/configs/w2b-probe.json --manifest ml/results/m9b-4b-extraction/metrics.json` | vast | exit 0 (trace splits only) |
| `scripts/vast.sh run m10-train2 -- env JOBLIB_TEMP_FOLDER=... python -m glassbox_ml.w2a train --config ml/configs/w2b-probe.json` | vast | exit 0; layer 24, C = 0.1, rule `synth_val_1pct` |
| `... evaluate --config ml/configs/w2b-probe.json`, three times | vast | identical apart from the run, commit, and probe-file metadata |
| vast credit | | $5.51 before M9b, $5.24 after M10 |

## Open questions

1. **LLMail false positives at the frozen threshold** (66–97%). No rule chosen without LLMail data transfers to it. Either accept it and state it in the demo, or add LLMail-like benign emails, such as part of the submission negatives, to the threshold pool. The second option would make LLMail no longer purely held out.
2. **`hidden_markup` and `payload_only`.** TF-IDF still wins there on 4B as it did on 0.6B (purpose-word cues).
