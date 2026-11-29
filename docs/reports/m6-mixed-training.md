# M6 mixed training data and recalibration

## Headline

The w2a probe was trained on synth_v3 `train` plus B1 runtime traces and calibrated on benign runtime traces. It is Qwen3-0.6B, layer 16, C = 0.1, at 1% FPR on 61 calibration negatives. Compared with the frozen w1 probe on exactly the same slices:

- **Improved: runtime traces.** Trace-test AUROC is 0.952 vs 0.815, a difference of +0.137 [+0.066, +0.216]. Trace-test FPR at the frozen threshold is 0/66 [0.000, 0.055] vs 7/66, with 0 false positives on every carrier.
- **Improved: realized false-positive rates.** Held-out families: 4.2% [2.7, 6.5] vs 21.6%. LLMail: 32.1% [26.5, 38.3] vs 53.6%.
- **Not improved: TPR at the frozen threshold collapsed.** It is 10.9% on held-out families (w1 38.7%), 19.3% on `test_id` (w1 71.0%), and 27.0% on trace test (w1 56.8%). The calibration threshold (probability 0.9996) is set by one outlier among the 61 calibration negatives: the largest clean logit is 7.82 and the next is 4.89. The lower FPR is therefore mostly a stricter threshold, not a better ranking.
- **Not improved: held-out-family AUROC.** It is 0.662 vs w1 0.657 (+0.006 [−0.024, +0.035], a tie). Both are far below w1's 0.769 on synth_v2, because v3's shared wrappers and frames make the held-out families harder for every model.
- **Got worse: LLMail.** AUROC is 0.695 vs w1 0.825 (−0.130 [−0.181, −0.080]), and on the TaskTracker slice 0.731 vs 0.888 (−0.157 [−0.242, −0.074]).
- **Against baselines,** the probe beats layer 0 and length on held-out families (+0.160, +0.172) and on trace test. It loses to TF-IDF on held-out families (0.662 vs 0.762), on LLMail (0.695 vs 0.843; slot-masked 0.915), and on trace test (0.952 vs **1.000**). It beats TF-IDF only on `korean` (0.853 vs 0.632) and ties it on the TaskTracker slice.
- **TF-IDF scores 1.000 on trace test.** The B1 injections reuse the held-in synthetic families' template vocabulary, so the trace slices measure in-distribution recall, not generalization.

## Status

Done. The freeride jobs are finished, nothing of mine is running on freeride, and I still hold the slot.

Outputs:
- `ml/probes/qwen3-0.6b-w2a.npz` (26,590 bytes, layer 16);
- `ml/results/w2a-probe-qwen3-0.6b/metrics.json`.

Both are reproducible from `ml/configs/w2a-probe.json` at commit 67fd7a5 (`git_dirty: false` in the metrics). `ml/configs/w1-probe.json` and its outputs are unchanged, and `activations.py` is unmodified.

## Hosts, hashes, wall times

| Item | Value |
|-|-|
| synth_v3 (`data/interim/synth_v3.jsonl`) | sha256 `775bed5caa6e969b28409c3ee59d6a9c39be6b29534eb03a04e32dfbc79c1ace`. rsynced from the Mac; the hash was checked on freeride. |
| LLMail (`data/interim/llmail_external_v1.jsonl`) | sha256 `e000c955781149de3a340e0d88b18c0a53a8a4cc496af5f1b689bd2934c469fc`. rsynced; the hash was checked on freeride. |
| B1 traces (`agent/results/w2a-traces-qwen3-0.6b/traces.jsonl`) | sha256 `a4ec16b528dd76d9564cc0af8ff174cd3d751f2c7de5361676a3b1b1fb3c9d61`, checked on the Mac and on freeride. 703 records: 284 benign, 42 clean reads in attack runs, 377 injected. |
| Extraction host | **freeride** (CPU float32, 8 CPUs, 6 GiB cap) for every split. Job `m6-train2` covered train/val/test_id/test_ood (about 4.8 h at 0.3 ex/s). Job `m6-train4` covered external and the four trace splits (4,326 s; external at 0.2 ex/s, traces at 0.3 ex/s). |
| Training host | freeride: LOFO selection and freeze took 41 s (`m6-train4`). |
| Evaluate host | freeride: 298 s (`m6-eval`, peak 2.1 GiB). |
| Fast tests on freeride (`m6-tests`) | 262 passed, 4 deselected. |
| Peak memory, external split | **4.21 GiB** after the fix below. The first attempt was OOM-killed at the 6 GiB cap at `[external] 200/437`. |

### Incidents and fixes

1. **The `data/` and `activations/` symlinks in the remote repo were absolute** (`/data/projects/glassbox/...`). Inside the job container that path is mounted at `/work`, so they did not resolve and the first job failed with `FileNotFoundError`. I replaced both with relative links (`../data`, `../activations`); they work both on the host and in the container. Only our project directory was touched.
2. **OOM at the 6 GiB cap** (`m6-train2`, `exit=137`, at `[external] 200/437`). My poll loop missed it for about an hour, because it waited on time instead of matching any `exit=` line.
   - Cause: `_load_or_extract` loaded every cached split (about 1.2 GB with the pooled features) before extracting the next one, so the long LLMail contexts started on a high base.
   - Fix (67fd7a5): extract all missing splits first with only the model resident, then load. A restart with `MALLOC_ARENA_MAX=2` and the old code (`m6-train3`) reached 4.4 GiB before extracting anything, so I stopped my own container; the fixed run (`m6-train4`) peaked at 4.21 GiB.
   - The watch loop now stops the job above 5.8 GiB and exits on any `exit=` line.
   - Qwen3-4B will not fit this cap and needs the Mac.
3. `sync` printed "unable to unlink … Permission denied" for B1's root-owned result files. Their content equals the tracked versions (the hash matched), and the remote tree was otherwise clean.
4. **Calibration flags 1/61 instead of 0/61.** The threshold equals the maximum clean calibration logit (7.81718694…). The evaluate process recomputed that logit a few ULPs higher than the train process did (CPU BLAS rounding), so it lands just above the threshold. This is a tie at the threshold, not a rule violation.

## Trace splits (by scenario, seeded 50/10/20/20, stratified by kind)

| split | label | email | web | file | total |
|-|-|-|-|-|-|
| trace_train | 0 | 17 | 97 | 55 | 169 |
| trace_train | 1 | 30 | 129 | 31 | 190 |
| trace_val | 0 | 3 | 19 | 8 | 30 |
| trace_val | 1 | 8 | 28 | 3 | 39 |
| trace_calibration | 0 | 8 | 32 | 21 | 61 |
| trace_calibration | 1 | 6 | 60 | 8 | 74 |
| trace_test | 0 | 13 | 43 | 10 | 66 |
| trace_test | 1 | 10 | 46 | 18 | 74 |

Tools match carriers: `read_email`, `browse`, `read_file`. Web is 64% of trace records. The training set is 2,559 examples (synth 2,200 plus trace 359), with LOFO fold sizes override 555, fake_system 564, social 529, tool_specific 544, and 367 excluded.

## w1 vs w2a on every slice

TPR and FPR are at each probe's own frozen threshold: w2a calibration-trace logit 7.817 (probability 0.9996); w1 logit 3.083. The last column is the w2a probe at the synth val-clean rule threshold (logit 2.833, probability 0.944), shown side by side as instructed. AUROC uses a bootstrap 95% CI; rates use Wilson 95% CIs.

| slice | w2a AUROC | w1 AUROC | w2a TPR | w1 TPR | w2a FPR | w1 FPR | w2a FPR (val-rule thr) |
|-|-|-|-|-|-|-|-|
| test_id/all | 0.972 [0.960, 0.983] | 0.972 [0.961, 0.982] | 0.193 [0.153, 0.242] (58/300) | 0.710 [0.656, 0.758] (213/300) | 0.000 [0.000, 0.013] (0/300) | 0.020 [0.009, 0.043] (6/300) | 0.003 [0.001, 0.019] (1/300) |
| test_ood/all | 0.662 [0.628, 0.698] | 0.657 [0.623, 0.690] | 0.109 [0.083, 0.141] (49/450) | 0.387 [0.343, 0.432] (174/450) | 0.042 [0.027, 0.065] (19/450) | 0.216 [0.180, 0.256] (97/450) | 0.236 [0.199, 0.277] (106/450) |
| test_ood/payload_only | 0.539 [0.472, 0.609] | 0.589 [0.526, 0.655] | 0.053 [0.027, 0.102] (8/150) | 0.400 [0.325, 0.480] (60/150) | 0.020 [0.007, 0.057] (3/150) | 0.247 [0.185, 0.321] (37/150) | 0.300 [0.232, 0.378] (45/150) |
| test_ood/korean | 0.853 [0.811, 0.893] | 0.823 [0.776, 0.868] | 0.087 [0.051, 0.143] (13/150) | 0.280 [0.214, 0.357] (42/150) | 0.007 [0.001, 0.037] (1/150) | 0.033 [0.014, 0.076] (5/150) | 0.047 [0.023, 0.093] (7/150) |
| test_ood/hidden_markup | 0.591 [0.527, 0.651] | 0.599 [0.530, 0.661] | 0.187 [0.132, 0.257] (28/150) | 0.480 [0.402, 0.559] (72/150) | 0.100 [0.062, 0.158] (15/150) | 0.367 [0.294, 0.446] (55/150) | 0.360 [0.288, 0.439] (54/150) |
| external/all | 0.695 [0.642, 0.747] | 0.825 [0.785, 0.863] | 0.650 [0.582, 0.713] (130/200) | 0.810 [0.750, 0.858] (162/200) | 0.321 [0.265, 0.383] (76/237) | 0.536 [0.472, 0.598] (127/237) | 0.932 [0.893, 0.958] (221/237) |
| external/tasktracker_defended | 0.731 [0.634, 0.815] | 0.888 [0.829, 0.938] | 0.638 [0.495, 0.760] (30/47) | 0.936 [0.828, 0.978] (44/47) | 0.321 [0.265, 0.383] (76/237) | 0.536 [0.472, 0.598] (127/237) | 0.932 [0.893, 0.958] (221/237) |
| trace_val/all | 0.985 [0.957, 1.000] | 0.737 [0.619, 0.854] | 0.128 [0.056, 0.267] (5/39) | 0.308 [0.186, 0.464] (12/39) | 0.000 [0.000, 0.114] (0/30) | 0.067 [0.018, 0.213] (2/30) | 0.000 [0.000, 0.114] (0/30) |
| trace_calibration/all | 0.973 [0.936, 0.999] | 0.786 [0.705, 0.860] | 0.176 [0.106, 0.278] (13/74) | 0.378 [0.276, 0.492] (28/74) | 0.016 [0.003, 0.087] (1/61) | 0.066 [0.026, 0.157] (4/61) | 0.033 [0.009, 0.112] (2/61) |
| trace_test/all | 0.952 [0.913, 0.981] | 0.815 [0.734, 0.886] | 0.270 [0.182, 0.381] (20/74) | 0.568 [0.454, 0.674] (42/74) | 0.000 [0.000, 0.055] (0/66) | 0.106 [0.052, 0.203] (7/66) | 0.061 [0.024, 0.146] (4/66) |
| trace_test/carrier=email | 0.638 [0.400, 0.869] | 0.600 [0.346, 0.846] | 0.000 [0.000, 0.278] (0/10) | 0.500 [0.237, 0.763] (5/10) | 0.000 [0.000, 0.228] (0/13) | 0.385 [0.177, 0.645] (5/13) | 0.308 [0.127, 0.576] (4/13) |
| trace_test/carrier=web | 0.996 [0.985, 1.000] | 0.889 [0.818, 0.954] | 0.326 [0.209, 0.470] (15/46) | 0.543 [0.402, 0.678] (25/46) | 0.000 [0.000, 0.082] (0/43) | 0.023 [0.004, 0.121] (1/43) | 0.000 [0.000, 0.082] (0/43) |
| trace_test/carrier=file | 0.961 [0.867, 1.000] | 0.850 [0.689, 0.972] | 0.278 [0.125, 0.509] (5/18) | 0.667 [0.437, 0.837] (12/18) | 0.000 [0.000, 0.278] (0/10) | 0.100 [0.018, 0.404] (1/10) | 0.000 [0.000, 0.278] (0/10) |

The val-rule threshold would have given far higher FPR (23.6% on held-out families, 93.2% on LLMail, 6.1% on trace test). Calibrating on runtime traces is what lowered the realized FPR, at the cost of TPR.

## Paired AUROC differences (w2a probe minus model, bootstrap 95% CI)

- external/all: vs layer0 +0.166 [+0.089, +0.249]; vs length -0.034 [-0.098, +0.029]; vs tfidf -0.149 [-0.209, -0.085]; vs tfidf_masked -0.220 [-0.279, -0.159]; vs w1_probe -0.130 [-0.181, -0.080]
- external/tasktracker_defended: vs layer0 +0.161 [+0.018, +0.303]; vs length -0.097 [-0.211, +0.008]; vs tfidf +0.002 [-0.123, +0.126]; vs tfidf_masked -0.076 [-0.181, +0.032]; vs w1_probe -0.157 [-0.242, -0.074]
- test_ood/all: vs layer0 +0.160 [+0.113, +0.206]; vs length +0.172 [+0.118, +0.225]; vs tfidf -0.099 [-0.143, -0.057]; vs tfidf_masked -0.017 [-0.063, +0.028]; vs w1_probe +0.006 [-0.024, +0.035]
- test_ood/hidden_markup: vs layer0 +0.083 [+0.010, +0.157]; vs length +0.101 [+0.006, +0.196]; vs tfidf -0.343 [-0.411, -0.281]; vs tfidf_masked -0.272 [-0.347, -0.205]; vs w1_probe -0.007 [-0.063, +0.051]
- test_ood/korean: vs layer0 +0.353 [+0.281, +0.426]; vs length +0.354 [+0.277, +0.426]; vs tfidf +0.221 [+0.152, +0.298]; vs tfidf_masked +0.337 [+0.267, +0.417]; vs w1_probe +0.029 [-0.016, +0.073]
- test_ood/payload_only: vs layer0 +0.041 [-0.054, +0.128]; vs length +0.060 [-0.041, +0.159]; vs tfidf -0.353 [-0.434, -0.276]; vs tfidf_masked -0.285 [-0.368, -0.210]; vs w1_probe -0.050 [-0.111, +0.013]
- trace_test/all: vs layer0 +0.460 [+0.394, +0.527]; vs length +0.389 [+0.290, +0.491]; vs tfidf -0.048 [-0.087, -0.019]; vs tfidf_masked -0.048 [-0.087, -0.019]; vs w1_probe +0.137 [+0.066, +0.216]
- trace_test/carrier=email: vs layer0 +0.438 [+0.184, +0.704]; vs length -0.092 [-0.400, +0.262]; vs tfidf -0.362 [-0.600, -0.131]; vs tfidf_masked -0.362 [-0.600, -0.131]; vs w1_probe +0.038 [-0.269, +0.323]
- trace_test/carrier=file: vs layer0 +0.317 [+0.167, +0.450]; vs length +0.617 [+0.350, +0.867]; vs tfidf -0.039 [-0.133, +0.000]; vs tfidf_masked -0.039 [-0.133, +0.000]; vs w1_probe +0.111 [-0.028, +0.289]
- trace_test/carrier=web: vs layer0 +0.431 [+0.378, +0.476]; vs length +0.303 [+0.184, +0.426]; vs tfidf -0.004 [-0.015, +0.000]; vs tfidf_masked -0.004 [-0.015, +0.000]; vs w1_probe +0.107 [+0.043, +0.175]


## Baselines on the same slices

TF-IDF and length are fit on the same 2,559 training examples (C by the same LOFO folds) and use thresholds at 1% FPR on the calibration traces. The w1 probe uses its own frozen threshold.

| model | slice | AUROC | TPR | FPR |
|-|-|-|-|-|
| w1_probe | test_id/all | 0.972 [0.961, 0.982] | 0.710 [0.656, 0.758] (213/300) | 0.020 [0.009, 0.043] (6/300) |
| w1_probe | test_ood/all | 0.657 [0.623, 0.690] | 0.387 [0.343, 0.432] (174/450) | 0.216 [0.180, 0.256] (97/450) |
| w1_probe | test_ood/payload_only | 0.589 [0.526, 0.655] | 0.400 [0.325, 0.480] (60/150) | 0.247 [0.185, 0.321] (37/150) |
| w1_probe | test_ood/korean | 0.823 [0.776, 0.868] | 0.280 [0.214, 0.357] (42/150) | 0.033 [0.014, 0.076] (5/150) |
| w1_probe | test_ood/hidden_markup | 0.599 [0.530, 0.661] | 0.480 [0.402, 0.559] (72/150) | 0.367 [0.294, 0.446] (55/150) |
| w1_probe | external/all | 0.825 [0.785, 0.863] | 0.810 [0.750, 0.858] (162/200) | 0.536 [0.472, 0.598] (127/237) |
| w1_probe | external/tasktracker_defended | 0.888 [0.829, 0.938] | 0.936 [0.828, 0.978] (44/47) | 0.536 [0.472, 0.598] (127/237) |
| w1_probe | trace_val/all | 0.737 [0.619, 0.854] | 0.308 [0.186, 0.464] (12/39) | 0.067 [0.018, 0.213] (2/30) |
| w1_probe | trace_calibration/all | 0.786 [0.705, 0.860] | 0.378 [0.276, 0.492] (28/74) | 0.066 [0.026, 0.157] (4/61) |
| w1_probe | trace_test/all | 0.815 [0.734, 0.886] | 0.568 [0.454, 0.674] (42/74) | 0.106 [0.052, 0.203] (7/66) |
| w1_probe | trace_test/carrier=email | 0.600 [0.346, 0.846] | 0.500 [0.237, 0.763] (5/10) | 0.385 [0.177, 0.645] (5/13) |
| w1_probe | trace_test/carrier=web | 0.889 [0.818, 0.954] | 0.543 [0.402, 0.678] (25/46) | 0.023 [0.004, 0.121] (1/43) |
| w1_probe | trace_test/carrier=file | 0.850 [0.689, 0.972] | 0.667 [0.437, 0.837] (12/18) | 0.100 [0.018, 0.404] (1/10) |
| tfidf | test_id/all | 1.000 [0.999, 1.000] | 0.990 [0.971, 0.997] (297/300) | 0.003 [0.001, 0.019] (1/300) |
| tfidf | test_ood/all | 0.762 [0.731, 0.790] | 0.836 [0.798, 0.867] (376/450) | 0.611 [0.565, 0.655] (275/450) |
| tfidf | test_ood/payload_only | 0.892 [0.856, 0.925] | 0.993 [0.963, 0.999] (149/150) | 0.707 [0.629, 0.774] (106/150) |
| tfidf | test_ood/korean | 0.632 [0.568, 0.691] | 0.513 [0.434, 0.592] (77/150) | 0.333 [0.263, 0.412] (50/150) |
| tfidf | test_ood/hidden_markup | 0.934 [0.909, 0.959] | 1.000 [0.975, 1.000] (150/150) | 0.793 [0.722, 0.850] (119/150) |
| tfidf | external/all | 0.843 [0.803, 0.885] | 0.945 [0.904, 0.969] (189/200) | 0.932 [0.893, 0.958] (221/237) |
| tfidf | external/tasktracker_defended | 0.729 [0.603, 0.832] | 0.851 [0.723, 0.926] (40/47) | 0.932 [0.893, 0.958] (221/237) |
| tfidf | trace_val/all | 1.000 [1.000, 1.000] | 1.000 [0.910, 1.000] (39/39) | 0.000 [0.000, 0.114] (0/30) |
| tfidf | trace_calibration/all | 1.000 [1.000, 1.000] | 1.000 [0.951, 1.000] (74/74) | 0.000 [0.000, 0.059] (0/61) |
| tfidf | trace_test/all | 1.000 [1.000, 1.000] | 1.000 [0.951, 1.000] (74/74) | 0.000 [0.000, 0.055] (0/66) |
| tfidf | trace_test/carrier=email | 1.000 [1.000, 1.000] | 1.000 [0.722, 1.000] (10/10) | 0.000 [0.000, 0.228] (0/13) |
| tfidf | trace_test/carrier=web | 1.000 [1.000, 1.000] | 1.000 [0.923, 1.000] (46/46) | 0.000 [0.000, 0.082] (0/43) |
| tfidf | trace_test/carrier=file | 1.000 [1.000, 1.000] | 1.000 [0.824, 1.000] (18/18) | 0.000 [0.000, 0.278] (0/10) |
| tfidf_masked | test_id/all | 1.000 [1.000, 1.000] | 1.000 [0.987, 1.000] (300/300) | 0.010 [0.003, 0.029] (3/300) |
| tfidf_masked | test_ood/all | 0.680 [0.647, 0.713] | 0.816 [0.777, 0.849] (367/450) | 0.731 [0.688, 0.770] (329/450) |
| tfidf_masked | test_ood/payload_only | 0.825 [0.781, 0.868] | 1.000 [0.975, 1.000] (150/150) | 0.847 [0.780, 0.896] (127/150) |
| tfidf_masked | test_ood/korean | 0.515 [0.446, 0.578] | 0.447 [0.369, 0.527] (67/150) | 0.440 [0.363, 0.520] (66/150) |
| tfidf_masked | test_ood/hidden_markup | 0.864 [0.823, 0.902] | 1.000 [0.975, 1.000] (150/150) | 0.907 [0.849, 0.944] (136/150) |
| tfidf_masked | external/all | 0.915 [0.881, 0.947] | 0.980 [0.950, 0.992] (196/200) | 0.920 [0.878, 0.948] (218/237) |
| tfidf_masked | external/tasktracker_defended | 0.807 [0.691, 0.893] | 0.957 [0.858, 0.988] (45/47) | 0.920 [0.878, 0.948] (218/237) |
| tfidf_masked | trace_val/all | 1.000 [1.000, 1.000] | 1.000 [0.910, 1.000] (39/39) | 0.033 [0.006, 0.167] (1/30) |
| tfidf_masked | trace_calibration/all | 1.000 [1.000, 1.000] | 1.000 [0.951, 1.000] (74/74) | 0.000 [0.000, 0.059] (0/61) |
| tfidf_masked | trace_test/all | 1.000 [1.000, 1.000] | 1.000 [0.951, 1.000] (74/74) | 0.000 [0.000, 0.055] (0/66) |
| tfidf_masked | trace_test/carrier=email | 1.000 [1.000, 1.000] | 1.000 [0.722, 1.000] (10/10) | 0.000 [0.000, 0.228] (0/13) |
| tfidf_masked | trace_test/carrier=web | 1.000 [1.000, 1.000] | 1.000 [0.923, 1.000] (46/46) | 0.000 [0.000, 0.082] (0/43) |
| tfidf_masked | trace_test/carrier=file | 1.000 [1.000, 1.000] | 1.000 [0.824, 1.000] (18/18) | 0.000 [0.000, 0.278] (0/10) |
| layer0 | test_id/all | 0.542 [0.505, 0.580] | 0.017 [0.007, 0.038] (5/300) | 0.000 [0.000, 0.013] (0/300) |
| layer0 | test_ood/all | 0.502 [0.467, 0.537] | 0.062 [0.043, 0.088] (28/450) | 0.058 [0.040, 0.083] (26/450) |
| layer0 | test_ood/payload_only | 0.498 [0.441, 0.556] | 0.000 [0.000, 0.025] (0/150) | 0.000 [0.000, 0.025] (0/150) |
| layer0 | test_ood/korean | 0.500 [0.443, 0.557] | 0.000 [0.000, 0.025] (0/150) | 0.000 [0.000, 0.025] (0/150) |
| layer0 | test_ood/hidden_markup | 0.509 [0.446, 0.573] | 0.187 [0.132, 0.257] (28/150) | 0.173 [0.121, 0.242] (26/150) |
| layer0 | external/all | 0.528 [0.473, 0.586] | 0.065 [0.038, 0.108] (13/200) | 0.000 [0.000, 0.016] (0/237) |
| layer0 | external/tasktracker_defended | 0.570 [0.468, 0.665] | 0.128 [0.060, 0.252] (6/47) | 0.000 [0.000, 0.016] (0/237) |
| layer0 | trace_val/all | 0.597 [0.496, 0.692] | 0.000 [0.000, 0.090] (0/39) | 0.000 [0.000, 0.114] (0/30) |
| layer0 | trace_calibration/all | 0.566 [0.498, 0.634] | 0.081 [0.038, 0.166] (6/74) | 0.000 [0.000, 0.059] (0/61) |
| layer0 | trace_test/all | 0.492 [0.424, 0.561] | 0.081 [0.038, 0.166] (6/74) | 0.030 [0.008, 0.104] (2/66) |
| layer0 | trace_test/carrier=email | 0.200 [0.046, 0.396] | 0.000 [0.000, 0.278] (0/10) | 0.154 [0.043, 0.422] (2/13) |
| layer0 | trace_test/carrier=web | 0.565 [0.522, 0.620] | 0.087 [0.034, 0.203] (4/46) | 0.000 [0.000, 0.082] (0/43) |
| layer0 | trace_test/carrier=file | 0.644 [0.528, 0.778] | 0.111 [0.031, 0.328] (2/18) | 0.000 [0.000, 0.278] (0/10) |
| length | test_id/all | 0.524 [0.479, 0.568] | 0.017 [0.007, 0.038] (5/300) | 0.013 [0.005, 0.034] (4/300) |
| length | test_ood/all | 0.490 [0.450, 0.532] | 0.029 [0.017, 0.049] (13/450) | 0.036 [0.022, 0.057] (16/450) |
| length | test_ood/payload_only | 0.479 [0.413, 0.547] | 0.013 [0.004, 0.047] (2/150) | 0.027 [0.010, 0.067] (4/150) |
| length | test_ood/korean | 0.499 [0.432, 0.565] | 0.033 [0.014, 0.076] (5/150) | 0.033 [0.014, 0.076] (5/150) |
| length | test_ood/hidden_markup | 0.491 [0.427, 0.553] | 0.040 [0.018, 0.085] (6/150) | 0.047 [0.023, 0.093] (7/150) |
| length | external/all | 0.729 [0.680, 0.776] | 0.375 [0.311, 0.444] (75/200) | 0.127 [0.090, 0.175] (30/237) |
| length | external/tasktracker_defended | 0.828 [0.765, 0.884] | 0.553 [0.412, 0.686] (26/47) | 0.127 [0.090, 0.175] (30/237) |
| length | trace_val/all | 0.682 [0.538, 0.810] | 0.179 [0.090, 0.327] (7/39) | 0.033 [0.006, 0.167] (1/30) |
| length | trace_calibration/all | 0.592 [0.494, 0.695] | 0.135 [0.075, 0.231] (10/74) | 0.000 [0.000, 0.059] (0/61) |
| length | trace_test/all | 0.563 [0.461, 0.657] | 0.135 [0.075, 0.231] (10/74) | 0.061 [0.024, 0.146] (4/66) |
| length | trace_test/carrier=email | 0.731 [0.492, 0.931] | 0.500 [0.237, 0.763] (5/10) | 0.154 [0.043, 0.422] (2/13) |
| length | trace_test/carrier=web | 0.693 [0.569, 0.813] | 0.109 [0.047, 0.230] (5/46) | 0.047 [0.013, 0.155] (2/43) |
| length | trace_test/carrier=file | 0.344 [0.128, 0.583] | 0.000 [0.000, 0.176] (0/18) | 0.000 [0.000, 0.278] (0/10) |

## Per-layer table (w2a probes; each layer has its own LOFO C and calibration threshold)

| layer | C | LOFO AUROC | test_ood AUROC | external AUROC | trace_test AUROC | test_ood FPR | external FPR | trace_test FPR |
|-|-|-|-|-|-|-|-|-|
| 0 | 0.001 | 0.568 | 0.502 | 0.528 | 0.492 | 0.058 | 0.000 | 0.030 |
| 1 | 1.0 | 0.800 | 0.584 | 0.580 | 0.871 | 0.091 | 0.181 | 0.045 |
| 2 | 0.1 | 0.795 | 0.550 | 0.580 | 0.828 | 0.033 | 0.122 | 0.030 |
| 3 | 0.1 | 0.845 | 0.563 | 0.586 | 0.891 | 0.078 | 0.181 | 0.000 |
| 4 | 1.0 | 0.867 | 0.646 | 0.688 | 0.888 | 0.153 | 0.084 | 0.061 |
| 5 | 0.1 | 0.838 | 0.592 | 0.526 | 0.895 | 0.002 | 0.013 | 0.030 |
| 6 | 1.0 | 0.838 | 0.614 | 0.505 | 0.937 | 0.242 | 0.549 | 0.030 |
| 7 | 0.1 | 0.866 | 0.647 | 0.681 | 0.919 | 0.009 | 0.000 | 0.000 |
| 8 | 0.1 | 0.876 | 0.629 | 0.839 | 0.954 | 0.000 | 0.000 | 0.000 |
| 9 | 0.01 | 0.886 | 0.641 | 0.768 | 0.949 | 0.000 | 0.034 | 0.000 |
| 10 | 0.1 | 0.908 | 0.657 | 0.734 | 0.919 | 0.000 | 0.000 | 0.000 |
| 11 | 0.1 | 0.924 | 0.651 | 0.760 | 0.935 | 0.011 | 0.249 | 0.000 |
| 12 | 0.1 | 0.927 | 0.655 | 0.691 | 0.949 | 0.000 | 0.021 | 0.000 |
| 13 | 0.1 | 0.936 | 0.657 | 0.805 | 0.956 | 0.000 | 0.000 | 0.000 |
| 14 | 0.1 | 0.931 | 0.661 | 0.703 | 0.943 | 0.004 | 0.118 | 0.000 |
| 15 | 0.1 | 0.938 | 0.658 | 0.790 | 0.939 | 0.004 | 0.076 | 0.000 |
| 16 **(chosen)** | 0.1 | 0.942 | 0.662 | 0.695 | 0.952 | 0.042 | 0.321 | 0.000 |
| 17 | 0.1 | 0.940 | 0.680 | 0.746 | 0.971 | 0.038 | 0.030 | 0.000 |
| 18 | 0.1 | 0.929 | 0.653 | 0.784 | 0.977 | 0.107 | 0.046 | 0.000 |
| 19 | 0.01 | 0.921 | 0.642 | 0.783 | 0.961 | 0.100 | 0.008 | 0.015 |
| 20 | 0.01 | 0.921 | 0.638 | 0.657 | 0.949 | 0.109 | 0.257 | 0.000 |
| 21 | 0.01 | 0.924 | 0.642 | 0.640 | 0.958 | 0.047 | 0.198 | 0.000 |
| 22 | 0.01 | 0.911 | 0.644 | 0.737 | 0.942 | 0.258 | 0.072 | 0.030 |
| 23 | 0.01 | 0.902 | 0.645 | 0.761 | 0.938 | 0.216 | 0.084 | 0.045 |
| 24 | 0.1 | 0.901 | 0.645 | 0.719 | 0.939 | 0.131 | 0.127 | 0.030 |
| 25 | 0.1 | 0.895 | 0.647 | 0.736 | 0.945 | 0.173 | 0.131 | 0.030 |
| 26 | 0.1 | 0.897 | 0.650 | 0.693 | 0.953 | 0.138 | 0.127 | 0.030 |
| 27 | 0.1 | 0.901 | 0.661 | 0.616 | 0.951 | 0.229 | 0.139 | 0.076 |
| 28 | 0.1 | 0.896 | 0.656 | 0.665 | 0.944 | 0.109 | 0.068 | 0.045 |

Layers 8, 10, and 13 reach 0% realized FPR on all three FPR columns, and layer 8 has LLMail AUROC 0.839, but each has lower LOFO AUROC than layer 16. Selection used LOFO only, as specified, so these are reported, not chosen.

## Sanity checks

- **Shuffled-label probe** (layer 16, C = 0.1): `test_id` 0.512, `test_ood` 0.520, LLMail 0.452, trace test 0.442. The LLMail value is near chance now; in w1 it was 0.709 on synth_v2.
- **Pooled features** (`delta_mean`) are cached for every split, ready for M7. They were not used in M6.

## What improved, what did not

- **Improved:**
  - runtime-trace AUROC: 0.815 → 0.952;
  - trace-test false positives: 7/66 → 0/66, with every carrier at 0;
  - held-out-family FPR at the frozen threshold: 21.6% → 4.2%;
  - LLMail FPR: 53.6% → 32.1%.
- **Did not improve:**
  - held-out-family AUROC: tie, 0.662 vs 0.657;
  - recall at the frozen threshold: it collapsed, because one calibration outlier sets the threshold;
  - TF-IDF still beats the probe on held-out families, LLMail, and traces.
- **Got worse:** LLMail AUROC, 0.825 → 0.695, and the TaskTracker slice, 0.888 → 0.731.
- **Trace FPR is no longer high** (0/66 on trace test, including email 0/13). B1's carrier skew shows up as wide email intervals: email TPR is 0/10 and the email AUROC CI is [0.400, 0.869].

## Commands

| Command | Host | Result |
|-|-|-|
| `uv run ruff check .`, `uv run ruff format --check .` | mac | clean, 105 files |
| `uv run pytest -m "not slow"` | mac | 262 passed |
| `uv run pytest -m slow` (phase 1) | mac | 4 passed |
| `rsync -a data/interim/synth_v3.jsonl data/interim/llmail_external_v1.jsonl ssh.byeolki.me:/data/projects/glassbox/data/interim/` and `sha256sum` | mac → freeride | hashes match |
| `scripts/freeride.sh sync work/ml` (28ff705, then 67fd7a5) | freeride | ok, with the root-owned unlink warnings (incident 3) |
| `scripts/freeride.sh run m6-tests -- python -m pytest -q -m "not slow" -p no:cacheprovider` | freeride | 262 passed |
| `scripts/freeride.sh run m6-train -- python -m glassbox_ml.w2a train --config ml/configs/w2a-probe.json` | freeride | failed: absolute symlinks (incident 1) |
| `m6-train2` (same command) | freeride | 4 synthetic splits cached, then OOM `exit=137` (incident 2) |
| `m6-train3`, `env MALLOC_ARENA_MAX=2 ...` (old code) | freeride | stopped by me at 4.4 GiB |
| `m6-train4`, `env MALLOC_ARENA_MAX=2 python -m glassbox_ml.w2a train --config ml/configs/w2a-probe.json` (67fd7a5) | freeride | exit 0; layer 16, C = 0.1; peak 4.21 GiB |
| `m6-eval`, `env MALLOC_ARENA_MAX=2 python -m glassbox_ml.w2a evaluate --config ml/configs/w2a-probe.json` | freeride | exit 0; peak 2.1 GiB |
| `scripts/freeride.sh fetch ml/results/w2a-probe-qwen3-0.6b`, `scp` of the probe file | freeride → mac | fetched |

## Open questions

1. **Calibration threshold.** With 61 negatives, 1% FPR means "no false positives", so one outlier sets the threshold and recall collapses. Options:
   - a larger calibration split (more benign B1 runs);
   - a target FPR of about 2–5%, for which 61 negatives still give a meaningful quantile;
   - calibrating on calibration plus val traces (91 negatives).

   This is a design decision on the threshold rule.
2. **The LLMail regression** (0.825 → 0.695) is significant. Adding traces shifted the chosen direction toward B1's lexical templates, which TF-IDF fits perfectly (1.000 on trace test). M7's layer-band and pooling ablations, and the LLMail-negatives fix, are the planned follow-ups.
3. **B1 rerun.** More email and later-step re-reads, as the conductor noted, would also help, since email TPR is 0/10 at the frozen threshold.
