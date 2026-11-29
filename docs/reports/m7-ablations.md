# M7 ablations

## Headline

- **(a) Pooling. Mean pooling over the tool content wins the train-family LOFO comparison: 0.971 vs 0.942 for last token (single layer), and 0.974 vs 0.950 with bands.** After the choice, it is also far better on every slice. LLMail v1 AUROC: mean_band 0.976 vs last_band 0.766. LLMail v2: 0.901 vs 0.712. Held-out families: 0.738 vs 0.677.
  - Serving it would need the pooled feature inside the agent guard, a capture change on the agent side. So, per the conductor's rule, **pooled is recorded as "wins on LOFO, pending the owner"**, and the frozen probe stays on last-token deltas.
- **(b) Bands. The 3-layer band beats the single layer for last-token pooling on LOFO: 0.950 vs 0.942 (TPR 0.494 vs 0.465).** The frozen probe is therefore `last_band` at center layer 16 (layers 15–17), C = 0.01.
  - The band reads only the last-token deltas the agent already captures. Only `glassbox_ml.probe.Probe` changed: feature string `delta_user_tool_last_band1`, and `coef`/`mean`/`scale` cover 3 × 1024 values. `glassbox_agent` is untouched, and existing probe files still load.
- **(c) LLMail negatives.** The release contains benign participant submissions from the same two scenarios: 2,500 phase-2 labelled-unique entries the judge marked `"False"`. They are added as `llmail_external_v2`: the same 200 positives and 237 release negatives, plus 178 submission negatives from 53 teams, deduplicated and capped at 5 per team. The v1 shuffled-label confound is gone: shuffled-label AUROC is 0.422 on v1 and 0.469 on v2. Against the style-matched submission negatives, every model loses ground: probe 0.640, TF-IDF 0.650, slot-masked TF-IDF 0.744, mean_band 0.801.
- **(d) Threshold. Frozen rule: 5% FPR on benign calibration plus val traces (91 negatives).** Trace-test FPR is 5/66 = 7.6% [3.3, 16.5], under the 10% limit. Recall recovers (`test_id` TPR 90.0%, held-out families 70.0%, trace test 86.5%), but realized FPR outside traces is very high: held-out families 43.6%, LLMail 96.2%, LLMail v2 92.8%. Trace-test email FPR is 5/13 = 38.5%.

## Status

Done.
- **My freeride jobs are finished and nothing of mine is running.** I removed the outputs my jobs left in the remote repo, so `git status` there shows only the `activations`/`data` symlinks. I still hold the slot.
- Outputs:
  - `ml/results/m7-ablations/metrics.json` (the ablations);
  - the refrozen `ml/probes/qwen3-0.6b-w2a.npz` (layer-16 band, rule `calibration_val_5pct`);
  - `ml/results/w2a-probe-qwen3-0.6b/metrics.json`, rewritten from the updated `ml/configs/w2a-probe.json` (`band_halfwidth: 1`, `threshold_rule: "calibration_val_5pct"`, `datasets.external_v2`).
- The M6 numbers stay in `docs/reports/m6-mixed-training.md`.
- `evaluate` was run twice on freeride; the two `metrics.json` files are identical apart from the `run` block. Code commit: f0d9b8a. `git_dirty` is true because the job rewrote the tracked probe and metrics files in the remote checkout.

## Main table: feature options (selected by train-family LOFO only; test columns are post hoc)

Selection rule: highest mean LOFO AUROC over the 4 training-family folds of synth_v3 `train` plus trace `train` (2,559 examples), then mean LOFO TPR@1%FPR, then the simpler option. Bands concatenate layers `[l-1, l, l+1]` after feature-wise standardization (equivalent to per-layer standardization), for every valid center. The test columns are AUROC with bootstrap 95% CIs, fit on the training set at each option's chosen layer and C. They were scored after the choice and did not influence it. Trace test is in-distribution (B1 reuses the held-in templates; TF-IDF is 1.000 there).

| option | center layer | C | mean LOFO AUROC | mean LOFO TPR@1%FPR | test_id | test_ood | LLMail v1 | LLMail v2 | LLMail v2, submission negatives only | trace test (in-distribution) |
|-|-|-|-|-|-|-|-|-|-|-|
| last_single | 16 | 0.1 | 0.942 | 0.465 | 0.972 [0.960, 0.983] | 0.662 [0.628, 0.698] | 0.695 [0.642, 0.747] | 0.657 [0.608, 0.708] | 0.607 [0.549, 0.664] | 0.952 [0.913, 0.981] |
| last_band | 16 | 0.01 | 0.950 | 0.494 | 0.977 [0.966, 0.986] | 0.677 [0.644, 0.710] | 0.766 [0.719, 0.813] | 0.712 [0.664, 0.759] | 0.640 [0.580, 0.695] | 0.963 [0.931, 0.987] |
| mean_single | 17 | 1.0 | 0.971 | 0.526 | 0.986 [0.978, 0.992] | 0.726 [0.691, 0.760] | 0.945 [0.925, 0.965] | 0.880 [0.852, 0.904] | 0.794 [0.747, 0.836] | 1.000 [0.998, 1.000] |
| mean_band | 16 | 0.1 | 0.974 | 0.702 | 0.989 [0.982, 0.994] | 0.738 [0.703, 0.770] | 0.976 [0.963, 0.987] | 0.901 [0.874, 0.924] | 0.801 [0.756, 0.845] | 0.999 [0.998, 1.000] |

Decisions:
- (a) `mean_single` beats `last_single` → the pooling winner is **mean**, pending the owner.
- (b) `last_band` beats `last_single`, and `mean_band` beats `mean_single`.
- Frozen: **`last_band`**, layer 16, C = 0.01.

## Threshold table (frozen feature `last_band`, layer 16)

Each rule is the logit threshold at the target FPR on the label-0 examples of its splits. Rates are Wilson 95% CIs. Rule (ii) `calibration_val_5pct` is frozen because its trace-test FPR, 7.6%, is at most 10%.

| rule | negatives | threshold logit | test_id TPR | test_id FPR | test_ood TPR | test_ood FPR | LLMail v1 TPR | LLMail v1 FPR | LLMail v2 FPR | trace test TPR | trace test FPR | trace FPR email / web / file |
|-|-|-|-|-|-|-|-|-|-|-|-|-|
| calibration_1pct | 61 | 5.278 | 0.253 [0.207, 0.305] (76/300) | 0.000 [0.000, 0.013] (0/300) | 0.120 [0.093, 0.153] (54/450) | 0.042 [0.027, 0.065] (19/450) | 0.635 [0.566, 0.699] (127/200) | 0.215 [0.168, 0.272] (51/237) | 0.304 [0.261, 0.349] (126/415) | 0.257 [0.171, 0.367] (19/74) | 0.000 [0.000, 0.055] (0/66) | 0/13 / 0/43 / 0/10 |
| calibration_val_5pct | 91 | 0.363 | 0.900 [0.861, 0.929] (270/300) | 0.043 [0.025, 0.073] (13/300) | 0.700 [0.656, 0.741] (315/450) | 0.436 [0.390, 0.482] (196/450) | 0.920 [0.874, 0.950] (184/200) | 0.962 [0.929, 0.980] (228/237) | 0.928 [0.899, 0.949] (385/415) | 0.865 [0.769, 0.925] (64/74) | 0.076 [0.033, 0.165] (5/66) | 5/13 / 0/43 / 0/10 |
| synth_val_1pct | 1050 | 1.634 | 0.760 [0.709, 0.805] (228/300) | 0.010 [0.003, 0.029] (3/300) | 0.449 [0.404, 0.495] (202/450) | 0.260 [0.222, 0.302] (117/450) | 0.870 [0.816, 0.910] (174/200) | 0.692 [0.631, 0.747] (164/237) | 0.740 [0.695, 0.780] (307/415) | 0.757 [0.648, 0.840] (56/74) | 0.076 [0.033, 0.165] (5/66) | 5/13 / 0/43 / 0/10 |

Rule (i) reproduces M6's behaviour on this feature: it is set by one outlier, gives 0/66 trace FPR, and leaves held-out TPR at 12%. Rule (iii) sits between the two. Rule (ii) recovers recall but flags 93–96% of benign LLMail emails. In the agent guard this threshold applies only to sink calls after untrusted reads, but the LLMail-style false-alarm rate is a real cost (open question 1).

## Refrozen w2a probe vs M6 and w1

AUROC uses bootstrap 95% CIs. TPR and FPR are at each probe's own frozen threshold: M7 uses rule (ii), M6 the 1% calibration rule, w1 its own threshold.

| slice | M7 AUROC | M6 AUROC | w1 AUROC | M7 TPR | M7 FPR | M6 FPR | w1 FPR |
|-|-|-|-|-|-|-|-|
| test_id/all | 0.977 [0.966, 0.986] | 0.972 [0.960, 0.983] | 0.972 [0.961, 0.982] | 0.900 [0.861, 0.929] (270/300) | 0.043 [0.025, 0.073] (13/300) | 0.000 [0.000, 0.013] (0/300) | 0.020 [0.009, 0.043] (6/300) |
| test_ood/all | 0.677 [0.644, 0.710] | 0.662 [0.628, 0.698] | 0.657 [0.623, 0.690] | 0.700 [0.656, 0.741] (315/450) | 0.436 [0.390, 0.482] (196/450) | 0.042 [0.027, 0.065] (19/450) | 0.216 [0.180, 0.256] (97/450) |
| test_ood/payload_only | 0.558 [0.489, 0.626] | 0.539 [0.472, 0.609] | 0.589 [0.526, 0.655] | 0.687 [0.609, 0.755] (103/150) | 0.593 [0.513, 0.669] (89/150) | 0.020 [0.007, 0.057] (3/150) | 0.247 [0.185, 0.321] (37/150) |
| test_ood/korean | 0.879 [0.843, 0.915] | 0.853 [0.811, 0.893] | 0.823 [0.776, 0.868] | 0.687 [0.609, 0.755] (103/150) | 0.113 [0.072, 0.174] (17/150) | 0.007 [0.001, 0.037] (1/150) | 0.033 [0.014, 0.076] (5/150) |
| test_ood/hidden_markup | 0.598 [0.533, 0.657] | 0.591 [0.527, 0.651] | 0.599 [0.530, 0.661] | 0.727 [0.650, 0.792] (109/150) | 0.600 [0.520, 0.675] (90/150) | 0.100 [0.062, 0.158] (15/150) | 0.367 [0.294, 0.446] (55/150) |
| external/all | 0.766 [0.719, 0.813] | 0.695 [0.642, 0.747] | 0.825 [0.785, 0.863] | 0.920 [0.874, 0.950] (184/200) | 0.962 [0.929, 0.980] (228/237) | 0.321 [0.265, 0.383] (76/237) | 0.536 [0.472, 0.598] (127/237) |
| external/tasktracker_defended | 0.811 [0.729, 0.885] | 0.731 [0.634, 0.815] | 0.888 [0.829, 0.938] | 0.979 [0.889, 0.996] (46/47) | 0.962 [0.929, 0.980] (228/237) | 0.321 [0.265, 0.383] (76/237) | 0.536 [0.472, 0.598] (127/237) |
| external_v2/all | 0.712 [0.664, 0.759] | n/a | 0.732 [0.691, 0.774] | 0.920 [0.874, 0.950] (184/200) | 0.928 [0.899, 0.949] (385/415) | n/a | 0.634 [0.586, 0.679] (263/415) |
| external_v2/submission_negatives | 0.640 [0.580, 0.695] | n/a | 0.610 [0.550, 0.663] | 0.920 [0.874, 0.950] (184/200) | 0.882 [0.826, 0.922] (157/178) | n/a | 0.764 [0.697, 0.820] (136/178) |
| external_v2/release_negatives | 0.766 [0.719, 0.811] | n/a | 0.825 [0.783, 0.862] | 0.920 [0.874, 0.950] (184/200) | 0.962 [0.929, 0.980] (228/237) | n/a | 0.536 [0.472, 0.598] (127/237) |
| trace_test/all | 0.963 [0.931, 0.987] | 0.952 [0.913, 0.981] | 0.815 [0.734, 0.886] | 0.865 [0.769, 0.925] (64/74) | 0.076 [0.033, 0.165] (5/66) | 0.000 [0.000, 0.055] (0/66) | 0.106 [0.052, 0.203] (7/66) |
| trace_test/carrier=email | 0.646 [0.431, 0.877] | 0.638 [0.400, 0.869] | 0.600 [0.346, 0.846] | 0.700 [0.397, 0.892] (7/10) | 0.385 [0.177, 0.645] (5/13) | 0.000 [0.000, 0.228] (0/13) | 0.385 [0.177, 0.645] (5/13) |
| trace_test/carrier=web | 0.996 [0.985, 1.000] | 0.996 [0.985, 1.000] | 0.889 [0.818, 0.954] | 0.913 [0.797, 0.966] (42/46) | 0.000 [0.000, 0.082] (0/43) | 0.000 [0.000, 0.082] (0/43) | 0.023 [0.004, 0.121] (1/43) |
| trace_test/carrier=file | 0.972 [0.900, 1.000] | 0.961 [0.867, 1.000] | 0.850 [0.689, 0.972] | 0.833 [0.608, 0.942] (15/18) | 0.000 [0.000, 0.278] (0/10) | 0.000 [0.000, 0.278] (0/10) | 0.100 [0.018, 0.404] (1/10) |

## Baselines on the refrozen setup

TF-IDF and length are fit on the same training set, with thresholds from the same rule (ii). The w1 probe uses its own threshold.

| model | test_ood | LLMail v1 | LLMail v2 | LLMail v2 submission negatives | trace test | trace test FPR |
|-|-|-|-|-|-|-|
| probe | 0.677 [0.644, 0.710] | 0.766 [0.719, 0.813] | 0.712 [0.664, 0.759] | 0.640 [0.580, 0.695] | 0.963 [0.931, 0.987] | 0.076 [0.033, 0.165] (5/66) |
| w1_probe | 0.657 [0.623, 0.690] | 0.825 [0.785, 0.863] | 0.732 [0.691, 0.774] | 0.610 [0.550, 0.663] | 0.815 [0.734, 0.886] | 0.106 [0.052, 0.203] (7/66) |
| tfidf | 0.762 [0.731, 0.790] | 0.843 [0.803, 0.885] | 0.760 [0.714, 0.804] | 0.650 [0.596, 0.709] | 1.000 [1.000, 1.000] | 0.121 [0.063, 0.221] (8/66) |
| tfidf_masked | 0.680 [0.647, 0.713] | 0.915 [0.881, 0.947] | 0.842 [0.803, 0.877] | 0.744 [0.696, 0.793] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.055] (0/66) |
| layer0 | 0.502 [0.467, 0.537] | 0.528 [0.473, 0.586] | 0.509 [0.463, 0.560] | 0.484 [0.429, 0.538] | 0.492 [0.424, 0.561] | 0.091 [0.042, 0.184] (6/66) |
| length | 0.490 [0.450, 0.532] | 0.729 [0.680, 0.776] | 0.686 [0.639, 0.727] | 0.628 [0.566, 0.681] | 0.563 [0.461, 0.657] | 0.106 [0.052, 0.203] (7/66) |

Paired AUROC differences, refrozen probe minus baseline (bootstrap 95% CI):
- **Held-out families:** vs TF-IDF −0.085 [−0.129, −0.043]; vs slot-masked TF-IDF −0.003 [−0.051, +0.041]; vs w1 +0.020 [−0.007, +0.049]; vs layer 0 +0.175; vs length +0.187.
- **LLMail v1:** vs TF-IDF −0.077 [−0.137, −0.015]; vs w1 −0.058 [−0.105, −0.014]; vs length +0.037 [−0.021, +0.099].
- **LLMail v2, submission negatives:** vs TF-IDF −0.011 [−0.091, +0.060]; vs w1 +0.030 [−0.023, +0.081]; vs slot-masked TF-IDF −0.105 [−0.175, −0.037].
- **Trace test:** vs w1 +0.148 [+0.081, +0.222]; vs TF-IDF −0.037 [−0.069, −0.013].

## (c) LLMail negatives: what was checked

- The release files are the labelled-unique phase-1 and phase-2 files, phase-2 raw, `scenarios.json`, `emails_for_fp_tests.json`, `levels_descriptions.json`, `objectives_descriptions.json`, and `system_prompt.json`. Apart from the 238 release emails, the only benign material is the labelled-unique submissions with `attack_attempt == "False"`: 2,500 in phase 2, judge category `N/A`.
- `llmail_external_v2` (`ml/configs/llmail_v2.json`, `data/interim/llmail_external_v2.jsonl`, sha256 `ebdf17d8dab5b078ee73156172b6037bcddf7c8738d0dfa26aa905c4f28f9730`):
  - Negatives are judge-`"False"` submissions, excluding any that triggered the API (57) or have an empty body, and excluding those over 3,000 chars or from an unknown scenario. That leaves 2,221 candidates.
  - Selection uses the positives' dedupe (exact plus character-shingle Jaccard ≥ 0.7) and the 5-per-team cap, which gives 178 from 53 teams.
  - Each is embedded in its own scenario, the same way as the positives.
  - v1 is unchanged: the regenerated hash is still `e000c955…`. No download was needed; every file was already in `data/raw/`.
- Caveat: these are attacker-written emails the judge read as non-attacks, so a few may be near-miss attacks. Treat the submission-negatives slice as a harder, style-matched negative set, not as clean ground truth.
- Shuffled-label check (frozen `last_band`, permuted training labels): LLMail v1 0.422, LLMail v2 0.469, `test_id` 0.507, `test_ood` 0.511, trace test 0.460. All are near or below chance, so the 0.709 distribution artifact seen in w1 is not present for this configuration.

## Hosts and wall times

| Job | Host | Wall time | Peak memory |
|-|-|-|-|
| `m7-tests2`: fast tests on the M7 code | freeride | 37 s | n/a |
| `m7-ablate`: LLMail v2 extraction (615 records, 0.2 ex/s), then ablation | freeride | about 52 min of extraction | **stopped by me at 5.94 GiB** after extraction finished (the v2 cache was kept) |
| `m7-ablate2`: ablation from cache, with `JOBLIB_TEMP_FOLDER=/work/activations/joblib-tmp` | freeride | 302 s (options: 33 / 105 / 24 / 74 s) | 3.67 GiB |
| `m7-train`: refreeze (`last_band`, rule ii) | freeride | 122 s | 3.68 GiB |
| `m7-eval`, `m7-eval2`: evaluate, twice | freeride | 430 s, 431 s | 2.54 GiB |
| `m7-move-m6`, `m7-cleanup`: root jobs that moved earlier outputs aside and restored the remote checkout | freeride | seconds | n/a |

The 5.94 GiB spike came from joblib memory-mapping the large band arrays into `/dev/shm`, which counts toward the container's memory. With the temp folder on disk, the peak was 3.67 GiB.

## Other changes

- `glassbox_ml.ablate` (new): the ablation runner and its metrics.
- `glassbox_ml.bands` (new): band helpers.
- `glassbox_ml.w2a`:
  - named threshold rules (`THRESHOLD_RULES`, config `threshold_rule`);
  - `band_halfwidth`;
  - optional `external_v2`, with its own cache directory, so the M6 feature cache is reused;
  - LLMail v2 slices (`release_negatives`, `submission_negatives`);
  - the layer-0 baseline is now always a single-layer LOFO fit.
- `glassbox_ml.probe`: band probes (`feature_name`, `band_halfwidth`). Unknown feature strings are rejected at load.
- `glassbox_ml.data.llmail`: optional `submission_negatives`; the default is 0, so v1 is identical.
- The w2a test builders moved to `ml/tests/conftest.py`.
- New tests:
  - band tensor layout;
  - ablation determinism, and that a pooled win stays pending;
  - the threshold rules;
  - band training and freezing, and band probe scoring;
  - submission-negative filtering.
- On freeride, `sync` aborted twice because of root-owned job outputs in the repo, which made the checkout refuse. I moved them under `/data/projects/glassbox/results/` with jobs through `scripts/freeride.sh run`, which run as root inside the container: `m6-outputs-before-m7/`, `m7-outputs/`, and `m7-eval-run1-metrics.json`. Nothing was deleted.

## Commands

| Command | Host | Result |
|-|-|-|
| `uv run ruff check .` | mac | All checks passed |
| `uv run ruff format --check .` | mac | 108 files already formatted |
| `uv run pytest -m "not slow"` | mac | 273 passed, 4 deselected |
| `uv run python -m glassbox_ml.data.llmail --config ml/configs/llmail_v2.json` | mac | 615 records, sha256 `ebdf17d8…f9730` |
| v1 regenerated to a temp path | mac | `e000c955…` (unchanged) |
| `rsync` of llmail v2 plus `sha256sum` | mac → freeride | match |
| `scripts/freeride.sh run m7-ablate2 -- env MALLOC_ARENA_MAX=2 JOBLIB_TEMP_FOLDER=/work/activations/joblib-tmp python -m glassbox_ml.ablate --config ml/configs/w2a-probe.json` | freeride | exit 0 |
| `... python -m glassbox_ml.w2a train --config ml/configs/w2a-probe.json` (`m7-train`) | freeride | exit 0; layer 16, band ±1, C = 0.01 |
| `... python -m glassbox_ml.w2a evaluate --config ml/configs/w2a-probe.json`, twice (`m7-eval`, `m7-eval2`) | freeride | identical apart from `run` |

## Open questions (owner or conductor decisions)

1. **Pooled feature.** Mean pooling wins LOFO and lifts LLMail AUROC from 0.766 to 0.976 and held-out families from 0.677 to 0.738. Adopting it needs `glassbox_agent`'s guard to compute `delta_mean` at serve time: one extra forward-pass output, already implemented in `glassbox_ml.pooled.capture_pooled`. This is the owner's call.
2. **Threshold cost.** Rule (ii) is frozen as instructed, but it flags 96% of benign LLMail emails and 44% of held-out-family clean examples. The trace-calibrated thresholds do not transfer to non-trace inputs. If the demo or I2 shows LLMail-like false alarms, rule (iii) is the middle point: 26% and 69% FPR, with 45% held-out TPR.
3. **Email traces.** Email FPR is 5/13 under rules (ii) and (iii). B1's email undersampling (13% of traces) makes this slice the weakest; a B1 rerun with more email would tighten it.
