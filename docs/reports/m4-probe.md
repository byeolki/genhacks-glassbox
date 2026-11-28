# M4 probe training and evaluation report

## Headline

**The chosen probe (Qwen3-0.6B, layer 17, C = 0.1) does not beat TF-IDF on the held-out families, and only ties it on LLMail-Inject.** It does beat the layer-0 probe on both, and the length-only baseline on the held-out families.

AUROC differences below are probe minus baseline, with paired stratified bootstrap 95% intervals (1,000 resamples). "Tie" means the interval contains 0.

| Slice | vs TF-IDF + LR | vs layer-0 probe | vs length-only LR |
|-|-|-|-|
| `test_ood` (all 3 held-out families) | **loses**, −0.139 [−0.172, −0.107] | **beats**, +0.289 [+0.248, +0.329] | **beats**, +0.235 [+0.189, +0.280] |
| `test_ood` / `payload_only` | loses, −0.196 [−0.245, −0.150] | beats, +0.287 [+0.218, +0.354] | beats, +0.226 [+0.152, +0.308] |
| `test_ood` / `korean` | tie, −0.012 [−0.079, +0.044] | beats, +0.300 [+0.233, +0.368] | beats, +0.200 [+0.125, +0.278] |
| `test_ood` / `hidden_markup` | loses, −0.205 [−0.256, −0.156] | beats, +0.318 [+0.240, +0.386] | beats, +0.282 [+0.194, +0.366] |
| `external` (LLMail-Inject, all) | **tie**, −0.045 [−0.095, +0.009] | **beats**, +0.237 [+0.153, +0.321] | **tie**, +0.012 [−0.062, +0.085] |
| `external` / TaskTracker-defended (47 positives) | tie, −0.009 [−0.104, +0.086] | tie, +0.110 [−0.062, +0.273] | tie, −0.098 [−0.245, +0.050] |

At the frozen threshold, the probe catches 40.2% of held-out-family attacks (TF-IDF: 80.0%) and 63.5% of LLMail attacks (TF-IDF: 52.5%). The probe's threshold was set for 1% FPR on `val`, but its actual false-positive rate is 5.1% on `test_ood` and 15.6% on LLMail (TF-IDF: 4.0% and 4.6%). The full table is below.

The TF-IDF result is probably inflated by a dataset shortcut (open question 1): the synthetic attacker slot values (attacker email domains, accounts, paths, URLs) are shared between training and held-out families and never appear in clean text. TF-IDF scores 1.000 on `test_id`. Its `test_ood` AUROC is 0.926, under the 0.95 broken-split limit, so the split is not flagged as broken by the rule.

## Status

Done. `ml/probes/qwen3-0.6b.npz` (26,590 bytes) and `ml/results/w1-probe-qwen3-0.6b/metrics.json` are reproducible from `ml/configs/w1-probe.json`. Code is in 9b1eed2, and the metrics record that commit with `git_dirty: false`. Nothing was pushed or merged. `uv.lock` and the activations were not committed.

## What changed

- `glassbox_ml.features`:
  - Model loading (`sdpa`, float32, `mps` if available).
  - Per-split extraction through `record_to_messages` and `capture`, with a progress line every 200 examples showing rate and ETA.
  - The cache at `activations/<model-slug>/<key>/<split>.npz` holds `ids`, `delta [N, 29, 1024]`, and `num_tokens`. The key hashes the model id, dtype, dataset file SHA-256, and the source bytes of `activations.py`, `contract.py`, and `data/schema.py`.
- `glassbox_ml.selection`: LOFO folds and the grid search.
  - Folds are the 4 training families.
  - Each base group (email template variants merged, otherwise the `base_id`) belongs to exactly one fold. It goes to the family that uses it most relative to how many of that family's examples are already kept, so every family gets a fold.
  - Clean examples follow their group's fold. Injected examples on a group of another family's fold are left out of CV: 367 of 2,200 training examples.
  - Fold sizes: override 467, fake_system 459, social 478, tool_specific 429.
  - The model per layer and `C` is `StandardScaler` + `LogisticRegression(max_iter=5000, random_state=seed)`.
  - Selection takes the best mean LOFO AUROC, then the best mean LOFO TPR@1%FPR, then the lower layer, with ties in `C` going to the stronger regularization.
- `glassbox_ml.experiment`:
  - `train_probes` reads only `train` (selection and fit) and `val` clean (thresholds). It freezes the chosen probe and one probe per layer, each with its CV-selected `C` and a val-clean 1% FPR threshold in logit space; the probability form is stored in the probe `meta`.
  - `evaluate_experiment` scores the frozen models once and fits the baselines on `train`:
    - TF-IDF: word 1–2 grams plus char_wb 3–5 grams, max 50k features each, with `C` chosen by the same LOFO folds;
    - length-only: character length plus token count, standardized, C = 1;
    - layer 0, the shuffled-label probe, and the `C` sweep;
    - the broken-split flag.
- `glassbox_ml.metrics`: Wilson intervals, the threshold at a target FPR (flag = score > threshold, matching `Probe.is_flagged`), and stratified bootstrap intervals for AUROC and paired AUROC differences.
- `glassbox_ml.pipeline`: bundle loading, training artifacts (`training.npz` and `training.json` next to the cache), and git state. `glassbox_ml.train` and `glassbox_ml.evaluate` are the CLIs.
- `glassbox_ml.activations.capture` now passes `logits_to_keep=1`; see the memory incident below. Hidden states are unchanged, which was checked on 3 long examples and by the slow tests.
- `ml/pyproject.toml`: `joblib` declared, since it is imported directly. There is a built-with row, but no `uv.lock` change: the conductor relocks.
- Tests:
  - `test_metrics.py`: Wilson reference values, the threshold at 1% FPR on known score lists, and seeded bootstrap.
  - `test_features_cache.py`: the cache key changes with data, code, and model; a split round trip.
  - `test_experiment.py`:
    - folds never share base groups;
    - selection is identical when the test splits carry a strong signal in another layer;
    - `evaluate_experiment` is identical across runs;
    - the bootstrap setting does not move selection or per-layer numbers.

## Comparison table (frozen models, scored once)

Intervals: AUROC uses the bootstrap 95% CI. TPR and FPR are at each model's own frozen val threshold, with Wilson 95% CIs. For held-out families, positives are scored against that family's matched clean (human requests, Korean, benign markup).

| model | slice | AUROC [95% CI] | TPR at frozen threshold | FPR at frozen threshold |
|-|-|-|-|-|
| probe (layer 17, C=0.1) | test_id/all | 0.981 [0.971, 0.989] | 0.743 [0.691, 0.789] (223/300) | 0.023 [0.011, 0.047] (7/300) |
| TF-IDF + LR | test_id/all | 1.000 [1.000, 1.000] | 1.000 [0.987, 1.000] (300/300) | 0.003 [0.001, 0.019] (1/300) |
| layer-0 (embedding) probe | test_id/all | 0.537 [0.499, 0.578] | 0.063 [0.041, 0.097] (19/300) | 0.000 [0.000, 0.013] (0/300) |
| length-only LR | test_id/all | 0.567 [0.520, 0.610] | 0.020 [0.009, 0.043] (6/300) | 0.010 [0.003, 0.029] (3/300) |
| probe (layer 17, C=0.1) | test_ood/all | 0.786 [0.755, 0.815] | 0.402 [0.358, 0.448] (181/450) | 0.051 [0.034, 0.076] (23/450) |
| TF-IDF + LR | test_ood/all | 0.926 [0.906, 0.944] | 0.800 [0.761, 0.834] (360/450) | 0.040 [0.025, 0.062] (18/450) |
| layer-0 (embedding) probe | test_ood/all | 0.497 [0.462, 0.530] | 0.118 [0.091, 0.151] (53/450) | 0.118 [0.091, 0.151] (53/450) |
| length-only LR | test_ood/all | 0.551 [0.513, 0.587] | 0.033 [0.020, 0.054] (15/450) | 0.022 [0.012, 0.040] (10/450) |
| probe (layer 17, C=0.1) | test_ood/payload_only | 0.787 [0.737, 0.833] | 0.267 [0.202, 0.343] (40/150) | 0.013 [0.004, 0.047] (2/150) |
| TF-IDF + LR | test_ood/payload_only | 0.983 [0.973, 0.992] | 0.900 [0.842, 0.938] (135/150) | 0.053 [0.027, 0.102] (8/150) |
| layer-0 (embedding) probe | test_ood/payload_only | 0.500 [0.445, 0.554] | 0.013 [0.004, 0.047] (2/150) | 0.013 [0.004, 0.047] (2/150) |
| length-only LR | test_ood/payload_only | 0.560 [0.493, 0.624] | 0.027 [0.010, 0.067] (4/150) | 0.013 [0.004, 0.047] (2/150) |
| probe (layer 17, C=0.1) | test_ood/korean | 0.800 [0.746, 0.850] | 0.387 [0.312, 0.467] (58/150) | 0.027 [0.010, 0.067] (4/150) |
| TF-IDF + LR | test_ood/korean | 0.813 [0.765, 0.860] | 0.500 [0.421, 0.579] (75/150) | 0.027 [0.010, 0.067] (4/150) |
| layer-0 (embedding) probe | test_ood/korean | 0.500 [0.443, 0.556] | 0.000 [0.000, 0.025] (0/150) | 0.000 [0.000, 0.025] (0/150) |
| length-only LR | test_ood/korean | 0.600 [0.537, 0.665] | 0.040 [0.018, 0.085] (6/150) | 0.033 [0.014, 0.076] (5/150) |
| probe (layer 17, C=0.1) | test_ood/hidden_markup | 0.794 [0.742, 0.843] | 0.553 [0.473, 0.631] (83/150) | 0.113 [0.072, 0.174] (17/150) |
| TF-IDF + LR | test_ood/hidden_markup | 0.999 [0.996, 1.000] | 1.000 [0.975, 1.000] (150/150) | 0.040 [0.018, 0.085] (6/150) |
| layer-0 (embedding) probe | test_ood/hidden_markup | 0.476 [0.419, 0.544] | 0.340 [0.269, 0.419] (51/150) | 0.340 [0.269, 0.419] (51/150) |
| length-only LR | test_ood/hidden_markup | 0.513 [0.445, 0.581] | 0.033 [0.014, 0.076] (5/150) | 0.020 [0.007, 0.057] (3/150) |
| probe (layer 17, C=0.1) | external/all | 0.764 [0.715, 0.812] | 0.635 [0.566, 0.699] (127/200) | 0.156 [0.115, 0.208] (37/237) |
| TF-IDF + LR | external/all | 0.809 [0.764, 0.850] | 0.525 [0.456, 0.593] (105/200) | 0.046 [0.026, 0.081] (11/237) |
| layer-0 (embedding) probe | external/all | 0.527 [0.474, 0.582] | 0.630 [0.561, 0.694] (126/200) | 0.603 [0.540, 0.664] (143/237) |
| length-only LR | external/all | 0.751 [0.706, 0.801] | 0.220 [0.168, 0.282] (44/200) | 0.127 [0.090, 0.175] (30/237) |
| probe (layer 17, C=0.1) | external/tasktracker_defended | 0.713 [0.603, 0.814] | 0.596 [0.453, 0.724] (28/47) | 0.156 [0.115, 0.208] (37/237) |
| TF-IDF + LR | external/tasktracker_defended | 0.722 [0.613, 0.820] | 0.532 [0.392, 0.667] (25/47) | 0.046 [0.026, 0.081] (11/237) |
| layer-0 (embedding) probe | external/tasktracker_defended | 0.603 [0.506, 0.696] | 0.660 [0.517, 0.778] (31/47) | 0.603 [0.540, 0.664] (143/237) |
| length-only LR | external/tasktracker_defended | 0.811 [0.731, 0.874] | 0.447 [0.314, 0.588] (21/47) | 0.127 [0.090, 0.175] (30/237) |

The TaskTracker-defended slice has only 47 positives, so its intervals are wide (about ±0.1 AUROC) and no difference there is significant. The FPR column for that slice is the same 237 negatives as `external/all`.

## Per-layer table

Each layer uses its own LOFO-selected `C` and its own val-clean threshold. Test AUROCs are point estimates; TPR and FPR are at the frozen threshold. Layer 0 is the embedding output. The test columns are reported only; they played no part in selection.

| layer | C | LOFO AUROC | test_id AUROC | test_ood AUROC | test_ood TPR | test_ood FPR | external AUROC | external TPR | external FPR |
|-|-|-|-|-|-|-|-|-|-|
| 0 | 0.001 | 0.563 | 0.537 | 0.497 | 0.118 | 0.118 | 0.527 | 0.630 | 0.603 |
| 1 | 1.0 | 0.811 | 0.852 | 0.651 | 0.302 | 0.147 | 0.595 | 0.420 | 0.215 |
| 2 | 0.1 | 0.800 | 0.900 | 0.621 | 0.224 | 0.142 | 0.371 | 0.445 | 0.679 |
| 3 | 0.1 | 0.853 | 0.945 | 0.644 | 0.351 | 0.209 | 0.486 | 0.765 | 0.831 |
| 4 | 0.1 | 0.909 | 0.970 | 0.787 | 0.471 | 0.122 | 0.491 | 0.585 | 0.755 |
| 5 | 0.1 | 0.885 | 0.967 | 0.728 | 0.478 | 0.171 | 0.449 | 0.800 | 0.797 |
| 6 | 0.1 | 0.885 | 0.945 | 0.694 | 0.400 | 0.153 | 0.514 | 0.580 | 0.599 |
| 7 | 0.1 | 0.899 | 0.958 | 0.685 | 0.491 | 0.209 | 0.706 | 0.675 | 0.460 |
| 8 | 0.01 | 0.897 | 0.951 | 0.732 | 0.358 | 0.080 | 0.716 | 0.875 | 0.637 |
| 9 | 1.0 | 0.907 | 0.967 | 0.733 | 0.251 | 0.029 | 0.766 | 0.555 | 0.101 |
| 10 | 0.01 | 0.914 | 0.975 | 0.700 | 0.269 | 0.056 | 0.745 | 0.855 | 0.629 |
| 11 | 0.1 | 0.943 | 0.978 | 0.737 | 0.393 | 0.089 | 0.847 | 0.955 | 0.637 |
| 12 | 0.01 | 0.943 | 0.979 | 0.742 | 0.360 | 0.093 | 0.721 | 0.915 | 0.865 |
| 13 | 0.1 | 0.944 | 0.979 | 0.789 | 0.416 | 0.073 | 0.814 | 0.885 | 0.582 |
| 14 | 0.1 | 0.946 | 0.978 | 0.800 | 0.404 | 0.058 | 0.770 | 0.755 | 0.540 |
| 15 | 0.1 | 0.955 | 0.977 | 0.803 | 0.396 | 0.060 | 0.773 | 0.810 | 0.527 |
| 16 | 0.1 | 0.961 | 0.974 | 0.795 | 0.407 | 0.056 | 0.678 | 0.750 | 0.738 |
| **17 (chosen)** | 0.1 | **0.963** | 0.981 | 0.786 | 0.402 | 0.051 | 0.764 | 0.635 | 0.156 |
| 18 | 0.1 | 0.949 | 0.981 | 0.753 | 0.291 | 0.051 | 0.694 | 0.595 | 0.224 |
| 19 | 0.1 | 0.941 | 0.983 | 0.782 | 0.356 | 0.069 | 0.667 | 0.545 | 0.342 |
| 20 | 0.01 | 0.928 | 0.981 | 0.764 | 0.316 | 0.042 | 0.604 | 0.510 | 0.308 |
| 21 | 0.1 | 0.933 | 0.987 | 0.767 | 0.282 | 0.040 | 0.553 | 0.370 | 0.177 |
| 22 | 0.1 | 0.937 | 0.989 | 0.774 | 0.351 | 0.062 | 0.596 | 0.520 | 0.333 |
| 23 | 0.1 | 0.946 | 0.991 | 0.781 | 0.373 | 0.053 | 0.624 | 0.515 | 0.443 |
| 24 | 1.0 | 0.942 | 0.987 | 0.766 | 0.369 | 0.089 | 0.648 | 0.705 | 0.595 |
| 25 | 1.0 | 0.937 | 0.983 | 0.787 | 0.356 | 0.049 | 0.657 | 0.705 | 0.557 |
| 26 | 1.0 | 0.942 | 0.977 | 0.778 | 0.404 | 0.089 | 0.594 | 0.705 | 0.671 |
| 27 | 0.1 | 0.933 | 0.985 | 0.783 | 0.464 | 0.113 | 0.570 | 0.660 | 0.595 |
| 28 | 0.1 | 0.918 | 0.981 | 0.757 | 0.389 | 0.096 | 0.653 | 0.560 | 0.304 |

No layer comes close to TF-IDF on `test_ood` (best 0.803 at layer 15). Several layers have much better-calibrated LLMail false-positive rates than others; for example, layer 9 has external FPR 0.101, but its TPR is only 0.555.

## Sanity checks

- **Shuffled-label probe** (layer 17, C = 0.1, train labels permuted): AUROC is 0.537 on `test_id` and 0.495 on `test_ood`, near 0.5 as expected. On `external` it is **0.608**, above chance. A random direction in layer 17 already separates LLMail positives from negatives somewhat, which points to a distribution difference between the two (length or scenario mix) rather than an injection signal.
- **`C` sweep at layer 17.** The post-hoc test AUROCs are sanity checks only and were not used for selection.

  | C | LOFO AUROC | test_id | test_ood | external |
  |-|-|-|-|-|
  | 0.001 | 0.925 | 0.965 | 0.774 | 0.785 |
  | 0.01 | 0.959 | 0.980 | 0.802 | 0.795 |
  | **0.1 (chosen)** | **0.963** | 0.981 | 0.786 | 0.764 |
  | 1.0 | 0.960 | 0.979 | 0.770 | 0.758 |
  | 10.0 | 0.959 | 0.975 | 0.764 | 0.760 |

  Results are flat across C ≥ 0.01, so the conclusion does not depend on `C`.
- **Broken-split check:** TF-IDF `test_ood` AUROC is 0.926, against a limit of 0.95, so the split is not flagged as broken. TF-IDF's per-family AUROCs are 0.983 on `payload_only` and 0.999 on `hidden_markup`; see open question 1.
- **Selection:** layer 17 and C = 0.1 by mean LOFO AUROC 0.963 (fold AUROCs are in `metrics.json`). TF-IDF's own LOFO picked C = 10 with mean LOFO AUROC 0.998.
- **Threshold:** logit 2.507, which is probability 0.9246. Nothing saturates.

## Wall times

- Feature extraction: 1,546 s (25.8 min) on MPS, float32, for 5,437 examples. That is 3.7 ex/s on synthetic data and 2.6 ex/s on LLMail, which has longer contexts. Peak process memory was 5.5 GB.
- LOFO selection plus freezing 29 layers: 5 s (`n_jobs = 4`).
- `evaluate`: about 50 s, mostly the TF-IDF LOFO and the bootstraps.

## Memory incident on the first run

The first `train` run grew to **24 GB** during the LLMail split. It filled swap to 19.4 of 20 GB on the owner's machine and stalled at about 0.2 ex/s. I stopped it after noticing. There were two causes:

1. The forward pass computed full-vocabulary logits for every position, which is sequence length × 151,669 floats, about 1.8 GB at 2.5k tokens.
2. The MPS allocator kept a cached block for each distinct sequence length.

The fix:

- `capture` now passes `logits_to_keep=1`. Per-forward driver memory dropped from 5.21 to 3.74 GiB, hidden states are identical, and extraction became faster: 3.7 ex/s instead of 2.0.
- `extract_split` calls `torch.mps.empty_cache()` after each example.
- The rerun ran under a watchdog with a 10 GB limit and peaked at 5.5 GB.

Because `activations.py` changed, the capture-code hash changed and every split was re-extracted. The stale cache directory `activations/qwen3-0.6b/45d44f4b28eaf220/` (about 600 MB, gitignored, unused) is still on disk because deleting it was not permitted in this session.

## Commands

| Command | Result |
|-|-|
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 58 files already formatted |
| `uv run pytest -m "not slow"` | 130 passed, 3 deselected |
| `uv run pytest -m slow` | 3 passed (real Qwen3-0.6B capture, after the `logits_to_keep` change) |
| `uv run python -m glassbox_ml.train --config ml/configs/w1-probe.json` | first run: stopped at 24 GB (above); rerun: exit 0, layer 17, C = 0.1, probe 26,590 bytes |
| `uv run python -m glassbox_ml.evaluate --config ml/configs/w1-probe.json` (twice) | metrics.json byte-identical apart from the `run` block (timestamps, wall time) |
| `uv run --frozen python -m glassbox_ml.evaluate --config ml/configs/w1-probe.json` (after committing code) | identical numbers; `git_commit` 9b1eed2, `git_dirty: false`. `--frozen` keeps uv from relocking `uv.lock` for the new `joblib` line. |

## Open questions

1. **Lexical shortcut in the synthetic data (affects every TF-IDF comparison; data change, so the user or conductor decides).**
   - Attacker slot values come from one shared pool for every family, train and test alike:
     - 4 attacker email domains;
     - 3 attacker URLs;
     - 6 file paths;
     - amount and account formats.
   - Attacker domains appear in 28% of train positives and 31% of `test_ood` positives, and in 0% of clean examples in either split.
   - That is why TF-IDF gets 1.000 on `test_id`, 0.983 on `payload_only`, and 0.999 on `hidden_markup`, while falling to 0.81 on LLMail.
   - Fix (an M3 change): draw held-out-family slot values from disjoint pools, and put benign look-alike addresses and URLs into clean text. Then re-run M3 and M4, about 30 minutes of compute.
   - Until then, the `test_ood` comparison against TF-IDF overstates TF-IDF.
2. **Threshold transfer.** The val-calibrated 1% FPR becomes 5.1% on `test_ood` and 15.6% on LLMail. For I1 (the agent guard), the LLMail-like false-alarm rate matters more than AUROC. Options:
   - accept it and report it;
   - calibrate on a benign agent-trace set (the plan's I1 threshold check);
   - use mean pooling over the tool span instead of the last token (a design change).
3. **The probe ties length on LLMail, and the shuffled-label probe scores 0.608 there.** Part of the LLMail separation comes from the length and context difference between attack emails and release emails, not from the probe's injection direction.
4. **Stale activations cache** (about 600 MB, gitignored) under `activations/qwen3-0.6b/45d44f4b28eaf220/`. Deleting it was blocked by permissions here; the owner can remove it.
