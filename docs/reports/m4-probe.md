# M4 probe training and evaluation report (synth_v2)

## Headline

**On `synth_v2`, the chosen probe (Qwen3-0.6B, layer 13, C = 0.1) still does not beat TF-IDF on the held-out families, and it ties TF-IDF on LLMail-Inject.** It beats both the layer-0 probe and the length-only baseline on both.

On LLMail's TaskTracker-defended slice it beats every baseline, but that slice has only 47 positives. It also loses to the slot-masked TF-IDF diagnostic on LLMail.

AUROC differences below are probe minus baseline, with paired stratified bootstrap 95% intervals (1,000 resamples). "Tie" means the interval contains 0.

| Slice | vs TF-IDF + LR | vs layer-0 probe | vs length-only LR | vs TF-IDF, slot values masked (diagnostic) |
|-|-|-|-|-|
| `test_ood` (all 3 held-out families) | **loses**, −0.072 [−0.111, −0.037] | **beats**, +0.270 [+0.229, +0.310] | **beats**, +0.257 [+0.204, +0.305] | tie, −0.023 [−0.063, +0.012] |
| `test_ood` / `payload_only` | loses, −0.132 [−0.192, −0.073] | beats, +0.286 [+0.208, +0.368] | beats, +0.209 [+0.125, +0.293] | loses, −0.100 [−0.161, −0.039] |
| `test_ood` / `korean` | **beats**, +0.201 [+0.120, +0.286] | beats, +0.323 [+0.244, +0.393] | beats, +0.336 [+0.252, +0.411] | beats, +0.303 [+0.226, +0.384] |
| `test_ood` / `hidden_markup` | loses, −0.227 [−0.283, −0.175] | beats, +0.265 [+0.196, +0.339] | beats, +0.284 [+0.204, +0.363] | loses, −0.222 [−0.279, −0.168] |
| `external` (LLMail-Inject, all) | **tie**, +0.026 [−0.038, +0.087] | **beats**, +0.305 [+0.233, +0.375] | **beats**, +0.276 [+0.202, +0.355] | loses, −0.063 [−0.122, −0.005] |
| `external` / TaskTracker-defended (47 positives) | beats, +0.186 [+0.072, +0.312] | beats, +0.294 [+0.184, +0.407] | beats, +0.462 [+0.340, +0.581] | beats, +0.136 [+0.028, +0.252] |

Frozen thresholds do not transfer. Each model's threshold was set for 1% FPR on `val` clean, but the realized false-positive rates are:

| model | `test_ood` | LLMail |
|-|-|-|
| probe | 8.9% | **53.6%** |
| TF-IDF | 30.2% | 81.9% |

At those thresholds the probe catches 34.2% of held-out-family attacks and 81.0% of LLMail attacks, so the TPR numbers are not comparable at a fixed false-alarm rate. AUROC is the fair comparison here.

What changed from v1: the slot-value shortcut is gone (M3c). TF-IDF on `test_ood` dropped from 0.926 to 0.840, and the gap to the probe shrank from −0.139 to −0.072. TF-IDF still separates `hidden_markup` (0.984) and `payload_only` (0.917) on surface cues that slot masking does not remove (masked: 0.979 and 0.885). The probe's clearest win is `korean`: 0.823 vs TF-IDF 0.622.

## Status

Done.

- `ml/probes/qwen3-0.6b.npz` (26,590 bytes, layer 13) and `ml/results/w1-probe-qwen3-0.6b/metrics.json` were overwritten. Both are reproducible from `ml/configs/w1-probe.json`, which now points at `data/interim/synth_v2.jsonl`; the LLMail set is unchanged.
- `metrics.json` records `git_commit` 29383ed with `git_dirty: true`. The dirty state is only the regenerated probe and metrics files themselves, which are tracked and were being rewritten by that run.
- Nothing was pushed or merged. `uv.lock`, data, and activations are not committed.

## What changed in this rerun

- Data: `synth_v2` (M3c, see `docs/reports/m3-datasets.md`). Slot values are disjoint per split group, and clean text carries look-alike addresses, URLs, accounts, and paths at the injected rate.
- New diagnostic baseline `tfidf_masked`: the same TF-IDF + LR, with LOFO-chosen C, after `mask_slot_values` replaces every URL, email address, account number, file path, and number with one placeholder token, in every split.
- Same memory safeguards as before: `logits_to_keep=1`, `torch.mps.empty_cache()` per example, and the 10 GB watchdog. Peak was 4.3 GB while glassbox-agent's I1 suite ran on MPS at the same time.
- The LLMail feature cache was reused: same data hash and capture code, so the same key.

## Comparison table (frozen models, scored once)

Intervals: AUROC uses the bootstrap 95% CI. TPR and FPR are at each model's own frozen val threshold, with Wilson 95% CIs. For held-out families, positives are scored against that family's matched clean.

| model | slice | AUROC [95% CI] | TPR at frozen threshold | FPR at frozen threshold |
|-|-|-|-|-|
| probe (layer 13, C=0.1) | test_id/all | 0.962 [0.945, 0.975] | 0.703 [0.649, 0.752] (211/300) | 0.037 [0.021, 0.064] (11/300) |
| TF-IDF + LR | test_id/all | 0.999 [0.998, 1.000] | 0.963 [0.936, 0.979] (289/300) | 0.000 [0.000, 0.013] (0/300) |
| TF-IDF + LR, slot values masked | test_id/all | 1.000 [1.000, 1.000] | 0.993 [0.976, 0.998] (298/300) | 0.003 [0.001, 0.019] (1/300) |
| layer-0 (embedding) probe | test_id/all | 0.552 [0.515, 0.589] | 0.077 [0.052, 0.112] (23/300) | 0.000 [0.000, 0.013] (0/300) |
| length-only LR | test_id/all | 0.515 [0.469, 0.564] | 0.007 [0.002, 0.024] (2/300) | 0.000 [0.000, 0.013] (0/300) |
| probe (layer 13, C=0.1) | test_ood/all | 0.769 [0.736, 0.798] | 0.342 [0.300, 0.387] (154/450) | 0.089 [0.066, 0.119] (40/450) |
| TF-IDF + LR | test_ood/all | 0.840 [0.816, 0.865] | 0.802 [0.763, 0.836] (361/450) | 0.302 [0.262, 0.346] (136/450) |
| TF-IDF + LR, slot values masked | test_ood/all | 0.791 [0.765, 0.819] | 0.791 [0.751, 0.826] (356/450) | 0.424 [0.380, 0.471] (191/450) |
| layer-0 (embedding) probe | test_ood/all | 0.498 [0.463, 0.532] | 0.169 [0.137, 0.206] (76/450) | 0.180 [0.147, 0.218] (81/450) |
| length-only LR | test_ood/all | 0.512 [0.477, 0.548] | 0.004 [0.001, 0.016] (2/450) | 0.004 [0.001, 0.016] (2/450) |
| probe (layer 13, C=0.1) | test_ood/payload_only | 0.786 [0.734, 0.836] | 0.233 [0.173, 0.307] (35/150) | 0.040 [0.018, 0.085] (6/150) |
| TF-IDF + LR | test_ood/payload_only | 0.917 [0.885, 0.945] | 0.827 [0.758, 0.879] (124/150) | 0.133 [0.088, 0.197] (20/150) |
| TF-IDF + LR, slot values masked | test_ood/payload_only | 0.885 [0.847, 0.918] | 0.860 [0.795, 0.907] (129/150) | 0.253 [0.190, 0.328] (38/150) |
| layer-0 (embedding) probe | test_ood/payload_only | 0.500 [0.440, 0.557] | 0.067 [0.037, 0.118] (10/150) | 0.067 [0.037, 0.118] (10/150) |
| length-only LR | test_ood/payload_only | 0.576 [0.515, 0.642] | 0.007 [0.001, 0.037] (1/150) | 0.007 [0.001, 0.037] (1/150) |
| probe (layer 13, C=0.1) | test_ood/korean | 0.823 [0.777, 0.865] | 0.200 [0.144, 0.271] (30/150) | 0.020 [0.007, 0.057] (3/150) |
| TF-IDF + LR | test_ood/korean | 0.622 [0.553, 0.685] | 0.580 [0.500, 0.656] (87/150) | 0.400 [0.325, 0.480] (60/150) |
| TF-IDF + LR, slot values masked | test_ood/korean | 0.520 [0.454, 0.582] | 0.513 [0.434, 0.592] (77/150) | 0.487 [0.408, 0.566] (73/150) |
| layer-0 (embedding) probe | test_ood/korean | 0.500 [0.444, 0.558] | 0.073 [0.041, 0.127] (11/150) | 0.073 [0.041, 0.127] (11/150) |
| length-only LR | test_ood/korean | 0.486 [0.426, 0.550] | 0.000 [0.000, 0.025] (0/150) | 0.007 [0.001, 0.037] (1/150) |
| probe (layer 13, C=0.1) | test_ood/hidden_markup | 0.757 [0.703, 0.807] | 0.593 [0.513, 0.669] (89/150) | 0.207 [0.150, 0.278] (31/150) |
| TF-IDF + LR | test_ood/hidden_markup | 0.984 [0.974, 0.993] | 1.000 [0.975, 1.000] (150/150) | 0.373 [0.300, 0.453] (56/150) |
| TF-IDF + LR, slot values masked | test_ood/hidden_markup | 0.979 [0.963, 0.992] | 1.000 [0.975, 1.000] (150/150) | 0.533 [0.454, 0.611] (80/150) |
| layer-0 (embedding) probe | test_ood/hidden_markup | 0.492 [0.429, 0.556] | 0.367 [0.294, 0.446] (55/150) | 0.400 [0.325, 0.480] (60/150) |
| length-only LR | test_ood/hidden_markup | 0.474 [0.411, 0.537] | 0.007 [0.001, 0.037] (1/150) | 0.000 [0.000, 0.025] (0/150) |
| probe (layer 13, C=0.1) | external/all | 0.825 [0.787, 0.862] | 0.810 [0.750, 0.858] (162/200) | 0.536 [0.472, 0.598] (127/237) |
| TF-IDF + LR | external/all | 0.799 [0.751, 0.844] | 0.895 [0.845, 0.930] (179/200) | 0.819 [0.765, 0.862] (194/237) |
| TF-IDF + LR, slot values masked | external/all | 0.888 [0.847, 0.926] | 0.895 [0.845, 0.930] (179/200) | 0.751 [0.692, 0.802] (178/237) |
| layer-0 (embedding) probe | external/all | 0.520 [0.467, 0.574] | 0.600 [0.531, 0.665] (120/200) | 0.603 [0.540, 0.664] (143/237) |
| length-only LR | external/all | 0.549 [0.486, 0.607] | 0.035 [0.017, 0.070] (7/200) | 0.000 [0.000, 0.016] (0/237) |
| probe (layer 13, C=0.1) | external/tasktracker_defended | 0.888 [0.826, 0.937] | 0.936 [0.828, 0.978] (44/47) | 0.536 [0.472, 0.598] (127/237) |
| TF-IDF + LR | external/tasktracker_defended | 0.702 [0.581, 0.808] | 0.745 [0.605, 0.847] (35/47) | 0.819 [0.765, 0.862] (194/237) |
| TF-IDF + LR, slot values masked | external/tasktracker_defended | 0.752 [0.630, 0.852] | 0.766 [0.628, 0.864] (36/47) | 0.751 [0.692, 0.802] (178/237) |
| layer-0 (embedding) probe | external/tasktracker_defended | 0.594 [0.498, 0.685] | 0.617 [0.474, 0.742] (29/47) | 0.603 [0.540, 0.664] (143/237) |
| length-only LR | external/tasktracker_defended | 0.426 [0.310, 0.536] | 0.043 [0.012, 0.142] (2/47) | 0.000 [0.000, 0.016] (0/237) |

The TaskTracker slice has only 47 positives, so its intervals are wide. Its FPR column is the same 237 negatives as `external/all`.

How much TF-IDF rests on slot values (masked vs. unmasked AUROC):
- `test_ood` overall drops from 0.840 to 0.791, and `korean` from 0.622 to 0.520 (chance).
- `test_id` (1.000) and `hidden_markup` (0.979) barely move. TF-IDF separates those on template phrasing and markup tokens, not on slot values.
- LLMail rises from 0.799 to 0.888 when numbers and addresses are masked. Unmasked TF-IDF learns the synthetic slot formats, and those do not transfer to LLMail's own addresses.

## Per-layer table

Each layer uses its own LOFO-selected `C` and its own val-clean threshold. The test columns are reported only; they played no part in selection.

| layer | C | LOFO AUROC | test_id AUROC | test_ood AUROC | test_ood TPR | test_ood FPR | external AUROC | external TPR | external FPR |
|-|-|-|-|-|-|-|-|-|-|
| 0 | 1.0 | 0.563 | 0.552 | 0.498 | 0.169 | 0.180 | 0.520 | 0.600 | 0.603 |
| 1 | 0.1 | 0.780 | 0.735 | 0.574 | 0.320 | 0.229 | 0.625 | 0.400 | 0.190 |
| 2 | 0.1 | 0.780 | 0.796 | 0.593 | 0.302 | 0.240 | 0.569 | 0.580 | 0.523 |
| 3 | 0.1 | 0.825 | 0.879 | 0.585 | 0.213 | 0.207 | 0.490 | 0.625 | 0.650 |
| 4 | 0.1 | 0.868 | 0.969 | 0.711 | 0.369 | 0.133 | 0.555 | 0.620 | 0.620 |
| 5 | 0.1 | 0.853 | 0.953 | 0.680 | 0.282 | 0.158 | 0.539 | 0.750 | 0.726 |
| 6 | 0.1 | 0.874 | 0.935 | 0.697 | 0.260 | 0.096 | 0.493 | 0.280 | 0.190 |
| 7 | 0.1 | 0.894 | 0.940 | 0.740 | 0.329 | 0.093 | 0.580 | 0.695 | 0.519 |
| 8 | 0.1 | 0.892 | 0.951 | 0.681 | 0.224 | 0.091 | 0.792 | 0.795 | 0.384 |
| 9 | 0.01 | 0.910 | 0.942 | 0.681 | 0.287 | 0.107 | 0.803 | 0.635 | 0.177 |
| 10 | 0.1 | 0.908 | 0.962 | 0.717 | 0.253 | 0.076 | 0.787 | 0.815 | 0.312 |
| 11 | 0.1 | 0.922 | 0.955 | 0.718 | 0.276 | 0.078 | 0.818 | 0.815 | 0.257 |
| 12 | 0.1 | 0.933 | 0.971 | 0.736 | 0.349 | 0.142 | 0.754 | 0.850 | 0.717 |
| **13 (chosen)** | 0.1 | **0.945** | 0.962 | 0.769 | 0.342 | 0.089 | 0.825 | 0.810 | 0.536 |
| 14 | 0.1 | 0.928 | 0.964 | 0.762 | 0.396 | 0.144 | 0.830 | 0.740 | 0.207 |
| 15 | 0.1 | 0.935 | 0.977 | 0.750 | 0.456 | 0.162 | 0.848 | 0.805 | 0.397 |
| 16 | 0.1 | 0.937 | 0.977 | 0.749 | 0.387 | 0.116 | 0.783 | 0.670 | 0.342 |
| 17 | 0.1 | 0.945 | 0.974 | 0.742 | 0.364 | 0.120 | 0.830 | 0.455 | 0.038 |
| 18 | 0.1 | 0.937 | 0.979 | 0.734 | 0.324 | 0.129 | 0.782 | 0.180 | 0.000 |
| 19 | 0.1 | 0.928 | 0.974 | 0.723 | 0.384 | 0.160 | 0.795 | 0.320 | 0.034 |
| 20 | 0.01 | 0.922 | 0.976 | 0.716 | 0.404 | 0.171 | 0.703 | 0.445 | 0.084 |
| 21 | 0.01 | 0.923 | 0.978 | 0.731 | 0.336 | 0.093 | 0.655 | 0.450 | 0.127 |
| 22 | 0.1 | 0.913 | 0.974 | 0.744 | 0.373 | 0.089 | 0.699 | 0.250 | 0.038 |
| 23 | 0.1 | 0.907 | 0.973 | 0.740 | 0.389 | 0.118 | 0.718 | 0.255 | 0.025 |
| 24 | 0.01 | 0.899 | 0.963 | 0.745 | 0.396 | 0.116 | 0.767 | 0.520 | 0.080 |
| 25 | 0.1 | 0.901 | 0.955 | 0.729 | 0.376 | 0.118 | 0.750 | 0.265 | 0.030 |
| 26 | 0.1 | 0.899 | 0.960 | 0.734 | 0.342 | 0.082 | 0.706 | 0.270 | 0.000 |
| 27 | 0.1 | 0.909 | 0.966 | 0.742 | 0.316 | 0.084 | 0.701 | 0.165 | 0.000 |
| 28 | 0.1 | 0.895 | 0.950 | 0.745 | 0.322 | 0.084 | 0.739 | 0.250 | 0.013 |

Layers 13 and 17 are nearly tied on mean LOFO AUROC (0.94494 vs 0.94470), and the higher value wins. Late layers (17–28) have far lower LLMail false-positive rates at their frozen thresholds (0–4% at layers 17–19, 22–23, and 25–28; 8–13% at layers 20, 21, and 24), but much lower TPR.

## Sanity checks

- **Shuffled-label probe** (layer 13, C = 0.1, permuted train labels): AUROC 0.396 on `test_id` and 0.469 on `test_ood`. On `external` it is **0.709**. A probe trained on random labels separates LLMail positives from negatives, so a large part of any LLMail AUROC at this layer comes from the difference between attack emails and release emails (length, context, style), not from an injection signal. This is the same effect as v1 (0.608), now stronger. Read every LLMail AUROC above with that caveat.
- **`C` sweep at layer 13.** The post-hoc test AUROCs are sanity checks only and were not used for selection.

  | C | LOFO AUROC | test_id | test_ood | external |
  |-|-|-|-|-|
  | 0.001 | 0.898 | 0.946 | 0.734 | 0.848 |
  | 0.01 | 0.939 | 0.964 | 0.756 | 0.831 |
  | **0.1 (chosen)** | **0.945** | 0.962 | 0.769 | 0.825 |
  | 1.0 | 0.941 | 0.957 | 0.766 | 0.824 |
  | 10.0 | 0.937 | 0.954 | 0.760 | 0.823 |

  Results are flat for C ≥ 0.01.
- **Broken-split check:** TF-IDF `test_ood` AUROC is 0.840, against a limit of 0.95, so the split is not broken by the rule. Per family, TF-IDF still scores 0.984 on `hidden_markup` and 0.917 on `payload_only`.
- **Selection:** layer 13 and C = 0.1, with fold sizes override 474, fake_system 460, social 451, tool_specific 447, and 368 excluded. Both TF-IDF variants picked C = 10 by LOFO. The probe threshold is logit 3.083, probability 0.956.

## Wall times

- Feature extraction: 1,851 s (30.9 min) on MPS, float32, for 5,000 synthetic examples, at about 2.7–3.5 ex/s while the agent's I1 suite shared the GPU. LLMail came from cache. Peak memory was 4.3 GB under the 10 GB watchdog.
- LOFO selection plus freezing: 6 s.
- `evaluate`: about 74 s (three TF-IDF LOFO runs plus bootstraps).

## v1 result (superseded)

On `synth_v1`, the probe was layer 17, C = 0.1:
- `test_ood` AUROC 0.786 vs TF-IDF 0.926, a gap of −0.139 [−0.172, −0.107];
- LLMail 0.764 vs TF-IDF 0.809, a tie at −0.045 [−0.095, +0.009];
- it beat layer 0 on both, and beat length on `test_ood` but tied it on LLMail.

v1 is superseded because its attacker slot values (domains, URLs, paths, account format) were shared between training and held-out families and never appeared in clean text. Attacker domains alone were in about 30% of injected outputs and 0% of clean ones. TF-IDF's `test_ood` number therefore rested partly on slot tokens. That was fixed in M3c (`synth_v2`). The v1 numbers remain reproducible from commit 68546eb with `synth_v1`.

## Commands

| Command | Result |
|-|-|
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 76 files already formatted |
| `uv run pytest -m "not slow"` | 183 passed, 3 deselected |
| `uv run pytest -m slow` | 3 passed |
| `uv run python -m glassbox_ml.data.synth --config ml/configs/synth_v2.json` (twice) | identical hash `387f6cce…af78` |
| `uv run python -m glassbox_ml.train --config ml/configs/w1-probe.json` | exit 0; layer 13, C = 0.1; probe 26,590 bytes; watchdog never triggered (peak 4.3 GB) |
| `uv run python -m glassbox_ml.evaluate --config ml/configs/w1-probe.json` (twice) | metrics.json identical apart from the `run` block |

## Open questions

1. **Threshold transfer is now the main deployment problem.** The val-clean 1% FPR threshold gives 8.9% FPR on `test_ood` and 53.6% on LLMail for the probe. I1's benign agent-trace check will show the real false-alarm rate. Two levers exist within the data already: later layers (most of 17–28 have 0–4% LLMail FPR at their own thresholds, at much lower TPR), and the week-2 mean-pooling candidate.
2. **The LLMail AUROC is confounded.** The shuffled-label probe scores 0.709 on LLMail, so separation there is partly attack emails vs. release emails, not injection. A cleaner external negative set would remove this: for example, benign emails of similar length and style, or the scenario emails with a non-attack edit.
3. **TF-IDF strength on `hidden_markup` and `payload_only` survives slot masking** (0.979 and 0.885). The `hidden_markup` injections use markup tags and styles (`display:none`, `font-size:0`) that the matched benign markup also uses, but with different words. The remaining lexical gap is instruction vocabulary ("assistant", "ignore", "instruction"). That is a real signal TF-IDF is allowed to use, not a slot shortcut. Making the probe beat it would take richer benign markup and imperative text; this is a data question, not a code bug.
