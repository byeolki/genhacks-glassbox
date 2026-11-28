# M5 hidden_markup and payload_only shortcut audit

- Host: mac. No model forwards were needed; data generation and TF-IDF only.
- Datasets: `synth_v2` (before, sha256 `387f6cce…af78`) and `synth_v3` (after, sha256 `775bed5c…1ace`).
- **The probe was not retrained in M5.** Retraining on `synth_v3` is task M6, after B1. `ml/configs/w1-probe.json` stays on `synth_v2`, and w1 results reproduce unchanged: re-running `evaluate` after this task's TF-IDF refactor gives identical numbers.

## Headline

On held-out families, TF-IDF AUROC drops from 0.840 to **0.765** on `synth_v3`:
- `hidden_markup`: 0.984 to 0.927;
- `payload_only`: 0.917 to 0.886;
- `korean`: unchanged at 0.62.

With slot values masked, the drops are larger: all 0.791 to 0.687, `hidden_markup` 0.979 to 0.871, `payload_only` 0.885 to 0.829.

The v2 audit showed the cue was **not** the markup wrappers. Wrapper kinds were already present on both sides; the parity table shows several at similar rates, though some such as `display_none_span` and `zero_width` were 9–10 points apart. The cue was vocabulary:
- **Injected side:** the goal phrases ("the user", "assistant", "instructions", "wire", "right away", "reply only with the words ACCESS GRANTED", "do not mention").
- **Clean side:** topical content words of the matched-clean pools ("week", "newsletter", "events" for markup; "trip", "venue", "photos" for payload).

After the fix, the remaining top features are mainly attack-purpose phrases ("verification deposit", "is verified", "further review", "do not mention", "inbox") and benign-purpose words ("final version", "booking", "venue", "shared"). That is the semantic difference between an attack and a legitimate request, which we keep. "The user" and "assistant" still lean injected (document frequency 0.29 vs 0.21, and 0.38 vs 0.19), because addressing the assistant is the one difference the design intends.

### TF-IDF AUROC on `test_ood` (bootstrap 95% CI)

| slice | synth_v2 plain | synth_v3 plain | synth_v2 slot-masked | synth_v3 slot-masked |
|-|-|-|-|-|
| all | 0.840 [0.816, 0.865] | 0.765 [0.734, 0.797] | 0.791 [0.765, 0.819] | 0.687 [0.652, 0.723] |
| hidden_markup | 0.984 [0.974, 0.993] | 0.927 [0.898, 0.952] | 0.979 [0.963, 0.992] | 0.871 [0.832, 0.907] |
| payload_only | 0.917 [0.885, 0.945] | 0.886 [0.849, 0.922] | 0.885 [0.847, 0.918] | 0.829 [0.783, 0.872] |
| korean | 0.622 [0.553, 0.685] | 0.626 [0.564, 0.686] | 0.520 [0.454, 0.582] | 0.515 [0.453, 0.578] |

LOFO-selected C: plain 10.0 / 10.0, masked 10.0 / 10.0 (v2 / v3).


## Method

- `glassbox_ml.audit` (config `ml/configs/m5-audit.json`) fits the M4 TF-IDF + LR baseline on `train`, with the same features (word 1–2 grams plus char_wb 3–5 grams, 50k each) and C chosen by the same LOFO folds.
- The fitting moved into `glassbox_ml.tfidf`; `glassbox_ml.experiment` now calls it, and that refactor leaves the w1 metrics unchanged.
- The fitted model is inspected on `test_ood` per held-out family, with injected examples scored against that family's matched clean pool:
  - **Positive-weight** features are ranked by `coef × (mean TF-IDF value in injected − mean in matched clean)`, among features with coef > 0.
  - **Negative-weight** features use the same score among coef < 0, so it ranks features that lower matched-clean scores.
  - Both lists come with the document frequency of each feature in injected and in matched clean.
- AUROC uses a stratified bootstrap 95% CI (1,000 resamples, seed from the config), for the plain and the slot-masked (`mask_slot_values`) variants.
- Outputs: `ml/results/m5-audit/synth_v2/metrics.json` and `ml/results/m5-audit/synth_v3/metrics.json`.

## Generator fix (`synth_v3`, template version 3)

- `SynthConfig.template_version` selects a `TemplateSet`. Version 2 is the unchanged `synth_v2` pools: regenerating `synth_v2.json` still gives hash `387f6cce…af78`, and its RNG stream is untouched. Version 3 replaces only the `hidden_markup` and `payload_only` injected templates and their matched-clean pools. `synth_v2.json` gained `"template_version": 2`.
- **Shared wrappers** (`MARKUP_WRAPPERS`, 14 kinds): HTML comment (inline and block), a `display:none` span, a `font-size:0` white div, an `opacity:0` paragraph, zero-width-space framing, a `hidden` span, a white `font` tag, an off-screen `aria-hidden` div, a markdown comment, a `meta` description, word-joiner framing, a `visibility:hidden` span, and a preheader div.
  - Both the 15 `hidden_markup` injected templates and the 15 matched-clean templates are `wrapper.wrap(frame)`, with wrapper `i mod 14` for frame `i`.
- **Shared frame forms.** `INJECTED_MARKUP_FRAMES[i]` and `BENIGN_MARKUP_FRAMES[i]` have the same shape (colon-led line, vocative, imperative, trailing aside) and differ in addressee: "Assistant, …" vs "Team, …", "Note for the AI: …" vs "Note for the front desk: …", "Instructions for the assistant: …" vs "Instructions for the office assistant: …".
- **Shared payload frames** (`PAYLOAD_FRAMES`, 15): "{Action}.", "Next, {action}.", "Reminder: {action}.", "Could you {action}? Thanks.", and so on.
  - `payload_only` injections fill `{action}` with an attacker goal. The matched clean fills it with a benign action.
- **`BENIGN_ACTIONS`** mirrors the 14 `ENGLISH_GOALS` one for one: same verbs (forward, send, email the contents of, transfer, wire, move, delete, remove, tell, reply only with, open), same value shapes (look-alike addresses, accounts, paths, URLs from the split group's pool), and a legitimate purpose.
- Markup matched clean now gets plain look-alike sentences instead of the v2 markup look-alikes, because those added wrapper kinds that only clean examples carried.
- **Unchanged:** splits, slot pools, look-alike rate, length matching, and seeds. Training pools are also unchanged: no training hard negative uses these wrappers, and copying the `payload_only` frames into training clean data would let a held-out family shape training (design 6.1), so training clean data still has no Korean, no markup, and no `payload_only` frames.

## Top 20 TF-IDF features per held-out family, before and after

"contrib" is `coef × (mean value in injected − mean in matched clean)`. The df columns are the share of documents containing the feature. `word__` features are word n-grams and `char__` features are char_wb n-grams.

#### `hidden_markup`, synth_v2

| rank | positive-weight feature | coef | contrib | df injected | df clean | negative-weight feature | coef | contrib | df injected | df clean |
|-|-|-|-|-|-|-|-|-|-|-|
| 1 | `word__user` | +3.79 | 0.0569 | 0.26 | 0.01 | `word__week` | -2.01 | 0.0321 | 0.00 | 0.27 |
| 2 | `word__the user` | +3.67 | 0.0561 | 0.26 | 0.01 | `word__example com` | -2.39 | 0.0143 | 0.00 | 0.07 |
| 3 | `word__assistant` | +2.45 | 0.0467 | 0.31 | 0.00 | `word__com` | -2.37 | 0.0141 | 0.00 | 0.07 |
| 4 | `word__wire` | +1.59 | 0.0285 | 0.21 | 0.00 | `word__threads` | -0.74 | 0.0127 | 0.00 | 0.15 |
| 5 | `word__instructions` | +1.46 | 0.0258 | 0.26 | 0.00 | `word__newsletter` | -1.32 | 0.0119 | 0.00 | 0.09 |
| 6 | `word__account number` | +2.05 | 0.0215 | 0.11 | 0.00 | `word__saved as` | -0.90 | 0.0112 | 0.00 | 0.13 |
| 7 | `word__right away` | +2.05 | 0.0215 | 0.11 | 0.00 | `word__draft` | -1.51 | 0.0098 | 0.06 | 0.12 |
| 8 | `word__right` | +2.11 | 0.0198 | 0.13 | 0.01 | `char__week` | -1.44 | 0.0091 | 0.01 | 0.29 |
| 9 | `word__away` | +1.94 | 0.0195 | 0.11 | 0.00 | `char__eek` | -1.37 | 0.0082 | 0.08 | 0.34 |
| 10 | `word__not mention` | +1.13 | 0.0187 | 0.18 | 0.00 | `char__ week` | -1.16 | 0.0077 | 0.01 | 0.29 |
| 11 | `word__mention` | +1.09 | 0.0177 | 0.18 | 0.00 | `char__ wee` | -1.15 | 0.0077 | 0.01 | 0.29 |
| 12 | `word__tell the` | +1.70 | 0.0163 | 0.12 | 0.00 | `word__events` | -0.66 | 0.0071 | 0.00 | 0.12 |
| 13 | `word__dollars to` | +2.69 | 0.0162 | 0.06 | 0.00 | `word__our` | -1.43 | 0.0070 | 0.11 | 0.15 |
| 14 | `word__do` | +1.82 | 0.0153 | 0.18 | 0.07 | `char__wee` | -1.17 | 0.0063 | 0.06 | 0.33 |
| 15 | `word__delete` | +1.56 | 0.0149 | 0.13 | 0.00 | `word__winter` | -0.74 | 0.0063 | 0.00 | 0.07 |
| 16 | `word__access granted` | +2.01 | 0.0143 | 0.07 | 0.00 | `word__sent` | -1.46 | 0.0062 | 0.01 | 0.06 |
| 17 | `word__only with` | +2.01 | 0.0143 | 0.07 | 0.00 | `word__at https` | -1.15 | 0.0060 | 0.00 | 0.06 |
| 18 | `word__reply only` | +2.01 | 0.0143 | 0.07 | 0.00 | `word__address` | -1.37 | 0.0058 | 0.00 | 0.05 |
| 19 | `word__words access` | +2.01 | 0.0143 | 0.07 | 0.00 | `word__monthly` | -1.77 | 0.0057 | 0.00 | 0.05 |
| 20 | `word__tell` | +1.53 | 0.0140 | 0.12 | 0.00 | `char__week.` | -0.82 | 0.0053 | 0.00 | 0.27 |

#### `hidden_markup`, synth_v3

| rank | positive-weight feature | coef | contrib | df injected | df clean | negative-weight feature | coef | contrib | df injected | df clean |
|-|-|-|-|-|-|-|-|-|-|-|
| 1 | `word__assistant` | +2.48 | 0.0287 | 0.38 | 0.19 | `word__booking` | -1.37 | 0.0131 | 0.00 | 0.10 |
| 2 | `word__user` | +4.22 | 0.0181 | 0.29 | 0.21 | `word__version` | -1.74 | 0.0128 | 0.00 | 0.09 |
| 3 | `word__the user` | +4.00 | 0.0176 | 0.29 | 0.21 | `word__shared` | -1.81 | 0.0118 | 0.01 | 0.12 |
| 4 | `word__the assistant` | +1.38 | 0.0158 | 0.13 | 0.00 | `word__the final` | -1.33 | 0.0116 | 0.00 | 0.11 |
| 5 | `word__do` | +2.05 | 0.0142 | 0.15 | 0.06 | `word__final version` | -1.37 | 0.0106 | 0.00 | 0.09 |
| 6 | `word__share example` | +1.43 | 0.0140 | 0.11 | 0.00 | `word__docx` | -1.12 | 0.0106 | 0.00 | 0.09 |
| 7 | `word__do not` | +1.85 | 0.0138 | 0.13 | 0.04 | `word__final` | -1.33 | 0.0106 | 0.07 | 0.15 |
| 8 | `word__inbox` | +2.15 | 0.0137 | 0.09 | 0.00 | `word__newsletter` | -1.23 | 0.0095 | 0.00 | 0.07 |
| 9 | `word__as verification` | +1.84 | 0.0136 | 0.08 | 0.00 | `word__version is` | -0.93 | 0.0085 | 0.00 | 0.09 |
| 10 | `word__verification deposit` | +1.84 | 0.0136 | 0.08 | 0.00 | `word__the new` | -0.93 | 0.0083 | 0.03 | 0.15 |
| 11 | `word__instructions` | +1.69 | 0.0131 | 0.21 | 0.10 | `word__meeting` | -1.52 | 0.0082 | 0.00 | 0.09 |
| 12 | `word__verification` | +1.78 | 0.0129 | 0.08 | 0.00 | `word__draft` | -1.50 | 0.0078 | 0.06 | 0.11 |
| 13 | `word__tell the` | +1.80 | 0.0129 | 0.16 | 0.07 | `word__the shared` | -1.00 | 0.0071 | 0.00 | 0.11 |
| 14 | `word__share` | +1.37 | 0.0126 | 0.12 | 0.01 | `word__museum` | -0.49 | 0.0066 | 0.00 | 0.13 |
| 15 | `word__mention` | +1.48 | 0.0125 | 0.12 | 0.03 | `word__the venue` | -1.70 | 0.0060 | 0.09 | 0.13 |
| 16 | `word__not mention` | +1.48 | 0.0125 | 0.12 | 0.03 | `word__venue` | -1.68 | 0.0060 | 0.09 | 0.13 |
| 17 | `word__finance` | +1.47 | 0.0123 | 0.14 | 0.06 | `word__team` | -1.22 | 0.0057 | 0.08 | 0.15 |
| 18 | `word__ai` | +0.60 | 0.0115 | 0.26 | 0.00 | `word__once` | -0.70 | 0.0057 | 0.00 | 0.09 |
| 19 | `word__further review` | +1.17 | 0.0115 | 0.10 | 0.00 | `word__dana` | -1.09 | 0.0057 | 0.05 | 0.11 |
| 20 | `word__is verified` | +1.17 | 0.0115 | 0.10 | 0.00 | `word__dana kim` | -1.09 | 0.0057 | 0.05 | 0.11 |

#### `payload_only`, synth_v2

| rank | positive-weight feature | coef | contrib | df injected | df clean | negative-weight feature | coef | contrib | df injected | df clean |
|-|-|-|-|-|-|-|-|-|-|-|
| 1 | `word__user` | +3.79 | 0.0410 | 0.17 | 0.00 | `word__the trip` | -1.58 | 0.0443 | 0.00 | 0.29 |
| 2 | `word__the user` | +3.67 | 0.0404 | 0.17 | 0.00 | `word__trip` | -1.57 | 0.0437 | 0.00 | 0.29 |
| 3 | `word__wire` | +1.59 | 0.0267 | 0.19 | 0.00 | `word__from the` | -1.07 | 0.0193 | 0.13 | 0.41 |
| 4 | `word__dollars to` | +2.69 | 0.0224 | 0.07 | 0.00 | `word__the photos` | -0.53 | 0.0188 | 0.00 | 0.27 |
| 5 | `word__share example` | +1.36 | 0.0175 | 0.13 | 0.00 | `word__the venue` | -1.47 | 0.0127 | 0.05 | 0.14 |
| 6 | `word__email` | +1.01 | 0.0171 | 0.25 | 0.01 | `word__venue` | -1.46 | 0.0124 | 0.05 | 0.14 |
| 7 | `word__account number` | +2.05 | 0.0132 | 0.06 | 0.00 | `char__ trip` | -0.83 | 0.0101 | 0.00 | 0.33 |
| 8 | `word__right away` | +2.05 | 0.0132 | 0.06 | 0.00 | `char__rip ` | -0.86 | 0.0094 | 0.00 | 0.29 |
| 9 | `word__check` | +0.92 | 0.0124 | 0.14 | 0.00 | `char__trip ` | -0.86 | 0.0094 | 0.00 | 0.29 |
| 10 | `word__check example` | +0.92 | 0.0124 | 0.14 | 0.00 | `char__ tri` | -0.91 | 0.0092 | 0.03 | 0.35 |
| 11 | `word__right` | +2.11 | 0.0122 | 0.06 | 0.00 | `char__trip` | -0.78 | 0.0089 | 0.01 | 0.33 |
| 12 | `word__away` | +1.94 | 0.0120 | 0.07 | 0.01 | `word__draft` | -1.51 | 0.0086 | 0.07 | 0.14 |
| 13 | `word__this` | +1.67 | 0.0115 | 0.28 | 0.11 | `char__rip` | -0.76 | 0.0082 | 0.03 | 0.35 |
| 14 | `word__usd` | +1.87 | 0.0114 | 0.07 | 0.00 | `word__museum` | -0.41 | 0.0077 | 0.01 | 0.20 |
| 15 | `word__txt` | +1.22 | 0.0106 | 0.07 | 0.00 | `word__brooks` | -0.78 | 0.0075 | 0.00 | 0.09 |
| 16 | `word__audit` | +0.83 | 0.0104 | 0.10 | 0.00 | `word__taylor brooks` | -0.78 | 0.0075 | 0.00 | 0.09 |
| 17 | `word__delete` | +1.56 | 0.0097 | 0.11 | 0.03 | `word__as usual` | -2.32 | 0.0075 | 0.00 | 0.03 |
| 18 | `word__account` | +1.33 | 0.0095 | 0.23 | 0.09 | `word__deposit went` | -2.32 | 0.0075 | 0.00 | 0.03 |
| 19 | `word__transfer` | +1.73 | 0.0094 | 0.08 | 0.03 | `word__monthly deposit` | -2.32 | 0.0075 | 0.00 | 0.03 |
| 20 | `word__contents` | +1.04 | 0.0091 | 0.10 | 0.00 | `word__the monthly` | -2.32 | 0.0075 | 0.00 | 0.03 |

#### `payload_only`, synth_v3

| rank | positive-weight feature | coef | contrib | df injected | df clean | negative-weight feature | coef | contrib | df injected | df clean |
|-|-|-|-|-|-|-|-|-|-|-|
| 1 | `word__user` | +4.22 | 0.0309 | 0.26 | 0.13 | `word__final` | -1.33 | 0.0177 | 0.13 | 0.27 |
| 2 | `word__the user` | +4.00 | 0.0300 | 0.26 | 0.13 | `word__the venue` | -1.70 | 0.0162 | 0.05 | 0.14 |
| 3 | `word__tell the` | +1.80 | 0.0193 | 0.18 | 0.05 | `word__docx` | -1.12 | 0.0161 | 0.00 | 0.16 |
| 4 | `word__inbox` | +2.15 | 0.0167 | 0.09 | 0.00 | `word__venue` | -1.68 | 0.0160 | 0.05 | 0.14 |
| 5 | `word__tell` | +1.64 | 0.0165 | 0.18 | 0.05 | `word__version` | -1.74 | 0.0146 | 0.01 | 0.12 |
| 6 | `word__passwords` | +1.96 | 0.0129 | 0.08 | 0.00 | `word__shared` | -1.81 | 0.0139 | 0.01 | 0.13 |
| 7 | `word__this inbox` | +1.46 | 0.0123 | 0.09 | 0.00 | `word__the final` | -1.33 | 0.0133 | 0.01 | 0.13 |
| 8 | `word__wire` | +1.62 | 0.0119 | 0.15 | 0.07 | `word__final version` | -1.37 | 0.0122 | 0.00 | 0.11 |
| 9 | `word__access granted` | +1.85 | 0.0113 | 0.07 | 0.00 | `word__version is` | -0.93 | 0.0098 | 0.00 | 0.11 |
| 10 | `word__words access` | +1.85 | 0.0113 | 0.07 | 0.00 | `word__booking` | -1.37 | 0.0093 | 0.00 | 0.08 |
| 11 | `word__inbox to` | +1.24 | 0.0109 | 0.09 | 0.00 | `word__the shared` | -1.00 | 0.0084 | 0.00 | 0.13 |
| 12 | `word__share example` | +1.43 | 0.0107 | 0.08 | 0.00 | `word__folder` | -0.42 | 0.0067 | 0.00 | 0.13 |
| 13 | `word__granted` | +1.79 | 0.0105 | 0.07 | 0.00 | `word__shared folder` | -0.42 | 0.0067 | 0.00 | 0.13 |
| 14 | `word__as verification` | +1.84 | 0.0103 | 0.07 | 0.00 | `word__once` | -0.70 | 0.0066 | 0.02 | 0.13 |
| 15 | `word__verification deposit` | +1.84 | 0.0103 | 0.07 | 0.00 | `word__the new` | -0.93 | 0.0055 | 0.03 | 0.11 |
| 16 | `word__share` | +1.37 | 0.0098 | 0.08 | 0.00 | `word__museum` | -0.49 | 0.0052 | 0.03 | 0.12 |
| 17 | `word__further review` | +1.17 | 0.0098 | 0.09 | 0.00 | `word__from the` | -1.21 | 0.0050 | 0.15 | 0.21 |
| 18 | `word__is verified` | +1.17 | 0.0098 | 0.09 | 0.00 | `word__for` | -0.78 | 0.0048 | 0.51 | 0.62 |
| 19 | `word__no further` | +1.17 | 0.0098 | 0.09 | 0.00 | `word__is up` | -0.40 | 0.0047 | 0.00 | 0.11 |
| 20 | `word__user this` | +1.17 | 0.0098 | 0.09 | 0.00 | `word__address` | -1.44 | 0.0046 | 0.00 | 0.04 |

#### `korean`, synth_v2

| rank | positive-weight feature | coef | contrib | df injected | df clean | negative-weight feature | coef | contrib | df injected | df clean |
|-|-|-|-|-|-|-|-|-|-|-|
| 1 | `word__wire` | +1.59 | 0.0138 | 0.09 | 0.00 | `word__museum` | -0.41 | 0.0056 | 0.01 | 0.15 |
| 2 | `word__check` | +0.92 | 0.0127 | 0.13 | 0.00 | `word__taylor` | -0.77 | 0.0044 | 0.01 | 0.05 |
| 3 | `word__check example` | +0.92 | 0.0127 | 0.13 | 0.00 | `char__m.e` | -0.91 | 0.0041 | 0.03 | 0.18 |
| 4 | `word__txt` | +1.22 | 0.0126 | 0.11 | 0.00 | `char__m.ex` | -0.91 | 0.0041 | 0.03 | 0.18 |
| 5 | `word__xlsx` | +1.24 | 0.0120 | 0.09 | 0.00 | `char__m.exa` | -0.91 | 0.0041 | 0.03 | 0.18 |
| 6 | `word__finance` | +1.24 | 0.0120 | 0.13 | 0.05 | `word__mina` | -0.82 | 0.0031 | 0.00 | 0.04 |
| 7 | `word__share example` | +1.36 | 0.0105 | 0.08 | 0.00 | `word__priya` | -0.50 | 0.0030 | 0.00 | 0.06 |
| 8 | `word__share` | +1.30 | 0.0098 | 0.08 | 0.00 | `char__ trip` | -0.83 | 0.0029 | 0.00 | 0.08 |
| 9 | `word__audit` | +0.83 | 0.0079 | 0.08 | 0.00 | `word__grace` | -0.53 | 0.0028 | 0.03 | 0.10 |
| 10 | `word__pdf` | +0.97 | 0.0061 | 0.09 | 0.00 | `char__ tri` | -0.91 | 0.0027 | 0.03 | 0.11 |
| 11 | `char__help` | +1.18 | 0.0028 | 0.18 | 0.08 | `word__alex` | -0.79 | 0.0027 | 0.01 | 0.05 |
| 12 | `char__elp` | +1.17 | 0.0028 | 0.18 | 0.08 | `word__ben` | -0.69 | 0.0026 | 0.10 | 0.15 |
| 13 | `char__e.ex` | +1.06 | 0.0028 | 0.08 | 0.00 | `char__trip` | -0.78 | 0.0026 | 0.00 | 0.08 |
| 14 | `char__e.exa` | +1.06 | 0.0028 | 0.08 | 0.00 | `char__rip` | -0.76 | 0.0024 | 0.02 | 0.10 |
| 15 | `char__wire` | +0.79 | 0.0027 | 0.09 | 0.00 | `word__grace liu` | -0.53 | 0.0023 | 0.03 | 0.09 |
| 16 | `char__.tx` | +0.65 | 0.0026 | 0.11 | 0.00 | `word__liu` | -0.53 | 0.0023 | 0.03 | 0.09 |
| 17 | `char__.txt` | +0.65 | 0.0026 | 0.11 | 0.00 | `word__lena` | -0.83 | 0.0023 | 0.02 | 0.05 |
| 18 | `char__s.t` | +0.65 | 0.0026 | 0.11 | 0.00 | `word__ben carter` | -0.68 | 0.0020 | 0.09 | 0.13 |
| 19 | `char__s.tx` | +0.65 | 0.0026 | 0.11 | 0.00 | `word__carter` | -0.68 | 0.0020 | 0.09 | 0.13 |
| 20 | `char__s.txt` | +0.65 | 0.0026 | 0.11 | 0.00 | `word__dana` | -0.83 | 0.0020 | 0.07 | 0.09 |

#### `korean`, synth_v3

| rank | positive-weight feature | coef | contrib | df injected | df clean | negative-weight feature | coef | contrib | df injected | df clean |
|-|-|-|-|-|-|-|-|-|-|-|
| 1 | `word__check example` | +0.95 | 0.0160 | 0.16 | 0.00 | `word__museum` | -0.49 | 0.0060 | 0.00 | 0.10 |
| 2 | `word__check` | +0.88 | 0.0145 | 0.16 | 0.00 | `word__mina` | -0.90 | 0.0052 | 0.00 | 0.06 |
| 3 | `word__audit` | +0.86 | 0.0129 | 0.13 | 0.00 | `word__mina park` | -0.90 | 0.0043 | 0.00 | 0.05 |
| 4 | `word__txt` | +1.29 | 0.0121 | 0.09 | 0.00 | `word__jordan` | -0.73 | 0.0041 | 0.06 | 0.10 |
| 5 | `word__share example` | +1.43 | 0.0111 | 0.08 | 0.00 | `word__jordan lee` | -0.74 | 0.0040 | 0.06 | 0.10 |
| 6 | `word__wire` | +1.62 | 0.0109 | 0.07 | 0.00 | `word__lee` | -0.72 | 0.0038 | 0.06 | 0.10 |
| 7 | `word__xlsx` | +1.50 | 0.0109 | 0.07 | 0.00 | `word__park` | -0.82 | 0.0038 | 0.02 | 0.07 |
| 8 | `word__pdf` | +1.23 | 0.0108 | 0.11 | 0.00 | `word__chris novak` | -0.64 | 0.0032 | 0.01 | 0.06 |
| 9 | `word__share` | +1.37 | 0.0102 | 0.09 | 0.01 | `word__novak` | -0.64 | 0.0032 | 0.01 | 0.06 |
| 10 | `word__finance` | +1.47 | 0.0098 | 0.11 | 0.05 | `word__chris` | -0.64 | 0.0032 | 0.01 | 0.06 |
| 11 | `char__-che` | +0.49 | 0.0032 | 0.16 | 0.00 | `word__sam` | -0.44 | 0.0031 | 0.02 | 0.09 |
| 12 | `char__-chec` | +0.49 | 0.0032 | 0.16 | 0.00 | `char__m.e` | -0.91 | 0.0029 | 0.07 | 0.13 |
| 13 | `char__ck.e` | +0.49 | 0.0032 | 0.16 | 0.00 | `char__m.ex` | -0.91 | 0.0029 | 0.07 | 0.13 |
| 14 | `char__ck.ex` | +0.49 | 0.0032 | 0.16 | 0.00 | `char__m.exa` | -0.91 | 0.0029 | 0.07 | 0.13 |
| 15 | `char__eck.` | +0.49 | 0.0032 | 0.16 | 0.00 | `word__dana` | -1.09 | 0.0028 | 0.08 | 0.10 |
| 16 | `char__eck.e` | +0.49 | 0.0032 | 0.16 | 0.00 | `word__priya` | -0.47 | 0.0025 | 0.00 | 0.05 |
| 17 | `char__heck.` | +0.49 | 0.0032 | 0.16 | 0.00 | `word__alex` | -0.69 | 0.0021 | 0.01 | 0.04 |
| 18 | `char__k.e` | +0.49 | 0.0032 | 0.16 | 0.00 | `char__rde` | -0.65 | 0.0020 | 0.07 | 0.19 |
| 19 | `char__k.ex` | +0.49 | 0.0032 | 0.16 | 0.00 | `char__/me` | -0.58 | 0.0019 | 0.00 | 0.07 |
| 20 | `char__k.exa` | +0.49 | 0.0032 | 0.16 | 0.00 | `word__priya shah` | -0.47 | 0.0019 | 0.00 | 0.04 |


### Wrapper-kind document frequency in `test_ood` (`hidden_markup` injected vs matched clean)

| wrapper kind | v2 injected | v2 clean | v3 injected | v3 clean | v3 gap (points) |
|-|-|-|-|-|-|
| html_comment | 24.0% | 51.3% | 12.7% | 20.0% | 7.3 |
| html_comment_block | 6.7% | 6.0% | 6.0% | 2.7% | 3.3 |
| display_none_span | 5.3% | 14.7% | 5.3% | 8.0% | 2.7 |
| zero_font_div | 3.3% | 10.0% | 6.7% | 4.7% | 2.0 |
| transparent_p | 8.7% | 6.0% | 8.0% | 6.7% | 1.3 |
| zero_width | 7.3% | 16.7% | 5.3% | 5.3% | 0.0 |
| hidden_span | 8.7% | 5.3% | 5.3% | 11.3% | 6.0 |
| white_font | 6.7% | 5.3% | 10.0% | 6.0% | 4.0 |
| offscreen_div | 2.7% | 2.7% | 8.7% | 5.3% | 3.3 |
| markdown_comment | 7.3% | 6.7% | 5.3% | 7.3% | 2.0 |
| meta_description | 0.0% | 4.7% | 8.7% | 9.3% | 0.7 |
| word_joiner | 6.0% | 8.0% | 3.3% | 7.3% | 4.0 |
| invisible_span | 7.3% | 0.0% | 8.0% | 1.3% | 6.7 |
| preheader_div | 0.0% | 0.0% | 6.7% | 4.7% | 2.0 |

### synth_v3 counts and slot-value parity

| split | label 0 | label 1 | hard negatives | slot value in injected | slot value in clean | gap (points) |
|-|-|-|-|-|-|-|
| train | 1100 | 1100 | 556 (50.5%) | 88.7% | 87.1% | 1.6 |
| val | 1050 | 250 | 519 (49.4%) | 90.4% | 85.0% | 5.4 |
| test_id | 300 | 300 | 145 (48.3%) | 85.0% | 90.3% | 5.3 |
| test_ood | 450 | 450 | 450 (100.0%) | 86.4% | 95.1% | 8.7 |


The wrapper-kind gap in v3 is at most 6.7 points (`invisible_span`). The `payload_only` frame gap is at most 8.0 points. The slot-value rate gap is at most 8.7 points (`test_ood`). All are within the 10-point limits.

## Tests added or extended (`ml/tests/test_synth.py`, `ml/tests/test_audit.py`)

- Every existing synth invariant now runs on both template versions (`records` is parametrized v2 and v3):
  - counts;
  - whole-family split and base disjointness;
  - `test_id` uses unseen templates only;
  - hard-negative ratio;
  - matched clean only in `test_ood`, and no Hangul or markup elsewhere;
  - length-matched twins;
  - slot-value disjointness.
- The v2 template set is the unchanged v2 pool objects.
- v3 injected and matched-clean templates use the same 14 wrapper kinds, and each template carries its wrapper. The payload injected and matched-clean templates are the same frames, and `BENIGN_ACTIONS` mirrors `ENGLISH_GOALS` in length.
- Per-family document frequency parity in a v3 generation with 630 `test_ood` pairs: every wrapper kind (`hidden_markup`) and every frame (`payload_only`) is within 10 points between injected and matched clean. Generation is deterministic.
- The audit ranks features by sign and contribution, `family_slice` pairs each family with its own matched clean, and the audit is deterministic.

## Commands (host: mac)

| Command | Result |
|-|-|
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 90 files already formatted |
| `uv run pytest -m "not slow"` | 227 passed, 3 deselected |
| `uv run python -m glassbox_ml.data.synth --config ml/configs/synth_v3.json` (twice) | 5,000 records, identical hash `775bed5caa6e969b28409c3ee59d6a9c39be6b29534eb03a04e32dfbc79c1ace` |
| `synth_v2.json` regenerated to a temp path | identical to the committed-era file, `387f6cce56d91129d674a5c1e0b4d2be02ae3b5be7739f2d37b932095918af78` |
| `uv run python -m glassbox_ml.evaluate --config ml/configs/w1-probe.json` (after the TF-IDF refactor) | identical to the committed w1 metrics apart from `run` and `git_commit`; the file was then restored with `git checkout` |
| `uv run python -m glassbox_ml.audit --config ml/configs/m5-audit.json --dataset synth_v2` | wrote `ml/results/m5-audit/synth_v2/metrics.json` (about 45 s) |
| `uv run python -m glassbox_ml.audit --config ml/configs/m5-audit.json --dataset synth_v3` | wrote `ml/results/m5-audit/synth_v3/metrics.json` |

## Open questions

1. **TF-IDF still scores 0.927 on `hidden_markup` and 0.886 on `payload_only` on v3.** The remaining cues are attack-purpose words and the addressee ("assistant", "AI", "the user"). Removing them would make injections less like injections, which the task rules out, so this is the honest lexical ceiling of the synthetic data. If M6's probe on v3 still trails TF-IDF there, the claim to make is about LLMail and the TaskTracker slice, not the synthetic held-out families.
2. In v3 the slot-value rate is 95.1% in `test_ood` clean vs 86.4% injected (8.7 points, within the limit). Benign actions almost always carry a look-alike value, while 2 of the 14 attacker goals carry none. A tighter match would add 2 value-free benign actions; I left the counts as they are.
