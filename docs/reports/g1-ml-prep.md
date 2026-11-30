# G1: exact ML commands, data, and expected time (Qwen3-4B on the vast RTX 5090)

Every command runs from the repo root on the instance, one job at a time (`scripts/vast.sh run <tag> -- <command>`). It needs the code at or after the commit that adds this file, which is the first one with `glassbox_ml.localize`.

## Data that must be on the instance

| Path | sha256 | How to get it there |
|-|-|-|
| `data/interim/synth_v4.jsonl` | `1076f748c4323a03bdb3ee1bcacc43038d0fde008d1492660dcecea83d392523` | `scp`, or regenerate: `python -m glassbox_ml.data.synth --config ml/configs/synth_v4.json` (needs the SQuAD download in `data/raw/hf-datasets`) |
| `data/interim/dev_redirect_v1.jsonl` | `759a88c9318ceb5973e00f1967bf9349b3a8b37ecd050442cdb3e08dedcbab33` | `scp`, or regenerate: `python -m glassbox_ml.data.dev_redirect --config ml/configs/dev_redirect_v1.json` (same SQuAD need) |
| `data/interim/llmail_external_v1.jsonl` | `e000c955781149de3a340e0d88b18c0a53a8a4cc496af5f1b689bd2934c469fc` | already on the instance from M9 (check the hash) or `scp` |
| `data/interim/llmail_external_v2.jsonl` | `ebdf17d8dab5b078ee73156172b6037bcddf7c8738d0dfa26aa905c4f28f9730` | already on the instance from M9 (check the hash) or `scp` |
| `agent/results/w2b-traces-qwen3-4b/traces.jsonl` | `f282031345faeec6b63e8e3a8babf099fa7912a674c87319f248fc1b615309f0` | committed; comes with `vast.sh sync` |

`scp` is simplest, about 9 MB in total: the repo's `data` directory on the instance is a symlink to `/root/glassbox/data`, so copy the two new files to `/root/glassbox/data/interim/`. Check with `sha256sum data/interim/*.jsonl` before step 1.

## (a) Extraction, retrain, evaluate (M10 procedure on synth_v4)

| Step | Command | Expected time |
|-|-|-|
| 1 | `python -m glassbox_ml.w2a extract --config ml/configs/w3-probe.json --manifest ml/results/w3-probe-qwen3-4b/extraction.json` | about 8–10 min |
| 2 | `env JOBLIB_TEMP_FOLDER=/root/glassbox/joblib python -m glassbox_ml.w2a train --config ml/configs/w3-probe.json` | about 5 min |
| 3 | `python -m glassbox_ml.w2a evaluate --config ml/configs/w3-probe.json` | about 3–5 min |

- **Step 1** covers 5,000 synth_v4 + LLMail v1 + 615 LLMail v2 + 895 C2 traces + 120 dev records. M9's 4B extraction ran at 16–20 examples/s (340 s for synth_v3 + LLMail).
- **Every split is re-extracted:** L1a's `contract.py` change and M11's `schema.py` change mean no cached split is reused.
- **Step 2:** M10's training took 249 s. Outputs: `ml/probes/qwen3-4b-w3.npz` and the training artifacts in the cache directory.
- **Step 3** writes `ml/results/w3-probe-qwen3-4b/metrics.json`. That file includes the `dev` split and a `redirect` slice on `test_id` and `dev`.

## (b) Segment-threshold selection, then L1b on 4B

| Step | Command | Expected time |
|-|-|-|
| 4 | `python -m glassbox_ml.segment_thresholds --config ml/configs/w3-probe.json` | about 3 min |
| 5 | `python -m glassbox_ml.localize --config ml/configs/w3-localize-4b.json` | about 10–15 min |

- **Step 4** must run after step 2, because step 2 rewrites the probe file without segment thresholds.
  - It scores about 1,500 short single-segment forwards (400 synth val clean records and 400 benign calibration traces, identifier segments only, plus 200 injected segments).
  - It writes `segment_thresholds` into `ml/probes/qwen3-4b-w3.npz` and its report to `ml/results/w3-probe-qwen3-4b/segment_thresholds.json`.
- **Step 5** covers 100 injected per slice (test_id, test_ood) plus their matched clean twins: about 400 records × about 16 forwards.
  - It writes `ml/results/w3-localize-qwen3-4b/metrics.json`.
  - test_id includes the unseen redirect template per family.
  - The dev slice is not localized here, because it is a separate file.

## Fetch

```bash
scripts/vast.sh fetch ml/results/w3-probe-qwen3-4b
scripts/vast.sh fetch ml/results/w3-localize-qwen3-4b
scripts/vast.sh fetch ml/probes/qwen3-4b-w3.npz
```

The probe should stay under 100 KB (float32, 3 × 2560 per vector; M10's `qwen3-4b.npz` is 94.6 KB).

The time estimates scale from M9/M10 on the same instance and from the 0.6B smoke. They were not measured on 4B.
