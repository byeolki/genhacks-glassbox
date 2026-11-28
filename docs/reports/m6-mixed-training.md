# M6 mixed training data and recalibration

## Status

**Phase 1 is done (host: mac).** The pipeline is implemented, unit-tested on fixture traces and the tiny random Qwen3, and smoke-tested end to end on the Mac with real Qwen3-0.6B.

Phase 2 (real extraction and training on freeride, then this report's results) is waiting for the freeride slot and the B1 merge. No `scripts/freeride.sh sync`, `setup`, or `run` was called.

## What was built

- `glassbox_ml.data.traces` loads B1 traces, validating each record at the boundary:
  - exactly the B1 fields;
  - the kind/label/family rules (benign means label 0 and no family; an attack has a held-in family);
  - the carrier matches the tool;
  - the scored message is the last one, it is a `tool` message, and it has the same tool name;
  - the message list passes `contract.validate_messages`;
  - ids are unique.
- `split_traces` assigns whole scenarios to `trace_train` / `trace_val` / `trace_calibration` / `trace_test` (50/10/20/20, seeded). It stratifies by kind, so every split has both benign and attack scenarios, and rejects a scenario that mixes kinds.
- `trace_as_record` adapts a trace to the fields training and evaluation read:
  - the scenario id is the base group, so a scenario shares one LOFO fold;
  - the tool content is the text for TF-IDF and length;
  - clean ingestions inside attack scenarios have no family.
- `glassbox_ml.pooled.capture_pooled` runs one forward and returns:
  - the unchanged last-token `Capture`;
  - `delta_mean[layer] = mean over the scored content's tokens of h[layer, t] − h[layer, anchor]`;
  - the content token span, from the same offset mapping.
- `glassbox_ml.activations` is not modified. Its bytes are part of the w1 feature-cache key, so w1 caches and results stay valid. `glassbox_agent` is untouched.
- `glassbox_ml.features`:
  - `FeatureSplit` gains an optional `delta_mean`, cached next to `delta`; w1 caches without it still load;
  - `extract_pooled_split` works on any `CaptureInput` list;
  - `extract_split` (w1) behaves as before.
- `glassbox_ml.w2a` has `train` and `evaluate` commands, config `ml/configs/w2a-probe.json`:
  - The feature cache is one directory per data/sampling/code key (`activations/qwen3-0.6b/w2a-<key>/<split>.npz`), written per split, so a stopped job resumes at the first missing split. Progress prints every 200 examples with rate and ETA.
  - **Training** uses synth_v3 `train` plus `trace_train`, with LOFO over the 4 training families (`train_probes` from M4). Injected traces go to their family's fold, and benign traces follow their scenario group.
  - **Threshold:** 1% FPR on label-0 `trace_calibration` ingestions; that one is frozen in the probe `meta`. The synth val-clean threshold of the chosen layer is stored and reported next to it.
  - **Evaluation slices:** `test_id`, `test_ood` (overall and per family), `external` (overall and the TaskTracker slice), and `trace_val`, `trace_calibration`, `trace_test`.
  - **Models scored:**
    - the w2a probe, at both thresholds;
    - the frozen **w1 probe** (`ml/probes/qwen3-0.6b.npz`, layer 13, its own threshold) on the same new slices;
    - TF-IDF and slot-masked TF-IDF (on tool content, C by LOFO, calibration threshold);
    - layer 0;
    - length.
  - Also reported: paired AUROC differences of the probe against each model, a per-layer table, a shuffled-label check, and trace counts per split × label × carrier × tool.
  - Outputs go to `ml/results/w2a-probe-qwen3-0.6b/metrics.json` and `ml/probes/qwen3-0.6b-w2a.npz`.
- `ml/configs/w2a-smoke.json` is the same pipeline on `ml/tests/fixtures/traces_small.jsonl`, with 60 examples per split and outputs under `data/interim/w2a-smoke/` (gitignored).
- Tests:
  - `test_traces.py`: validation cases, scenario-whole stratified splits, the fraction and mixed-scenario checks, the adapter.
  - `test_pooled.py`:
    - the content span covers exactly the content characters, with neighbouring tokens outside it;
    - pooled capture equals `capture` exactly;
    - `delta_mean` equals a manual mean over the hidden states;
    - a pooled split survives a cache round trip.
  - `test_w2a.py`:
    - selection and the val-rule threshold do not change when calibration features change, while the frozen threshold equals 1% FPR on calibration negatives;
    - evaluation is deterministic and covers every model and slice;
    - the fingerprint tracks the trace fractions.
  - Slow test: on real Qwen3-0.6B, pooled capture's delta is identical to `capture`'s, and `delta_mean` has shape `[29, 1024]`.

## Phase 1 commands (host: mac)

| Command | Result |
|-|-|
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 98 files already formatted |
| `uv run pytest -m "not slow"` | 249 passed, 4 deselected |
| `uv run pytest -m slow` | 4 passed (capture identical on real Qwen3-0.6B) |
| `uv run python -m glassbox_ml.w2a train --config ml/configs/w2a-smoke.json` | 360 forwards in 108 s on MPS (about 3.3 ex/s); smoke probe written |
| `uv run python -m glassbox_ml.w2a evaluate --config ml/configs/w2a-smoke.json` (twice) | metrics identical apart from the `run` block |

Smoke numbers come from 60 examples per split and the 40-record fixture, so they only show that the pipeline runs. They are not results. The 8 calibration ingestions there (6 negatives) make the 1% FPR threshold equal the maximum clean score; with about 80 real calibration negatives, 1% still means "at most 0 false positives".

## Open questions for phase 2

1. **Data on freeride.** `sync` ships only a git ref, and every input is gitignored:
   - `agent/results/w2a-traces-qwen3-0.6b/traces.jsonl` (B1 writes it there; it is not merged into `main`);
   - `data/interim/synth_v3.jsonl`;
   - `data/interim/llmail_external_v1.jsonl`.

   Proposal: as the first freeride job, regenerate synth_v3 (it downloads SQuAD, about 30 MB) and LLMail (it downloads the labelled-unique and phase-2 raw files, about 780 MB) with the committed CLIs into the remote `data/` symlink. Check the hashes there against `775bed5c…` and `e000c955…`. Read the traces from wherever B1 left them on the remote, and record their hash in the report. If the conductor prefers another way to move data, I will follow it.
2. **Calibration resolution.** With about 80 calibration negatives, the 1% FPR threshold is the largest clean calibration score: zero false positives are allowed. The report will give its Wilson interval and the val-rule threshold side by side, as instructed.
