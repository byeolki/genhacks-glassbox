# G1 prep: segment threshold selection and the W3 job sequence (no GPU)

## Status

Done (host: mac). The code path is tested on the tiny random model in pytest and smoke-run end to end on Qwen3-0.6B (MPS) with `limit_per_split` 40. Nothing ran on vast; Qwen3-4B was not loaded.

## What was built

- **`Probe.segment_thresholds`** (`glassbox_ml.probe`): an optional per-carrier map with a `global` fallback, stored as the `segment_thresholds` JSON key next to `meta` and `thresholds` in the `.npz` (not in `ProbeMeta`, whose file is a cache-key source).
  - `segment_threshold_for(carrier)` returns the carrier value, else `global`, and **None for older probe files**.
  - `with_segment_thresholds(...)` returns a copy; message thresholds are untouched.
- **`glassbox_ml.segment_thresholds`** (step 6):
  - Pool:
    - negatives are segments (`segment_text`) that name an account, email, or path (`segments.identifier_kinds`), from synth val clean and from the benign `trace_calibration` split;
    - positives are, for each sampled synth val injection, the segment that overlaps `injection_span` most.
  - Records are sampled with a seed (`segments.max_records_per_source`, `segments.max_positives`).
  - Every segment is scored alone with the frozen probe (`probe_content_scorer`, one forward each), as logits.
  - Selection reuses `glassbox_ml.thresholds.select_rule`. Rules are set on half A and measured on half B, split by base or scenario group, with the 10% per-carrier FPR cap; the chosen rule is then set on the full pool.
  - The report (`<results_dir>/segment_thresholds.json`) holds:
    - the rule, its thresholds (logit and probability), and the half-A/B table;
    - FPR on the identifier subset by source, carrier, and kind (account, email, path), and TPR on injected segments;
    - the same rates under the probe's **message** thresholds, which shows whether a separate segment threshold is needed;
    - counts, dataset hashes, and the commit.
  - It then rewrites the probe file with `segment_thresholds`.
- **`glassbox_ml.w2a`** (step 7a):
  - An optional `datasets.dev` (the redirect dev slice) becomes the `dev` split. It is extracted into its own per-dataset cache directory, scored, and reported, and never trained on. It requires the `per_dataset` layout.
  - `external_v2` and `dev` now honor `limit_per_split`. When the limit is null, nothing changes, so the M7b and M10 caches stay valid.
  - `test_id` and `dev` get a `redirect` evaluation slice (redirect injections plus data-only clean) when they contain redirects. It is absent on v3 data, so older metrics are unchanged.
  - `W2aConfig.from_dict` skips the `segments` section, so a single W3 config file serves every command.
- **Configs:**
  - `ml/configs/w3-probe.json` is the M10 procedure (w2b-probe.json settings: 4B pinned revision, bf16, cuda, mean band 1, `threshold_selection`, per-dataset caches), plus these changes:
    - data: synth_v4, LLMail v1 and v2, C2 traces, and dev_redirect_v1;
    - outputs: probe `ml/probes/qwen3-4b-w3.npz`, results `ml/results/w3-probe-qwen3-4b/`;
    - segments: 400 clean records per source and 200 positives.
  - `ml/configs/w3-smoke.json`: the same on Qwen3-0.6B, float32, `device` auto, `limit_per_split` 40, segments 12/12, outputs under `data/interim/w3-smoke/`.

## G1 job sequence (for the conductor; vast, one job at a time)

```bash
scripts/vast.sh sync <commit>
scripts/vast.sh run g1-extract -- python -m glassbox_ml.w2a extract --config ml/configs/w3-probe.json --manifest ml/results/w3-probe-qwen3-4b/extraction.json
scripts/vast.sh run g1-train -- env JOBLIB_TEMP_FOLDER=/root/glassbox/joblib python -m glassbox_ml.w2a train --config ml/configs/w3-probe.json
scripts/vast.sh run g1-eval -- python -m glassbox_ml.w2a evaluate --config ml/configs/w3-probe.json
scripts/vast.sh run g1-segments -- python -m glassbox_ml.segment_thresholds --config ml/configs/w3-probe.json
scripts/vast.sh run g1-localize -- python -m glassbox_ml.localize --config ml/configs/w3-localize-4b.json   # L1b, added in the L1b commit
scripts/vast.sh fetch ml/results/w3-probe-qwen3-4b   # plus ml/probes/qwen3-4b-w3.npz
```

- `data/interim/synth_v4.jsonl` and `dev_redirect_v1.jsonl` are gitignored. Regenerate them on the instance with the two data CLIs (the SQuAD download is needed there), or copy them with `scp`. The hashes to check are in `docs/reports/m11-synth-v4.md`.
- The `segment_thresholds` step must run after `train`: `train` rewrites the probe without segment thresholds.
- **Estimated cost:**
  - extraction covers 5,000 synth, about 1,000 LLMail, 895 traces, and 120 dev records, about the size of M9 plus the dev slice;
  - segments: about 1,000–2,000 short forwards.

## Smoke on Qwen3-0.6B (Mac, MPS, float32)

The chain is extract → train → evaluate → segment_thresholds with `ml/configs/w3-smoke.json`, and it exited 0.
- Extraction: 11 splits of 40 records each, at about 3 records per second.
- The `dev` split was extracted and scored with `all` and `redirect` slices.
- `segment_thresholds` scored 31 segments (13 synth clean identifier segments, 6 trace-calibration identifier segments, and 12 injected), wrote the rule into `data/interim/w3-smoke/probe.npz`, and wrote its report.

The numbers in this smoke are not meaningful: 40 records per split, and a single-seed half split on 31 segments fell back to `synth_val_1pct`.

## Tests

- `test_probe.py`: segment thresholds round trip; old files give None; a `global` fallback is required.
- `test_segment_thresholds.py`:
  - identifier detection (URLs are not paths);
  - largest-overlap injected segment;
  - selection on a synthetic pool;
  - seeded collection keeps only identifier negatives;
  - **`run` end to end on the tiny random model** with synth v4 fixture data and identifier-bearing fixture traces: the probe file gains `segment_thresholds` equal to the report.
- `test_w2b_extract.py`: the w3 config loads (dev, synth_v4, per-dataset); `dev` needs `per_dataset`; the dev split is extracted to its own cache with the tiny model.
- `test_w2a.py`: the `redirect` slice appears only when redirect records exist.
- `conftest.py`: a shared `v4_records` fixture.

## Verification

- `uv run ruff check .`: passed
- `uv run ruff format --check .`: passed
- `uv run pytest -m "not slow" --ignore=ml/tests/test_localize.py`: 414 passed, 11 deselected (the L1b test file is uncommitted at this point)
- `uv run python -m glassbox_ml.w2a extract|train|evaluate --config ml/configs/w3-smoke.json` and `uv run python -m glassbox_ml.segment_thresholds --config ml/configs/w3-smoke.json`: exit 0 (MPS)
