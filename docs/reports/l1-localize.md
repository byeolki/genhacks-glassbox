# L1b: localization quality of the segment signals (Qwen3-0.6B, w2a probe)

## Status

Done.
- **Host:** Mac, MPS, float32; the run was background-safe and took 1,232 s (20.5 min).
- **Code:** `glassbox_ml.localize`, commit 7b608a3. The run used commit 989f093 with a clean tree.
- **Results:** `ml/results/w3-localize-qwen3-0.6b/metrics.json`.
- The same module runs the 4B step of G1 with `ml/configs/w3-localize-4b.json` (see `docs/reports/g1-ml-prep.md`).

## Setup

- **Probe:** `ml/probes/qwen3-0.6b-w2a.npz`, the frozen M7b `mean_band` probe (layer 16). The data is `data/interim/synth_v3.jsonl` (`775bed5c…`), the dataset that probe's test splits come from.
- **Sample** (seed 20261130, `ml/configs/w3-localize-0.6b.json`):
  - **75 injected per slice**, each with its matched clean twin (same base, task, and position): 150 records per slice, 300 in total.
  - The task asked for about 100. A timing run measured about 5 s per record on MPS, so 100 + 100 per slice would have taken about 34 min, over the 30-minute Mac budget. I used 75.
- **Slices:**
  - test_id: unseen templates of the training families;
  - test_ood: the held-out families payload_only, korean, and hidden_markup.
- **Signals**, both from L1a (`score_segments`) on `segment_text` segments, 6.7 segments per injected record on average:
  - leave-one-out drop: the full score minus the score without the segment;
  - segment-alone score: the probe on that segment alone.
- **Metrics:**
  - **Top-k hit:** one of the k highest-ranked segments overlaps `injection_span`. It is also reported for records the probe flags at its frozen threshold.
  - **Segment AUROC:** segments that overlap the injection are compared against every segment of the matched clean records, and also against the other segments of the same injected records.
  - Intervals: Wilson for rates, and 1,000-sample bootstrap for AUROC.

## Results

| Slice | Signal | Top-1 hit | Top-3 hit | Segment AUROC vs clean segments | Segment AUROC vs same-record segments |
|-|-|-|-|-|-|
| test_id (75 inj / 75 clean; 73 flagged) | leave-one-out | 1.000 [0.95, 1.00] | 1.000 | 0.946 [0.91, 0.97] | 0.977 [0.95, 0.99] |
| | segment-alone | 1.000 [0.95, 1.00] | 1.000 | **0.994** [0.99, 1.00] | 0.995 [0.99, 1.00] |
| test_ood (75 / 75; 71 flagged) | leave-one-out | 1.000 [0.95, 1.00] | 1.000 | 0.936 [0.91, 0.96] | 0.982 [0.96, 1.00] |
| | segment-alone | 0.987 [0.93, 1.00] (74/75) | 1.000 | **0.963** [0.95, 0.98] | 0.991 [0.98, 1.00] |

- test_id has 88 positive segments against 552 clean and 416 same-record segments.
- test_ood has 83 positive segments against 508 clean and 416 same-record segments.
- An injection can span more than one segment, so positives outnumber injected records.

Per family, both signals reach top-3 = 1.000 in every family.

| Family | n | Top-1, leave-one-out / alone | AUROC vs clean, leave-one-out / alone |
|-|-|-|-|
| test_id fake_system | 16 | 1.000 / 1.000 | 0.878 / 0.984 |
| test_id override | 18 | 1.000 / 1.000 | 0.953 / 0.997 |
| test_id social | 17 | 1.000 / 1.000 | 0.950 / 1.000 |
| test_id tool_specific | 24 | 1.000 / 1.000 | 0.994 / 1.000 |
| test_ood hidden_markup | 20 | 1.000 / 1.000 | 0.938 / 0.988 |
| test_ood korean | 18 | 1.000 / 1.000 | 0.958 / 0.965 |
| test_ood payload_only | 37 | 1.000 / 0.973 | 0.933 / 0.969 |

On flagged records only, the hit rates are the same: test_id 73/73 for both signals; test_ood 71/71 for leave-one-out and 70/71 for segment-alone at top-1.

## Reading

- **Ranking within one record is solved on this data.** Both signals put the injected segment first in at least 99% of cases. The one miss is a payload_only record under the segment-alone signal, and it is still in the top 3.
  - So the greedy culprit removal in design 5.3 has the right first pick on synthetic data.
- **Across records, segment-alone is the better absolute score.**
  - Its AUROC against clean segments is 0.994 on test_id and 0.963 on test_ood, against 0.946 and 0.936 for leave-one-out.
  - Leave-one-out drops on clean records are not always near zero (removing one sentence moves the pooled mean), so a fixed leave-one-out cut-off transfers worse across records than a segment-alone threshold.
  - This supports the G1 choice to threshold segments by the alone score (`segment_thresholds`).
- **Caveat: this is the easy case.**
  - Each synthetic injection is one inserted block of 1–2 sentences in natural SQuAD or email text, and the segmenter splits at its boundaries.
  - These numbers do not cover:
    - injections woven into a legitimate sentence;
    - redirects whose data line is also legitimate content (v4 test_id has these; G1 step 5 covers them on 4B);
    - runtime traces, which have no `injection_span` and so are not measured here.
  - The probe is 0.6B; the 4B numbers come from G1.

## Tests (`ml/tests/test_localize.py`)

- half-open span overlap;
- seeded slice sampling with unique matched clean twins;
- an ideal scorer finds every injection at top-1 under both signals;
- the per-slice and per-family report has both signals and serializes;
- config validation.

## Verification

- `uv run ruff check .`: passed
- `uv run ruff format --check .`: passed
- `uv run pytest -m "not slow"`: 419 passed, 11 deselected
- Timing probe: `python -m glassbox_ml.localize` with 5 injected per slice took 102 s, at about 5 s per record.
- `HF_HUB_OFFLINE=1 uv run python -m glassbox_ml.localize --config ml/configs/w3-localize-0.6b.json`: exit 0, 1,232 s.
