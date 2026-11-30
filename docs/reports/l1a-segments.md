# L1a: segmenter, segment scores, and frozen event schema

## Status

Done (host: mac; no GPU, no model downloads). This is the shared API that P1, R1, and U1 build on.

## What was built

- **`glassbox_ml.segments`** (new):
  - `segment_text(text) -> list[Segment]` (frozen `Segment`: `index`, `start`, `end`, `text`).
    - Visible text splits at sentence ends (`.`, `!`, `?` followed by whitespace) and at newlines.
    - These are each **one atomic segment**: HTML comments, hidden HTML elements (`display:none`, `font-size:0`, `opacity:0`, `visibility:hidden`, `hidden`, `aria-hidden`, white font), `<meta>` tags, markdown comments, and every wrapper kind in synth_v3's `MARKUP_WRAPPERS`, including zero-width-space and word-joiner framing.
    - **Cap of 40:** the shortest adjacent pair of visible segments is merged first, so hidden blocks stay separate as long as possible.
    - Only whitespace lies between segments, so the gaps and segments together reproduce the text exactly (tested).
  - `score_segments(score_content, text, segments)` and `greedy_removal(...)` are the model-free core. They take any content scorer, so the logic is tested with fake probes.
  - `segment_scores(probe, model, tokenizer, messages, tools, tool_message_index, segments=None) -> list[SegmentScore]` (`segment`, `loo_drop`, `alone_score`):
    - `loo_drop` is the full score minus the score with the segment removed;
    - `alone_score` is the probe on the conversation where that tool message's content is just the segment.
    - Every capture goes through `glassbox_ml.probe.capture_for_probe`, so last-token and `mean_band` probes both work.
    - Only that tool message changes (`replace_tool_content`); every other message is the same object.
    - Cost: `2n + 1` forwards for `n` segments.
  - `greedy_culprits(..., threshold, max_segments=3)`: removes the top leave-one-out segment, rescores, and repeats until the score is at or under the threshold, at most 3 times. It returns segment indices in removal order.
  - `normalize_identifier(kind, value)` implements the design 5.6 normalizers in one place:
    - email: trimmed and lowercased;
    - account: digits only;
    - path: lowercased, leading `./` and trailing `/` stripped.
  - `find_value_segments(segments, normalized_value, normalize)` returns the segments whose normalized text contains the value. For example, `7391 0054 2286` in the text matches the argument `7391-0054-2286`.
  - If removing a segment would leave the content empty, the scorer uses `[no content]`, because the chat template and the capture need non-blank content.
- **Frozen event schema in `glassbox_ml.contract`:** TypedDicts `SegmentScoreEvent` (with `SegmentScoreEntry`), `ProvenanceEvent` (with `ProvenanceCall`), and `RepairEvent` (with `RemovedSegment`), with the field names and literal values from the L1a task.
  - **Note:** `contract.py` bytes are part of the feature-cache key (`CAPTURE_SOURCES`), so this change **invalidates every existing feature cache by design**: 0.6B w1/w2a on freeride and the Mac, and the 4B cache on vast. L1a needs no cached features. Re-running any of those experiments re-extracts.
- `ml/README.md`: a short section with an example.

## Tests (`ml/tests/test_segments.py`, 32 tests)

- exact coverage on an email, a web page with an HTML comment, a hidden span, and a meta tag, and a file;
- sentence and line splitting;
- every `MARKUP_WRAPPERS` kind is one segment;
- the 40-segment cap keeps hidden blocks and still covers the text;
- `score_segments` values with a fake scorer;
- `greedy_removal` stops at the threshold and after 3;
- `replace_tool_content` changes only the scored message;
- `segment_scores` on the tiny random Qwen3 with a real `mean` probe, where `alone_score` and `loo_drop` equal direct `capture_for_probe` scores;
- every normalizer kind, and rejection of an unknown kind;
- `find_value_segments` across formatting and letter case.

## Commands

| Command | Result |
|-|-|
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | clean |
| `uv run pytest -m "not slow"` | 377 passed, 11 deselected |
