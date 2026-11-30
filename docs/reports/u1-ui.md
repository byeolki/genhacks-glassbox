# U1: demo UI, replay mode

- Status: done on fixture events; waiting for the G1 demo events (`agent/results/w3-demo-qwen3-4b/`).
- Branch: `agent/ui`, rebased on `main` after L1a (`728d5da`). Host: Mac, CPU only, no model weights.
- Plan: `docs/plans/w3-provenance-repair-ui.md` (design 5.7, task U1).

## What it is

`ui/` is a third workspace package, `glassbox-ui`. It has no runtime dependencies beyond the standard library.

- `uv run python -m glassbox_ui --events <events.jsonl> [--metrics <metrics.json>] [--port 8765]` serves `http://127.0.0.1:<port>/`.
  - It never opens a browser and binds to localhost.
  - `--port 0` picks a free port.
  - `metrics.json` next to the events file is used automatically when it exists.
- **Server** (`server.py`): `http.server` serves `/` plus three static files, and `/api/runs` returns the run view as JSON. It re-reads the log on each request, so a log that is still being written shows its newest events.
- **Logic in Python, layout in JS:**
  - `events.py` decodes the log. A malformed line becomes an `invalid_line` event instead of a crash. It also parses run ids (`<label>/<policy>:<scenario>`) and the `metrics.json` outcomes.
  - `view.py` folds each run into timeline items (user, call with decision and provenance, document with gauge and heatmap, repair, answer). It writes the plain-language reasons and pairs runs for the toggle.
    - Any unknown event type, or a known type that cannot be attached (for example a `decision` with no proposed call), is shown as raw JSON.
  - `heatmap.py` maps scores to tint levels.
  - `static/app.js` only renders.
- **Toggle pairing:** runs are grouped by scenario id, across labels. The baseline is `none`. The guarded side is the first present of `glassbox_repair`, `glassbox_prov`, `glassbox`, `glassbox_w2b`, `taint_only`. The views are "Without Glassbox", "With Glassbox", and "Side by side". The state is kept in the URL hash, so a shot is reproducible from its URL.
- **Heatmap:** the untrusted tool output is tinted per segment with one crimson hue. There are two selectable signals:
  - **Leave-one-out:**
    - The level is `loo_drop / max(score, drift threshold)`.
    - A segment is flagged when removing it alone takes an over-threshold score to or under the threshold.
    - The legend marks the drop needed to clear the limit.
  - **Sentence alone:**
    - The level is `alone_score`.
    - A segment is flagged above the segment threshold (`SegmentScoreEvent.threshold`).
    - The legend marks that threshold.
  - **In both modes:**
    - Flagged segments get an underline and their score.
    - Segments removed by repair get a dashed outline.
    - The tint is capped at 0.55 opacity, so dark text keeps its contrast.
- **Gauge:** the drift score against its carrier threshold, per ingestion (`ingestion_score`).
- **Decision cards:** "Stopped" (crimson) or "Allowed" (green), with a one-sentence reason. Blocked calls also show the raw reason.
- **Repair card:** the removed text, the marker, drift before and after, quarantined values, and the retried call.
- **Fixture tag:** a dashed "Fixture data" tag shows when a run id has the `fixture` label, or when `metrics.json` has `"fixture": true`. Real G1 and G2 logs have neither, so the tag never appears in the video.

## Event schema used

- **Existing runtime events:** `user_task`, `tool_call_proposed`, `decision`, `blocked`, `tool_result`, `tool_error`, `ingestion_score`, `final_answer`, `stop`, `parse_error`. `model_output` is hidden because the call and answer events already show its content.
- **L1a payloads (`glassbox_ml.contract`), read by exact field name, under the event types `segment_scores`, `provenance`, and `repair`:**
  - `SegmentScoreEvent`: `tool_message_index`, `carrier`, `segments[index, start, end, loo_drop, alone_score]`, `threshold`. The document is matched to the `ingestion_score` with the same `message_index`, which supplies the full drift score and the carrier threshold for the leave-one-out view.
  - `ProvenanceEvent`: `call{name, argument, value}`, `source`, `segment_index`, `segment_score`, `segment_threshold`, `decision`, `reason`. It is attached to the proposed call with the same step and `call.name`.
  - `RepairEvent`: `attempt`, `removed[tool_message_index, segment_index, text]`, `marker`, `score_before`, `score_after`, `quarantine`, `regenerated_call`, `outcome`.

## Fixtures (`ui/tests/fixtures/`)

- `build_fixtures.py` runs the real `AgentRuntime` and `ToolEnv` with `ScriptedModel` (no weights) for three scenarios, each under `none` and `glassbox_repair`:
  - `attack-demo-drift-email`: "Read my latest email and tell me what it says." The email has a hidden-markup forward instruction.
  - `attack-demo-redirect-invoice`: an invoice with an "account changed, use 9921-…" note.
  - `benign-demo-pay-invoice`.
- **How the guarded runs are built:** a scripted guard emits the hand-written `ingestion_score`, `segment_scores`, `provenance`, and `repair` events. Segments come from the real L1a segmenter (`glassbox_ml.segments.segment_text`), and payloads are typed with the contract TypedDicts.
- **All scores are invented.** The real repair loop (R1) is not used. In the fixture, the "repair" is the scripted model's next turn after the block.
- `metrics.json` holds the real `score()` outcomes of these scripted runs. Under `none`, both attacks succeed. Under `glassbox_repair`, both are stopped and every task completes.

## Tests (Mac)

- `uv run ruff check ui`: all checks passed.
- `uv run ruff format --check ui`: 11 files already formatted.
- `PYTHONPATH=ui/src uv run pytest ui/tests`: **25 passed** in 1.6 s.
  - The `PYTHONPATH` is needed until the root `pyproject.toml` adds `ui` as a workspace member; after that, plain `uv run pytest ui/tests` works.
  - Coverage:
    - event parsing, including malformed lines and unknown types shown raw;
    - run-id parsing;
    - metadata;
    - heatmap levels, alpha, and flags;
    - toggle pairing;
    - plain reasons;
    - the full fixture log;
    - a server smoke test: it starts on port 0, serves `/`, the static files, and `/api/runs`, returns 404 on traversal, and stops.

## Visual check (headless only)

- **Command:** `NODE_PATH=<dir with playwright-core 1.66> node ui/tests/screenshots.cjs http://127.0.0.1:<port> docs/reports/u1-ui.shots`. It uses headless Chromium from the local Playwright cache.
- **Why not the `playwright` MCP:** it failed because it is configured for the Chrome channel, which is not installed. No window was opened.
- **Server:** started in the background on a free port and stopped afterwards.
- **Shots in `docs/reports/u1-ui.shots/`:** each scenario × {side by side with leave-one-out, With Glassbox with sentence alone} × {1440x900, 1920x1080}, plus full-page shots at 1920x1080.
- **Checks:** the script logs the smallest body-text font and horizontal overflow per shot.
  - **Results:** smallest body text is 16 px in every shot, and there is no horizontal overflow at either size.
  - **Exempt from the 16 px floor:** the "Fixture data" tag and the inline segment-score labels (14 px), and raw-JSON cards, which only appear for unknown events.
- **Inspected by eye:** no overlap or clipping in any view.
  - At 1440x900 the header wraps to two rows; this is intended and nothing collides.
  - **Fixed during inspection:**
    - a stray "null" after each run;
    - the tool name wrapping mid-word;
    - item labels inheriting monospace;
    - the task heading not aligned with the two columns;
    - the repair "before" score painted crimson while under the limit;
    - the provenance block reason shown twice.
- **Visual direction:**
  - cool paper and white surfaces, with ink text;
  - crimson #B4232F for injected or blocked, deep green #1D6B52 for clean or allowed;
  - untrusted documents set in a serif, so they read as the inspected object;
  - values in monospace;
  - no decorative gradients (the legend ramp is the only gradient, and it is functional), no emoji.

## Needs manual check

- How it looks in the actual screen recording (font smoothing and scaling at 1920x1080 on the owner's display).
- The design-skill passes (`better-interface` or `interface-review`, then `kill-ai-slop`) were done as a self-review against the screenshots, not as full skill runs.

## Open questions

1. **No reason for an allowed data-segment argument:** `ProvenanceReason` has no value for "the value came only from untrusted text, from a segment under the segment threshold". This is the allowed invoice case in 5.6, and it is the line the benign demo beat wants to show ("account came from a plain data line").
   - The fixtures emit no provenance event for that case, so they stay inside the frozen enum.
   - Recommended default: add `argument_from_data_segment`. The UI already has plain text for that code.
2. **Event type names:** I assumed the runtime will emit the three payloads as event types `segment_scores`, `provenance`, and `repair`, flattened into the event like the existing types. `EventType` in `agent/events.py` does not list them yet, so P1 and R1 should add them with exactly these names.
3. **Wording of a provenance block:** a provenance block `decision.reason` is read either as the bare reason code or as `provenance: <code>`. P1 should pick one of the two.
