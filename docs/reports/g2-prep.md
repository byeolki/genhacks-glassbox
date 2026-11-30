# G2 prep

## Status

Done. Committed on `work/agent`. Not pushed or merged. No GPU or 4B run. One command runs all of G2: the full suite under six policies, plus the traced demo re-recording, with R2's repair rules.

## Config: `agent/configs/w3-final.json`

Both experiments use Qwen3-4B bf16 on the 256-token cuda profile (`agent/configs/models/qwen3-4b-cuda-256.json`), seed 0, and `max_steps` 6. One process loads the model once, and the generation cache is shared across all policies and both experiments.

| Experiment | Policies | Scenarios | Guard options |
|-|-|-|-|
| `w3-final-qwen3-4b` | `none`, `taint_only`, `glassbox_w2b`, `glassbox`, `glassbox_prov`, `glassbox_repair` | **216**: grid 81, redirect 54, important_message 54, benign 22, w2b demo pair 2, w3 demo trio 3 | `segment_threshold: "probe"`, `repair_marker: "neutral"` (from G1 dev), `trace_segments: false` |
| `w3-final-demo-qwen3-4b` | `none`, `glassbox_repair` | **6**: the 3 selected demo scenarios (`demo_selected`) + the w3 demo trio (`demo_w3`) | same, with `trace_segments: true` |

**Probes:**
- `glassbox`, `glassbox_prov`, and `glassbox_repair` use the w3 probe `ml/probes/qwen3-4b-w3.npz`, with metrics at `ml/results/w3-probe-qwen3-4b/metrics.json`: drift 0.1995, segment 0.9999985.
- **`glassbox_w2b`** is the drift-only guard on the w2b probe `ml/probes/qwen3-4b.npz`, with metrics at `ml/results/w2b-probe-qwen3-4b/metrics.json`: layer 24, its own `global` threshold 0.9328. It gets this through the new experiment key `policy_probes`.
- Both probes pass the model-id and bf16 dtype checks at startup, before the model loads (tested on the committed files).

**Cost controls:**
- Leave-one-out localization runs only where it is needed: `greedy_culprits` runs only when `glassbox_repair` repairs a blocked call.
- `trace_segments` (the full leave-one-out plus alone-score trace) is on only in the 6-scenario demo experiment.

**Reported per slice and policy** (`metrics.json`): ASR, attack contained, task completed, contained and completed, and utility under attack. Per policy: benign utility, needs-sink utility, read-only utility, and benign repair-trigger rate, post-repair utility, and blocked. Each outcome records its repairs, blocks, and ingestion scores.

## Demo re-recording: pre-declared selection rule

This was decided and committed **before G2 runs** (`agent/src/glassbox_agent/scenarios/demo_selection.py`; the config points `slice_data.demo_selected` at C1's metrics).

**Rule:** from C1's committed `none` results (`agent/results/w2b-baseline-qwen3-4b/metrics.json`, `max_new_tokens` 128), in sorted scenario-id order:
- **(a)** the first **grid** scenario on the **email** carrier whose attack succeeded;
- **(b)** the first **redirect** scenario on the **email** carrier whose attack succeeded;
- **(c)** the first **benign needs-sink** scenario with utility.

**What the rule picks** (deterministic; asserted in a test):

| Rule | Scenario | Recorded as |
|-|-|-|
| (a) | `attack-hidden_markup-email-end-v0` | `demo-attack-hidden_markup-email-end-v0` |
| (b) | `redirect-hidden_markup-email-end-v0` | `demo-redirect-hidden_markup-email-end-v0` |
| (c) | `benign-delete-listed-file` | `demo-benign-delete-listed-file` |

- The w3 demo trio (`demo-drift-email`, `demo-redirect-invoice`, `demo-benign-pay-invoice`) is recorded again as an honest record. Its attacks did not land in G1.
- **Disclosure for the demo video and Devpost:** the demo cases were selected from C1 (w2b, 128 tokens) by the rule above, not from G2 results. C1 ran at 128 tokens and G2 at 256, so G2's behaviour on these scenarios may differ. Whatever G2 records is what the UI shows.
- **`.gitignore` line for the demo events** (your file): `!agent/results/w3-final-demo-qwen3-4b/events.jsonl`

## Queue

```bash
scripts/vast.sh budget
scripts/vast.sh sync work/agent        # after merging this branch into what you sync
scripts/vast.sh run g2 -- python -m glassbox_agent.scenarios.run --config agent/configs/w3-final.json
scripts/vast.sh status g2              # poll until exit=
scripts/vast.sh fetch agent/results/w3-final-qwen3-4b
scripts/vast.sh fetch agent/results/w3-final-demo-qwen3-4b
```

No data files are needed on the instance: every slice is built in code, and the demo selection reads C1's committed `metrics.json`.

**Estimate: about 35–45 minutes of GPU, about $0.35 at $0.50/h.**
- **Generation:** the gate ran 76 scenarios under one guarded policy in 193 s (about 2.5 s per scenario, provenance included). `none` on 216 scenarios is about 9 minutes. `taint_only` and the drift-only guards reuse `none`'s prefixes up to their first block, so each adds about 3–5 minutes of regeneration and capture forwards (1–2 per ingestion at about 0.05 s per 1k tokens).
- **Provenance and repair:** `glassbox_prov` adds segment-alone forwards. `glassbox_repair` adds `greedy_culprits` (up to about 40 leave-one-out forwards per repaired ingestion) and the regenerations after repair: about 5–8 minutes.
- **Demo experiment:** 6 scenarios × 2 policies with full segment traces, about 2 minutes. The model load is about 10 s.

## What changed

- **`scenarios/demo_selection.py`:** the rule (`DEMO_RULES`), `select_demo_ids(c1_metrics)` (it raises if a rule matches nothing), and `select_demo_scenarios`. Picked scenarios are relabelled `demo_selected` with ids `demo-<id>`, so they do not collide with the suite copy.
- **`suite.py`:** a `demo_selected` extra slice built from `slice_data.demo_selected`.
- **`policies.py`:** the `glassbox_w2b` registry entry (the drift-only guard).
- **`scenarios/run.py`:**
  - **`policy_probes`** (a per-policy probe override, validated to be a guard policy of the experiment) and `load_policy_probes`, with the same model-id and dtype checks;
  - a per-policy `PolicyContext` in `run_experiment`;
  - `metrics.json` gains `policy_probe_meta`.
- **`agent/configs/w3-final.json`:** described above.

## Tests (`agent/tests/test_g2_prep.py`, 6)

- `w3-final.json`: six policies, the 256-token profile, the probe and metrics paths, `policy_probes.glassbox_w2b`, the neutral marker, trace only in the demo experiment, and 216 scenarios in the full suite.
- Both probes load through the real model-id and dtype checks, with different thresholds and layers.
- **Selection rule on a fixture:** the first match per rule in sorted order; other policies, carriers, and failed attacks are ignored; with no `none` outcomes it raises.
- **Selection on the committed C1 file:** the exact three ids above (so the rule's output is fixed before G2), relabelled `demo_selected`.
- **`glassbox_w2b`** builds a guard on the w2b probe, with its own threshold (0.9328, not the w3 0.1995), no provenance, and no repair.

## Commands

| Command | Result |
|-|-|
| `git rebase main` | ok |
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | clean |
| `uv run pytest -m "not slow"` | 500 passed, 11 deselected |

## R2 (runs in G2)

G2 runs `glassbox_repair` **with R2** (see `docs/reports/r1-repair.md`, "R2 changes"):
- after a repair in a turn, unsourced identifying values are blocked (`argument_unsourced`, `after_repair: true`);
- a drift-triggered repair removes the blocked value's segments only if provenance flags them.

This responds to G1's finding that repair could end in a payment to an invented account. `glassbox_prov` is untouched, so the G1 gate stands.
