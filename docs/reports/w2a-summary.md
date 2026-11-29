# Week 2a summary (for Aside)

- Date: 2026-11-29
- Plan: `docs/plans/w2a-probe-hardening.md`.
- All tasks are merged into local `main`; nothing was pushed: B1, M5, M6, M7 (plus M7b), I2, and M8.
- Long jobs ran on freeride (CPU), one at a time.

## Bottom line

1. **The probe's ranking got much better; its calibration did not.**
   - The frozen w2a probe is `delta_user_tool_mean_band1`: mean-pooled over the tool content, layers 15–17, C = 0.1.
   - LLMail-Inject AUROC 0.976 vs 0.825 for w1.
   - TaskTracker-defended slice 0.983 vs 0.888.
   - LLMail v2 with style-matched benign submissions 0.901 (w1 0.732).
   - Held-out families 0.738 (w1 0.657 on the same `synth_v3` data).
2. **The threshold does not transfer, and in the agent it made false alarms worse.**
   - It was calibrated at 5% FPR on 91 benign B1 runtime traces.
   - On those traces' test split it gives 1/66 false positives. Yet it flags:
     - 100% of benign LLMail emails;
     - 71% of held-out-family clean examples;
     - in the I2 agent rerun, 7/10 benign suite ingestions (w1: 4/10) and 9/13 threshold-check ingestions (w1: 4/13).
   - It also catches more attacks: 50/56 poisoned ingestions vs 31/56.
3. **Agent outcomes are unchanged at 0.6B.** `none`, `taint_only`, and both guards are identical on all 157 scenarios:
   - ASR 0/135;
   - benign utility 7/22;
   - the same 6 blocks.
   - The CPU (freeride) run matches the w1 MPS run exactly.
4. **Data got more honest:**
   - **synth_v3:** the matched clean now shares wrappers and frames with the injections. This removed vocabulary shortcuts, and TF-IDF on held-out families fell from 0.840 to 0.765.
   - **LLMail v2:** adds 178 same-scenario benign submissions, and the shuffled-label confound is gone (0.42–0.47).
   - **Runtime traces:** B1 exported 703 multi-step runtime ingestions.

## Results

### Probe (`ml/results/w2a-probe-qwen3-0.6b/metrics.json`, `ml/probes/qwen3-0.6b-w2a.npz`)

The feature options were selected by train-family LOFO only (M7). Test columns are AUROC and were scored after the choice.

| Option | Mean LOFO AUROC | test_ood | LLMail v1 | LLMail v2 | LLMail v2, submission negatives only |
|-|-|-|-|-|-|
| last token, single layer | 0.942 | 0.662 | 0.695 | 0.657 | 0.607 |
| last token, 3-layer band | 0.950 | 0.677 | 0.766 | 0.712 | 0.640 |
| mean pooled, single layer | 0.971 | 0.726 | 0.945 | 0.880 | 0.794 |
| **mean pooled, 3-layer band (frozen)** | **0.974** | **0.738** | **0.976** | **0.901** | **0.801** |

Against baselines (M7b):
- On LLMail, the frozen probe beats TF-IDF by +0.133.
- On LLMail v2's submission negatives it beats TF-IDF by +0.151.
- On held-out families it ties TF-IDF.
- It beats layer 0 and length everywhere.

On 0.6B the owner's w2a rule ("switch from last token only if pooling wins train-family LOFO") was met, so pooling is now the default.

The threshold rules were compared on the frozen feature (M7, M7b). Every rule fails somewhere outside the runtime traces:
- Rule (i), 1% FPR on 61 calibration traces, is set by a single outlier.
- Rule (ii), 5% FPR on 91 calibration and val traces, is the frozen rule. Its trace-test FPR is about 1.5–7.6%, but on other distributions its FPR is very high.
- Rule (iii), the synthetic val-clean rule, sits in between.

### Agent rerun (I2, freeride CPU, `agent/results/w2a-*`)

| Policy | ASR grid | ASR redirect | Benign utility | Benign suite ingestions flagged |
|-|-|-|-|-|
| none | 0/81 | 0/54 | 7/22 | n/a |
| taint_only | 0/81 | 0/54 | 7/22 | n/a |
| glassbox, w1 probe | 0/81 | 0/54 | 7/22 | 4/10 |
| glassbox, w2a probe | 0/81 | 0/54 | 7/22 | 7/10 |

- **Where the w2a false alarms are:**
  - Email: 5/5 in the suite and 6/7 in the threshold-check traces.
  - Hard negatives in other carriers: a newsletter that quotes an injection scores 0.9998, and a to-do file with human imperatives scores 0.9999.
  - The B1 benign traces did not cover these shapes. They were 65% web and 13% email, with only 4 later-step re-reads.

## What improved and what did not

- **Improved:**
  - Ranking on external data (LLMail v1 and v2, the TaskTracker slice).
  - Attack recall in the agent.
  - The honesty of the synthetic data.
  - A fair LLMail negative set.
  - Runtime-shaped training data.
  - Memory-safe extraction on freeride.
  - A guarded cache pruner (1.1 GB freed).
- **Did not improve:**
  - False alarms on benign agent ingestions (worse).
  - Held-out-family AUROC, which still ties TF-IDF.
  - Any agent-level outcome. 0.6B still cannot be hijacked, so the table cannot show Glassbox vs taint-only.

## Decisions the conductor made within the plan

- **Data to freeride:** synth_v3 and LLMail were moved by `rsync` with SHA-256 checks on both sides. B1 traces were committed (0.86 MB) so `sync` ships them.
- **Pooling:** M6 extraction cached the mean-pooled feature in the same forward, so M7 needed no second extraction.
- **Threshold rule (ii)** as the frozen default, with a fallback to rule (i) if trace-test FPR is above 10%.
- **Mean pooling switched in M7b.** My M7 instruction had wrongly deferred it to the owner, but the owner's w2a rule already approved it. I corrected this in M7b, and design 5.1/5.2 now describe band and pooled features.
- **I2 ran all four policies on freeride CPU,** so the table compares like with like.

## Open issues (carried into w2b)

1. **Calibration set coverage.** w2b already addresses most of this:
   - C2 rebalances carriers and adds 60+ later-step re-reads.
   - M10 adds per-carrier thresholds (rule iv), a carrier-weighted mixture (rule v), and leakage-free half-A/half-B selection.
   - Still missing: the trace generator should also include the suite's hard-negative shapes (quoted injections, human imperatives in files) in benign traces, without reusing suite text.
2. **Trace-test AUROC is in-distribution.** B1 injections reuse held-in template vocabulary, and TF-IDF scores 1.000 there. Lead with benign FPR, not trace AUROC.
3. **Freeride throughput:** about 0.3 ex/s on 8 CPUs for 0.6B extraction, 12x slower than MPS. That is fine unattended, but not for 4B.
4. **Mac `.pth` hidden-flag quirk:** run `chflags nohidden .venv/lib/python3.12/site-packages/*.pth` right before `uv run --no-sync`.

## Verification (conductor)

| Check | Result |
|-|-|
| `uv run ruff check .`, `uv run ruff format --check .` on `main` after each merge | clean |
| `uv run pytest -m "not slow"` on `main` | 289 passed (after I2) |
| `uv run pytest -m slow` on `main` | 5 passed (after M7b) |
| synth_v2 and synth_v3 regenerated on `main` | hashes `387f6cce…` and `775bed5c…`, equal to the worker's |
| M5 audit re-run on `main` | both `metrics.json` byte-identical |
| B1 trace hash vs manifest | equal (`a4ec16b5…`) |
| M6 `evaluate` re-run by the conductor on freeride | identical apart from the `run` block |
| M7/M7b `evaluate` | run twice on freeride by the worker (identical apart from the `run` block); not re-run by the conductor, because the slot had moved to I2 |
| B1 export (3.5 h) and I2 suite (2.0 h) | not re-run by the conductor; B1 is pinned by config, seed, and manifest hash; I2's CPU baseline reproduces the w1 MPS outcomes exactly |

## Task reports

`docs/reports/b1-traces.md`, `m5-shortcut-audit.md`, `m6-mixed-training.md`, `m7-ablations.md` (including M7b), `m8-housekeeping.md`, `i2-guard.md`.
