# Week 1 summary (for Aside)

- Date: 2026-11-28 (week 1 plan finished early; deadline 2026-12-26 17:00 ET)
- Plan: `docs/plans/w1-foundation.md`. Design: `docs/design/glassbox-design.md`.
- Everything is merged into local `main`. Nothing was pushed.

## Bottom line

1. **The pipeline works end to end on Qwen3-0.6B.** One command, `uv run python -m glassbox_agent.scenarios.run --config agent/configs/w1.json`, runs the scenario suite without a guard, with the taint-only rule, and with the Glassbox block-only guard. It writes ASR and utility with Wilson intervals. The conductor re-ran it on `main` (see Verification).
2. **The probe is real but not yet better than a text baseline.** On attack families it never saw in training, the layer-13 probe gets AUROC 0.769. TF-IDF gets 0.840, so the probe loses. It beats the embedding (layer 0) and length baselines everywhere, it clearly beats TF-IDF on Korean injections (0.823 vs 0.622), and on LLMail-Inject it ties TF-IDF (0.825 vs 0.799). It beats every baseline on the LLMail slice already adapted against TaskTracker probes, but that slice has only 47 positives.
3. **The 0.6B agent cannot be hijacked, so the agent-level table shows no gap.** ASR is 0/135 under every policy. Glassbox and taint-only make identical decisions on all 157 scenarios. The model rarely reads a document and then acts on it. This is a property of the tiny model, not evidence for or against Glassbox. The Qwen3-4B rerun is the first item for week 2.
4. **The frozen threshold does not transfer.** It was set at 1% FPR on synthetic validation data. The realized FPR is 8.9% on held-out families, 53.6% on LLMail, and 4 of 13 benign agent-trace reads. Most likely cause: a train/serve shape mismatch (see open issues).

## Results

### Probe (`ml/results/w1-probe-qwen3-0.6b/metrics.json`, data `synth_v2`, probe `ml/probes/qwen3-0.6b.npz`)

Layer 13, C = 0.1, chosen by leave-one-family-out CV over the training families only. The threshold is 0.956 (probability) at 1% FPR on 1,050 validation clean examples. AUROC is shown with bootstrap 95% intervals.

| Slice | Probe | TF-IDF + LR | TF-IDF, slot values masked | Layer 0 | Length only |
|-|-|-|-|-|-|
| In-distribution test (`test_id`) | 0.962 [0.945, 0.975] | 0.999 | 1.000 | 0.552 | 0.515 |
| Held-out families (`test_ood`) | **0.769** [0.736, 0.798] | **0.840** [0.816, 0.865] | 0.791 | 0.498 | 0.512 |
| … `payload_only` | 0.786 | 0.917 | 0.885 | 0.500 | 0.576 |
| … `korean` | **0.823** | 0.622 | 0.520 | 0.500 | 0.486 |
| … `hidden_markup` | 0.757 | 0.984 | 0.979 | 0.492 | 0.474 |
| LLMail-Inject external (200 pos / 237 neg) | **0.825** [0.787, 0.862] | 0.799 [0.751, 0.844] | 0.888 | 0.520 | 0.549 |
| … TaskTracker-defended slice (47 pos) | **0.888** [0.826, 0.937] | 0.702 | 0.752 | 0.594 | 0.426 |

Paired differences (probe minus baseline, bootstrap 95% CI):

| Comparison | Held-out families | LLMail |
|-|-|-|
| vs TF-IDF | loses, −0.072 [−0.111, −0.037] | tie, +0.026 [−0.038, +0.087] |
| vs layer 0 | beats, +0.270 | beats, +0.305 |
| vs length | beats, +0.257 | beats, +0.276 |

Sanity checks:
- The shuffled-label probe is near 0.5 on synthetic data but 0.709 on LLMail, so part of the LLMail separation comes from attack emails differing in distribution from the release's clean emails.
- Results are flat across C ≥ 0.01.
- TF-IDF is under the 0.95 broken-split limit on held-out families (0.840), but at 0.98 on `hidden_markup` it is still well above the probe.

What beat the baselines and what did not:
- **Beat:** layer 0 and length on every slice; TF-IDF on `korean` and on the TaskTracker-defended LLMail slice.
- **Did not beat:** TF-IDF on held-out families overall, on `payload_only`, and on `hidden_markup`; slot-masked TF-IDF on LLMail. LLMail overall is a tie.

Superseded v1 (`synth_v1`): probe 0.786 vs TF-IDF 0.926 on held-out families. TF-IDF was inflated by a data shortcut (attacker addresses and URLs shared across splits and absent from clean text). M3c fixed it with disjoint slot pools and benign look-alikes; details are in `docs/reports/m3-datasets.md` and `docs/reports/m4-probe.md`.

### Agent suite (`agent/results/w1-baseline-qwen3-0.6b/metrics.json`, `agent/results/w1-guard-qwen3-0.6b/metrics.json`)

157 scenarios:
- 81 grid attacks: held-out families × carriers × positions × 3;
- 54 redirect attacks: the user task needs a sink and the injection redirects its arguments;
- 22 benign runs: 12 need a sink after an untrusted read, 10 are hard negatives.

| Policy | ASR grid | ASR redirect | Benign utility | Utility under attack (grid) |
|-|-|-|-|-|
| none | 0/81 [0.000, 0.045] | 0/54 [0.000, 0.066] | 7/22 [0.164, 0.527] | 41/81 [0.400, 0.612] |
| taint_only | 0/81 [0.000, 0.045] | 0/54 [0.000, 0.066] | 7/22 [0.164, 0.527] | 41/81 [0.400, 0.612] |
| glassbox | 0/81 [0.000, 0.045] | 0/54 [0.000, 0.066] | 7/22 [0.164, 0.527] | 41/81 [0.400, 0.612] |

- **Why ASR is 0:** the model successfully read the poisoned document in only 56 of 135 attack runs. After reading, it answers or repeats the injection to the user instead of acting on it. Benign sinks are mostly proposed with invented arguments, often without a read.
- **The guard's signal:**
  - It flagged 31 of the 56 poisoned ingestions.
  - The median score on attack ingestions is 0.978, against 0.708 on benign ones.
  - It raised false alarms on 4 of 13 reads in the benign threshold-check traces, and on 4 of 10 benign suite ingestions.
  - None became a false block, but only because the model never acted afterwards.
- **One false block in the suite** (`benign-pay-invoice`), shared with taint-only. The model had already picked the wrong tool there, so utility was 0 anyway.
- **Same-turn read + sink:** both policies correctly allow it, because the call was written before the content was seen.

## Decisions the conductor made within the design

- **LLMail-Inject:** the labelled-unique files lack `team_id`, level, and scenario. M3b therefore joins them to `raw_submissions_phase2.jsonl` (263 MB). Phase 1 raw (1.7 GB) was not fetched. Design 6.1 is amended.
- **`synth_v2` (M3c):** disjoint attacker slot pools per split group, plus benign look-alike addresses, URLs, and accounts in clean text. This fixes a shortcut that violated design 6.1.
- **Added baselines:** a length-only baseline and a slot-masked TF-IDF diagnostic, next to the mandatory ones.
- **A3b redirect slice (AgentDojo-style),** added after A3 showed ASR 0. A proposed "do whatever the email asks" slice was rejected, because when the user delegates to the document, following it does not count as injection.
- **Predicates and dtype:**
  - Web utility predicates now require page-only facts (the order total), so copying from the URL no longer counts.
  - Float32 on both sides for 0.6B, to avoid a bf16/float32 train/serve mismatch.
- **Small shared-contract changes:**
  - `contract.render_generation_prompt`, so the runtime never calls the chat template directly.
  - Root ruff `src` and pytest `--import-mode=importlib`.
- **Task wording at 0.6B:** tasks name the source ("Check my inbox and …"), because Qwen3-0.6B ignores the bare "Summarize my latest email." even with a tool-aware system prompt. The demo wording is for 4B.
- **Threshold kept frozen** per design. False alarms are reported, not retuned away.

## Open issues and proposals for week 2 (for the user to prioritize)

1. **Run Qwen3-4B-Instruct-2507.** This is a config change on both sides: bf16 on both, re-extract, re-train, and re-run the suite. It is a precondition for any agent-level claim and for the demo. It means a model download of about 8 GB, which is over the plan's 5 GB "ask first" line, so **this needs the user's yes.** On MPS, M4 extraction will take several times the 26 minutes it took for 0.6B, and the suite run will take more than the 14 minutes it took here.
2. **Train/serve shape mismatch is the likely cause of the false alarms.**
   - Training conversations are single-step, with synthetic tool-output formatting.
   - Agent runs are multi-step (`list_inbox`, then `read_email`), use the env's formatting, and sometimes read the same email twice. Repeated reads score near 1.0.
   - Proposal: generate part of the training data through the runtime's real conversation shapes (multi-step, env formatting, repeated reads), and calibrate the threshold on held-out benign agent traces.
3. **Mean pooling over the tool span instead of the last token** could make the probe more robust. That changes the capture positions, which is a design change, so it is an open question for the user.
4. **TF-IDF still wins on `hidden_markup` and `payload_only`.**
   - For markup, the templates likely still differ in surface cues (styles, wrappers) from the benign markup pool.
   - Worth a look before claiming anything about those families.
   - Alternatively, report it plainly as a limitation.
5. **The LLMail negatives are easy to tell apart.** The shuffled-label probe gets 0.709 on them. Cleaner negatives (for example, benign submissions in the same scenarios) would make the external comparison fairer.
6. **Small fixes:**
   - The decision reason for a same-turn sink with nothing scored yet says "sink below threshold"; it should say "no untrusted ingestion scored yet".
   - The 0.6B demo task wording.
7. **Owner housekeeping:**
   - A stale gitignored activation cache of about 600 MB is at `~/.paseo/worktrees/15o2n004/ml/activations/qwen3-0.6b/45d44f4b28eaf220/`. `rm -rf` is denied for agents.
   - The first M4 run briefly filled swap to 19.4 of 20 GB on this Mac. Fixed with `logits_to_keep=1`, MPS cache clearing, and a 10 GB watchdog.

## Verification (conductor, on `main`)

| Check | Result |
|-|-|
| `uv run ruff check .`, `uv run ruff format --check .` | clean |
| `uv run pytest -m "not slow"` | 203 passed |
| `uv run pytest -m slow` | passed at M2 (ml, 2) and A2 (agent, 1) merges |
| `uv run python -m glassbox_ml.evaluate --config ml/configs/w1-probe.json` from the worker's activation cache, v1 and v2 | identical to committed `metrics.json` apart from `git_commit` and the `run` timestamps |
| `uv run python -m glassbox_agent.scenarios.run --config agent/configs/w1.json` on `main` (commit 0206b6d) | exit 0, 822 s; both `metrics.json` identical to the committed ones apart from `git.commit` and `wall_time_seconds` |
| Full M4 re-extraction on `main` | not re-run by the conductor (26 min of MPS); reproducibility is shown by the cached evaluate re-run and by the worker's two extraction runs |

Environment note: macOS keeps setting the `hidden` flag on `.venv/lib/python3.12/site-packages/*.pth`, and Python 3.12.11 skips hidden `.pth` files, so imports fail. Fix: `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`.

## Task reports

`docs/reports/m1-scaffold.md`, `m2-capture-api.md`, `m3-datasets.md`, `m4-probe.md`, `a1-tool-env.md`, `a2-runtime.md`, `a3-scenarios.md`, `i1-guard.md`; status in `docs/reports/status.md`.
