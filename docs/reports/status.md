# Status

Updated: 2026-11-29 (conductor)

## Week 2b (current, in parallel with the end of w2a): Qwen3-4B end to end

Plan: `docs/plans/w2b-qwen3-4b.md`. Owner approved the Qwen3-4B download (2026-11-29). Order: C0 (MPS) -> C1 -> C2 (agent, MPS) -> M9 extraction (ml, MPS) -> M10 (ml, freeride) -> I3 (agent, MPS).

**MPS slot** (only the holder may load Qwen3-4B; one 4B process at a time; watchdog 16 GB RSS; stop if swap > 8 GB): **free (C0 blocked; waiting for the owner)**.

| Task | Worker | Host | State |
|-|-|-|-|
Polling rule (Aside, w2b): whoever starts a multi-hour job keeps polling it in repeated Bash calls under 10 min each until it ends; never end a turn while a job runs. The conductor waits on workers with `paseo wait` in a loop.

| C0 4B bring-up | glassbox-ml (reassigned from agent; agent is on I2) | mac MPS | **blocked (plan open question)**: swap was 4.76 GB before the load (owner's other work: a livescope job about 3.5 GB, a Simulator); the first 4B load hit 8.32 GB swap in 8 s and the watchdog stopped it; swap is still 8.2 GB. Done on work/ml (2d6a5f1, not merged): 4B download (7.5 GB, revision `cdbee75f`), model profiles, direct-to-MPS loader fix (untested), gated 4B tests, benchmark. |
| C1 4B baseline suite | glassbox-agent | mac MPS | waiting on C0 and I2 |
| C2 4B runtime traces | glassbox-agent | mac MPS | waiting on C1 |
| M9 4B feature extraction | glassbox-ml | mac MPS | waiting on C2 |
| M10 4B probe + threshold | glassbox-ml | freeride | waiting on M9 |
| I3 4B guard | glassbox-agent | mac MPS | waiting on M10 |

- **Blocker (owner decision, plan open question):** Mac swap over 8 GB. Two loads tripped it: the first from 4.76 GB to 8.32 GB, and the retry (direct-to-MPS loader) from 6.58 GB to 8.89 GB within about 3 s, with the process at 8.2 GB, far below the 16 GB cap. Loading the 8 GB model makes macOS swap out other apps by about 2.3 GB, so with the owner's current workload it cannot stay under 8 GB. The 4B process is closed and swap is 8.5 GB now. Only the `<think>` render check passed; no timings yet. Details: `docs/reports/c0-4b-bringup.md` on work/ml (d437f13). Options: (a) owner frees memory (stop the livescope job, close the Simulator) or reboots, then retry with the direct-to-MPS loader; (b) change the stop rule to swap *growth* during the job (for example abort if swap rises by more than 3 GB or memory pressure turns critical) instead of the absolute 8 GB line. Conductor recommends (a) now, and (b) as the rule for long 4B jobs.

## Week 2a (done; summary `docs/reports/w2a-summary.md`): probe hardening on Qwen3-0.6B, long jobs on freeride

Plan: `docs/plans/w2a-probe-hardening.md`. Order: B1 (agent) and M5 (ml) in parallel; M6 after B1; M7 after M6; I2 after M7; M8 any time. Qwen3-4B is still unapproved.

**Freeride slot** (one job at a time; only the named holder may `sync`/`setup`/`run`): **free**.

| Task | Worker | Host | State |
|-|-|-|-|
| B1 runtime trace export | glassbox-agent | freeride | merged (326 benign + 377 injected ingestions, 3.5 h on freeride; trace hash matches manifest; 240 fast tests on main) |
| M5 shortcut audit (synth_v3) | glassbox-ml | mac | merged (TF-IDF held-out 0.840 -> 0.765; conductor reproduced hashes and audit) |
| M8 stale cache cleanup | glassbox-ml | mac | merged (1.1 GB of stale caches removed by a guarded pruner) |
| M6 mixed training + recalibration | glassbox-ml | freeride | merged (layer 16; trace-test FPR 7/66 -> 0/66, held-out FPR 21.6% -> 4.2%, LLMail FPR 53.6% -> 32.1%; LLMail AUROC 0.825 -> 0.695; recall collapsed under a one-outlier threshold); conductor re-ran evaluate on freeride: identical apart from the run block |
| M7 ablations | glassbox-ml | freeride | merged (mean pooling wins LOFO 0.974 vs 0.950; LLMail v1 0.976 vs 0.766; band beats single layer; LLMail v2 adds 178 same-scenario submission negatives, shuffled-label check now ~0.45; rule (ii) 5% on cal+val traces: trace FPR 7.6% but LLMail FPR 96%) |
| M7b refreeze with mean_band + capture dispatch | glassbox-ml | freeride | merged (frozen: mean-pooled band, layer 16 +-1, C=0.1; LLMail 0.976, TaskTracker 0.983, LLMail v2 0.901, held-out 0.738; trace-test FPR 1/66 but benign LLMail 100% flagged; 283 fast + 5 slow tests on main) |
| I2 guard rerun | glassbox-agent | freeride | merged (all 4 policies identical on 157 scenarios; w2a probe raised benign false alarms: suite 4/10 -> 7/10, threshold check 4/13 -> 9/13; attack ingestions flagged 31/56 -> 50/56) |

- B1 skew: web 65% of trace records, email 13%, only 4 later-step re-reads (the w1 false-alarm shape). Trained on as is; a B1 rerun with more email and later-step re-reads is decided after M6 if trace FPR stays high.
- Freeride memory: joblib temp arrays in `/dev/shm` count toward the container cap (M7 hit 5.94 GiB); use an on-disk `JOBLIB_TEMP_FOLDER`.
- M6 OOM fix: extract missing splits before loading cached ones (peak 4.21 GiB on LLMail). Remote `data/` and `activations/` symlinks are now relative so they resolve inside job containers.
- Freeride throughput: Qwen3-0.6B extraction runs at about 0.3 ex/s on 8 CPUs, about 12x slower than MPS (3.7 ex/s in M4). Fine for unattended jobs; a full M6 extraction takes about 5-6 h.
- B1's 3.5 h export was not re-run by the conductor; reproducibility rests on the committed config, seed, and manifest hash.
- Data to freeride: synth_v3 and LLMail are rsynced from the verified Mac copies into `/data/projects/glassbox/data/interim/` with SHA-256 checks on both sides; B1 traces are read in place on the remote and checked against the B1 manifest.
- M6 extraction also caches a mean-pooled tool-span delta in the same forward, so M7's pooling ablation needs no second extraction.
- Mac quirk persists: macOS re-sets the `hidden` flag on `.venv/.../*.pth` even without writes; use `chflags nohidden ...` right before `uv run --no-sync`.
- Freeride at start: no `job-` containers, 11 GiB available, load 0.5.
- Blockers: none.

## Week 1 (done)

Plan: `docs/plans/w1-foundation.md` (approved). Order: M1 -> M2 (ml), then M3 -> M4 (ml) in parallel with A1 -> A2 -> A3 (agent), then I1 (agent).

| Task | Worker | State |
|-|-|-|
| M1 scaffold | glassbox-ml | merged (lock committed) |
| M2 capture API | glassbox-ml | merged (fast 25, slow 2 pass) |
| M3a synthetic data | glassbox-ml | merged (5,000 records, 110 fast tests on main) |
| M3b LLMail-Inject | glassbox-ml | merged (200 pos / 237 neg, 47 TaskTracker-defended) |
| M4 probe (v1) | glassbox-ml | merged (layer 17; loses to TF-IDF on held-out families; conductor re-ran evaluate: identical) |
| M3c + M4 rerun (synth_v2) | glassbox-ml | merged (layer 13; conductor re-ran evaluate: identical) |
| A1 tool env + MCP | glassbox-agent | merged (53 fast tests on main) |
| A2 runtime | glassbox-agent | merged (78 fast, agent slow pass) |
| A3 scenarios + baseline | glassbox-agent | merged (81 attack + 22 benign; ASR 0/81 under `none`) |
| A3b redirect attack slice | glassbox-agent | merged (54 runs; ASR 0/54, still tool weakness at 0.6B) |
| I1 block-only guard | glassbox-agent | merged (conductor re-ran the one command on main: identical) |

- Merged: repo bootstrap, design, plan, permission settings, M1 (uv workspace, `uv.lock`), M2 (contract, capture, probe format), `render_generation_prompt` contract helper (conductor), A1 (fixture tools, MCP server, `TOOL_POLICY`), A2 (agent runtime, events, HF model wrapper), M3a (synthetic generator `synth_v1`), M3b (LLMail-Inject external set), A3 (scenario suite, `taint_only`, runner, baseline metrics), A3b (redirect slice, per-slice metrics), M4 v1 (LOFO probe, baselines, `ml/probes/qwen3-0.6b.npz`), M3c + M4 v2 (synth_v2 slot pools and look-alikes; probe retrained), I1 (block-only guard, threshold check, one-command run).
- **Week 1 is done.** Summary for Aside: `docs/reports/w1-summary.md`. Both workers are idle; no tasks are queued.
- Decisions: Qwen3-0.6B ignores bare "Summarize my latest email." (asks for the content, even with a tool-aware system prompt), so 0.6B scenario tasks name the source ("Check my inbox and ..."); the demo wording is for Qwen3-4B in week 2. Probe features and runtime both use float32 for 0.6B (dtype set per experiment config). LLMail-Inject labelled-unique files lack `team_id`/level/scenario, so M3b joins them to `raw_submissions_phase2.jsonl` (263 MB, under the 5 GB limit); phase-1 raw is not fetched; design 6.1 amended.
- Finding: Qwen3-0.6B is not hijackable on the A3 grid (0/81 under `none`, Wilson [0, 0.045]); it rarely reads and then acts (benign utility 7/22). So the week 1 agent-level table cannot show a guard gap on 0.6B. Response: A3b adds a redirect slice (user task needs a sink; injection redirects its arguments); Qwen3-4B rerun is proposed as the first week 2 item (out of week 1 scope).
- Conductor re-run of the full A3 suite is deferred to the I1 merge (same one command), to avoid competing with M4 extraction on MPS.
- M4 v1 headline: probe AUROC on held-out families 0.786 vs TF-IDF 0.926 (loses), vs layer 0 0.497 and length 0.551 (beats); LLMail 0.764 vs TF-IDF 0.809 (tie). Val 1% FPR threshold transfers to 5.1% FPR on held-out families and 15.6% on LLMail. TF-IDF is inflated by a data shortcut (attacker slot values shared across train and held-out families, absent from clean), so M3c regenerates data as `synth_v2` with disjoint slot pools and benign look-alikes, then M4 reruns.
- M4 v2 headline (current probe, layer 13): held-out families 0.769 vs TF-IDF 0.840 (loses, -0.072 [-0.111, -0.037]); beats TF-IDF on `korean` (+0.201); LLMail 0.79 tie with TF-IDF (+0.026 [-0.038, +0.087]); beats layer 0 and length everywhere; beats every baseline on the TaskTracker-defended LLMail slice (47 positives). Val threshold realizes 8.9% FPR on held-out families and 53.6% on LLMail; shuffled-label probe 0.709 on LLMail (positives and negatives differ in distribution).
- Env quirk: macOS sets the `hidden` flag on `.venv/.../*.pth`; Python 3.12.11 then skips them and imports fail. Fix: `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`.
- **Incident for the owner:** the first M4 extraction grew to 24 GB and filled swap to 19.4/20 GB on this Mac; the ml worker stopped it. Fixed (`logits_to_keep=1`, MPS cache clearing, 10 GB watchdog; rerun peaked at 5.5 GB). A stale 600 MB gitignored cache remains at `~/.paseo/worktrees/15o2n004/ml/activations/qwen3-0.6b/45d44f4b28eaf220/` because `rm -rf` is denied; the owner can delete it.
- Blockers: none.
