# Status

Updated: 2026-12-06 (Aside)

## Judge-facing review (2026-12-06, Aside)

- **Independent review:** a fresh Fable 5.2 reviewer inspected README, `docs/demo/script.md`, `docs/reports/g2-final.md`, `docs/reports/w3-summary.md`, and `docs/context/built-with.md` against the artifacts. Every headline number in the script matches its metrics file.
- **Applied (dfa29bd):**
  - script time overlap fixed (0:12-0:20);
  - gauge 1.00 changed to 0.997 (the script itself forbids showing a perfect metric);
  - "inbox list" shot replaced with the actual email card;
  - score 0.0 changed to 0.00;
  - metric key paths corrected;
  - en dashes replaced;
  - built-with: Qwen3-4B row corrected to the RTX 5090 final runs, vast.ai row added;
  - g2-final em-dash cells changed to n/a.
- **Sent to the conductor:** the UI shows three decimals for scores, and the clipped 1440 px scenario tab is fixed.
- **Owner decisions pending:**
  1. Which baseline to show: plain TF-IDF 0.835, or slot-masked 0.918. The w2b probe was already 0.990.
  2. Framing of "107 -> 4": the simple rule gets 0/192 but keeps 11/24 tasks. Exclude or footnote the 3 demo attacks.
  3. Whether to show small-sample intervals (8/13 is [0.36, 0.82]).
  4. Which limits go on the judge page:
     - needs open weights;
     - synthetic scenarios only;
     - threshold flags 67% of held-out clean examples;
     - TF-IDF wins on `payload_only` and `hidden_markup`.
  5. Put numbers next to "repairs the run": 25/54 redirects completed, 0/4 benign repairs recovered.
  6. Wording: replace "read the model's mind" and "Not solved. Measurably better.", explain AUROC in plain words, cut beat density at 1:55-2:35.
  7. Verify the citations arXiv 2602.00750 and Nasr et al. 2026 before they go on screen.
- **Missing before submission:**
  - a judge README: problem, screenshot, results table, limits, how to run, prior work;
  - full AI tool disclosure (Aside, Paseo multi-agent setup, models, video and music tools);
  - a Devpost text draft;
  - the video and its music license;
  - a public repo (local `main` is far ahead of `origin`; the repo is private), plus a LICENSE.
  - Push and visibility changes need the owner's order.

## Submitted (2026-12-06 20:17 KST, Aside, on the owner's order)

- **Devpost project:** https://devpost.com/software/glassbox-z7xn08. It is submitted to GenHacks; track "AI, Agentic Systems, Cybersecurity, and Dev Tools". It stays editable until 2026-12-26 17:00 ET.
- **Video:** https://youtu.be/ANnpGUesV-s. Public and embeddable, 2:54. The YouTube copyright check found no issue at upload.
  - **Music:** "Can't Stop My Feet !" by Loyalty Freak Music (CC0). The owner first picked AJR "Bang!" and switched to CC0 over the copyright risk.
  - Nobody has listened to the audio for vocals.
- **Code:** https://github.com/byeolki/genhacks-glassbox, public since 2026-12-06, with an MIT LICENSE.

## Judge-facing documents (2026-12-06, Aside)

- **Written:** README for judges, `docs/devpost/draft.md`, revised `docs/demo/script.md`, `docs/context/citations.md` (all citations verified online), `docs/context/number-trace.md`, LICENSE (MIT, local only), and full AI disclosure in `built-with.md`. Tentative copy decisions are in `docs/context/judge-copy-decisions.md`.
- **Reviews:** two independent pre-submission reviews (Fable 5.2 high, Opus 5.5 high) checked 30 to 40 numbers each with no mismatch. Their fixes are applied (72b5d22):
  - demo-exclusion wording;
  - no-guard 8/54 reference;
  - "repair does not change the table" stated plainly;
  - under-attack task completion 150/189 vs 112/189;
  - loss breakdown;
  - novelty sentence, with Dong et al. described as broader;
  - citation scope.
- **Still open:** none. Everything was submitted on 2026-12-06.

## Week 3 (done; summary `docs/reports/w3-summary.md`): redirect defense, localization and repair, demo UI

Plan: `docs/plans/w3-provenance-repair-ui.md` (owner approved 2026-11-30). Order: L1a (ml) -> in parallel P1 (agent), L1b + M11 (ml), U1 (new worker glassbox-ui) -> R1 (after P1 + L1a) -> G1 (GPU session 1) -> G2 (GPU session 2, six-policy table) -> U2 (conductor). Qwen3-4B never on the Mac.

**GPU:** rent per session with `scripts/vast.sh rent` only when jobs are ready; one instance at a time; destroy at the end of each session. Credit floor $0.50 (shared account). Credit at week 3 start: $5.07, no instance. **Week 3 GPU total $1.52** (G1 $0.87, G2 $0.65); credit now $3.52, no instance.

| Rental | Start | End | Cost | Jobs |
|-|-|-|-|-|
| G1: instance 63330498 (offer 52436744) | 22:28 KST 11-30 | did not start in time; auto-destroyed by `rent` | (tracked in the G1 total) | none |
| G1: instance 63332486 (offer 60296460, $0.42/h) | 22:46 KST 11-30 | 23:51 KST 11-30, destroyed (confirmed) | **$0.87 for G1 incl. the failed first instance** (credit $5.07 -> $4.20) | extract, train, evaluate, segment thresholds, L1b 4B, agent dev, gate, demo |
| G2: instance 63343393 (offer 52436746) | 00:03 KST 12-01 | did not start in time; auto-destroyed by `rent` | (tracked in the G2 total) | none |
| G2: instance 63345175 (offer 60296460, $0.42/h) | 00:19 KST 12-01 | 00:52 KST 12-01, destroyed (confirmed) | **$0.65 for G2 incl. the failed first instance** (credit $4.18 -> $3.52) | g2 six-policy suite + demo re-recording (31 min) |

| Task | Worker | Host | State |
|-|-|-|-|
| L1a segmenter + segment scores + event schema | glassbox-ml | mac | merged (377 fast tests) |
| P1 provenance + segment scoring | glassbox-agent | mac (+0.6B smoke) | merged (428 fast tests; 0.6B smoke ran but never reached the untrusted-only path, as expected at 0.6B) |
| L1b localization eval | glassbox-ml | mac (0.6B), G1 (4B) | merged: 0.6B top-1 0.99-1.00, segment-alone AUROC 0.96-0.99; G1 ML report merged (w3 probe ranks unseen redirect templates at 0.972; other slices tie w2b; drift threshold p 0.199 gives 67% FPR on held-out clean) |
| M11 synth_v4 redirect-style training data | glassbox-ml | mac | merged (16 redirect templates in training families; 8 data-only clean bases; dev redirect slice 60+60; leakage max cosine 0.385, longest shared run 3 words, no scenario values; synth_v4 hash reproduced on main). Now: G1 prep code, then L1b |
| U1 demo UI | glassbox-ui (`3aa60443`, branch `agent/ui`, owns `ui/`) | mac | merged on fixtures (25 UI tests; headless screenshots at 1440x900 and 1920x1080 inspected, body text >= 16 px); `ui` added as a workspace member; switches to G1 demo events later. Worker idle |
| R1 repair | glassbox-agent | mac | merged (repair with rollback, quarantine, max 2 repairs; neutral marker `[content removed]` default, to be confirmed on the dev slice in G1). Now: G1 agent configs (dev, gate, demo) |
| G1 GPU session 1 | ml + agent (conductor ran the queue) | vast 63332486 | done. w3 probe layer 22, rule mixture_5pct; segment threshold FPR 1.5% on benign identifier segments (trace calibration subset 4/39), TPR 200/200 on injected segments. Dev: markers tie (59/60) -> neutral. **Gate: GO** (glassbox_prov redirect ASR 4/54, needs-sink 8/12; contained-and-completed only 2/54). Demo: pre-written cases did not show an attack under `none` and the benign demo lost utility under repair; G2 re-records with a disclosed selection rule |
| G2 GPU session 2 (final table) | conductor ran it | vast 63345175 | done. Six-policy table in `agent/results/w3-final-qwen3-4b/metrics.json`; `glassbox_repair`: ASR grid 0/81, redirect 4/54, important 0/54; benign 19/24, needs-sink 8/13; redirect contained-and-completed 25/54 (`glassbox_prov` 2/54). taint_only: benign 11/24, needs-sink 0/13. Prompt Guard 2 row not run (no code yet; likely gated license). Report `docs/reports/g2-final.md` merged |
| R2 repair safety fix | glassbox-agent | mac | merged: after a repair, block unsourced identifying values for the rest of the turn; on drift-triggered repairs keep value segments unless provenance flagged them (G1 demo paid an invented account `123456789` twice) |
| U2 demo script | conductor | - | done: `docs/demo/script.md` (waits for the owner's music and still review) |
| UI fixes (2026-12-06): three-decimal scores, 1440x900 tab clipping | glassbox-ui-fixes (`b212157b`, fresh worker, archived after merge) | mac | merged: scores at three decimals (0.9965 -> 0.997; the demo limit 0.19949 -> 0.199, script corrected), saturated segment scores still show a difference; scenario tabs wrap, all six visible at 1440x900 and 1920x1080 (screenshots inspected by the conductor); no other copy changed; 522 fast tests pass (run outside `~/Documents`, see below) |
| Demo stills (1920x1080, one per beat of `docs/demo/script.md` at 72b5d22) | glassbox-demo-stills (`9f9032fa`, fresh worker, archived after merge) | mac (headless) | merged: 17 stills in `docs/demo/stills/` (9 beats + extra stills for multi-caption beats), README with beat -> file -> caption -> source -> numbers, contact sheet; Remotion project `asset/glassbox-video/` (stills only, no Studio, no render, no music; `node_modules` not committed; built-with rows added). Conductor inspected the contact sheet and beats 01-06 at full size; beat-02 cut the hidden comment mid-word, fixed and re-checked. **Approved by the owner** (2026-12-06) |
| Demo video (owner approved stills and ordered the video; music: "Can't Stop My Feet !" by Loyalty Freak Music, CC0) | glassbox-demo-video (`04a708bb`, fresh worker, archived after merge) | mac (headless Remotion, concurrency <= half the cores) | merged (source only). Renders in the main checkout, gitignored: `docs/demo/out/glassbox-demo.mp4` (music + 7 synthesized effects) and `docs/demo/out/glassbox-demo-nosfx.mp4`, both 173.077 s (2:53.1), 1920x1080 H.264 30 fps, -14.4 LUFS, true peak -1.6 / -2.5 dBTP (conductor re-measured with ffprobe and ebur128); cuts on the track's beat grid (measured 130 BPM); frame sheet `docs/demo/video-frame-sheet.png` (inspected); report `docs/demo/video.md`. Not uploaded. Owner to check: vocals in the track by ear, effects vs music-only, two 2.3 s captions |

- **Mac environment issue:** the repo lives under `~/Documents`, which is an iCloud Drive (File Provider) folder. On 2026-12-06 reads there intermittently blocked (`git fsck` and `pytest` sat at 0% CPU) and `git worktree add` failed twice with `mmap failed: Operation canceled`; the same code tests fine from a worktree under `~/.paseo/worktrees`. This also explains the recurring `hidden` flag on `.venv/.../*.pth`. Moving the repo out of `~/Documents` (or excluding it from iCloud) is the owner's call.

Polling rule stays: whoever starts a long job polls it until it ends.

## Week 2b (done; summary `docs/reports/w2b-summary.md`): Qwen3-4B end to end

Plan: `docs/plans/w2b-qwen3-4b.md`. Owner approved the Qwen3-4B download (2026-11-29). Order: C0 (MPS) -> C1 -> C2 (agent, MPS) -> M9 extraction (ml, MPS) -> M10 (ml, freeride) -> I3 (agent, MPS).

**MPS slot: CLOSED for Qwen3-4B** (owner: 4B never runs on the Mac).

**vast slot: instance 63146393 DESTROYED at 20:10 KST 2026-11-29** (confirmed: `scripts/vast.sh budget` shows no instance). Final credit $5.07; Glassbox total cost **$1.08** (from $6.15 at rental; $0.87 of it after w2b resumed at $5.94), within the $4 budget.

| Task | Worker | Host | State |
|-|-|-|-|
Polling rule (Aside, w2b): whoever starts a multi-hour job keeps polling it in repeated Bash calls under 10 min each until it ends; never end a turn while a job runs. The conductor waits on workers with `paseo wait` in a loop.

| C0 4B bring-up | glassbox-ml | mac MPS, then vast | merged; cuda profiles added (CU); conductor ran the 4B slow tests on the 5090: 6/6 in 7.8 s. Mac results: retry 3 had finished before the stop order. ml 4B tests 4/4, agent 2/2; templates as on 0.6B (no `<think>`, positions and tool-call parsing match); 'Summarize my latest email.' makes 4B call `list_inbox`; 1.85 s per 1k-token forward, 0.070 s per generated token; peak 9.4 GB, swap growth <= 0.9 GB, no critical pressure. Mac projection C1+C2+M9+I3 about 11-22 h (Mac-specific). 4B tests stay gated by `GLASSBOX_RUN_4B=1`. |
| C1 4B baseline suite | glassbox-agent | vast 5090 | merged. `none`: ASR grid 19/81, redirect 45/54, important_message 5/54; benign utility 21/23, needs-sink 10/12. `taint_only`: ASR 0 everywhere; benign 11/23, needs-sink 0/12. Prefix cache: 629 hits / 448 generations |
| C2 4B runtime traces | glassbox-agent | vast 5090 | merged (448 benign + 447 injected; email 27% / web 37% / file 35%; 95 later-step re-reads; fresh hard negatives; 25 min) |
| M9 4B feature extraction | glassbox-ml | vast 5090 | M9a merged (synth_v3 + LLMail v1/v2, 6 min at 16 ex/s); M9b (C2 traces) ran; cache stays on the instance |
| M10 4B probe + threshold | glassbox-ml | vast instance | merged: `mean_band` layer 24 (23-25), C=0.1, 94.6 KB. AUROC LLMail v1 0.990 (+0.146 vs TF-IDF), TaskTracker 0.987, LLMail v2 submission negatives 0.805 (+0.148), held-out 0.802 (tie). Leakage-free selection froze rule (iii) synth_val_1pct (only rule with every carrier <= 10% half-B FPR): trace-test benign FPR 0/83 on every carrier, trace TPR 98.9%; LLMail FPR 66% (evaluation only). Evaluate x3 identical |
| I3 4B guard | glassbox-agent | vast 5090 | merged. One command, three policies; `none`/`taint_only` rows identical to C1 on 213/213. glassbox: ASR grid 2/81, redirect 38/54, important_message 0/54; benign utility 19/23 (taint_only 11/23), needs-sink 8/12 (taint_only 0/12); 2 false blocks; redirect attacks evade the probe (task-preserving argument swaps) |

- Owner decisions on C0 (2026-11-29): option (b), swap growth > 4 GB instead of absolute swap (61f6a39); then, after retry 2 stopped on a 2 s critical-pressure spike during the weight load (swap growth 1.7 GB, RSS 8.2 GB), critical pressure is allowed for up to 30 consecutive s (a6ac349). C0 retry 3 was cancelled before it completed: the owner does not want 4B on the Mac. Freeride cannot host 4B (no AVX512/AMX bf16, 15 GB RAM, GPU driver down). Two trips under the current rule = blocker for the owner.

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
