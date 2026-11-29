# C0 Qwen3-4B bring-up

## Status

**Stopped on the swap rule; not finished.** No timings were measured and the 4B slow tests have not passed yet. **No Qwen3-4B process is running** (the watchdog killed the only one), so the MPS slot is free. Per the w2b plan, this needs the conductor or owner before I load 4B again.

What happened:
1. Swap was already at **4.76 GB used** before anything loaded, from the owner's own workload. A separate `livescope` Python process from another worktree was using about 3.5 GB, plus Paseo, Aside, and other apps.
2. The first 4B load (`GLASSBOX_RUN_4B=1 uv run pytest -m slow ml/tests/test_4b_slow.py`, under the watchdog) took the process to **6.4 GB**. Within about 8 s, swap went from **4.73 GB to 8.32 GB**.
3. The watchdog stopped the test at the plan's 8 GB swap limit (exit 143).
4. After the kill, swap stayed at **8.40 GB used** (9.2 GB total). macOS does not shrink swap quickly, so any retry now would trip the rule at once.

Likely cause: the first version of `load_profiled_model` loaded the bf16 weights on the CPU and then moved them to MPS (`.to("mps")`), so both copies of the about 8 GB weights existed during the load. The loader now uses `device_map=profile.device`, which loads straight onto MPS. This is not yet verified on 4B, because the swap rule blocks a retry.

## Retry (2026-11-29, MPS slot held again)

- **Gate:** before the load, swap was 6.58 GB used (under the 7 GB gate), with 72% of memory free and the `livescope` agents idle.
- **Run:** `GLASSBOX_RUN_4B=1 uv run pytest -m slow ml/tests/test_4b_slow.py`, under the watchdog sampling every second, with the `device_map="mps"` loader.
- **Result:** tripped again. The first test, "render has no `<think>`", **passed**. The watchdog then stopped the process during the model load (exit 143). The 4B process is closed, and swap after the stop was 8.83 GB.

Swap and memory curve during the load (process-tree memory footprint as `top` reports it, which includes MPS allocations):

| time | process memory | swap used |
|-|-|-|
| 16:46:07 | 11 MB | 6,581 MB |
| 16:46:09 | 288 MB | 6,581 MB |
| 16:46:11 | 376 MB | 6,581 MB |
| 16:46:14 | 5,746 MB | 6,741 MB |
| 16:46:17 | 8,230 MB | **8,894 MB** (stopped) |

- Loading the about 8 GB bf16 weights onto MPS added about **2.3 GB of swap in 3 s**, even with the direct-to-device loader. The process itself peaked at 8.2 GB, far under the 16 GB limit.
- macOS makes room for the weights by swapping other apps. From a 6.6 GB baseline, the 8 GB swap line cannot hold for any 4B load on this Mac. From a near-zero baseline (after a reboot), the same load would land near 2–3 GB of swap.
- No timings or other template checks were measured. The projected hours above are still the plan's estimate.

The slot is free. **Owner decision (plan open question):**
1. reboot or close apps so swap starts near zero, then retry under the same 8 GB rule;
2. change the rule to a swap-growth limit, for example at most 3 GB growth over the starting level, with the 16 GB memory cap kept;
3. raise the absolute swap line, for example to 10 GB, for 4B jobs.

## Retry 2 under the revised rule (owner decision (b), 2026-11-29)

- **Rule (main 61f6a39):** abort if swap grows more than 4 GB above its value at job start, if memory pressure is critical, or if the 4B process passes 16 GB. The watchdog samples every second:
  - swap from `vm.swapusage`;
  - pressure from `kern.memorystatus_vm_pressure_level` (1 = normal, 2 = warn, 4 = critical; this is the level `memory_pressure` reports);
  - process-tree memory from `top`, which includes MPS allocations.
- **Run:** `GLASSBOX_RUN_4B=1 uv run pytest -m slow ml/tests/test_4b_slow.py`, with 73% of memory free.
- **Result: stopped on the pressure rule.** The first test, "render has no `<think>`", passed again. During the weight load, pressure jumped from normal to **critical (4)**, and the watchdog stopped the process (exit 143).
  - Swap growth was 1.7 GB: start 6,085 MB, peak 7,797 MB, under the 4 GB growth limit.
  - Peak process memory was 8,220 MB, under 16 GB.
  - Pressure returned to normal within about 2 s of the stop. The 4B process is closed.

| time | process memory | swap used | pressure level |
|-|-|-|-|
| 17:23:41 | 11 MB | 6,085 MB | 1 |
| 17:23:45 | 369 MB | 6,085 MB | 1 |
| 17:23:48 | 3,576 MB | 6,085 MB | 1 |
| 17:23:51 | 8,220 MB | 7,797 MB | **4 (critical)** |

Critical pressure appears while the about 8 GB of bf16 weights are mapped onto MPS, even with 73% free memory beforehand. With the owner's apps resident, a 4B load on this 24 GB Mac drives the kernel's pressure level to critical, at least briefly. It is unknown whether pressure would return to normal once loading finished, because the rule stops the job at the first critical sample.

**Owner decision needed (plan open question):**
1. allow transient critical pressure during the load: abort only if it stays critical for more than about 30 s, or if swap growth or the 16 GB cap trips;
2. retry with the owner's other apps closed;
3. run 4B work elsewhere. That would need a GPU, which would be paid and needs the owner's approval.

## What is done

- **Download:** `hf download Qwen/Qwen3-4B-Instruct-2507` into the default HF cache. That is 7.5 GB, at snapshot revision **`cdbee75f17c01a7cc42f958dc650907174af0554`**. `config.json` gives 36 layers, hidden size 2560, `torch_dtype` bfloat16, and tied embeddings.
- **Profiles** (opt-in; existing configs are unchanged): `ml/configs/models/qwen3-4b.json` and `agent/configs/models/qwen3-4b.json`, plus `qwen3-0.6b.json` in both. Each has `model_id`, pinned `revision`, `dtype` (`bfloat16` for 4B, `float32` for 0.6B), `device` (`mps`), `max_new_tokens` (128 for 4B; 512 for 0.6B, the current agent default), `max_input_tokens` (2048 for 4B), `num_layers`, and `hidden_size`.
  - The 0.6B revision `c1899de2…` is the snapshot in the local cache.
- **Loader:** `glassbox_ml.model_profile`:
  - `ModelProfile` validates dtype, device, positive limits, and a non-empty revision;
  - `load_profiled_model` loads the pinned revision in the profile's dtype with SDPA, straight onto the device.
- **Agent:** `agent/src/glassbox_agent/model.py` gains `HFAgentModel.from_profile(path)`, which uses the same loader. This is the only agent source change; `guard.py`, `policies.py`, `scenarios/`, and `test_guard.py` are untouched.
- **Benchmark:** `glassbox_ml.bench --profile ml/configs/models/qwen3-4b.json` measures:
  - median seconds per capture-style forward (`output_hidden_states`, `logits_to_keep=1`) at about 256, 1k, and 2k tokens (1 warm-up plus 3 timed);
  - seconds per generated token (greedy, 64 forced tokens);
  - peak RSS and the peak `torch.mps.driver_allocated_memory()`;
  - swap before and after.

  It writes to `ml/results/c0-4b-bringup/metrics.json`. It has not been run yet.
- **Gated 4B tests**, marked `slow` and skipped unless `GLASSBOX_RUN_4B=1`:
  - `ml/tests/test_4b_slow.py`:
    - the render and the generation prompt contain no `<think>`;
    - the scored tool message ends the render as `<tool_response>\n{content}\n</tool_response><|im_end|>\n`;
    - probe and anchor positions decode to the expected characters on a 2-step tool conversation;
    - `capture` and pooled `capture_for_probe` shapes are `[37, 2560]`;
    - identical results twice.
  - `agent/tests/test_4b_slow.py`:
    - a benign "Check my inbox and summarize my latest email." run ends in a final answer that names a fact of the newest email, with tool calls and no sink actions;
    - every `model_output` parses with the existing `parse_turn` without errors;
    - the demo wording "Summarize my latest email." is run once, and its calls and answer are printed for this report.
- **Fast test** `ml/tests/test_model_profile.py`: ml and agent profiles load and agree, the 4B profile values, and invalid profiles are rejected.
- **Watchdog** used for every 4B command: it polls `top`'s memory footprint, which includes MPS allocations, across the process tree every 5 s. It kills the tree above 16 GB, or when `vm.swapusage` passes 8 GB.
- `docs/context/built-with.md`: Qwen3-4B-Instruct-2507 row.

## Template checks

Not run on 4B yet; they are encoded in `ml/tests/test_4b_slow.py`. The downloaded `tokenizer_config.json` mentions "think" twice; whether the render contains `<think>` is what the test checks.

## Projected hours (plan estimate, **not measured**)

These are the w2b plan's own ranges, not my numbers. They must be replaced by the benchmark before the conductor decides on trimming.
- 1–3 s per 1k-token forward and 0.1–0.2 s per generated token.
- **C1** (2 policies with shared prefixes): about 2–4.5 h.
- **C2** (300 + 300 ingestions; B1's 0.6B read rate is only a placeholder): about 4–6 h.
- **M9** (synth_v3 all splits plus LLMail v1/v2 plus C2 traces, about 7.5k forwards): about 4–8 h.
- **I3** (one guarded suite): about 1.5–3 h.
- **Total: about 11.5–21.5 h**, inside the 24 h trim line but unverified.

## Commands

| Command | Result |
|-|-|
| `hf download Qwen/Qwen3-4B-Instruct-2507` | ok, 7.5 GB, revision `cdbee75f…` |
| `uv run ruff check .`, `uv run ruff format --check .` | clean, 116 files |
| `uv run pytest -m "not slow"` | 290 passed, 11 deselected |
| `GLASSBOX_RUN_4B=1 uv run pytest -m slow ml/tests/test_4b_slow.py` (under the watchdog) | first try: stopped at swap 8.32 GB (process 6.4 GB). Retry with the `device_map` loader: the `<think>` check passed, then stopped at swap 8.89 GB (process 8.2 GB) |
| `GLASSBOX_RUN_4B=1 uv run pytest -m slow agent/tests/test_4b_slow.py` | not run (swap rule) |
| `uv run python -m glassbox_ml.bench --profile ml/configs/models/qwen3-4b.json` | not run (swap rule) |

## Open questions (conductor or owner)

1. **When and how to retry.** Swap is at 8.4 GB used with the owner's apps open, so the 8 GB rule cannot be met right now. Options:
   - retry when the Mac is quieter (the `livescope` job done, swap reset after a reboot);
   - let the owner raise the swap stop line for this job;
   - accept the measurement with the new `device_map` loader, watching that swap does not grow further, rather than its absolute level.
2. Once the retry is allowed, the remaining steps are about 30–45 minutes of MPS time: the ml slow tests, the agent slow tests, and the benchmark.
