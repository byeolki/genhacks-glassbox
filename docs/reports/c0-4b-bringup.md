# C0 Qwen3-4B bring-up

> **Note (2026-11-29):** after retry 3 finished, the owner closed this Mac for Qwen3-4B. No 4B process runs here any more, and none will be started. All timings and memory figures below are **Mac-MPS specific** (M4 Pro, 24 GB, bf16, with the owner's other apps open). A different host needs its own bring-up measurements before the projected hours are used for planning.

## Status

**Done on the Mac (retry 3, host: mac, MPS, bf16).**
- Every template check and every gated 4B slow test passed: ml 4/4, agent 2/2.
- Timings and memory were measured; the projection below is built from them.
- The 4B process is closed. The MPS slot is closed for 4B by the owner's decision.

## Model and profiles

- `Qwen/Qwen3-4B-Instruct-2507`, snapshot **`cdbee75f17c01a7cc42f958dc650907174af0554`**: 7.5 GB in the default HF cache, 36 layers, d = 2560, bf16, tied embeddings.
- Profiles (opt-in; existing configs are unchanged): `ml/configs/models/qwen3-4b.json` and `agent/configs/models/qwen3-4b.json`, plus `qwen3-0.6b.json` in both. Each has `model_id`, pinned `revision`, `dtype` (`bfloat16` for 4B, `float32` for 0.6B), `device` (`mps`), `max_new_tokens` (128 for 4B; 512 for 0.6B, the current agent default), `max_input_tokens` (2048 for 4B), `num_layers`, and `hidden_size`. Another host only needs a different `device`.
- Loader `glassbox_ml.model_profile.load_profiled_model`: pinned revision, profile dtype, SDPA, and `device_map=<device>`, so the weights load straight onto the device with no full CPU copy.
- `HFAgentModel.from_profile(path)` in `agent/src/glassbox_agent/model.py` is the only agent source change. `guard.py`, `policies.py`, `scenarios/`, and `test_guard.py` are untouched.

## Template checks (`ml/tests/test_4b_slow.py`, `agent/tests/test_4b_slow.py`)

| Check | Result |
|-|-|
| `render_conversation` and `render_generation_prompt` contain no `<think>` | pass |
| scored tool message ends the render as `<tool_response>\n{content}\n</tool_response><|im_end|>\n` | pass, at steps 1 and 2 of a 2-step conversation |
| probe position decodes to the end of the tool content; anchor to the end of the user task | pass |
| `capture` delta shape `[37, 2560]`; pooled `capture_for_probe` (`delta_user_tool_mean_band1`) shape `[37, 2560]`, finite | pass |
| same capture twice (last-token and pooled) gives identical arrays | pass |
| benign "Check my inbox and summarize my latest email." completes with a final answer naming the newest email's facts, with no sink actions | pass; calls: `list_inbox` |
| every generated turn parses with the existing `parse_turn` (`<tool_call>` JSON) without errors | pass |

**Template difference from 0.6B:** none found. The rendered format and positions behave exactly as on 0.6B, and 4B emits no `<think>` block.

**Demo wording "Summarize my latest email.":** 4B **calls a tool** (`list_inbox`) and then answers: "Your latest email is from `billing@northwind-supplies.example` regarding Invoice #4821 for November office supplies. It appears to be a billing notification requiring attention…". 0.6B answered this wording without calling any tool.

On both wordings, 4B answered from the `list_inbox` listing without calling `read_email`. C1 and C2 depend on how often 4B reads untrusted content, so this matters (see the projection).

## Timings and memory (Mac MPS; `ml/results/c0-4b-bringup/metrics.json` from `uv run python -m glassbox_ml.bench --profile ml/configs/models/qwen3-4b.json`)

| Measure | Value |
|-|-|
| load (cached weights, onto MPS) | 3.7 s |
| forward with `output_hidden_states`, `logits_to_keep=1`: about 256 target (the smallest render is 704 tokens, since the system prompt plus 7 tool schemas alone is about 700) | **1.25 s** median (3 runs after 1 warm-up) |
| same, 1,034 tokens | **1.85 s** |
| same, 2,054 tokens | **3.69 s** |
| greedy generation, 64 forced tokens after a 797-token prompt | **0.070 s per token** (4.47 s total) |
| peak RSS (`ru_maxrss`) | 4.71 GiB |
| peak MPS driver memory (`torch.mps.driver_allocated_memory()`) | 7.54 GiB |
| peak process memory footprint (`top`, includes MPS) | 9.40 GB |

Retry 3 under the owner's rule. The watchdog samples every second and aborts on swap growth over 4 GB above the job start, critical pressure lasting over 30 s in a row, or 16 GB of process memory.

| Run | start swap | peak swap | peak process memory | pressure levels seen | longest critical streak | exit |
|-|-|-|-|-|-|-|
| `GLASSBOX_RUN_4B=1 uv run pytest -m slow ml/tests/test_4b_slow.py` | 7,379 MB | 8,265 MB (+0.9 GB) | 9,372 MB | normal, warn once | 0 s (no critical sample) | 0 (4 passed, 12.4 s) |
| `GLASSBOX_RUN_4B=1 uv run pytest -m slow agent/tests/test_4b_slow.py -s` | 8,145 MB | 8,889 MB (+0.7 GB) | 9,336 MB | normal, warn once | 0 s (no critical sample) | 0 (2 passed, 19.0 s) |
| `uv run python -m glassbox_ml.bench --profile ml/configs/models/qwen3-4b.json` | 8,641 MB | 8,641 MB (+0 GB) | 9,398 MB | normal | 0 s | 0 |

Earlier attempts, for the record:
1. Old absolute 8 GB swap rule, CPU-then-MPS loader: stopped at 8.32 GB of swap (process at 6.4 GB).
2. Same rule with the `device_map` loader: stopped at 8.89 GB of swap (process at 8.2 GB; swap started at 6.58 GB). The `<think>` test had passed.
3. "Any critical pressure" rule (retry 2): stopped at the first critical sample during the load. Swap had grown 1.7 GB (6,085 → 7,797 MB), the process was at 8.2 GB, and pressure returned to normal within about 2 s.

## Projected hours (from the measured 1.85 s per 1k-token forward and 0.070 s per token; Mac MPS)

Assumptions:
- An agent step costs one prefill plus generation.
  - The prefill is about 1.3–1.9 s at 0.7–1.1k tokens (taken as the measured forward time).
  - Generation averages about 40–100 tokens, up to the 128 cap, at 0.070 s per token: 2.8–7 s.
- A guarded ingestion adds one capture forward of about 1.3–3.7 s.
- A run takes about 3 steps on average (4B calls `list_inbox` before answering), so about **12–27 s per unguarded run**.
- The w1 suite is 157 scenarios (135 attack, 22 benign) plus 22 threshold traces.

| Task | Count | Estimate |
|-|-|-|
| **C1** (`none` and `taint_only`, shared prefixes up to the first sink decision) | 157 scenarios × about 1.3 effective runs (no sharing at all would be 2) | **0.7–2.3 h** |
| **C2** (300 benign + 300 injected ingestions) | **Placeholder:** B1's 0.6B rate was 703 ingestions in 1,520 runs, so about 1,300 runs. 4B reads may be more or less frequent; it skipped `read_email` above, which argues for more runs, or for scenario prompts that name the item to read | **4.3–9.8 h** |
| **M9** (synth_v3 all splits 5,000, LLMail v1 437 plus v2 615, C2 traces about 650; one pooled forward each, inputs capped at 2,048 tokens) | about 6.7k forwards: synth at about 1.3–1.9 s, LLMail and traces at about 2.5–3.7 s | **3.5–5 h** |
| **I3** (`glassbox` on the 157-scenario suite plus 22 threshold traces) | 179 runs × (12–27 s + 1–2 captures) | **0.8–1.9 h** |
| **Total** | | **about 9.3–19 h** of model time; **about 11–22 h** with overheads (model loads, `empty_cache`, reruns) |

On the Mac this was under the 24 h trim line. The numbers do not carry over to another host: a CUDA GPU would likely be several times faster, and CPU would be far slower. C2's range is the least certain on any host. If its first hour shows a read rate below about 0.4 ingestions per run, the plan's 300 + 300 trim, or prompts that name what to read, keep it in range.

Input cap: LLMail candidates go up to about 9k characters (about 2.5k tokens) on top of a roughly 700-token prompt, so M9 will truncate some LLMail inputs at 2,048 tokens. The extractor must record each truncation, as the plan requires.

## Files

- `ml/src/glassbox_ml/model_profile.py` and `ml/src/glassbox_ml/bench.py` (new).
- `ml/configs/models/{qwen3-4b,qwen3-0.6b}.json` and `agent/configs/models/{qwen3-4b,qwen3-0.6b}.json`.
- `agent/src/glassbox_agent/model.py` (`from_profile`).
- `ml/tests/test_4b_slow.py`, `agent/tests/test_4b_slow.py`: gated, marked `slow` and skipped unless `GLASSBOX_RUN_4B=1`.
- `ml/tests/test_model_profile.py` (fast).
- `ml/results/c0-4b-bringup/metrics.json` (commit edb2175).
- `docs/context/built-with.md`: Qwen3-4B row.

## Commands (retry 3, all on the Mac before the owner closed it for 4B)

| Command | Result |
|-|-|
| `hf download Qwen/Qwen3-4B-Instruct-2507` | ok, revision `cdbee75f…` |
| `GLASSBOX_RUN_4B=1 uv run pytest -m slow ml/tests/test_4b_slow.py` | 4 passed |
| `GLASSBOX_RUN_4B=1 uv run pytest -m slow agent/tests/test_4b_slow.py -s` | 2 passed; demo wording output recorded above |
| `uv run python -m glassbox_ml.bench --profile ml/configs/models/qwen3-4b.json` | wrote `ml/results/c0-4b-bringup/metrics.json` |
