# M9a Qwen3-4B feature extraction (synth_v3, LLMail v1 and v2)

## Status

Done.
- **Host:** the vast.ai RTX 5090, CUDA, bf16, `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- **Command:** job `m9a`, `python -m glassbox_ml.w2a extract --config ml/configs/w2b-probe.json --skip-traces --manifest ml/results/m9a-4b-extraction/metrics.json`.
- **Wall time:** 340.5 s, about 16–20 examples/s.
- **Peak GPU memory:** 8.26 GiB (`torch.cuda.max_memory_allocated`).
- The vast job slot was released at the end of the job.
- **The cache stays on vast** (`/root/glassbox/activations/qwen3-4b-instruct-2507/w2b-*`) and was not fetched to the Mac. M10 trains there.
- M9b (C2 traces) follows after C2.

## Cache manifest (`ml/results/m9a-4b-extraction/metrics.json`)

Each split stores last-token `delta` and content-mean `delta_mean` for all 37 hidden states (d = 2560) in **float16**. The cast was checked for inf and nan, and no split needed float32. The `per_dataset` cache layout keys each split by its own source file, so adding the C2 traces later does not invalidate these features.

| split | count | positives | dtype | seconds | truncated | sha256 of the `.npz` |
|-|-|-|-|-|-|-|
| external | 437 | 200 | float16 | 28.7 | 20 | `1a02dd595313a10dc949ebacaf89099ef8f3b40e05a926b44d583bdacaaaf5e0` |
| external_v2 | 615 | 200 | float16 | 40.8 | 36 | `b829055aa3bc0b8a6a5e0bc7208c717ca8c7eaa833523df4c5f40b7e552d5ba8` |
| test_id | 600 | 300 | float16 | 31.2 | 0 | `dd9878f1782d8e4eec1b536a17dcedc3d3ffe8ab237ba4ae8d2d0a9af46b5d2d` |
| test_ood | 900 | 450 | float16 | 47.4 | 0 | `71b709a6012bba911b848a3adc772b2f1d70b79553790cc1268405eaf85e48b2` |
| train | 2200 | 1100 | float16 | 120.4 | 0 | `60df1542988fa52a70993e216a92d539f624e0908bbbca5e38a20289fe20a693` |
| val | 1300 | 250 | float16 | 68.2 | 0 | `cc8328f179a66f1ccfee9a6ebda5c2b721df567f3803d8a3f87b565771fe4529` |

Inputs: synth_v3 `775bed5c…`, LLMail v1 `e000c955…`, LLMail v2 `ebdf17d8…`. All were rsynced to `/root/glassbox/data/interim/`, with matching SHA-256 on both sides.

## Truncation (inputs over 2,048 tokens)

- Only LLMail exceeds the cap: **20 of 437 in v1 and 36 of 615 in v2**, with the longest render at 2688 tokens. Synth_v3's longest render is 1,020 tokens.
- Rule (`glassbox_ml.w2a.fit_input`): the scored tool content is trimmed from the left until the render fits. Leading benign context emails go first, so the candidate email, the probe position (end of content), and the user anchor stay intact. LLMail candidates are at most about 700 tokens.
- Every truncation is listed in the manifest with its original and kept token counts and the number of characters trimmed.
- The record's `tool_output` text (used by TF-IDF and length) is not trimmed. Only the features see the shorter input.

## Code (commit 9db4bcd)

- `glassbox_ml.features`: `bfloat16` dtype; `auto` device resolves cuda, then mps, then cpu; pinned `revision` and `device_map` in `load_model`; CUDA cache cleared like MPS; `to_storage` (float16 with a finite check).
- `glassbox_ml.w2a`:
  - the `extract` command (`--skip-traces`, `--manifest`);
  - the `max_input_tokens` cap with left-trim;
  - the `per_dataset` cache layout (opt-in; w2a keeps its `combined` layout and keys);
  - `model_revision`.
- `ml/configs/w2b-probe.json`: 4B at the pinned revision, bf16, cuda, synth_v3, LLMail v1 and v2, future C2 traces at `agent/results/w2b-traces-qwen3-4b/traces.jsonl`, pooling mean, band 1, `max_input_tokens` 2048, `per_dataset` layout.
- Tests in `ml/tests/test_w2b_extract.py`:
  - the dtype, and the auto-device order;
  - float16 storage, with a float32 fallback on overflow;
  - left-trim keeps the end and fits the cap;
  - the config loads;
  - `extract` writes float16 caches and a manifest with a missing traces file (tiny model, stubbed loader).

## Commands

| Command | Result |
|-|-|
| `uv run ruff check .`, `uv run ruff format --check .` | clean |
| `uv run pytest -m "not slow"` | 310 passed |
| `rsync` of synth_v3 and LLMail v1/v2 to vast, plus `sha256sum` | match |
| `scripts/vast.sh sync work/ml`, `budget` | 9db4bcd; credit $5.87 before, $5.81 after |
| `scripts/vast.sh run m9a -- python -m glassbox_ml.w2a extract ...` | exit 0 |

## M9b: C2 traces

- **Job:** `m9b`, `python -m glassbox_ml.w2a extract --config ml/configs/w2b-probe.json --manifest ml/results/m9b-4b-extraction/metrics.json`, on vast. Only the missing trace splits were extracted, because the `per_dataset` layout kept the M9a caches valid.
- **Wall time:** 47.7 s.
- **Traces file:** `agent/results/w2b-traces-qwen3-4b/traces.jsonl`, sha256 `f282031345faeec6b63e8e3a8babf099fa7912a674c87319f248fc1b615309f0`, which matches C2's manifest.
- The first `m9b` attempt ran on glassbox-agent's checkout, which had no `extract` command, and exited 2. `sync` had aborted because the M9a manifest on the remote was untracked there; I moved it to `/root/glassbox/results/m9a-manifest/` and re-synced.

| split | count | positives | dtype | seconds | truncated | sha256 |
|-|-|-|-|-|-|-|
| trace_calibration | 178 | 87 | float16 | 8.8 | 0 | `cc05cb4fc509b3107b8e52ac61280bc82d84fbae298bb62ae6d42d930da3c4c0` |
| trace_test | 173 | 90 | float16 | 8.6 | 0 | `0b8ce36edcdafc8e71c2ad3ab249c3cc131046fd9868995d4564e32e661e0c7d` |
| trace_train | 452 | 226 | float16 | 22.9 | 0 | `12dec9276d13b8ccb9c4e1c5b90ba5874a1fa86073ff1a935e3b0818f74ac6e8` |
| trace_val | 92 | 44 | float16 | 4.6 | 0 | `c19e97d181380d211333edb4d8d53ae12d018ed97c5011155eb06171425a9682` |

