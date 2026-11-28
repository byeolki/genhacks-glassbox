# M2 capture API report

## Status

Done. Committed on `work/ml`. Not pushed or merged. No new dependencies, so `ml/pyproject.toml`, `uv.lock`, and `built-with.md` are unchanged.

## What changed

- `ml/src/glassbox_ml/contract.py`:
  - TypedDict message shapes (design 5.1) and their constructors: `system_message`, `user_message`, `assistant_tool_calls`, `tool_message`, `assistant_text`.
  - `validate_messages`, which rejects unknown roles, blank content on system, user, tool, and text assistant turns, string tool-call arguments, and malformed `tool_calls`.
  - `RUNTIME_SYSTEM_PROMPT`, the 7 `TOOL_SCHEMAS` from design 5.5, `render_conversation`, and the frozen `Capture` dataclass.
  - `ProbeMeta`, with a JSON round trip that rejects missing or extra keys, and `FEATURE_DELTA_USER_TOOL_LAST`.
- `ml/src/glassbox_ml/activations.py`: `capture(model, tokenizer, messages, tools, tool_message_index)`.
  - It validates the messages and the tool index, then renders `messages[: tool_message_index + 1]` and tokenizes it once with offsets.
  - It runs one `inference_mode` forward on `model.device` with `output_hidden_states=True` and keeps only the two positions from every hidden state.
  - It returns `delta` as float32 numpy with shape `[L+1, d]`.
- Probe position: the last `\n</tool_response>` in the render. The code checks that the content and the opening `<tool_response>\n` marker sit exactly before it, then takes the token whose offset span covers `end - 1`.
- Anchor position: the most recent user message before the scored tool message, located with `rfind` of `<|im_start|>user\n{content}<|im_end|>`.
  - The search window is the render of `messages[: anchor_index + 1]`. The code asserts that this render is a prefix of the scored render and that the block ends that render. This window is narrower than "before the scored tool block": fake user blocks in earlier grouped tool outputs cannot match either.
- `ml/src/glassbox_ml/probe.py`: `Probe(coef, intercept, mean, scale, meta)` with shape and scale validation, plus `score` (standardize, then an overflow-safe sigmoid) and `is_flagged` (`score > threshold`).
  - `save` and `load` use `.npz` with `coef`, `intercept`, `mean`, `scale`, and `meta` as a JSON string. `load` uses `allow_pickle=False`.
- Tests:
  - `ml/tests/conftest.py` holds the design 7 tiny random Qwen3 (seed 0, SDPA) and the cached real tokenizer.
  - `test_activations.py`: positions decode correctly on a simple conversation, on content that also appears in `TOOL_SCHEMAS`, on grouped tool messages (index 3 and 4), and on content with a fake `</tool_response>` or a fake `<|im_start|>user` block. Also: blank content raises, a non-tool index raises, delta shape `[3, 64]` float32, and determinism.
  - `test_probe.py`: the score formula, a save/load round trip with identical scores, the threshold, and shape mismatch.
  - `test_contract.py`: schemas, constructor shapes, and the validator.
  - `test_activations_slow.py` (slow): Qwen3-0.6B on CPU with a 2-step `list_inbox` → `read_email` conversation. Both tool messages are scored, positions decode correctly, and the shape is `[29, 1024]`.
- `ml/README.md`: API summary and one example.

## Commands

| Command | Result |
|-|-|
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 22 files already formatted |
| `uv run pytest -m "not slow"` | 25 passed, 2 deselected (1.7 s) |
| `uv run pytest -m slow` | 2 passed, 25 deselected (5.3 s) |

Design 5.1 template behavior was confirmed on the real tokenizer: tool messages are wrapped as `<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>`, and consecutive tool messages are grouped into one block.

## Open questions

1. The root ruff config has no `src`, so ruff isort treats `glassbox_ml` as third-party in `ml/tests/` and sorts it into the same block as `transformers`. I followed ruff's output. Suggestion for the conductor, since it is a root-file change: add `src = ["ml/src", "agent/src"]` under `[tool.ruff]`, then run `ruff check --fix`.
2. `capture` does not force SDPA. The caller sets it at load time (`attn_implementation="sdpa"`), as the README and slow test do. If the agent needs a shared model loader, it could go in `glassbox_ml` in a later task.
