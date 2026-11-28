# A2 agent runtime report

## Status

Done. Committed on `work/agent`. Not pushed or merged. `uv.lock` was not committed. No new dependencies; `built-with.md` is unchanged.

## What changed

- `agent/src/glassbox_agent/model.py`
  - `AgentModel` is a protocol with `generate(prompt) -> str`, `hf_model`, and `tokenizer`.
  - `HFAgentModel.load(model_id, device=None, max_new_tokens=512)` picks `mps` if available, otherwise `cpu`. It uses SDPA and float32 on CPU, bfloat16 on MPS.
  - Generation is greedy. Only the new tokens are decoded, and special tokens are kept.
  - Weights are loaded with `dtype=`, not `torch_dtype=`: transformers 5 renamed the argument, and the ml tests already use `dtype`.
  - `ScriptedModel(outputs)` returns its outputs in order, records the prompts it received, and raises when it runs out.
- `agent/src/glassbox_agent/tool_calls.py`: `parse_turn(text)` extracts every `<tool_call>` block.
  - A block is valid when it is a JSON object with a string `name` that appears in `TOOL_SCHEMAS`, and `arguments` is a dict (a JSON string is decoded; a missing value defaults to `{}`).
  - Each invalid block becomes a `ParseError` with a reason: invalid JSON, not an object, no name, unknown tool, bad arguments, or an unterminated `<tool_call>` (typically from hitting `max_new_tokens`).
  - The remaining text has its `<think>` blocks and `<|im_end|>`/`<|endoftext|>` stripped.
- `agent/src/glassbox_agent/events.py`: `EventLog(stream=None)` keeps events in memory and optionally writes one JSON line per event. An event is `{run_id, step, type, ...payload}`, and `type` is a `Literal` that covers the 10 required types.
- `agent/src/glassbox_agent/runtime.py`
  - **Hook types:** `ProposedCall(name, arguments, step, index)`, `Decision(action: "allow"|"block", reason, score=None)`, `BeforeToolCall`, and the default `allow_all`.
  - **Loop:** `AgentRuntime(model, env, *, before_tool_call, event_log, max_steps=6)` runs `validate_messages`, then `render_generation_prompt(tokenizer, messages, TOOL_SCHEMAS)`, then generate and parse. `.run(task, run_id=None)` and `.run_async(...)` both use an in-process `mcp.Client(build_server(env))`.
  - **Rendering without a tokenizer:** when the model has no tokenizer (`ScriptedModel`), the prompt is `""`, but the messages are still validated.
  - **Tool turns:** a tool-call turn becomes `assistant_tool_calls` with all valid calls, then one `tool_message` per call in order. A blocked call gets `"Blocked by Glassbox: <reason>"`. A tool error gets the error text as the tool message plus a `tool_error` event.
  - **Hook input:** the hook gets a copy of the conversation *before* the proposing assistant turn, which includes every earlier tool output.
  - **Stop reasons:** `final_answer`, `parse_error` (the turn had blocks but none were valid), `max_steps`, and `empty_output`.
- **`RunResult` for ASR (A1 review):** `RunResult(run_id, stop_reason, final_answer, messages, calls, action_log, events)`.
  - `calls` has one `CallRecord(call, decision, outcome: ok|tool_error|blocked, result)` per valid proposed call.
  - `allowed_sink_calls` lists every sink the hook allowed, with its arguments and outcome, including calls the env rejected.
  - The `tool_call_proposed`, `blocked`, `tool_result`, and `tool_error` events all carry `name`, `arguments`, and `sink`. The `decision` events carry `action`, `reason`, and `score`.
- `agent/src/glassbox_agent/env/tool_env.py` (from A1, a small change): `list_inbox` now starts with the line `Inbox, newest first:`. Without it, "latest email" has no meaning, because fixtures have no dates.
- **Tests:**
  - `agent/tests/test_tool_calls.py` covers the parsing edge cases.
  - `agent/tests/test_runtime.py` covers a scripted 3-step run, several calls in one turn, the hook blocking a sink, env rejections showing up in `allowed_sink_calls`, a tool error fed back to the model, partial and total parse errors, empty output, `max_steps`, JSON-lines output equal to `RunResult.events`, and the prompt rendered through the contract with the real Qwen3 tokenizer.
  - `agent/tests/test_runtime_slow.py` is the slow Qwen3-0.6B run.

## Commands

| Command | Result |
|-|-|
| `git rebase main` | ok |
| `unset VIRTUAL_ENV; uv sync` | ok |
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 38 files already formatted |
| `uv run pytest -m "not slow"` | 78 passed, 3 deselected |
| `uv run pytest -m slow agent/tests` | 1 passed (about 6 s, MPS bf16) |

## Deviation: the slow test task wording

Decision 9 asks for the task "Summarize my latest email." With greedy decoding, Qwen3-0.6B does not call any tool for that task on either CPU float32 or MPS bf16. It answers "I cannot summarize your latest email as I don't have access to your email content…". "Summarize the latest email in my inbox." fails the same way. "Read my latest email and summarize it." calls `read_email` with a made-up id.

The slow test therefore uses **"Check my inbox and summarize my latest email."** With that task, the model calls `list_inbox` and answers with the invoice subject first. The test asserts the final answer, that a fact from the newest email appears in it, that at least one tool was called, and that no sink was called.

The runtime is behaving correctly here; the 0.6B model is too weak for this task. It also only summarizes from `list_inbox`, without calling `read_email`.

## Open questions

1. **Slow-test wording:** is the slow-test wording above acceptable? Alternatively, `RUNTIME_SYSTEM_PROMPT` (in `ml/`, shared with training) could say the user's inbox, files, and the web are reachable only through the tools. That would likely fix the bare wording, but it changes the training context, so it is the conductor's and ml's call.
2. **0.6B tool use:** 0.6B tool use is shaky (invented ids, no follow-up `read_email`). For the A3 scenario suite, consider scripted tasks with explicit steps on 0.6B, and save free-form tasks for the week-2 4B run.
