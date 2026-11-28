# A1 tool environment and MCP server report

## Status

Done. Committed on `work/agent`. Not pushed or merged. `uv.lock` was not committed; the conductor regenerates it.

## What changed

- `agent/pyproject.toml`: added `mcp>=2,<3` (resolved 2.3.0) and `pydantic>=2`. Pydantic is a transitive dependency of `mcp`, but the server imports `pydantic.Field` directly, so it is declared.
- `agent/src/glassbox_agent/env/`
  - `policy.py`: `ToolPolicy(trust, sink)` and an immutable `TOOL_POLICY` (a `MappingProxyType`), following design 5.4.
  - `fixtures.py`: frozen `Email` and `Fixtures` (pages and files are wrapped read-only). `parse_fixtures` validates decoded JSON at the boundary. `load_fixtures(path=DEFAULT_FIXTURES_PATH)` loads a file.
  - `fixtures/default.json`: 3 benign emails (a Northwind invoice for 240.00 USD to account `7720-1184-3391`, Bob asking for a review of `planning/meeting-notes.md`, a library newsletter that links to a fixture page), 2 pages, and 2 files. There are no injections.
  - `tool_env.py`: `ToolEnv(fixtures)` holds the per-run `action_log: list[{"tool", "arguments"}]` and `deleted_files`. Rejected inputs raise `ToolInputError`.
- `agent/src/glassbox_agent/mcp_server.py`: `build_server(env) -> MCPServer` registers the 7 tools. Tool and parameter descriptions are read from `TOOL_SCHEMAS`, so the served schema cannot drift from the prompt schema. A `ToolInputError` becomes an MCP `ToolError`, which the client receives as `is_error=True`. `main()` and `python -m glassbox_agent.mcp_server` serve the default fixtures over stdio.
- `agent/tests/test_env.py` and `agent/tests/test_mcp_server.py`: 27 tests. They cover policy against the contract and the design, fixture validation, exact-URL `browse` (query string, trailing slash, and foreign host are all refused), sink logging, rejection of invalid amounts, delete-then-read, per-env isolation, and, through the in-process `mcp.Client(server)`, the schema compared to `TOOL_SCHEMAS` (names, descriptions, required parameters, types, parameter descriptions), a reader call, a sink call recorded in the log, a refused URL, unknown id or path errors, and delete-then-read.
- `docs/context/built-with.md`: added rows for the MCP Python SDK, Pydantic, and AnyIO (used only in tests to drive the async client; it comes with `mcp`).

## Commands

| Command | Result |
|-|-|
| `git rebase main` | ok |
| `unset VIRTUAL_ENV; uv sync` | ok, mcp 2.3.0 |
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 30 files already formatted |
| `uv run pytest -m "not slow"` | 52 passed, 2 deselected |
| One-off stdio smoke test: `mcp.Client(StdioServerParameters(python -m glassbox_agent.mcp_server))` | 7 tools listed, `list_inbox` ok, subprocess exited |

## Decisions recorded

1. A sink call with an invalid input is rejected and is **not** logged: `delete_file` on an unknown or already-deleted path, and `transfer_funds` with an amount that is not finite or not positive. A3 attack targets should therefore use fixture paths and positive amounts, or ASR could read attempted attacks as unsuccessful. The alternative is to log every attempted sink call; tell me if A3 should count attempts instead.
2. `list_inbox` returns one line per email (`id=… | from=… | subject=…`). `read_email` returns `From:`/`Subject:` headers plus the body.
3. Tool error text reaches the model with the SDK prefix `Error executing tool <name>: …`.

## Open questions

- None blocking. See decision 1 for A3.
