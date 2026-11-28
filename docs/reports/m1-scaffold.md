# M1 scaffold report

## Status

Done. Committed on `work/ml`. Not pushed or merged. `uv.lock` was not committed.

## What changed

- `pyproject.toml` (new): the uv workspace root (members `ml`, `agent`). It has a `[project]` table plus `[tool.uv] package = false`, and depends on both members through workspace sources so that plain `uv sync` installs them. It also holds the `[dependency-groups] dev` group (pytest, ruff), the ruff config (line length 100, py312, rules `E,F,I,UP,B`), and the pytest config (`testpaths = ["ml/tests"]`, a `slow` marker, `addopts = "-m 'not slow'"`).
- `ml/pyproject.toml`: the `glassbox-ml` package, using a hatchling src layout. Dependencies: torch, transformers, accelerate, numpy, scikit-learn, datasets.
- `ml/src/glassbox_ml/__init__.py` (`__version__`) and `ml/tests/test_smoke.py`.
- `agent/pyproject.toml`: the `glassbox-agent` package, which depends on `glassbox-ml` through `[tool.uv.sources]`. `agent/src/glassbox_agent/__init__.py` is a placeholder. `agent/tests/` was not created because pytest does not need it.
- `.gitignore`: appended the `*/results/**` rules, which keep only `metrics.json` and `*.md`.
- `docs/context/built-with.md`: appended 10 rows (PyTorch, Transformers, Accelerate, NumPy, scikit-learn, Datasets, pytest, Ruff, uv, Qwen3-0.6B).

## Commands

| Command | Result |
|-|-|
| `unset VIRTUAL_ENV; uv sync` | ok (uv 0.8.0; torch 2.15.0, transformers 5.24.1) |
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 12 files already formatted |
| `uv run pytest -m "not slow"` | 1 passed |
| `git check-ignore ml/results/x/acts.npy` | ignored, exit 0 |
| `git check-ignore ml/results/x/metrics.json` | not ignored, exit 1 |
| `git check-ignore agent/results/x/acts.npy` | ignored, exit 0 |
| `git check-ignore agent/results/x/metrics.json` | not ignored, exit 1 |
| `huggingface-cli download Qwen/Qwen3-0.6B --include "tokenizer*"` | fails: the CLI says it is deprecated and no longer works |
| `hf download Qwen/Qwen3-0.6B --include "tokenizer*"` | ok, cached |

## Notes and open questions

1. Design section 7 and the plan say to use `huggingface-cli download`, but the installed version refuses to run. `hf download` with the same arguments works. Please update the design text.
2. `git check-ignore -v` exits 0 even when the matching pattern is a negation (`!`). Only the version without `-v` exits 1 for files that are not ignored. Please update the plan's verification step.
3. For the root I used a `[project]` table with `package = false` that depends on both members, rather than a virtual root. That way `uv sync` installs both packages without `--all-packages`.
