# M8 housekeeping: stale activation cache

- Host: mac.
- `glassbox_ml.cache_prune` deletes activation cache directories (`activations/<model-slug>/<key>/`) whose key is not the current key of any probe config passed with `--config`. The current key is the dataset hash plus the capture code hash, as in M4.
- Safety checks: every candidate must resolve inside the repository's `activations/` directory and be reported as ignored by `git check-ignore`. All checks run before anything is deleted, so one bad path aborts the whole run. `--dry-run` only lists.
- Tests in `ml/tests/test_cache_prune.py` run on temporary git repositories:
  - only stale, ignored directories are removed;
  - paths outside `activations/`, and `activations/` itself, are refused;
  - a cache directory git does not ignore is refused and left in place;
  - a missing `activations/` has nothing stale.

## Run in the glassbox-ml worktree

`uv run python -m glassbox_ml.cache_prune --config ml/configs/w1-probe.json`

| Directory | Size | Action |
|-|-|-|
| `activations/qwen3-0.6b/366241ca51ee5a14/` | 568 MB | kept (current `synth_v2` key for `w1-probe.json`) |
| `activations/qwen3-0.6b/802954765b0f9f9d/` | 50 MB | kept (current LLMail key for `w1-probe.json`) |
| `activations/qwen3-0.6b/45d44f4b28eaf220/` | 567 MB | **removed** (the stale pre-`logits_to_keep` cache from M4 v1) |
| `activations/qwen3-0.6b/3cecafce446571ae/` | 568 MB | **removed** (`synth_v1` features, no longer referenced by any committed config) |

Deletion was permitted, so no path is left to list. Freed about 1.1 GB. `synth_v1` features can be rebuilt by checking out commit 68546eb and re-running `train`.
