# Home server (freeride)

A second machine for long CPU jobs, so the Mac stays free for MPS work (and later Qwen3-4B). Use it through `scripts/freeride.sh`, never by hand-written `docker run`.

## Facts (checked 2026-11-29)

- **Host:** `ssh.byeolki.me` (user `admin`), Debian, 20 CPU threads, 15 GiB RAM, about 11 GiB usually free.
- **GPU:** the RTX 3060's NVIDIA driver is currently down (`nvidia-smi` fails). Fixing it needs the owner's sudo password, so **CPU only**. Do not try to fix it.
- **Project data:** `/data/projects/glassbox/`:
  - `repo/`: a detached checkout, updated by `sync`;
  - `venv-linux/`: CPU torch;
  - `cache/hf`: HF cache, which already holds Qwen3-0.6B;
  - `activations/` and `data/`: symlinked into `repo/`;
  - `results/<tag>.log`: job logs.
- **Image:** `glassbox-runner:1` (the uv python3.12 slim image plus git).
- **Verified there:** fast tests 203 passed, slow tests 3 passed. Peak memory with Qwen3-0.6B in float32 was about 3.6 GiB, so jobs are capped at 6 GiB and 8 CPUs.

## Rules (from the host's `~/SERVER.md`, binding)

- **One heavy job at a time.** `run` refuses if another `job-` container is running, available memory is under 7 GiB, the root disk is over 80%, or load is over 12.
- **Every job runs in a container with hard limits.** No restart policies. Outputs go under `/data` only, never `~`, `/tmp`, or `/var`.
- **Never touch other containers or volumes.** Never prune. Never change system settings. Never use `sudo`.
- **Keep SSH calls short.** Poll with `status`. If SSH stalls at key exchange, the host is starved: stop retrying and report to Aside.

## What runs where

| Work | Where |
|-|-|
| Qwen3-0.6B activation extraction, probe training and sweeps, TF-IDF baselines, data generation, scenario suites on 0.6B | freeride (CPU) |
| Anything on Qwen3-4B, quick iteration, tests during development | Mac (MPS) |
| Anything needing more than 6 GiB RAM or a GPU | Mac, or ask Aside (paid GPU needs the owner) |

## Workflow

```bash
scripts/freeride.sh sync work/ml            # ship the branch (commit first; uncommitted changes are not sent)
scripts/freeride.sh setup                   # only when uv.lock changed; then poll: status setup
scripts/freeride.sh run m4-extract -- python -m glassbox_ml.train --config ml/configs/w1-probe.json
scripts/freeride.sh status m4-extract       # poll every few minutes; the log ends with exit=<code>
scripts/freeride.sh fetch ml/results/w1-probe-qwen3-0.6b
```

- **Commands run from the repo root** with the Linux venv on `PATH`, so use `python -m ...` directly, not `uv run`.
- **Results come back with `fetch`.** Commit them on the branch as usual. The same command must also reproduce on the Mac; record `host: freeride` in the experiment report.
- **CPU is slower than MPS for single forwards,** but it frees the Mac and can run unattended. Prefer freeride for any job expected to take over about 10 minutes.
