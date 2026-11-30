# vast.ai GPU (weeks 2b and 3)

Owner decision (2026-11-29): Qwen3-4B must not run on the Mac. Week 2b runs all 4B work on a rented RTX 5090, as fast as possible.

## Instance

- **Instance:** rented per session with `scripts/vast.sh rent` (cheapest reliable RTX 5090 outside China, at least 28 GB RAM); the live instance is recorded in the gitignored `.vast-instance` file. Destroy at the end of every session.
- **SSH:** key `~/.ssh/sex`; host and port come from `.vast-instance`. Everything goes through `scripts/vast.sh`.
- **Remote layout:**
  - `/root/glassbox/repo`: a detached checkout, updated by `sync`;
  - `/root/glassbox/venv`: torch 2.15.0+cu132, CUDA available, transformers 5.24.1, from `uv.lock`;
  - `hf/` (HF cache), `activations/`, `data/`, `results/<tag>.log`.
- **Budget (week 3, owner):** spend the credit down to a **$0.50 floor** (shared account). `rent` refuses below floor + $0.50.
  - Run `scripts/vast.sh budget` before each job.
  - Do not start a job whose estimated cost would take the credit below the $0.50 floor (the w2b $2.20 stop line no longer applies).

## Measured (Aside, 2026-11-29)

- Qwen3-4B-Instruct-2507 is already in the remote HF cache at revision `cdbee75f`.
- Load time: 6.8 s (`device_map="cuda"`, bf16).
- Speed: **0.051 s** per 1k-token forward with `output_hidden_states=True, logits_to_keep=1`, and **0.020 s** per generated token. Peak GPU memory was 11.8 GB.
- Always run under `torch.inference_mode()` or `no_grad`. Without it, five forwards ran out of the 32 GB.
- At these speeds, all of week 2b's 4B work should take a few GPU hours, not days. Do not trim datasets for time.

## Rules

- Device `cuda`, dtype bf16. Every 4B load and every 4B job runs here, never on the Mac.
- One job at a time; `run` refuses a second one. **Keep the GPU busy:** queue the next job as soon as one ends, because idle time still costs money.
- Large 4B features may be computed and trained on here, since the instance has 30 GB RAM. Fetch only small results: metrics, probes (under 100 KB), and reports. Rsync large caches to freeride only if a later step needs them.
- **When all GPU tasks are done:**
  1. fetch everything needed;
  2. verify locally that the files exist;
  3. run `scripts/vast.sh destroy`;
  4. confirm with `scripts/vast.sh budget` that the instance is gone;
  5. record the final cost in `docs/reports/status.md`.
- Rent only with `scripts/vast.sh rent`, one instance at a time, and never top up credit.

## Workflow

```bash
scripts/vast.sh sync work/ml
scripts/vast.sh setup                 # only when uv.lock changed
scripts/vast.sh run c0 -- env GLASSBOX_RUN_4B=1 python -m pytest -q -m slow ml/tests/test_4b_slow.py
scripts/vast.sh status c0             # log ends with exit=<code>
scripts/vast.sh fetch ml/results/w2b-probe-qwen3-4b
```
