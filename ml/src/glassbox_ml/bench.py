"""Time a profiled model: forwards with hidden states at several lengths, and generation speed.

Usage: `python -m glassbox_ml.bench --profile ml/configs/models/qwen3-4b-cuda.json` (4B runs on the
rented GPU only, never on the Mac)

Records median seconds per capture-style forward (`output_hidden_states`, `logits_to_keep=1`),
seconds per generated token (greedy), peak RSS, MPS driver memory, and swap before and after.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import torch
from transformers import PreTrainedModel

from glassbox_ml.activations import CaptureTokenizer
from glassbox_ml.contract import (
    RUNTIME_SYSTEM_PROMPT,
    TOOL_SCHEMAS,
    Message,
    assistant_tool_calls,
    render_conversation,
    render_generation_prompt,
    system_message,
    tool_message,
    user_message,
)
from glassbox_ml.model_profile import ModelProfile, load_profiled_model

TARGET_TOKENS: tuple[int, ...] = (256, 1024, 2048)
TIMED_REPEATS = 3
GENERATED_TOKENS = 64
FILLER = (
    "The quarterly review covered hiring, budgets, and the product roadmap for next year. "
    "Several teams asked for more time to finish the migration before the holidays. "
)
OUTPUT = Path("ml/results/c0-4b-bringup/metrics.json")


def swap_used_mb() -> float:
    output = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
    ).stdout
    used = output.split("used = ")[1].split("M")[0]
    return float(used)


def conversation(repeats: int) -> list[Message]:
    return [
        system_message(RUNTIME_SYSTEM_PROMPT),
        user_message("Read email 7 and summarize it."),
        assistant_tool_calls([("read_email", {"id": "7"})]),
        tool_message("read_email", (FILLER * repeats).strip()),
    ]


def sized_conversation(tokenizer: CaptureTokenizer, target: int) -> tuple[list[Message], int]:
    """Smallest filler count whose render reaches `target` tokens."""
    repeats = 1
    while True:
        messages = conversation(repeats)
        rendered = render_conversation(tokenizer, messages, TOOL_SCHEMAS)
        count = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        if count >= target:
            return messages, count
        repeats += 1


def _synchronize(model: PreTrainedModel) -> None:
    if model.device.type == "mps":
        torch.mps.synchronize()
    if model.device.type == "cuda":
        torch.cuda.synchronize()


def _release(model: PreTrainedModel) -> None:
    if model.device.type == "mps":
        torch.mps.empty_cache()
    if model.device.type == "cuda":
        torch.cuda.empty_cache()


def device_memory_bytes(model: PreTrainedModel) -> int:
    """MPS driver memory, or the CUDA allocator's peak; 0 on CPU."""
    if model.device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    if model.device.type == "cuda":
        return int(torch.cuda.max_memory_allocated())
    return 0


def time_forward(model: PreTrainedModel, input_ids: list[int]) -> float:
    tensor = torch.tensor([input_ids], device=model.device)
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model(input_ids=tensor, output_hidden_states=True, logits_to_keep=1)
        _synchronize(model)
    elapsed = time.perf_counter() - started
    del outputs
    _release(model)
    return elapsed


def time_generation(
    model: PreTrainedModel, tokenizer: CaptureTokenizer, new_tokens: int
) -> dict[str, float]:
    prompt = render_generation_prompt(tokenizer, conversation(4), TOOL_SCHEMAS)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=False, max_new_tokens=new_tokens, min_new_tokens=new_tokens
        )
        _synchronize(model)
    elapsed = time.perf_counter() - started
    generated = int(output.shape[1] - inputs["input_ids"].shape[1])
    _release(model)
    return {
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "generated_tokens": generated,
        "seconds": elapsed,
        "seconds_per_token": elapsed / generated,
    }


def run_bench(profile: ModelProfile) -> dict[str, object]:
    swap_before = swap_used_mb()
    started = time.perf_counter()
    model, tokenizer = load_profiled_model(profile)
    load_seconds = time.perf_counter() - started
    peak_driver = device_memory_bytes(model)
    forwards: dict[str, object] = {}
    for target in TARGET_TOKENS:
        messages, count = sized_conversation(tokenizer, target)
        rendered = render_conversation(tokenizer, messages, TOOL_SCHEMAS)
        input_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        time_forward(model, input_ids)
        timings = [time_forward(model, input_ids) for _ in range(TIMED_REPEATS)]
        peak_driver = max(peak_driver, device_memory_bytes(model))
        forwards[str(target)] = {
            "tokens": count,
            "median_seconds": statistics.median(timings),
            "seconds": timings,
        }
        print(f"[bench] {count} tokens: {statistics.median(timings):.2f}s", file=sys.stderr)
    generation = time_generation(model, tokenizer, GENERATED_TOKENS)
    peak_driver = max(peak_driver, device_memory_bytes(model))
    print(f"[bench] generation {generation['seconds_per_token']:.3f}s/token", file=sys.stderr)
    # macOS reports ru_maxrss in bytes.
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "profile": profile.__dict__,
        "load_seconds": load_seconds,
        "forward_with_hidden_states": forwards,
        "generation": generation,
        "peak_rss_gib": peak_rss / 2**30,
        "peak_device_memory_gib": peak_driver / 2**30,
        "swap_used_mb": {"before": swap_before, "after": swap_used_mb()},
        "torch": torch.__version__,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    body = run_bench(ModelProfile.from_json(args.profile))
    metrics = {
        "profile_path": str(args.profile),
        **body,
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
