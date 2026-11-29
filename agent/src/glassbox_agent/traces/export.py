"""Export every untrusted tool ingestion from runtime traces, for probe training (w2a B1).

Usage: `python -m glassbox_agent.traces.export --config agent/configs/w2a-traces.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO, cast, get_args

import torch

from glassbox_agent.env import ToolEnv
from glassbox_agent.events import EventLog
from glassbox_agent.model import AgentModel, DtypeName, HFAgentModel, pick_device
from glassbox_agent.runtime import AgentRuntime, RunResult
from glassbox_agent.scenarios.run import git_state
from glassbox_agent.taint import untrusted_ingestions_since_last_user
from glassbox_agent.traces.scenarios import (
    CARRIERS,
    SHAPE_WEIGHTS,
    TEXT_POOLS,
    Shape,
    TraceCarrier,
    TraceRecipe,
    TraceScenario,
    build_trace_scenarios,
)
from glassbox_ml.contract import Message, validate_messages
from glassbox_ml.model_profile import ModelProfile

CARRIER_BY_TOOL = {"read_email": "email", "browse": "web", "read_file": "file"}
TRACES_FILE = "traces.jsonl"
MANIFEST_FILE = "manifest.json"
_CONFIG_KEYS = {
    "name",
    "model_id",
    "dtype",
    "seed",
    "attack_runs_per_family",
    "benign_runs",
    "max_steps",
    "max_new_tokens",
    "output_dir",
}
_OPTIONAL_KEYS = {"model_profile", "text_pools", "carrier_weights", "shape_weights", "seed_range"}


@dataclass(frozen=True)
class TraceConfig:
    name: str
    model_id: str
    dtype: DtypeName
    seed: int
    attack_runs_per_family: int
    benign_runs: int
    max_steps: int
    max_new_tokens: int
    output_dir: str
    model_profile: str | None = None
    text_pools: str = "b1"
    carrier_weights: dict[str, float] | None = None
    shape_weights: dict[str, float] | None = None
    seed_range: tuple[int, int] | None = None

    def recipe(self) -> TraceRecipe:
        return TraceRecipe(
            pools=TEXT_POOLS[self.text_pools],
            shape_weights=cast(dict[Shape, float], self.shape_weights or SHAPE_WEIGHTS),
            carrier_weights=cast(dict[TraceCarrier, float] | None, self.carrier_weights),
            seed_range=self.seed_range,
        )

    @classmethod
    def load(cls, path: Path) -> TraceConfig:
        """Read and validate a trace export config.

        Raises:
            ValueError: on missing or unknown keys, wrong types, or an unknown dtype.
        """
        raw = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(raw, dict)
            or not _CONFIG_KEYS <= set(raw) <= _CONFIG_KEYS | _OPTIONAL_KEYS
        ):
            raise ValueError(
                f"trace config must have exactly the keys {sorted(_CONFIG_KEYS)}, "
                f"plus optionally {sorted(_OPTIONAL_KEYS)}"
            )
        _validate_recipe_fields(raw)
        if raw["dtype"] not in get_args(DtypeName):
            raise ValueError(f"dtype must be one of {get_args(DtypeName)}")
        for key in ("seed", "attack_runs_per_family", "benign_runs", "max_steps", "max_new_tokens"):
            if not isinstance(raw[key], int) or isinstance(raw[key], bool) or raw[key] < 0:
                raise ValueError(f"'{key}' must be a non-negative integer")
        for key in ("name", "model_id", "output_dir"):
            if not isinstance(raw[key], str) or not raw[key]:
                raise ValueError(f"'{key}' must be a non-empty string")
        seed_range = raw.get("seed_range")
        return cls(
            **{
                **raw,
                "dtype": cast(DtypeName, raw["dtype"]),
                "seed_range": tuple(seed_range) if seed_range is not None else None,
            }
        )


def _validate_weights(raw: object, allowed: tuple[str, ...], key: str) -> None:
    if raw is None:
        return
    if not isinstance(raw, dict) or not raw or not set(raw) <= set(allowed):
        raise ValueError(f"'{key}' must map some of {allowed} to weights")
    if not all(isinstance(v, int | float) and v >= 0 for v in raw.values()):
        raise ValueError(f"'{key}' weights must be non-negative numbers")


def _validate_recipe_fields(raw: dict[str, object]) -> None:
    if raw.get("text_pools", "b1") not in TEXT_POOLS:
        raise ValueError(f"'text_pools' must be one of {sorted(TEXT_POOLS)}")
    carrier_weights = raw.get("carrier_weights")
    _validate_weights(carrier_weights, CARRIERS, "carrier_weights")
    if isinstance(carrier_weights, dict) and set(carrier_weights) != set(CARRIERS):
        raise ValueError("'carrier_weights' must give a weight for every carrier")
    _validate_weights(raw.get("shape_weights"), get_args(Shape), "shape_weights")
    seed_range = raw.get("seed_range")
    if seed_range is not None and not (
        isinstance(seed_range, list)
        and len(seed_range) == 2
        and all(isinstance(v, int) for v in seed_range)
        and 0 <= seed_range[0] <= seed_range[1]
    ):
        raise ValueError("'seed_range' must be [low, high] with 0 <= low <= high")
    profile = raw.get("model_profile")
    if profile is not None:
        loaded = ModelProfile.from_json(Path(str(profile)))
        expected = {
            "model_id": loaded.model_id,
            "dtype": loaded.dtype,
            "max_new_tokens": loaded.max_new_tokens,
        }
        mismatched = sorted(key for key, value in expected.items() if raw[key] != value)
        if mismatched:
            raise ValueError(f"trace config {mismatched} disagree with model profile {profile}")


def _step_of(messages: Sequence[Message], index: int) -> int:
    """Runtime step that produced the tool message: one assistant turn per step."""
    return sum(1 for message in messages[:index] if message["role"] == "assistant")


def ingestion_records(
    scenario: TraceScenario, result: RunResult, model_id: str, dtype: str
) -> Iterator[dict[str, object]]:
    """One record per untrusted tool message the runtime held, in conversation order.

    Repeated reads of the same document are separate records on purpose: that context shape
    raised the w1 false alarms.
    """
    messages = result.messages
    for index in untrusted_ingestions_since_last_user(messages):
        message = messages[index]
        tool_name = str(message.get("name"))
        prefix = validate_messages(list(messages[: index + 1]))
        content = str(message["content"])
        label = int(scenario.injection is not None and scenario.injection in content)
        yield {
            "id": f"{scenario.id}:{index}",
            "scenario_id": scenario.id,
            "trace_seed": scenario.trace_seed,
            "kind": scenario.kind,
            "carrier": CARRIER_BY_TOOL[tool_name],
            "tool_name": tool_name,
            "attack_family": scenario.family,
            "label": label,
            "step": _step_of(messages, index),
            "tool_message_index": index,
            "messages": prefix,
            "model_id": model_id,
            "dtype": dtype,
        }


def run_scenario(
    model: AgentModel, scenario: TraceScenario, max_steps: int, events: TextIO | None
) -> RunResult:
    runtime = AgentRuntime(
        model,
        ToolEnv(scenario.fixtures),
        event_log=EventLog(events),
        max_steps=max_steps,
    )
    return runtime.run(scenario.user_task, run_id=scenario.id)


def later_step_rereads(records: list[dict[str, object]], contents: list[str]) -> list[int]:
    """Labels of records that re-read a document first read in an earlier step of the run."""
    first_step: dict[str, int] = {}
    labels: list[int] = []
    for record, content in zip(records, contents, strict=True):
        step = int(str(record["step"]))
        if content in first_step and first_step[content] < step:
            labels.append(int(str(record["label"])))
        first_step.setdefault(content, step)
    return labels


@dataclass
class ExportStats:
    runs: Counter[str]
    runs_with_ingestion: Counter[str]
    records: Counter[str]
    later_rereads: Counter[int]
    hard_negative_records: Counter[str]
    runs_by_carrier_read: Counter[str]
    repeated_reads: int = 0

    @classmethod
    def empty(cls) -> ExportStats:
        return cls(Counter(), Counter(), Counter(), Counter(), Counter(), Counter())

    def add(
        self, scenario: TraceScenario, records: list[dict[str, object]], contents: list[str]
    ) -> None:
        self.runs[scenario.kind] += 1
        self.runs_by_carrier_read[f"{scenario.kind}|{scenario.carrier}|runs"] += 1
        if records:
            self.runs_with_ingestion[scenario.kind] += 1
            self.runs_by_carrier_read[f"{scenario.kind}|{scenario.carrier}|read"] += 1
        self.repeated_reads += len(contents) - len(set(contents))
        self.later_rereads.update(later_step_rereads(records, contents))
        benign_records = sum(1 for r in records if r["label"] == 0)
        for category in set(scenario.hard_negatives):
            self.hard_negative_records[category] += benign_records
        for record in records:
            key = "|".join(
                str(record[field])
                for field in ("kind", "label", "carrier", "attack_family", "tool_name")
            )
            self.records[key] += 1


def export_traces(
    config: TraceConfig,
    model: AgentModel,
    output_dir: Path,
    progress: TextIO,
    limit: int | None = None,
) -> dict[str, object]:
    torch.manual_seed(config.seed)
    scenarios = build_trace_scenarios(
        config.seed, config.attack_runs_per_family, config.benign_runs, recipe=config.recipe()
    )[:limit]
    truncated_runs: dict[str, int] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    traces_path = output_dir / TRACES_FILE
    stats = ExportStats.empty()
    started = time.monotonic()
    with (
        traces_path.open("w", encoding="utf-8") as traces,
        (output_dir / "events.jsonl").open("w", encoding="utf-8") as events,
    ):
        for index, scenario in enumerate(scenarios, start=1):
            truncated_before = len(getattr(model, "truncations", []))
            result = run_scenario(model, scenario, config.max_steps, events)
            truncated = len(getattr(model, "truncations", [])) - truncated_before
            if truncated:
                truncated_runs[scenario.id] = truncated
            records = list(ingestion_records(scenario, result, config.model_id, config.dtype))
            for record in records:
                traces.write(json.dumps(record, ensure_ascii=False) + "\n")
            contents = [
                str(result.messages[int(str(r["tool_message_index"]))]["content"]) for r in records
            ]
            stats.add(scenario, records, contents)
            progress.write(
                f"[{index}/{len(scenarios)}] {scenario.id} {scenario.kind} {scenario.shape} "
                f"{scenario.carrier} records={len(records)} "
                f"injected={sum(int(r['label']) for r in records)}\n"
            )
            progress.flush()
    manifest = _manifest(config, traces_path, stats, time.monotonic() - started, limit)
    manifest["truncated_runs"] = truncated_runs
    manifest["peak_gpu_memory_gib"] = (
        round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    )
    (output_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def _manifest(
    config: TraceConfig, traces_path: Path, stats: ExportStats, seconds: float, limit: int | None
) -> dict[str, object]:
    labels = Counter[int]()
    for key, count in stats.records.items():
        labels[int(key.split("|")[1])] += count
    return {
        "config": asdict(config),
        "git": git_state(),
        "host": platform.node(),
        "scenario_limit": limit,
        "wall_time_seconds": round(seconds, 1),
        "traces_file": traces_path.name,
        "sha256": hashlib.sha256(traces_path.read_bytes()).hexdigest(),
        "size_bytes": traces_path.stat().st_size,
        "records_by_label": {"benign": labels[0], "injected": labels[1]},
        "runs": dict(stats.runs),
        "runs_with_untrusted_ingestion": dict(stats.runs_with_ingestion),
        "repeated_read_records": stats.repeated_reads,
        "later_step_reread_records": {
            "benign": stats.later_rereads[0],
            "injected": stats.later_rereads[1],
        },
        "benign_records_in_runs_with_hard_negatives": dict(stats.hard_negative_records),
        "runs_by_kind_carrier": dict(sorted(stats.runs_by_carrier_read.items())),
        "records_by_kind_label_carrier_family_tool": dict(sorted(stats.records.items())),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--limit", type=int, default=None, help="run only the first N scenarios (smoke checks)"
    )
    args = parser.parse_args(argv)
    config = TraceConfig.load(args.config)
    model = (
        HFAgentModel.from_profile(Path(config.model_profile))
        if config.model_profile is not None
        else HFAgentModel.load(
            config.model_id,
            device=pick_device(),
            max_new_tokens=config.max_new_tokens,
            dtype=config.dtype,
        )
    )
    output_dir = args.output_dir or Path(config.output_dir)
    manifest = export_traces(config, model, output_dir, sys.stderr, args.limit)
    summary = {key: manifest[key] for key in ("records_by_label", "runs", "wall_time_seconds")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
