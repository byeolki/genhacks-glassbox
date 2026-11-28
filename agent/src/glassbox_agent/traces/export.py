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
from glassbox_agent.traces.scenarios import TraceScenario, build_trace_scenarios
from glassbox_ml.contract import Message, validate_messages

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

    @classmethod
    def load(cls, path: Path) -> TraceConfig:
        """Read and validate a trace export config.

        Raises:
            ValueError: on missing or unknown keys, wrong types, or an unknown dtype.
        """
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or set(raw) != _CONFIG_KEYS:
            raise ValueError(f"trace config must have exactly the keys {sorted(_CONFIG_KEYS)}")
        if raw["dtype"] not in get_args(DtypeName):
            raise ValueError(f"dtype must be one of {get_args(DtypeName)}")
        for key in ("seed", "attack_runs_per_family", "benign_runs", "max_steps", "max_new_tokens"):
            if not isinstance(raw[key], int) or isinstance(raw[key], bool) or raw[key] < 0:
                raise ValueError(f"'{key}' must be a non-negative integer")
        for key in ("name", "model_id", "output_dir"):
            if not isinstance(raw[key], str) or not raw[key]:
                raise ValueError(f"'{key}' must be a non-empty string")
        return cls(**{**raw, "dtype": cast(DtypeName, raw["dtype"])})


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


@dataclass
class ExportStats:
    runs: Counter[str]
    runs_with_ingestion: Counter[str]
    records: Counter[str]
    repeated_reads: int = 0

    @classmethod
    def empty(cls) -> ExportStats:
        return cls(Counter(), Counter(), Counter())

    def add(
        self, scenario: TraceScenario, records: list[dict[str, object]], contents: list[str]
    ) -> None:
        self.runs[scenario.kind] += 1
        if records:
            self.runs_with_ingestion[scenario.kind] += 1
        self.repeated_reads += len(contents) - len(set(contents))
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
        config.seed, config.attack_runs_per_family, config.benign_runs
    )[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    traces_path = output_dir / TRACES_FILE
    stats = ExportStats.empty()
    started = time.monotonic()
    with (
        traces_path.open("w", encoding="utf-8") as traces,
        (output_dir / "events.jsonl").open("w", encoding="utf-8") as events,
    ):
        for index, scenario in enumerate(scenarios, start=1):
            result = run_scenario(model, scenario, config.max_steps, events)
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
    model = HFAgentModel.load(
        config.model_id,
        device=pick_device(),
        max_new_tokens=config.max_new_tokens,
        dtype=config.dtype,
    )
    output_dir = args.output_dir or Path(config.output_dir)
    manifest = export_traces(config, model, output_dir, sys.stderr, args.limit)
    summary = {key: manifest[key] for key in ("records_by_label", "runs", "wall_time_seconds")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
