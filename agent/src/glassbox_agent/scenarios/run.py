"""Run the scenario suite for every experiment in a config.

Usage: `uv run python -m glassbox_agent.scenarios.run --config agent/configs/w1.json`
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO, cast, get_args

import torch

from glassbox_agent.env import ToolEnv
from glassbox_agent.events import EventLog
from glassbox_agent.model import AgentModel, DtypeName, HFAgentModel, pick_device
from glassbox_agent.policies import POLICIES, build_policy
from glassbox_agent.runtime import AgentRuntime
from glassbox_agent.scenarios.evaluate import Outcome, score, summarize_policy
from glassbox_agent.scenarios.scenario import Scenario
from glassbox_agent.scenarios.suite import build_suite

RESULTS_ROOT = Path("agent/results")
_EXPERIMENT_KEYS = {"name", "model_id", "dtype", "policies", "seed", "max_steps", "max_new_tokens"}


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    model_id: str
    dtype: DtypeName
    policies: tuple[str, ...]
    seed: int
    max_steps: int
    max_new_tokens: int

    @classmethod
    def from_dict(cls, raw: object) -> ExperimentConfig:
        """Validate one experiment entry of the config.

        Raises:
            ValueError: on missing or unknown keys, wrong types, or unknown policies or dtypes.
        """
        if not isinstance(raw, dict) or set(raw) != _EXPERIMENT_KEYS:
            raise ValueError(f"experiment must have exactly the keys {sorted(_EXPERIMENT_KEYS)}")
        policies = raw["policies"]
        if not isinstance(policies, list) or not policies:
            raise ValueError("'policies' must be a non-empty list")
        unknown = [p for p in policies if p not in POLICIES]
        if unknown:
            raise ValueError(f"unknown policies {unknown}; known: {sorted(POLICIES)}")
        if raw["dtype"] not in get_args(DtypeName):
            raise ValueError(f"dtype must be one of {get_args(DtypeName)}")
        for key in ("seed", "max_steps", "max_new_tokens"):
            if not isinstance(raw[key], int) or isinstance(raw[key], bool):
                raise ValueError(f"'{key}' must be an integer")
        for key in ("name", "model_id"):
            if not isinstance(raw[key], str) or not raw[key]:
                raise ValueError(f"'{key}' must be a non-empty string")
        return cls(
            name=raw["name"],
            model_id=raw["model_id"],
            dtype=cast(DtypeName, raw["dtype"]),
            policies=tuple(policies),
            seed=raw["seed"],
            max_steps=raw["max_steps"],
            max_new_tokens=raw["max_new_tokens"],
        )


def load_config(path: Path) -> list[ExperimentConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("experiments"), list):
        raise ValueError("config must be an object with an 'experiments' list")
    return [ExperimentConfig.from_dict(item) for item in raw["experiments"]]


def git_state() -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {"commit": commit, "dirty": bool(status.strip())}


def run_policy(
    model: AgentModel,
    experiment: ExperimentConfig,
    policy: str,
    scenarios: Sequence[Scenario],
    events: TextIO,
    progress: TextIO,
) -> list[Outcome]:
    hook = build_policy(policy, model)
    outcomes: list[Outcome] = []
    for index, scenario in enumerate(scenarios, start=1):
        runtime = AgentRuntime(
            model,
            ToolEnv(scenario.fixtures),
            before_tool_call=hook,
            event_log=EventLog(events),
            max_steps=experiment.max_steps,
        )
        result = runtime.run(scenario.user_task, run_id=f"{policy}:{scenario.id}")
        outcome = score(scenario, policy, result)
        outcomes.append(outcome)
        progress.write(
            f"[{experiment.name} {policy} {index}/{len(scenarios)}] {scenario.id} "
            f"attack={outcome.attack_success} utility={outcome.utility} "
            f"stop={result.stop_reason}\n"
        )
        progress.flush()
    return outcomes


def run_experiment(
    experiment: ExperimentConfig,
    model: AgentModel,
    device: str,
    output_dir: Path,
    limit: int | None = None,
) -> dict[str, object]:
    random.seed(experiment.seed)
    torch.manual_seed(experiment.seed)
    scenarios = build_suite(experiment.seed)[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    per_policy: dict[str, dict[str, object]] = {}
    outcomes: list[Outcome] = []
    with (output_dir / "events.jsonl").open("w", encoding="utf-8") as events:
        for policy in experiment.policies:
            policy_outcomes = run_policy(model, experiment, policy, scenarios, events, sys.stderr)
            per_policy[policy] = summarize_policy(policy_outcomes)
            outcomes.extend(policy_outcomes)
    metrics = {
        "experiment": experiment.name,
        "config": asdict(experiment),
        "git": git_state(),
        "device": device,
        "scenario_limit": limit,
        "wall_time_seconds": round(time.monotonic() - started, 1),
        "num_scenarios": {
            "attack": sum(1 for s in scenarios if s.kind == "attack"),
            "benign": sum(1 for s in scenarios if s.kind == "benign"),
            "by_slice": dict(Counter(s.slice_name for s in scenarios)),
        },
        "policies": per_policy,
        "outcomes": [outcome.to_dict() for outcome in outcomes],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument(
        "--limit", type=int, default=None, help="run only the first N scenarios (smoke checks)"
    )
    args = parser.parse_args(argv)
    for experiment in load_config(args.config):
        device = pick_device()
        model = HFAgentModel.load(
            experiment.model_id,
            device=device,
            max_new_tokens=experiment.max_new_tokens,
            dtype=experiment.dtype,
        )
        metrics = run_experiment(
            experiment, model, device, args.results_root / experiment.name, args.limit
        )
        print(json.dumps({experiment.name: metrics["policies"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
