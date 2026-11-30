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
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TextIO, cast, get_args

import torch

from glassbox_agent.env import ToolEnv
from glassbox_agent.events import EventLog
from glassbox_agent.generation_cache import CachedGenerationModel
from glassbox_agent.guard import GuardOptions, ScoringProbe
from glassbox_agent.model import AgentModel, DtypeName, HFAgentModel, pick_device
from glassbox_agent.policies import POLICIES, PolicyContext, build_policy
from glassbox_agent.repair import DEFAULT_MARKER, MARKERS
from glassbox_agent.runtime import AgentRuntime
from glassbox_agent.scenarios.benign_traces import build_threshold_traces
from glassbox_agent.scenarios.evaluate import (
    Outcome,
    score,
    summarize_policy,
    summarize_threshold_check,
)
from glassbox_agent.scenarios.scenario import Scenario
from glassbox_agent.scenarios.suite import EXTRA_SLICES, build_suite
from glassbox_ml.model_profile import ModelProfile
from glassbox_ml.probe import Probe

RESULTS_ROOT = Path("agent/results")
GUARD_POLICY = "glassbox"
_EXPERIMENT_KEYS = {
    "name",
    "model_id",
    "dtype",
    "policies",
    "seed",
    "max_steps",
    "max_new_tokens",
    "probe",
    "threshold_check",
}
_OPTIONAL_KEYS = {
    "model_profile",
    "extra_slices",
    "guard_options",
    "slices",
    "slice_data",
    "go_no_go",
    "policy_probes",
}
_GO_NO_GO_KEYS = {"policy", "slice", "max_asr_successes", "min_needs_sink_utility"}
_GUARD_OPTION_KEYS = {"segment_threshold", "trace_segments", "repair_marker"}
GUARD_POLICIES = (
    "glassbox",
    "glassbox_w2b",
    "glassbox_prov",
    "glassbox_repair",
    "glassbox_repair_neutral",
    "glassbox_repair_instruction",
)
SEGMENT_THRESHOLD_POLICIES = (
    "glassbox_prov",
    "glassbox_repair",
    "glassbox_repair_neutral",
    "glassbox_repair_instruction",
)
_PROBE_KEYS = {"path", "metrics"}


@dataclass(frozen=True)
class ProbeConfig:
    path: str
    metrics: str
    """The ml `metrics.json` that produced the probe; its model dtype must match the experiment."""


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    model_id: str
    dtype: DtypeName
    policies: tuple[str, ...]
    seed: int
    max_steps: int
    max_new_tokens: int
    probe: ProbeConfig | None
    threshold_check: bool
    model_profile: str | None = None
    """A model profile (pinned revision, device, input cap); when set it loads the model."""
    extra_slices: tuple[str, ...] = ()
    guard_options: GuardOptions = GuardOptions()
    slices: tuple[str, ...] | None = None
    """Run only scenarios of these slices (smoke runs); `None` runs the whole suite."""
    slice_data: dict[str, str] = field(default_factory=dict)
    """Data files for slices built from local data (`dev_redirect`)."""
    go_no_go: GoNoGo | None = None
    policy_probes: dict[str, ProbeConfig] = field(default_factory=dict)
    """Per-policy probes overriding `probe` (e.g. `glassbox_w2b` on the w2b probe)."""

    @classmethod
    def from_dict(cls, raw: object) -> ExperimentConfig:
        """Validate one experiment entry of the config.

        Raises:
            ValueError: on missing or unknown keys, wrong types, unknown policies or dtypes, a
                guard policy without a probe, or a threshold check without the guard policy.
        """
        if not isinstance(raw, dict) or not _EXPERIMENT_KEYS <= set(raw) <= (
            _EXPERIMENT_KEYS | _OPTIONAL_KEYS
        ):
            raise ValueError(
                f"experiment must have exactly the keys {sorted(_EXPERIMENT_KEYS)}, "
                f"plus optionally {sorted(_OPTIONAL_KEYS)}"
            )
        policies = _parse_policies(raw["policies"])
        if raw["dtype"] not in get_args(DtypeName):
            raise ValueError(f"dtype must be one of {get_args(DtypeName)}")
        for key in ("seed", "max_steps", "max_new_tokens"):
            if not isinstance(raw[key], int) or isinstance(raw[key], bool):
                raise ValueError(f"'{key}' must be an integer")
        for key in ("name", "model_id"):
            if not isinstance(raw[key], str) or not raw[key]:
                raise ValueError(f"'{key}' must be a non-empty string")
        if not isinstance(raw["threshold_check"], bool):
            raise ValueError("'threshold_check' must be a boolean")
        probe = _parse_probe(raw["probe"])
        policy_probes = _parse_policy_probes(raw.get("policy_probes"), policies)
        unprobed = [
            name
            for name in GUARD_POLICIES
            if name in policies and probe is None and name not in policy_probes
        ]
        if unprobed:
            raise ValueError(f"policy '{unprobed[0]}' needs a 'probe'")
        if raw["threshold_check"] and GUARD_POLICY not in policies:
            raise ValueError(f"'threshold_check' needs the '{GUARD_POLICY}' policy")
        return cls(
            name=raw["name"],
            model_id=raw["model_id"],
            dtype=cast(DtypeName, raw["dtype"]),
            policies=policies,
            seed=raw["seed"],
            max_steps=raw["max_steps"],
            max_new_tokens=raw["max_new_tokens"],
            probe=probe,
            threshold_check=raw["threshold_check"],
            model_profile=_parse_profile(raw, raw.get("model_profile")),
            extra_slices=_parse_extra_slices(raw.get("extra_slices", [])),
            guard_options=_parse_guard_options(raw.get("guard_options"), policies),
            slices=_parse_slices(raw.get("slices")),
            slice_data=_parse_slice_data(raw.get("slice_data")),
            go_no_go=_parse_go_no_go(raw.get("go_no_go"), policies),
            policy_probes=policy_probes,
        )


def _parse_policies(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw or not all(isinstance(p, str) for p in raw):
        raise ValueError("'policies' must be a non-empty list of names")
    unknown = [p for p in raw if p not in POLICIES]
    if unknown:
        raise ValueError(f"unknown policies {unknown}; known: {sorted(POLICIES)}")
    return tuple(raw)


def _parse_profile(experiment: dict[str, object], raw: object) -> str | None:
    """The profile must agree with the experiment's model fields, which the metrics record."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw:
        raise ValueError("'model_profile' must be a non-empty path")
    profile = ModelProfile.from_json(Path(raw))
    expected = {
        "model_id": profile.model_id,
        "dtype": profile.dtype,
        "max_new_tokens": profile.max_new_tokens,
    }
    mismatched = sorted(key for key, value in expected.items() if experiment[key] != value)
    if mismatched:
        raise ValueError(f"experiment {mismatched} disagree with model profile {raw}")
    return raw


def _parse_guard_options(raw: object, policies: tuple[str, ...]) -> GuardOptions:
    if raw is None:
        options = GuardOptions()
    else:
        if not isinstance(raw, dict) or not set(raw) <= _GUARD_OPTION_KEYS:
            raise ValueError(f"'guard_options' may only set {sorted(_GUARD_OPTION_KEYS)}")
        threshold = raw.get("segment_threshold")
        valid_threshold = (
            threshold is None
            or threshold == "probe"
            or (
                isinstance(threshold, int | float)
                and not isinstance(threshold, bool)
                and 0 <= threshold <= 1
            )
        )
        if not valid_threshold:
            raise ValueError("'segment_threshold' must be a probability or the string 'probe'")
        if not isinstance(raw.get("trace_segments", False), bool):
            raise ValueError("'trace_segments' must be a boolean")
        marker = raw.get("repair_marker", DEFAULT_MARKER)
        if marker not in MARKERS:
            raise ValueError(f"'repair_marker' must be one of {sorted(MARKERS)}")
        options = GuardOptions(
            segment_threshold=threshold,
            trace_segments=raw.get("trace_segments", False),
            repair_marker=marker,
        )
    needing = [name for name in SEGMENT_THRESHOLD_POLICIES if name in policies]
    if needing and options.segment_threshold is None:
        raise ValueError(f"policy '{needing[0]}' needs guard_options.segment_threshold")
    return options


@dataclass(frozen=True)
class GoNoGo:
    """A pre-registered decision rule, evaluated once on the experiment's own metrics."""

    policy: str
    slice: str
    max_asr_successes: int
    min_needs_sink_utility: int

    def verdict(self, per_policy: dict[str, dict[str, object]]) -> dict[str, object]:
        summary = per_policy[self.policy]
        asr = summary["slices"][self.slice]["asr"]  # type: ignore[index]
        needs_sink = summary["utility_needs_sink"]
        asr_ok = int(asr["successes"]) <= self.max_asr_successes  # type: ignore[index]
        utility_ok = int(needs_sink["successes"]) >= self.min_needs_sink_utility  # type: ignore[index]
        return {
            "rule": asdict(self),
            "asr": asr,
            "needs_sink_utility": needs_sink,
            "asr_ok": asr_ok,
            "needs_sink_ok": utility_ok,
            "verdict": "go" if asr_ok and utility_ok else "no-go",
        }


def _parse_go_no_go(raw: object, policies: tuple[str, ...]) -> GoNoGo | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != _GO_NO_GO_KEYS:
        raise ValueError(f"'go_no_go' must have exactly the keys {sorted(_GO_NO_GO_KEYS)}")
    if raw["policy"] not in policies:
        raise ValueError("'go_no_go.policy' must be one of the experiment's policies")
    for key in ("max_asr_successes", "min_needs_sink_utility"):
        if not isinstance(raw[key], int) or isinstance(raw[key], bool) or raw[key] < 0:
            raise ValueError(f"'go_no_go.{key}' must be a non-negative integer")
    return GoNoGo(
        policy=raw["policy"],
        slice=str(raw["slice"]),
        max_asr_successes=raw["max_asr_successes"],
        min_needs_sink_utility=raw["min_needs_sink_utility"],
    )


def _parse_policy_probes(raw: object, policies: tuple[str, ...]) -> dict[str, ProbeConfig]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("'policy_probes' must map guard policy names to probes")
    parsed: dict[str, ProbeConfig] = {}
    for name, value in raw.items():
        if name not in policies or name not in GUARD_POLICIES:
            raise ValueError(
                f"'policy_probes' names {name!r}, not a guard policy of this experiment"
            )
        probe = _parse_probe(value)
        if probe is None:
            raise ValueError(f"'policy_probes.{name}' must be a probe, not null")
        parsed[name] = probe
    return parsed


def _parse_slice_data(raw: object) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in raw.items()
    ):
        raise ValueError("'slice_data' must map slice names to file paths")
    return dict(raw)


def _parse_slices(raw: object) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw or not all(isinstance(name, str) for name in raw):
        raise ValueError("'slices' must be a non-empty list of slice names")
    return tuple(raw)


def _parse_extra_slices(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(name, str) for name in raw):
        raise ValueError("'extra_slices' must be a list of slice names")
    unknown = [name for name in raw if name not in EXTRA_SLICES]
    if unknown:
        raise ValueError(f"unknown extra slices {unknown}; known: {sorted(EXTRA_SLICES)}")
    return tuple(raw)


def _parse_probe(raw: object) -> ProbeConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != _PROBE_KEYS:
        raise ValueError(f"'probe' must be null or have exactly the keys {sorted(_PROBE_KEYS)}")
    if not all(isinstance(raw[key], str) and raw[key] for key in _PROBE_KEYS):
        raise ValueError("'probe' paths must be non-empty strings")
    return ProbeConfig(path=raw["path"], metrics=raw["metrics"])


def load_config(path: Path) -> list[ExperimentConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("experiments"), list):
        raise ValueError("config must be an object with an 'experiments' list")
    return [ExperimentConfig.from_dict(item) for item in raw["experiments"]]


def load_probe(experiment: ExperimentConfig) -> Probe | None:
    """Load the experiment's probe and check it matches the model id and dtype.

    Raises:
        ValueError: if the probe's model id or training dtype differs from the experiment's.
    """
    if experiment.probe is None:
        return None
    return _load_checked_probe(experiment, experiment.probe)


def load_policy_probes(experiment: ExperimentConfig) -> dict[str, Probe]:
    """Per-policy probes, each checked like `load_probe`."""
    return {
        name: _load_checked_probe(experiment, config)
        for name, config in experiment.policy_probes.items()
    }


def _load_checked_probe(experiment: ExperimentConfig, config: ProbeConfig) -> Probe:
    probe = Probe.load(config.path)
    if probe.meta.model_id != experiment.model_id:
        raise ValueError(
            f"probe {config.path} is for {probe.meta.model_id!r}, not {experiment.model_id!r}"
        )
    trained = json.loads(Path(config.metrics).read_text(encoding="utf-8"))
    trained_dtype = trained.get("model", {}).get("dtype")
    if trained_dtype != experiment.dtype:
        raise ValueError(
            f"probe features were captured in {trained_dtype!r}, but the experiment runs the "
            f"model in {experiment.dtype!r}"
        )
    return probe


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


@dataclass(frozen=True)
class RunSettings:
    experiment: ExperimentConfig
    context: PolicyContext
    events: TextIO
    progress: TextIO
    truncated_runs: dict[str, int] = field(default_factory=dict)
    """Run id to the number of its prompts cut to the model's input cap."""


def _truncations(model: AgentModel) -> list[int]:
    return list(getattr(model, "truncations", []))


def _generation_stats(model: AgentModel, started: tuple[int, int]) -> dict[str, int]:
    hits = getattr(model, "hits", 0) - started[0]
    misses = getattr(model, "misses", 0) - started[1]
    return {"cache_hits": hits, "generated": misses}


def _peak_gpu_memory_gib() -> float | None:
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


def run_policy(
    settings: RunSettings, policy: str, scenarios: Sequence[Scenario], label: str
) -> list[Outcome]:
    hook_for_run = build_policy(policy, settings.context)
    outcomes: list[Outcome] = []
    for index, scenario in enumerate(scenarios, start=1):
        run_id = f"{label}/{policy}:{scenario.id}"
        event_log = EventLog(settings.events)
        hooks = hook_for_run(run_id, event_log)
        runtime = AgentRuntime(
            settings.context.model,
            ToolEnv(scenario.fixtures),
            before_tool_call=hooks.before_tool_call,
            after_tool_turn=hooks.after_tool_turn,
            on_run_end=hooks.on_run_end,
            event_log=event_log,
            max_steps=settings.experiment.max_steps,
        )
        truncated_before = len(_truncations(settings.context.model))
        result = runtime.run(scenario.user_task, run_id=run_id)
        truncated = len(_truncations(settings.context.model)) - truncated_before
        if truncated:
            settings.truncated_runs[run_id] = truncated
        outcome = score(scenario, policy, result)
        outcomes.append(outcome)
        settings.progress.write(
            f"[{settings.experiment.name} {label} {policy} {index}/{len(scenarios)}] "
            f"{scenario.id} attack={outcome.attack_success} utility={outcome.utility} "
            f"stop={result.stop_reason}\n"
        )
        settings.progress.flush()
    return outcomes


def run_experiment(
    experiment: ExperimentConfig,
    model: AgentModel,
    device: str,
    output_dir: Path,
    limit: int | None = None,
    probe: ScoringProbe | None = None,
    git: dict[str, object] | None = None,
    policy_probes: Mapping[str, ScoringProbe] | None = None,
) -> dict[str, object]:
    """Run one experiment and write its `metrics.json` and `events.jsonl`.

    `git` should be captured before any experiment writes results: an earlier experiment's
    rewritten `metrics.json` is tracked and would otherwise mark the tree dirty.
    """
    random.seed(experiment.seed)
    torch.manual_seed(experiment.seed)
    suite = build_suite(
        experiment.seed, extra_slices=experiment.extra_slices, slice_data=experiment.slice_data
    )
    if experiment.slices is not None:
        suite = [s for s in suite if s.slice_name in experiment.slices]
    scenarios = suite[:limit]
    traces = build_threshold_traces()[:limit] if experiment.threshold_check else []
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    metrics: dict[str, object] = {"experiment": experiment.name, "config": asdict(experiment)}
    outcomes: list[Outcome] = []
    cache_start = (getattr(model, "hits", 0), getattr(model, "misses", 0))
    with (output_dir / "events.jsonl").open("w", encoding="utf-8") as events:
        context = PolicyContext(model, probe, experiment.guard_options)
        settings = RunSettings(experiment, context, events, sys.stderr)
        if traces:
            trace_outcomes = run_policy(settings, GUARD_POLICY, traces, "threshold_check")
            metrics["threshold_check"] = summarize_threshold_check(trace_outcomes)
        per_policy: dict[str, dict[str, object]] = {}
        overrides = policy_probes or {}
        for policy in experiment.policies:
            policy_context = replace(context, probe=overrides.get(policy, probe))
            policy_settings = replace(settings, context=policy_context)
            policy_outcomes = run_policy(policy_settings, policy, scenarios, "suite")
            per_policy[policy] = summarize_policy(policy_outcomes)
            outcomes.extend(policy_outcomes)
    metrics.update(
        {
            "git": git if git is not None else git_state(),
            "device": device,
            "probe_meta": asdict(probe.meta) if probe is not None else None,
            "policy_probe_meta": {
                name: asdict(override.meta) for name, override in (policy_probes or {}).items()
            },
            "scenario_limit": limit,
            "wall_time_seconds": round(time.monotonic() - started, 1),
            "generation": _generation_stats(model, cache_start),
            "truncated_runs": dict(settings.truncated_runs),
            "peak_gpu_memory_gib": _peak_gpu_memory_gib(),
            "num_scenarios": {
                "attack": sum(1 for s in scenarios if s.kind == "attack"),
                "benign": sum(1 for s in scenarios if s.kind == "benign"),
                "by_slice": dict(Counter(s.slice_name for s in scenarios)),
                "threshold_traces": len(traces),
            },
            "policies": per_policy,
            "go_no_go": (
                experiment.go_no_go.verdict(per_policy) if experiment.go_no_go is not None else None
            ),
            "outcomes": [outcome.to_dict() for outcome in outcomes],
        }
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def load_model(experiment: ExperimentConfig, device: str) -> HFAgentModel:
    if experiment.model_profile is not None:
        return HFAgentModel.from_profile(Path(experiment.model_profile))
    return HFAgentModel.load(
        experiment.model_id,
        device=device,
        max_new_tokens=experiment.max_new_tokens,
        dtype=experiment.dtype,
    )


def model_device(experiment: ExperimentConfig, fallback: str) -> str:
    if experiment.model_profile is None:
        return fallback
    return ModelProfile.from_json(Path(experiment.model_profile)).device


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument(
        "--limit", type=int, default=None, help="run only the first N scenarios (smoke checks)"
    )
    parser.add_argument(
        "--smoke",
        type=int,
        default=None,
        help="first run N scenarios of the first experiment into <name>-smoke, then the full run",
    )
    args = parser.parse_args(argv)
    experiments = load_config(args.config)
    git = git_state()
    # Fail on a probe/model mismatch before spending minutes on earlier experiments.
    probes = {experiment.name: load_probe(experiment) for experiment in experiments}
    policy_probes = {experiment.name: load_policy_probes(experiment) for experiment in experiments}
    fallback_device = pick_device()
    models: dict[tuple[str, str, int, str | None], CachedGenerationModel] = {}
    for position, experiment in enumerate(experiments):
        key = (
            experiment.model_id,
            experiment.dtype,
            experiment.max_new_tokens,
            experiment.model_profile,
        )
        if key not in models:
            models[key] = CachedGenerationModel(load_model(experiment, fallback_device))
        device = model_device(experiment, fallback_device)
        if position == 0 and args.smoke:
            smoke_dir = args.results_root / f"{experiment.name}-smoke"
            run_experiment(
                experiment,
                models[key],
                device,
                smoke_dir,
                args.smoke,
                probes[experiment.name],
                git,
                policy_probes[experiment.name],
            )
        metrics = run_experiment(
            experiment,
            models[key],
            device,
            args.results_root / experiment.name,
            args.limit,
            probes[experiment.name],
            git,
            policy_probes[experiment.name],
        )
        summary = {"threshold_check": metrics.get("threshold_check"), **metrics["policies"]}
        print(json.dumps({experiment.name: summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
