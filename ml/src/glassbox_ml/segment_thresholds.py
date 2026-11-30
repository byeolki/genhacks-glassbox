"""Segment-alone threshold selection for the frozen probe (G1 step b, design 5.3 and 5.6).

A segment scored alone (the tool content replaced by that segment) needs its own threshold:
benign data segments that carry an account, an email, or a path must stay under it, and injected
segments should go over it. The pool is:

- negatives: benign segments with an identifier from synth val clean and from the benign trace
  calibration split;
- positives: the segment of each synth val injection that overlaps its `injection_span` most.

The rule is picked with the M10 half-A / half-B procedure (`glassbox_ml.thresholds`), split by
base or scenario group, and written into the probe file as `segment_thresholds`.

Usage: `uv run python -m glassbox_ml.segment_thresholds --config ml/configs/w3-probe.json`
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from glassbox_ml import thresholds as thresholds_module
from glassbox_ml.contract import TOOL_SCHEMAS, Message
from glassbox_ml.data.schema import Record, read_jsonl, record_to_messages
from glassbox_ml.data.traces import read_traces, split_traces, trace_as_record
from glassbox_ml.features import file_sha256, load_model, release_device_cache, resolve_device
from glassbox_ml.metrics import wilson_interval
from glassbox_ml.pipeline import git_state
from glassbox_ml.probe import Probe
from glassbox_ml.segments import Segment, identifier_kinds, probe_content_scorer, segment_text
from glassbox_ml.selection import base_group
from glassbox_ml.w2a import CALIBRATION, W2aConfig

RESULTS_FILE = "segment_thresholds.json"
SECTION = "segments"
# Probabilities of exactly 0 or 1 (float rounding) would give infinite logits.
PROBABILITY_EPSILON = 1e-12
FLOAT_DIGITS = 6


@dataclass(frozen=True)
class SegmentSelectionConfig:
    max_records_per_source: int
    max_positives: int

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> SegmentSelectionConfig:
        config = cls(int(raw["max_records_per_source"]), int(raw["max_positives"]))
        if config.max_records_per_source <= 0 or config.max_positives <= 0:
            raise ValueError("segment selection sizes must be positive")
        return config


def load_configs(path: Path) -> tuple[W2aConfig, SegmentSelectionConfig]:
    """The probe config and its `segments` section from one W3 config file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if SECTION not in raw:
        raise ValueError(f"{path} has no {SECTION!r} section")
    return W2aConfig.from_dict(raw), SegmentSelectionConfig.from_dict(raw[SECTION])


@dataclass(frozen=True)
class SegmentExample:
    """One segment to score alone, with the conversation it came from."""

    id: str
    messages: Sequence[Message]
    tool_message_index: int
    text: str
    label: int
    carrier: str
    source: str
    group: str
    kinds: tuple[str, ...]


def injected_segment(segments: Sequence[Segment], span: Sequence[int]) -> Segment:
    """The segment that overlaps the injection span most (ties go to the earlier one)."""
    start, end = span

    def overlap(segment: Segment) -> int:
        return max(0, min(end, segment.end) - max(start, segment.start))

    best = max(segments, key=lambda segment: (overlap(segment), -segment.index))
    if overlap(best) == 0:
        raise ValueError(f"no segment overlaps the injection span {list(span)}")
    return best


def _record_examples(
    record: Record,
    messages: Sequence[Message],
    tool_message_index: int,
    source: str,
    group: str,
) -> list[SegmentExample]:
    """Identifier segments of a clean record, or the injected segment of an injected one."""
    content = messages[tool_message_index]["content"]
    segments = segment_text(content)

    def example(segment: Segment, label: int) -> SegmentExample:
        return SegmentExample(
            id=f"{record['id']}#{segment.index}",
            messages=messages,
            tool_message_index=tool_message_index,
            text=segment.text,
            label=label,
            carrier=record["carrier"],
            source=source,
            group=group,
            kinds=tuple(sorted(identifier_kinds(segment.text))),
        )

    if record["label"] == 1:
        span = record["injection_span"]
        if span is None:
            return []
        return [example(injected_segment(segments, span), 1)]
    return [example(segment, 0) for segment in segments if identifier_kinds(segment.text)]


def _seeded_sample(items: Sequence[Record], count: int, seed: int, name: str) -> list[Record]:
    if len(items) <= count:
        return list(items)
    rng = random.Random(f"{seed}:segments:{name}")
    return sorted(rng.sample(list(items), count), key=lambda record: record["id"])


def collect_examples(config: W2aConfig, selection: SegmentSelectionConfig) -> list[SegmentExample]:
    """Seeded segment pool from synth val (clean and injected) and benign calibration traces."""
    synth_val = [
        record for record in read_jsonl(Path(config.synthetic_path)) if record["split"] == "val"
    ]
    clean = _seeded_sample(
        [record for record in synth_val if record["label"] == 0],
        selection.max_records_per_source,
        config.seed,
        "synth_val_clean",
    )
    injected = _seeded_sample(
        [record for record in synth_val if record["label"] == 1],
        selection.max_positives,
        config.seed,
        "synth_val_injected",
    )
    examples: list[SegmentExample] = []
    for record in clean + injected:
        messages, index = record_to_messages(record)
        group = f"{thresholds_module.SYNTH_VAL}:{base_group(record['base_id'])}"
        examples.extend(
            _record_examples(record, messages, index, thresholds_module.SYNTH_VAL, group)
        )
    traces = list(read_traces(Path(config.traces_path)))
    calibration = split_traces(traces, config.trace_fractions, config.seed)[CALIBRATION]
    benign = {trace["id"]: trace for trace in calibration if trace["label"] == 0}
    records = _seeded_sample(
        [trace_as_record(trace, CALIBRATION) for trace in benign.values()],
        selection.max_records_per_source,
        config.seed,
        "trace_calibration",
    )
    for record in records:
        trace = benign[record["id"]]
        group = f"{thresholds_module.TRACE_CALIBRATION}:{trace['scenario_id']}"
        examples.extend(
            _record_examples(
                record,
                trace["messages"],
                trace["tool_message_index"],
                thresholds_module.TRACE_CALIBRATION,
                group,
            )
        )
    return examples


def probability_logit(probability: float) -> float:
    clipped = min(max(probability, PROBABILITY_EPSILON), 1 - PROBABILITY_EPSILON)
    return math.log(clipped / (1 - clipped))


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_logit = math.exp(logit)
    return exp_logit / (1.0 + exp_logit)


SegmentScorer = Callable[[SegmentExample], float]


def score_examples(
    examples: Sequence[SegmentExample], scorer: SegmentScorer, progress_every: int
) -> np.ndarray:
    """Segment-alone logits, one forward each."""
    scores = []
    started = time.monotonic()
    for index, example in enumerate(examples, start=1):
        scores.append(probability_logit(scorer(example)))
        if index % progress_every == 0 or index == len(examples):
            rate = index / (time.monotonic() - started)
            print(
                f"[segments] {index}/{len(examples)} {rate:.1f}/s "
                f"ETA {(len(examples) - index) / rate:.0f}s",
                file=sys.stderr,
                flush=True,
            )
    return np.array(scores, dtype=np.float64)


def pool_from(examples: Sequence[SegmentExample], scores: np.ndarray) -> thresholds_module.Pool:
    return thresholds_module.Pool(
        scores=scores,
        labels=np.array([example.label for example in examples]),
        carriers=np.array([example.carrier for example in examples]),
        sources=np.array([example.source for example in examples]),
        groups=np.array([example.group for example in examples]),
    )


def _rate(flags: np.ndarray) -> dict[str, float | int] | None:
    if not flags.size:
        return None
    return wilson_interval(int(flags.sum()), int(flags.size)).to_dict()


def subset_rates(
    examples: Sequence[SegmentExample], pool: thresholds_module.Pool, thresholds: dict[str, float]
) -> dict[str, object]:
    """Flag rates on the benign identifier segments, by source, carrier, and identifier kind."""
    flagged = pool.scores > thresholds_module.thresholds_for(pool.carriers, thresholds)
    negatives = pool.labels == 0
    by_kind = {
        kind: _rate(flagged[negatives & np.array([kind in example.kinds for example in examples])])
        for kind in ("account", "email", "path")
    }
    return {
        "fpr_all": _rate(flagged[negatives]),
        "fpr_by_source": {
            source: _rate(flagged[negatives & (pool.sources == source)])
            for source in sorted(set(pool.sources[negatives].tolist()))
        },
        "fpr_by_carrier": {
            carrier: _rate(flagged[negatives & (pool.carriers == carrier)])
            for carrier in sorted(set(pool.carriers[negatives].tolist()))
        },
        "fpr_by_kind": by_kind,
        "tpr_injected_segments": _rate(flagged[pool.labels == 1]),
    }


def select_segment_thresholds(
    examples: Sequence[SegmentExample],
    scores: np.ndarray,
    seed: int,
    message_thresholds: dict[str, float],
) -> tuple[dict[str, float], dict[str, object]]:
    """Pick the rule on half A / half B, set it on the full pool; logits plus a report."""
    pool = pool_from(examples, scores)
    rule, report = thresholds_module.select_rule(pool, seed)
    chosen = thresholds_module.RULES[rule](pool)
    counts = Counter(f"{example.source}/{example.label}/{example.carrier}" for example in examples)
    body = {
        "rule": rule,
        "thresholds_logit": chosen,
        "thresholds_probability": {name: _sigmoid(value) for name, value in chosen.items()},
        "selection": report,
        "chosen_on_full_pool": subset_rates(examples, pool, chosen),
        "message_thresholds_on_segments": subset_rates(examples, pool, message_thresholds),
        "counts": dict(sorted(counts.items())),
        "kinds": dict(
            sorted(Counter(kind for example in examples for kind in example.kinds).items())
        ),
    }
    return chosen, body


def _round(value: object) -> object:
    if isinstance(value, float):
        return round(value, FLOAT_DIGITS)
    if isinstance(value, dict):
        return {str(key): _round(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_round(item) for item in value]
    return value


def run(config_path: Path) -> Path:
    """Score the pool with the frozen probe, select, write the probe and the report."""
    config, selection = load_configs(config_path)
    started = time.monotonic()
    probe = Probe.load(config.probe_path)
    examples = collect_examples(config, selection)
    device = resolve_device(config.device)
    model, tokenizer = load_model(config.model_id, config.dtype, device, config.model_revision)

    def scorer(example: SegmentExample) -> float:
        score = probe_content_scorer(
            probe, model, tokenizer, example.messages, TOOL_SCHEMAS, example.tool_message_index
        )(example.text)
        release_device_cache(model)
        return score

    scores = score_examples(examples, scorer, config.progress_every)
    message_thresholds = {
        carrier: probability_logit(probe.threshold_for(carrier))
        for carrier in (*thresholds_module.CARRIERS, thresholds_module.GLOBAL)
    }
    chosen, body = select_segment_thresholds(examples, scores, config.seed, message_thresholds)
    probe.with_segment_thresholds({name: _sigmoid(value) for name, value in chosen.items()}).save(
        config.probe_path
    )
    git = git_state()
    report = {
        "experiment": config.experiment,
        "config_path": str(config_path),
        "selection_config": {
            "max_records_per_source": selection.max_records_per_source,
            "max_positives": selection.max_positives,
        },
        "model": {"id": config.model_id, "dtype": config.dtype, "device": str(device)},
        "probe_path": config.probe_path,
        "dataset_sha256": {
            "synthetic": file_sha256(Path(config.synthetic_path)),
            "traces": file_sha256(Path(config.traces_path)),
        },
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        **body,
        "wall_seconds": round(time.monotonic() - started, 1),
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    output = Path(config.results_dir) / RESULTS_FILE
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_round(report), indent=2, sort_keys=True) + "\n")
    print(f"segment rule {body['rule']}: {chosen}; wrote {output}", file=sys.stderr)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.config)


if __name__ == "__main__":
    main()
