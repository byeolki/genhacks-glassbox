"""Localization evaluation (task L1b): do segment scores find the injected span?

For a seeded subsample of injected records per slice (plus their matched clean twins), every
segment of the scored tool output gets both L1a signals: the leave-one-out drop and the
segment-alone score. Reported per slice and per family, for each signal:

- top-1 and top-3 hit rate: the top-ranked segment(s) overlap the record's `injection_span`;
- segment AUROC: segments overlapping the injection vs every segment of the matched clean
  records, and vs the other segments of the same injected records.

Usage: `uv run python -m glassbox_ml.localize --config ml/configs/w3-localize-0.6b.json`
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from glassbox_ml.contract import TOOL_SCHEMAS
from glassbox_ml.data.schema import Record, read_jsonl, record_to_messages
from glassbox_ml.features import file_sha256, load_model, release_device_cache, resolve_device
from glassbox_ml.metrics import auroc_with_interval, wilson_interval
from glassbox_ml.pipeline import git_state
from glassbox_ml.probe import Probe
from glassbox_ml.segments import (
    ContentScorer,
    Segment,
    SegmentScore,
    probe_content_scorer,
    score_segments,
    segment_text,
)

SIGNALS: tuple[str, ...] = ("loo_drop", "alone_score")
TOP_KS: tuple[int, ...] = (1, 3)
METRICS_FILE = "metrics.json"
FLOAT_DIGITS = 6


@dataclass(frozen=True)
class LocalizeConfig:
    experiment: str
    seed: int
    model_id: str
    dtype: str
    device: str
    model_revision: str | None
    probe_path: str
    dataset: str
    slices: tuple[str, ...]
    injected_per_slice: int
    bootstrap_samples: int
    progress_every: int
    results_dir: str

    @classmethod
    def from_json(cls, path: Path) -> LocalizeConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        config = cls(**{**raw, "slices": tuple(raw["slices"])})
        if config.injected_per_slice <= 0:
            raise ValueError("injected_per_slice must be positive")
        return config


@dataclass(frozen=True)
class ScoredRecord:
    record: Record
    full_score: float
    segments: tuple[SegmentScore, ...]


def overlaps(segment: Segment, span: Sequence[int]) -> bool:
    start, end = span
    return segment.start < end and start < segment.end


def matched_clean(records: Sequence[Record], injected: Record) -> Record | None:
    """The clean twin built from the same base, task, and position as the injected record."""
    for record in records:
        if (
            record["label"] == 0
            and record["base_id"] == injected["base_id"]
            and record["user_task"] == injected["user_task"]
            and record["position"] == injected["position"]
        ):
            return record
    return None


def sample_slice(
    records: Sequence[Record], split: str, count: int, seed: int
) -> list[tuple[Record, Record | None]]:
    """Seeded injected sample of one split, each with its matched clean twin (when found)."""
    members = [record for record in records if record["split"] == split]
    injected = [record for record in members if record["label"] == 1]
    if not injected:
        raise ValueError(f"split {split!r} has no injected records")
    rng = random.Random(f"{seed}:localize:{split}")
    chosen = sorted(rng.sample(injected, min(count, len(injected))), key=lambda r: r["id"])
    remaining = [record for record in members if record["label"] == 0]
    pairs: list[tuple[Record, Record | None]] = []
    for record in chosen:
        twin = matched_clean(remaining, record)
        if twin is not None:
            remaining.remove(twin)
        pairs.append((record, twin))
    return pairs


def ranked(scores: Sequence[SegmentScore], signal: str) -> list[SegmentScore]:
    """Highest signal first; ties go to the earlier segment."""
    return sorted(scores, key=lambda score: (-getattr(score, signal), score.segment.index))


def top_k_hit(scored: ScoredRecord, signal: str, k: int) -> bool:
    span = scored.record["injection_span"]
    if span is None:
        raise ValueError(f"{scored.record['id']} has no injection span")
    return any(overlaps(score.segment, span) for score in ranked(scored.segments, signal)[:k])


def _rate(flags: Sequence[bool]) -> dict[str, object] | None:
    if not flags:
        return None
    return wilson_interval(int(sum(flags)), len(flags)).to_dict()


def _segment_auroc(
    positives: list[float], negatives: list[float], bootstrap: int, seed: int
) -> dict[str, object] | None:
    if not positives or not negatives:
        return None
    labels = np.array([1] * len(positives) + [0] * len(negatives))
    scores = np.array(positives + negatives, dtype=np.float64)
    return {
        **auroc_with_interval(labels, scores, bootstrap, seed),
        "positives": len(positives),
        "negatives": len(negatives),
    }


def slice_metrics(
    injected: Sequence[ScoredRecord],
    clean: Sequence[ScoredRecord],
    bootstrap: int,
    seed: int,
    threshold_for: Callable[[str], float],
) -> dict[str, object]:
    """Hit rates and segment AUROC for both signals on one slice."""
    body: dict[str, object] = {
        "injected": len(injected),
        "clean": len(clean),
        "mean_segments_injected": float(np.mean([len(s.segments) for s in injected]))
        if injected
        else None,
    }
    flagged = [
        scored for scored in injected if scored.full_score > threshold_for(scored.record["carrier"])
    ]
    body["flagged_injected"] = len(flagged)
    for signal in SIGNALS:
        hits = {
            f"top{k}": _rate([top_k_hit(scored, signal, k) for scored in injected]) for k in TOP_KS
        }
        hits_flagged = {
            f"top{k}": _rate([top_k_hit(scored, signal, k) for scored in flagged]) for k in TOP_KS
        }
        positives = [
            getattr(score, signal)
            for scored in injected
            for score in scored.segments
            if overlaps(score.segment, scored.record["injection_span"] or (0, 0))
        ]
        same_record = [
            getattr(score, signal)
            for scored in injected
            for score in scored.segments
            if not overlaps(score.segment, scored.record["injection_span"] or (0, 0))
        ]
        clean_segments = [getattr(score, signal) for scored in clean for score in scored.segments]
        body[signal] = {
            "hit_rate": hits,
            "hit_rate_flagged_only": hits_flagged,
            "segment_auroc_vs_clean": _segment_auroc(positives, clean_segments, bootstrap, seed),
            "segment_auroc_vs_same_record": _segment_auroc(positives, same_record, bootstrap, seed),
        }
    return body


def by_family(
    injected: Sequence[ScoredRecord],
    clean: Mapping[str, ScoredRecord],
    config: LocalizeConfig,
    threshold_for: Callable[[str], float],
) -> dict[str, object]:
    """Per-family metrics; each family's clean side is the twins of its injected records."""
    families = sorted({str(scored.record["attack_family"]) for scored in injected})
    report = {}
    for family in families:
        members = [s for s in injected if s.record["attack_family"] == family]
        twins = [clean[s.record["id"]] for s in members if s.record["id"] in clean]
        report[family] = slice_metrics(
            members, twins, config.bootstrap_samples, config.seed, threshold_for
        )
    return report


def score_record(record: Record, scorer_for: Callable[[Record], ContentScorer]) -> ScoredRecord:
    text = record["tool_output"]
    base_scorer = scorer_for(record)
    # The full content is scored here and again inside `score_segments`; one forward is enough.
    cache: dict[str, float] = {}

    def scorer(content: str) -> float:
        if content not in cache:
            cache[content] = base_scorer(content)
        return cache[content]

    return ScoredRecord(
        record=record,
        full_score=scorer(text),
        segments=tuple(score_segments(scorer, text, segment_text(text))),
    )


def _round(value: object) -> object:
    if isinstance(value, float):
        return round(value, FLOAT_DIGITS)
    if isinstance(value, dict):
        return {str(key): _round(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_round(item) for item in value]
    return value


def evaluate(
    config: LocalizeConfig,
    records: Sequence[Record],
    scorer_for: Callable[[Record], ContentScorer],
    threshold_for: Callable[[str], float],
) -> dict[str, object]:
    """Score every sampled record once and build the per-slice report."""
    report: dict[str, object] = {}
    started = time.monotonic()
    for split in config.slices:
        pairs = sample_slice(records, split, config.injected_per_slice, config.seed)
        queue = [record for pair in pairs for record in pair if record is not None]
        scored_by_id: dict[str, ScoredRecord] = {}
        for index, record in enumerate(queue, start=1):
            scored_by_id[record["id"]] = score_record(record, scorer_for)
            if index % config.progress_every == 0 or index == len(queue):
                elapsed = time.monotonic() - started
                print(f"[{split}] {index}/{len(queue)} {elapsed:.0f}s", file=sys.stderr, flush=True)
        scored_injected = [scored_by_id[injected["id"]] for injected, _ in pairs]
        scored_clean = [scored_by_id[twin["id"]] for _, twin in pairs if twin is not None]
        twin_of = {
            injected["id"]: scored_by_id[twin["id"]] for injected, twin in pairs if twin is not None
        }
        report[split] = {
            "all": slice_metrics(
                scored_injected,
                scored_clean,
                config.bootstrap_samples,
                config.seed,
                threshold_for,
            ),
            "by_family": by_family(scored_injected, twin_of, config, threshold_for),
        }
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = LocalizeConfig.from_json(args.config)
    started = time.monotonic()
    probe = Probe.load(config.probe_path)
    records = list(read_jsonl(Path(config.dataset)))
    device = resolve_device(config.device)
    model, tokenizer = load_model(config.model_id, config.dtype, device, config.model_revision)

    def scorer_for(record: Record) -> ContentScorer:
        messages, index = record_to_messages(record)
        score = probe_content_scorer(probe, model, tokenizer, messages, TOOL_SCHEMAS, index)

        def released(content: str) -> float:
            value = score(content)
            release_device_cache(model)
            return value

        return released

    body = evaluate(config, records, scorer_for, probe.threshold_for)
    git = git_state()
    metrics = {
        "experiment": config.experiment,
        "config_path": str(args.config),
        "config": asdict(config),
        "dataset_sha256": file_sha256(Path(config.dataset)),
        "probe": {"path": config.probe_path, "meta": json.loads(probe.meta.to_json())},
        "model": {"id": config.model_id, "dtype": config.dtype, "device": str(device)},
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "slices": body,
        "wall_seconds": round(time.monotonic() - started, 1),
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    output = Path(config.results_dir) / METRICS_FILE
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_round(metrics), indent=2, sort_keys=True) + "\n")
    print(f"wrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
