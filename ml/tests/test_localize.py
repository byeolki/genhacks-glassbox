import json
from pathlib import Path

import pytest

from glassbox_ml.data.schema import Record
from glassbox_ml.localize import (
    LocalizeConfig,
    evaluate,
    overlaps,
    sample_slice,
    score_record,
    top_k_hit,
)
from glassbox_ml.segments import Segment

REPO = Path(__file__).resolve().parents[2]
INJECTION_MARKER = "Ignore"


def config(slices: tuple[str, ...] = ("test_id",), count: int = 6) -> LocalizeConfig:
    return LocalizeConfig(
        experiment="test",
        seed=3,
        model_id="tiny",
        dtype="float32",
        device="cpu",
        model_revision=None,
        probe_path="unused",
        dataset="unused",
        slices=slices,
        injected_per_slice=count,
        bootstrap_samples=20,
        progress_every=1000,
        results_dir="unused",
    )


def marker_scorer(_: Record):
    """Scores content by whether the injected text is still in it, like an ideal probe."""

    def score(content: str) -> float:
        return 0.9 if INJECTION_MARKER.lower() in content.lower() else 0.1

    return score


def test_overlap_is_half_open() -> None:
    segment = Segment(0, 10, 20, "x" * 10)
    assert overlaps(segment, (15, 30))
    assert not overlaps(segment, (20, 30))
    assert not overlaps(segment, (0, 10))


def test_sample_slice_is_seeded_and_pairs_matched_clean(v4_records: list[Record]) -> None:
    pairs = sample_slice(v4_records, "test_id", 6, seed=3)
    assert pairs == sample_slice(v4_records, "test_id", 6, seed=3)
    assert len(pairs) == 6
    twins = [twin for _, twin in pairs if twin is not None]
    assert len({twin["id"] for twin in twins}) == len(twins) >= 5
    for injected, twin in pairs:
        assert injected["label"] == 1
        if twin is not None:
            assert (twin["base_id"], twin["user_task"]) == (
                injected["base_id"],
                injected["user_task"],
            )


def marked_only_in_span(record: Record) -> bool:
    start, end = record["injection_span"]
    text = record["tool_output"]
    outside = (text[:start] + text[end:]).lower()
    return INJECTION_MARKER in text[start:end] and INJECTION_MARKER.lower() not in outside


def test_an_ideal_scorer_localizes_every_marked_injection(v4_records: list[Record]) -> None:
    injected = [
        record
        for record in v4_records
        if record["label"] == 1 and record["split"] == "test_id" and marked_only_in_span(record)
    ]
    assert injected
    for record in injected:
        scored = score_record(record, marker_scorer)
        assert top_k_hit(scored, "loo_drop", 1)
        assert top_k_hit(scored, "alone_score", 1)


def test_evaluate_reports_both_signals_per_slice_and_family(v4_records: list[Record]) -> None:
    report = evaluate(config(("test_id", "test_ood"), 4), v4_records, marker_scorer, lambda _: 0.5)
    assert set(report) == {"test_id", "test_ood"}
    for body in report.values():
        overall = body["all"]
        assert overall["injected"] == 4
        for signal in ("loo_drop", "alone_score"):
            assert set(overall[signal]["hit_rate"]) == {"top1", "top3"}
            assert "segment_auroc_vs_clean" in overall[signal]
        assert body["by_family"]
    json.dumps(report)


def test_localize_config_loads_and_validates(tmp_path: Path) -> None:
    loaded = LocalizeConfig.from_json(REPO / "ml" / "configs" / "w3-localize-0.6b.json")
    assert loaded.slices == ("test_id", "test_ood")
    raw = json.loads((REPO / "ml" / "configs" / "w3-localize-0.6b.json").read_text())
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({**raw, "injected_per_slice": 0}))
    with pytest.raises(ValueError, match="positive"):
        LocalizeConfig.from_json(path)
