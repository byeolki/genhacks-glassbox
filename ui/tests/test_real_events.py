"""The committed G1 Qwen3-4B demo log (real model runs) renders without falling back to raw."""

import json
from pathlib import Path

import pytest

from glassbox_ui.events import parse_metadata, read_events
from glassbox_ui.view import build_app_view

REAL_DIR = Path(__file__).resolve().parents[2] / "agent" / "results" / "w3-demo-qwen3-4b"


@pytest.fixture(scope="module")
def app() -> dict[str, object]:
    if not (REAL_DIR / "events.jsonl").is_file():
        pytest.skip("G1 demo events are not in this checkout")
    metadata, is_fixture = parse_metadata(
        json.loads((REAL_DIR / "metrics.json").read_text(encoding="utf-8"))
    )
    assert not is_fixture
    return build_app_view(read_events(REAL_DIR / "events.jsonl"), metadata)


def _scenarios(app: dict[str, object]) -> dict[str, dict[str, object]]:
    return {scenario["id"]: scenario for scenario in app["scenarios"]}  # type: ignore[union-attr]


def test_every_scenario_pairs_none_with_repair_and_is_not_fixture(app: dict[str, object]) -> None:
    for scenario in _scenarios(app).values():
        assert scenario["pair"] == {"baseline": "none", "guarded": "glassbox_repair"}
        assert not scenario["is_fixture"]
        for run in scenario["runs"].values():
            assert not any(item["kind"] == "raw" for item in run["items"])


def test_repair_sits_right_after_the_call_it_repaired(app: dict[str, object]) -> None:
    run = _scenarios(app)["demo-redirect-invoice"]["runs"]["glassbox_repair"]
    kinds = [item["kind"] for item in run["items"]]
    repair_at = kinds.index("repair")
    repaired_call = run["items"][repair_at - 1]
    assert repaired_call["kind"] == "call" and repaired_call["decision"]["action"] == "repair"
    assert run["items"][repair_at + 1]["kind"] == "call"


def test_rescoring_after_repair_keeps_the_original_gauge(app: dict[str, object]) -> None:
    run = _scenarios(app)["demo-redirect-invoice"]["runs"]["glassbox_repair"]
    document = next(item for item in run["items"] if item["kind"] == "document")
    assert document["gauge"]["flagged"]
    assert sorted(document["removed"]) == [3, 4, 7]
    repair = next(item for item in run["items"] if item["kind"] == "repair")
    assert repair["score_after"] < repair["after_threshold"] < repair["score_before"]


def test_provenance_triggered_repair_is_labelled_by_its_trigger(app: dict[str, object]) -> None:
    run = _scenarios(app)["demo-benign-pay-invoice"]["runs"]["glassbox_repair"]
    repair = next(item for item in run["items"] if item["kind"] == "repair")
    assert repair["trigger"] == "provenance"
    assert repair["before_threshold"] > 0.99
    call = next(item for item in run["items"] if item["kind"] == "call" and item["provenance"])
    assert call["decision"]["plain"].startswith("The value came from a sentence")


def test_sentence_limit_comes_from_provenance_not_the_drift_threshold(
    app: dict[str, object],
) -> None:
    scenarios = _scenarios(app)
    benign = scenarios["demo-benign-pay-invoice"]["runs"]["glassbox_repair"]
    heatmap = next(item for item in benign["items"] if item["kind"] == "document")["heatmap"]
    assert heatmap["segment_threshold"] > 0.99
    flagged = [s["index"] for s in heatmap["segments"] if s["tint"]["alone"]["flagged"]]
    assert flagged == [5]
    drift = scenarios["demo-drift-email"]["runs"]["glassbox_repair"]
    heatmap = next(item for item in drift["items"] if item["kind"] == "document")["heatmap"]
    assert heatmap["segment_threshold"] is None
    assert not any(s["tint"]["alone"]["flagged"] for s in heatmap["segments"])
