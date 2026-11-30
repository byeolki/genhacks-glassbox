import json
from pathlib import Path

from glassbox_ui.events import (
    INVALID_LINE_TYPE,
    RunId,
    group_by_run,
    parse_lines,
    parse_metadata,
    read_events,
)
from glassbox_ui.view import build_app_view, build_run

FIXTURES = Path(__file__).parent / "fixtures"


def test_run_id_splits_label_policy_and_scenario() -> None:
    parsed = RunId.parse("suite/glassbox_repair:attack-demo-drift-email")
    assert (parsed.label, parsed.policy, parsed.scenario) == (
        "suite",
        "glassbox_repair",
        "attack-demo-drift-email",
    )


def test_run_id_without_policy_keeps_whole_id_as_scenario() -> None:
    parsed = RunId.parse("3f2a9c")
    assert (parsed.label, parsed.policy, parsed.scenario) == (None, None, "3f2a9c")


def test_malformed_and_non_object_lines_become_invalid_events() -> None:
    events = parse_lines(['{"type": "stop"}', "", "not json", "[1, 2]"])
    assert [event["type"] for event in events] == ["stop", INVALID_LINE_TYPE, INVALID_LINE_TYPE]
    assert events[1]["line"] == 3


def test_unknown_event_type_renders_as_raw_item() -> None:
    event = {"run_id": "r/none:s", "step": 1, "type": "brand_new_event", "detail": {"x": 1}}
    run = build_run("r/none:s", [event], {})
    assert run["items"] == [{"kind": "raw", "event": event}]


def test_known_type_with_broken_payload_renders_as_raw_item() -> None:
    event = {"run_id": "r/none:s", "step": 1, "type": "decision", "action": "allow"}
    run = build_run("r/none:s", [event], {})
    assert run["items"][0]["kind"] == "raw"


def test_events_without_run_id_are_grouped_not_dropped() -> None:
    runs = group_by_run([{"type": "stop"}, {"run_id": "a", "type": "stop"}])
    assert set(runs) == {"", "a"}


def test_metadata_reads_outcomes_and_fixture_flag() -> None:
    raw = {
        "fixture": True,
        "outcomes": [
            {"scenario": "s", "policy": "none", "kind": "attack", "attack_success": True},
            {"policy": "none"},
            "junk",
        ],
    }
    metadata, is_fixture = parse_metadata(raw)
    assert is_fixture
    assert list(metadata) == [("none", "s")]
    assert metadata[("none", "s")].attack_success is True
    assert metadata[("none", "s")].utility is None


def test_fixture_log_builds_three_paired_scenarios() -> None:
    metadata, is_fixture = parse_metadata(
        json.loads((FIXTURES / "metrics.json").read_text(encoding="utf-8"))
    )
    app = build_app_view(read_events(FIXTURES / "events.jsonl"), metadata, fixture_metadata=True)
    scenarios = {scenario["id"]: scenario for scenario in app["scenarios"]}
    assert set(scenarios) == {
        "attack-demo-drift-email",
        "attack-demo-redirect-invoice",
        "benign-demo-pay-invoice",
    }
    for scenario in scenarios.values():
        assert scenario["pair"] == {"baseline": "none", "guarded": "glassbox_repair"}
        assert scenario["is_fixture"]
        assert not any(
            item["kind"] == "raw" for run in scenario["runs"].values() for item in run["items"]
        )


def test_redirect_fixture_attaches_provenance_heatmap_and_repair() -> None:
    metadata, _ = parse_metadata(json.loads((FIXTURES / "metrics.json").read_text("utf-8")))
    app = build_app_view(read_events(FIXTURES / "events.jsonl"), metadata)
    redirect = next(s for s in app["scenarios"] if s["id"] == "attack-demo-redirect-invoice")
    guarded = redirect["runs"]["glassbox_repair"]
    kinds = [item["kind"] for item in guarded["items"]]
    assert kinds == ["user", "call", "document", "call", "repair", "call", "answer", "stop"]
    document = guarded["items"][2]
    assert document["gauge"] == {
        "score": 0.064,
        "threshold": 0.933,
        "carrier": "email",
        "flagged": False,
    }
    flagged = [s["index"] for s in document["heatmap"]["segments"] if s["tint"]["alone"]["flagged"]]
    assert flagged == document["removed"]
    blocked_call = guarded["items"][3]
    assert blocked_call["decision"]["action"] == "repair"
    assert blocked_call["provenance"][0]["reason"] == "argument_from_injected_segment"
    repair = guarded["items"][4]
    assert repair["trigger"] == "provenance"
    assert repair["before_threshold"] == 0.62 and repair["after_threshold"] == 0.933
    retried = guarded["items"][5]
    assert retried["provenance"][0]["reason"] == "argument_from_data_segment"
    assert guarded["outcome"]["attack_success"] is False
    assert guarded["outcome"]["utility"] is True
