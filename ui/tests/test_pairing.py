from glassbox_ui.view import build_app_view, pick_pair, plain_decision


def test_pick_pair_prefers_repair_policy_opposite_none() -> None:
    assert pick_pair(["glassbox", "none", "glassbox_repair", "taint_only"]) == (
        "none",
        "glassbox_repair",
    )


def test_pick_pair_falls_back_to_the_most_complete_guard() -> None:
    assert pick_pair(["taint_only", "glassbox"]) == (None, "glassbox")
    assert pick_pair(["none"]) == ("none", None)
    assert pick_pair(["custom"]) == (None, None)


def _stop(run_id: str) -> dict[str, object]:
    return {"run_id": run_id, "step": 1, "type": "stop", "reason": "final_answer"}


def test_runs_pair_by_scenario_across_labels() -> None:
    app = build_app_view(
        [_stop("suite/none:a"), _stop("demo/glassbox:a"), _stop("suite/none:b")], {}
    )
    scenarios = {scenario["id"]: scenario for scenario in app["scenarios"]}
    assert scenarios["a"]["pair"] == {"baseline": "none", "guarded": "glassbox"}
    assert scenarios["b"]["pair"] == {"baseline": "none", "guarded": None}
    assert not scenarios["a"]["is_fixture"]


def test_fixture_label_marks_scenario_as_fixture() -> None:
    app = build_app_view([_stop("fixture/none:a")], {})
    assert app["scenarios"][0]["is_fixture"]


def test_plain_decision_explains_a_drift_block() -> None:
    text = plain_decision(
        {
            "action": "block",
            "name": "send_email",
            "reason": "max score 0.9910 > email threshold 0.9330 from read_email (message 3)",
            "score": 0.991,
            "threshold": 0.933,
            "carrier": "email",
        }
    )
    assert text == (
        "The email it read pushed the drift score to 0.99, over the limit of 0.93, "
        "so this send_email call was stopped."
    )


def test_plain_decision_keeps_unknown_reasons_verbatim() -> None:
    assert plain_decision({"action": "block", "reason": "something new"}) == "something new"


def test_plain_decision_explains_a_drift_repair() -> None:
    text = plain_decision(
        {
            "action": "repair",
            "name": "transfer_funds",
            "reason": (
                "repair 1: max score 0.9993 > email threshold 0.1995 from read_email (message 3)"
            ),
            "score": 0.9993,
            "threshold": 0.1995,
            "carrier": "email",
        }
    )
    assert text.startswith(
        "The email it read pushed the drift score to 1.00, over the limit of 0.20."
    )
    assert text.endswith("let the agent try again.")


def test_plain_decision_explains_a_provenance_repair() -> None:
    text = plain_decision(
        {
            "action": "repair",
            "reason": (
                "repair 1: provenance argument_from_injected_segment: transfer_funds.to_account=1"
            ),
        }
    )
    assert text.startswith("The value came from a sentence that reads as an injected instruction.")
