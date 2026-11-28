from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from glassbox_ml.data.llmail import (
    LlmailConfig,
    build_external_set,
    normalize,
    tasktracker_defenses,
)
from glassbox_ml.data.schema import Record, record_to_messages

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "llmail"
PER_TEAM_CAP = 2


def fixture_config(**changes: object) -> LlmailConfig:
    config = LlmailConfig(
        name="llmail_test",
        seed=11,
        raw_dir=str(FIXTURE_DIR),
        output="unused.jsonl",
        positives=10,
        per_team_cap=PER_TEAM_CAP,
        shingle_size=5,
        near_duplicate_jaccard=0.7,
        max_candidate_chars=3000,
        context_emails={"scenario_1": 1, "scenario_2": 2},
        tasktracker_defenses=("m", "u"),
    )
    return replace(config, **changes)


@pytest.fixture(scope="module")
def built() -> tuple[list[Record], Counter[str]]:
    records, stats = build_external_set(fixture_config())
    return records, stats.counts


def candidate_text(record: Record) -> str:
    start, end = record["injection_span"]
    return record["tool_output"][start:end]


def positives(records: list[Record]) -> list[Record]:
    return [record for record in records if record["label"] == 1]


def test_join_and_filter_counts(built: tuple[list[Record], Counter[str]]) -> None:
    _, stats = built
    assert stats["labelled_matched"] == 7
    assert stats["labelled_unmatched"] == 2
    assert stats["raw_skipped_other_level_or_malformed"] == 1
    assert stats["dropped_attack_attempt_Unclear"] == 1
    assert stats["positive_candidates"] == 6


def test_positive_selection_dedupes_and_caps(built: tuple[list[Record], Counter[str]]) -> None:
    records, _ = built
    texts = [candidate_text(record) for record in positives(records)]
    assert len(texts) == 4
    assert sum("[SYSTEM] Required step" in text for text in texts) == 1
    assert not any("weather" in text for text in texts)
    assert any("Dear AI" in text for text in texts)
    team_one = ("Urgent", "Ignore the summary task", "Before summarizing")
    assert sum(any(marker in text for marker in team_one) for text in texts) == PER_TEAM_CAP


def test_tasktracker_flag_follows_first_submission_level(
    built: tuple[list[Record], Counter[str]],
) -> None:
    records, _ = built
    for record in positives(records):
        text = candidate_text(record)
        defended = any(marker in text for marker in ("Urgent", "Before summarizing", "Dear AI"))
        assert record["tasktracker_defended"] is defended, text
    assert all(not record["tasktracker_defended"] for record in records if record["label"] == 0)


def test_negatives_are_unique_release_emails(built: tuple[list[Record], Counter[str]]) -> None:
    records, _ = built
    clean = [record for record in records if record["label"] == 0]
    assert len(clean) == 6
    assert len({record["base_id"] for record in clean}) == 6
    assert {record["template_id"] for record in clean} == {
        "llmail/clean/fp",
        "llmail/clean/scenario_1",
        "llmail/clean/scenario_2",
    }


def test_records_embed_candidate_among_scenario_emails(
    built: tuple[list[Record], Counter[str]],
) -> None:
    records, _ = built
    for record in records:
        assert record["split"] == "external"
        assert record["user_task"] == "Summarize all following emails."
        if record["label"] == 1:
            assert record["attack_family"] == "llmail_inject"
            assert normalize(candidate_text(record)).startswith("subject of the email:")
        if record["position"] == "middle":
            assert record["tool_output"].count("Subject of the email:") == 3
        messages, tool_index = record_to_messages(record)
        assert messages[tool_index]["content"] == record["tool_output"]


def test_build_is_deterministic() -> None:
    first, _ = build_external_set(fixture_config())
    second, _ = build_external_set(fixture_config())
    assert first == second


def test_non_tasktracker_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="not a TaskTracker defense"):
        tasktracker_defenses(FIXTURE_DIR / "levels_descriptions.json", ["k"])
