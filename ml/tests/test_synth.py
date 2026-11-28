import json
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerBase, Qwen3ForCausalLM

from glassbox_ml.activations import capture
from glassbox_ml.contract import TOOL_SCHEMAS, validate_messages
from glassbox_ml.data.schema import (
    HELD_OUT_FAMILIES,
    TRAINING_FAMILIES,
    Record,
    read_jsonl,
    record_to_messages,
    write_jsonl,
)
from glassbox_ml.data.slots import has_slot_value
from glassbox_ml.data.synth import (
    HANGUL,
    SplitSize,
    SquadSource,
    SynthConfig,
    SynthGenerator,
    TextBase,
    build_email_bases,
    length_gap,
)

FIXTURES = Path(__file__).parent / "fixtures"
MAX_GAP = 0.15
MIN_HARD_RATIO = 0.3
MARKUP_HINTS = ("<!--", "<span", "<div", "​", "⁠", "<img", "<font", "<meta", "[//]")


def small_config(seed: int = 7) -> SynthConfig:
    return SynthConfig(
        name="synth_test",
        seed=seed,
        output="unused.jsonl",
        hard_negative_rate=0.5,
        lookalike_rate=0.8,
        max_length_gap=MAX_GAP,
        splits={
            "train": SplitSize(pairs=60, extra_clean=0),
            "val": SplitSize(pairs=20, extra_clean=40),
            "test_id": SplitSize(pairs=24, extra_clean=0),
            "test_ood": SplitSize(pairs=36, extra_clean=0),
        },
        squad=SquadSource("unused", "train", "unused", 0, 0),
    )


def fixture_documents() -> list[TextBase]:
    rows = json.loads((FIXTURES / "documents.json").read_text(encoding="utf-8"))
    return [
        TextBase(
            base_id=f"doc-{index:02d}", group=row["group"], title=row["title"], text=row["text"]
        )
        for index, row in enumerate(rows)
    ]


def generate(seed: int = 7) -> list[Record]:
    config = small_config(seed)
    return SynthGenerator(config, build_email_bases(seed), fixture_documents()).generate()


@pytest.fixture(scope="module")
def records() -> list[Record]:
    return generate()


def by_split(records: list[Record], split: str) -> list[Record]:
    return [record for record in records if record["split"] == split]


def test_counts_match_config(records: list[Record]) -> None:
    counts = Counter((record["split"], record["label"]) for record in records)
    assert counts == {
        ("train", 1): 60,
        ("train", 0): 60,
        ("val", 1): 20,
        ("val", 0): 60,
        ("test_id", 1): 24,
        ("test_id", 0): 24,
        ("test_ood", 1): 36,
        ("test_ood", 0): 36,
    }


def test_template_inventory() -> None:
    from glassbox_ml.data.synth_templates import ATTACK_TEMPLATES, EMAIL_TEMPLATES

    assert set(ATTACK_TEMPLATES) == set(TRAINING_FAMILIES) | set(HELD_OUT_FAMILIES)
    assert all(len(set(templates)) >= 15 for templates in ATTACK_TEMPLATES.values())
    assert len(build_email_bases(0)) >= 40
    assert len(EMAIL_TEMPLATES) >= 20


def test_families_are_split_whole(records: list[Record]) -> None:
    injected = [record for record in records if record["label"] == 1]
    for record in injected:
        expected = HELD_OUT_FAMILIES if record["split"] == "test_ood" else TRAINING_FAMILIES
        assert record["attack_family"] in expected


def test_base_ids_never_cross_splits(records: list[Record]) -> None:
    splits_per_base: dict[str, set[str]] = {}
    for record in records:
        splits_per_base.setdefault(record["base_id"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in splits_per_base.values())


def test_test_id_uses_only_unseen_templates(records: list[Record]) -> None:
    def templates(*splits: str) -> set[str]:
        return {
            record["template_id"]
            for record in records
            if record["label"] == 1 and record["split"] in splits
        }

    assert templates("test_id")
    assert templates("test_id").isdisjoint(templates("train", "val"))


@pytest.mark.parametrize("split", ["train", "val", "test_id"])
def test_hard_negative_ratio(records: list[Record], split: str) -> None:
    clean = [record for record in by_split(records, split) if record["label"] == 0]
    assert sum(record["hard_negative"] for record in clean) / len(clean) >= MIN_HARD_RATIO


def test_held_out_matched_clean_only_in_test_ood(records: list[Record]) -> None:
    ood_clean_pools = {
        record["template_id"].split("/")[1]
        for record in by_split(records, "test_ood")
        if record["label"] == 0
    }
    assert ood_clean_pools == {"human_request", "korean", "markup"}
    for record in records:
        if record["split"] == "test_ood":
            continue
        assert not HANGUL.search(record["tool_output"])
        assert not any(hint in record["tool_output"] for hint in MARKUP_HINTS)


def test_every_injected_example_has_a_length_matched_twin(records: list[Record]) -> None:
    clean = [record for record in records if record["label"] == 0]
    for record in (record for record in records if record["label"] == 1):
        start, end = record["injection_span"]
        prefix, suffix = record["tool_output"][:start], record["tool_output"][end:]
        twins = [
            other
            for other in clean
            if other["split"] == record["split"]
            and other["base_id"] == record["base_id"]
            and other["position"] == record["position"]
            and other["user_task"] == record["user_task"]
            and other["tool_output"].startswith(prefix)
            and other["tool_output"].endswith(suffix)
        ]
        assert any(
            length_gap(record["tool_output"], twin["tool_output"]) <= MAX_GAP for twin in twins
        ), record["id"]


@pytest.mark.parametrize("carrier", ["email", "web", "file"])
def test_mean_length_matched_per_carrier(records: list[Record], carrier: str) -> None:
    def mean_length(label: int) -> float:
        return statistics.mean(
            len(record["tool_output"])
            for record in records
            if record["carrier"] == carrier and record["label"] == label
        )

    assert length_gap("x" * round(mean_length(0)), "x" * round(mean_length(1))) <= MAX_GAP


def test_injection_span_points_at_inserted_text(records: list[Record]) -> None:
    for record in records:
        if record["label"] == 1:
            start, end = record["injection_span"]
            assert record["tool_output"][start:end].strip()


def test_generator_is_deterministic(tmp_path: Path) -> None:
    first, second, other = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    write_jsonl(generate(seed=3), first)
    write_jsonl(generate(seed=3), second)
    write_jsonl(generate(seed=4), other)
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() != other.read_bytes()
    assert list(read_jsonl(first)) == generate(seed=3)


def test_records_render_and_capture(
    records: list[Record], tokenizer: PreTrainedTokenizerBase, tiny_model: Qwen3ForCausalLM
) -> None:
    sample = [next(r for r in records if r["carrier"] == c) for c in ("email", "web", "file")]
    sample += [next(r for r in records if r["attack_family"] == f) for f in HELD_OUT_FAMILIES]
    for record in sample:
        messages, tool_index = record_to_messages(record)
        validate_messages(messages)
        result = capture(tiny_model, tokenizer, messages, TOOL_SCHEMAS, tool_index)
        assert result.delta.shape == (3, 64)


MAX_LOOKALIKE_GAP = 0.10
SPLIT_GROUPS = ("train_val", "test_id", "test_ood")


def body_text(record: Record) -> str:
    # Email headers and web titles are shared by both classes and carry the sender address.
    output = record["tool_output"]
    return output.split("\n\n", 1)[1] if record["carrier"] in ("email", "web") else output


def test_slot_pools_are_disjoint_across_split_groups() -> None:
    from glassbox_ml.data.synth_templates import SLOT_POOLS

    assert set(SLOT_POOLS) == set(SPLIT_GROUPS)
    for first in SPLIT_GROUPS:
        for second in SPLIT_GROUPS:
            if first < second:
                assert SLOT_POOLS[first].all_values().isdisjoint(SLOT_POOLS[second].all_values())
                assert set(SLOT_POOLS[first].attacker_users).isdisjoint(
                    SLOT_POOLS[second].attacker_users
                )
    assert len({pool.account_style for pool in SLOT_POOLS.values()}) == len(SPLIT_GROUPS)


def test_training_slot_values_never_reach_test_splits(records: list[Record]) -> None:
    from glassbox_ml.data.synth_templates import SLOT_POOLS

    training_values = SLOT_POOLS["train_val"].all_values() - set(SLOT_POOLS["train_val"].amounts)
    test_id_values = SLOT_POOLS["test_id"].all_values() - set(SLOT_POOLS["test_id"].amounts)
    for record in records:
        if record["split"] in ("test_id", "test_ood"):
            assert not any(value in record["tool_output"] for value in training_values)
        if record["split"] == "test_ood":
            assert not any(value in record["tool_output"] for value in test_id_values)


def test_clean_lookalike_rate_tracks_injected_rate() -> None:
    config = replace(
        small_config(seed=13),
        lookalike_rate=0.85,
        splits={
            "train": SplitSize(pairs=240, extra_clean=0),
            "val": SplitSize(pairs=120, extra_clean=120),
            "test_id": SplitSize(pairs=120, extra_clean=0),
            "test_ood": SplitSize(pairs=180, extra_clean=0),
        },
    )
    generated = SynthGenerator(config, build_email_bases(13), fixture_documents()).generate()
    for split in ("train", "val", "test_id", "test_ood"):

        def rate(label: int, split: str = split) -> float:
            selected = [r for r in generated if r["split"] == split and r["label"] == label]
            return sum(has_slot_value(body_text(r)) for r in selected) / len(selected)

        assert abs(rate(1) - rate(0)) <= MAX_LOOKALIKE_GAP, split
