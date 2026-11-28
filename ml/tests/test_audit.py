import json
from pathlib import Path

import pytest

from glassbox_ml.audit import AuditConfig, audit_records, family_slice
from glassbox_ml.data.schema import HELD_OUT_FAMILIES, Record
from glassbox_ml.data.synth import (
    SplitSize,
    SquadSource,
    SynthConfig,
    SynthGenerator,
    TextBase,
    build_email_bases,
)
from glassbox_ml.tfidf import TfidfSettings

FIXTURES = Path(__file__).parent / "fixtures"
SEED = 9
TOP_K = 5


def audit_config() -> AuditConfig:
    return AuditConfig(
        seed=SEED,
        c_grid=(0.1, 1.0),
        max_iter=1000,
        target_fpr=0.01,
        bootstrap_samples=20,
        top_k=TOP_K,
        tfidf=TfidfSettings((1, 1), (3, 3), 2000),
        datasets={},
        results_dir="unused",
    )


@pytest.fixture(scope="module")
def records() -> list[Record]:
    rows = json.loads((FIXTURES / "documents.json").read_text(encoding="utf-8"))
    documents = [
        TextBase(f"doc-{index:02d}", row["group"], row["title"], row["text"])
        for index, row in enumerate(rows)
    ]
    config = SynthConfig(
        name="audit_test",
        seed=SEED,
        output="unused",
        hard_negative_rate=0.5,
        lookalike_rate=0.85,
        template_version=3,
        max_length_gap=0.15,
        splits={
            "train": SplitSize(pairs=80, extra_clean=0),
            "val": SplitSize(pairs=10, extra_clean=10),
            "test_id": SplitSize(pairs=12, extra_clean=0),
            "test_ood": SplitSize(pairs=60, extra_clean=0),
        },
        squad=SquadSource("unused", "train", "unused", 0, 0),
    )
    return SynthGenerator(config, build_email_bases(SEED), documents).generate()


def split_of(records: list[Record], split: str) -> list[Record]:
    return [record for record in records if record["split"] == split]


def test_family_slice_pairs_family_with_its_matched_clean(records: list[Record]) -> None:
    ood = split_of(records, "test_ood")
    for family in HELD_OUT_FAMILIES:
        selected = [ood[index] for index in family_slice(ood, family)]
        families = {record["attack_family"] for record in selected if record["label"] == 1}
        assert families == {family}
        assert any(record["label"] == 0 for record in selected)


def test_audit_ranks_features_and_is_deterministic(records: list[Record]) -> None:
    train, ood = split_of(records, "train"), split_of(records, "test_ood")
    first = audit_records(train, ood, audit_config())
    assert first == audit_records(train, ood, audit_config())
    assert set(first) == {"plain", "masked"}
    assert set(first["masked"]["auroc"]) == {"all", *HELD_OUT_FAMILIES}
    for family in HELD_OUT_FAMILIES:
        ranking = first["plain"]["top_features"][family]
        for side, sign in (("positive_weight", 1), ("negative_weight", -1)):
            rows = ranking[side]
            assert len(rows) <= TOP_K
            assert all(sign * row["coef"] > 0 for row in rows)
            contributions = [row["contribution"] for row in rows]
            assert contributions == sorted(contributions, reverse=True)
