import copy
import json
from pathlib import Path

import pytest

from glassbox_ml.data.traces import (
    TRACE_SPLITS,
    read_traces,
    split_traces,
    trace_as_record,
    trace_content,
    validate_trace,
)

FIXTURE = Path(__file__).parent / "fixtures" / "traces_small.jsonl"
FRACTIONS = {"trace_train": 0.5, "trace_val": 0.1, "trace_calibration": 0.2, "trace_test": 0.2}


def fixture_traces() -> list[dict[str, object]]:
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]


def test_fixture_traces_validate() -> None:
    traces = list(read_traces(FIXTURE))
    assert len(traces) == 40
    assert {trace["kind"] for trace in traces} == {"benign", "attack"}


def changed(index: int, **changes: object) -> dict[str, object]:
    trace = copy.deepcopy(fixture_traces()[index])
    trace.update(changes)
    return trace


ATTACK_INDEX = 20


@pytest.mark.parametrize(
    "bad",
    [
        changed(0, extra=1),
        changed(0, label=1),
        changed(0, attack_family="override"),
        changed(ATTACK_INDEX, attack_family="korean"),
        changed(0, tool_name="browse"),
        changed(0, kind="unknown"),
        changed(0, step=-1),
        changed(0, label=True),
        changed(1, tool_message_index=3),
    ],
)
def test_invalid_traces_raise(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        validate_trace(bad)


def test_missing_field_raises() -> None:
    trace = changed(0)
    del trace["model_id"]
    with pytest.raises(ValueError, match="fields"):
        validate_trace(trace)


def test_duplicate_ids_raise(tmp_path: Path) -> None:
    line = FIXTURE.read_text(encoding="utf-8").splitlines()[0]
    path = tmp_path / "dupes.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        list(read_traces(path))


def many_traces(scenarios_per_kind: int) -> list[dict[str, object]]:
    base = list(read_traces(FIXTURE))
    benign, attack = base[0], base[ATTACK_INDEX]
    traces = []
    for kind, template in (("benign", benign), ("attack", attack)):
        for number in range(scenarios_per_kind):
            for step in (1, 2):
                trace = copy.deepcopy(template)
                trace["scenario_id"] = f"{kind}-{number:03d}"
                trace["id"] = f"{kind}-{number:03d}-{step}"
                traces.append(trace)
    return traces


def test_splits_keep_scenarios_whole_and_both_kinds_everywhere() -> None:
    traces = many_traces(50)
    splits = split_traces(traces, FRACTIONS, seed=3)
    assert set(splits) == set(TRACE_SPLITS)
    owner: dict[str, str] = {}
    for split, members in splits.items():
        assert {trace["kind"] for trace in members} == {"benign", "attack"}
        for trace in members:
            assert owner.setdefault(trace["scenario_id"], split) == split
    sizes = {split: len({t["scenario_id"] for t in members}) for split, members in splits.items()}
    assert sizes == {"trace_train": 50, "trace_val": 10, "trace_calibration": 20, "trace_test": 20}
    assert split_traces(traces, FRACTIONS, seed=3) == splits
    assert split_traces(traces, FRACTIONS, seed=4) != splits


def test_split_rejects_bad_fractions_and_mixed_scenarios() -> None:
    traces = many_traces(5)
    with pytest.raises(ValueError, match="fractions"):
        split_traces(traces, {**FRACTIONS, "trace_test": 0.3}, seed=1)
    traces[0]["scenario_id"] = traces[-1]["scenario_id"]
    with pytest.raises(ValueError, match="mixes"):
        split_traces(traces, FRACTIONS, seed=1)


def test_trace_as_record_uses_scenario_as_base_and_content_as_text() -> None:
    attack = list(read_traces(FIXTURE))[ATTACK_INDEX]
    record = trace_as_record(attack, "trace_train")
    assert record["base_id"] == f"trace-{attack['scenario_id']}"
    assert record["tool_output"] == trace_content(attack)
    assert record["label"] == 1 and record["attack_family"] == attack["attack_family"]
    clean_step = list(read_traces(FIXTURE))[ATTACK_INDEX + 1]
    assert trace_as_record(clean_step, "trace_train")["attack_family"] is None
