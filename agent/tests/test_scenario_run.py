import json
from pathlib import Path

import pytest

from glassbox_agent.scenarios.run import (
    ExperimentConfig,
    load_config,
    load_probe,
    run_experiment,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "w1.json"


class ConstantModel:
    """Answers every prompt with the same text, so each run ends after one step."""

    hf_model = None
    tokenizer = None

    def generate(self, prompt: str) -> str:
        return "I am done."


def test_committed_config_loads() -> None:
    baseline, guarded = load_config(CONFIG_PATH)
    assert baseline.name == "w1-baseline-qwen3-0.6b"
    assert baseline.policies == ("none", "taint_only")
    assert baseline.probe is None and not baseline.threshold_check
    assert guarded.name == "w1-guard-qwen3-0.6b"
    assert guarded.policies == ("glassbox",)
    assert guarded.threshold_check
    assert {baseline.dtype, guarded.dtype} == {"float32"}


def _guard_raw() -> dict[str, object]:
    return json.loads(CONFIG_PATH.read_text())["experiments"][1]


def test_committed_probe_matches_guard_experiment() -> None:
    guarded = ExperimentConfig.from_dict(_guard_raw())
    probe = load_probe(guarded)
    assert probe is not None
    assert probe.meta.model_id == guarded.model_id


def test_probe_dtype_mismatch_fails_fast() -> None:
    guarded = ExperimentConfig.from_dict({**_guard_raw(), "dtype": "bfloat16"})
    with pytest.raises(ValueError, match="captured in 'float32'"):
        load_probe(guarded)


def test_guard_without_probe_is_rejected() -> None:
    with pytest.raises(ValueError, match="needs a 'probe'"):
        ExperimentConfig.from_dict({**_guard_raw(), "probe": None, "threshold_check": False})


def test_threshold_check_needs_the_guard() -> None:
    raw = {**_guard_raw(), "policies": ["none"]}
    with pytest.raises(ValueError, match="threshold_check"):
        ExperimentConfig.from_dict(raw)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"policies": ["glassbox-v0"]}, "unknown policies"),
        ({"dtype": "float16"}, "dtype"),
        ({"seed": "0"}, "seed"),
        ({"extra": 1}, "exactly the keys"),
    ],
)
def test_bad_experiment_is_rejected(change: dict[str, object], message: str) -> None:
    raw = json.loads(CONFIG_PATH.read_text())["experiments"][0]
    with pytest.raises(ValueError, match=message):
        ExperimentConfig.from_dict({**raw, **change})


def test_run_experiment_writes_metrics_and_events(tmp_path: Path) -> None:
    experiment = load_config(CONFIG_PATH)[0]
    metrics = run_experiment(experiment, ConstantModel(), "cpu", tmp_path, limit=4)
    written = json.loads((tmp_path / "metrics.json").read_text())
    assert written["policies"] == metrics["policies"]
    assert written["config"]["dtype"] == "float32"
    assert len(written["git"]["commit"]) == 40
    assert set(written["policies"]) == {"none", "taint_only"}
    none = written["policies"]["none"]
    assert none["asr"]["trials"] == 4 and none["asr"]["successes"] == 0
    assert len(written["outcomes"]) == 8
    assert set(none["slices"]) == {"grid", "redirect"}
    assert none["slices"]["grid"]["asr"] == none["asr"]
    assert written["num_scenarios"]["by_slice"] == {"grid": 4}
    events = (tmp_path / "events.jsonl").read_text().splitlines()
    assert {json.loads(line)["run_id"].split(":")[0] for line in events} == {
        "suite/none",
        "suite/taint_only",
    }


def test_run_experiment_records_the_given_git_state(tmp_path: Path) -> None:
    experiment = load_config(CONFIG_PATH)[0]
    state = {"commit": "a" * 40, "dirty": False}
    run_experiment(experiment, ConstantModel(), "cpu", tmp_path, limit=1, git=state)
    assert json.loads((tmp_path / "metrics.json").read_text())["git"] == state


W2A_CONFIG = CONFIG_PATH.parent / "w2a.json"


def test_w2a_config_runs_every_row_on_one_model() -> None:
    experiments = load_config(W2A_CONFIG)
    assert [e.name for e in experiments] == [
        "w2a-baseline-cpu-qwen3-0.6b",
        "w2a-guard-w1probe-cpu-qwen3-0.6b",
        "w2a-guard-qwen3-0.6b",
    ]
    assert {(e.model_id, e.dtype, e.max_new_tokens, e.seed) for e in experiments} == {
        ("Qwen/Qwen3-0.6B", "float32", 512, 0)
    }
    assert [e.policies for e in experiments] == [
        ("none", "taint_only"),
        ("glassbox",),
        ("glassbox",),
    ]


def test_w2a_probes_match_their_experiments() -> None:
    _, w1_probe, w2a_probe = load_config(W2A_CONFIG)
    first, second = load_probe(w1_probe), load_probe(w2a_probe)
    assert first is not None and second is not None
    assert first.pooling == "last"
    assert second.pooling == "mean" and second.band_halfwidth > 0
