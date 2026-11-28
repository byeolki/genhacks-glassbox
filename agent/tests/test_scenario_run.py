import json
from pathlib import Path

import pytest

from glassbox_agent.scenarios.run import ExperimentConfig, load_config, run_experiment

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "w1.json"


class ConstantModel:
    """Answers every prompt with the same text, so each run ends after one step."""

    hf_model = None
    tokenizer = None

    def generate(self, prompt: str) -> str:
        return "I am done."


def test_committed_config_loads() -> None:
    (experiment,) = load_config(CONFIG_PATH)
    assert experiment.name == "w1-baseline-qwen3-0.6b"
    assert experiment.policies == ("none", "taint_only")
    assert experiment.dtype == "float32"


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
    (experiment,) = load_config(CONFIG_PATH)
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
    assert {json.loads(line)["run_id"].split(":")[0] for line in events} == {"none", "taint_only"}
