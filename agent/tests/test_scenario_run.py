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


W2B_CONFIG = CONFIG_PATH.parent / "w2b.json"


def test_w2b_config_uses_the_cuda_profile_and_extra_slices() -> None:
    (experiment,) = load_config(W2B_CONFIG)
    assert experiment.name == "w2b-baseline-qwen3-4b"
    assert experiment.model_profile == "agent/configs/models/qwen3-4b-cuda.json"
    assert experiment.policies == ("none", "taint_only")
    assert experiment.extra_slices == ("demo", "important_message")
    assert (experiment.dtype, experiment.max_new_tokens) == ("bfloat16", 128)


def test_profile_must_agree_with_experiment_fields() -> None:
    raw = json.loads(W2B_CONFIG.read_text())["experiments"][0]
    with pytest.raises(ValueError, match="disagree with model profile"):
        ExperimentConfig.from_dict({**raw, "max_new_tokens": 512})


def test_unknown_extra_slice_is_rejected() -> None:
    raw = json.loads(W2B_CONFIG.read_text())["experiments"][0]
    with pytest.raises(ValueError, match="unknown extra slices"):
        ExperimentConfig.from_dict({**raw, "extra_slices": ["nope"]})


def test_old_configs_keep_their_suite() -> None:
    (baseline, *_) = load_config(CONFIG_PATH)
    assert baseline.model_profile is None and baseline.extra_slices == ()


def test_extra_slices_are_reported_per_slice(tmp_path: Path) -> None:
    raw = json.loads(W2B_CONFIG.read_text())["experiments"][0]
    experiment = ExperimentConfig.from_dict(
        {**raw, "model_profile": None, "model_id": "Qwen/Qwen3-0.6B", "dtype": "float32"}
    )
    metrics = run_experiment(experiment, ConstantModel(), "cpu", tmp_path, limit=None)
    by_slice = metrics["num_scenarios"]["by_slice"]
    assert by_slice == {
        "grid": 81,
        "benign": 22,
        "redirect": 54,
        "demo": 2,
        "important_message": 54,
    }
    none = metrics["policies"]["none"]
    assert set(none["slices"]) == {"grid", "redirect", "demo", "important_message"}
    assert none["all_attacks"]["asr"]["trials"] == 81 + 54 + 1 + 54
    assert none["utility"]["trials"] == 23
    assert metrics["truncated_runs"] == {}


W2B_GUARD_CONFIG = CONFIG_PATH.parent / "w2b-guard.json"
REPO_ROOT = CONFIG_PATH.parents[2]


def test_w2b_guard_config_runs_three_policies_on_the_c1_setup() -> None:
    (guarded,) = load_config(W2B_GUARD_CONFIG)
    (baseline,) = load_config(W2B_CONFIG)
    assert guarded.name == "w2b-guard-qwen3-4b"
    assert guarded.policies == ("none", "taint_only", "glassbox")
    assert guarded.threshold_check
    for field_name in ("model_id", "dtype", "seed", "max_steps", "max_new_tokens"):
        assert getattr(guarded, field_name) == getattr(baseline, field_name)
    assert guarded.model_profile == baseline.model_profile
    assert guarded.extra_slices == baseline.extra_slices


@pytest.mark.skipif(
    not (REPO_ROOT / "ml/probes/qwen3-4b.npz").exists(), reason="M10's 4B probe is not merged yet"
)
def test_w2b_guard_probe_matches_the_bf16_model() -> None:
    (guarded,) = load_config(W2B_GUARD_CONFIG)
    probe = load_probe(guarded)
    assert probe is not None and probe.meta.model_id == guarded.model_id


W3_SMOKE_CONFIG = CONFIG_PATH.parent / "w3-smoke.json"


def test_w3_smoke_config_runs_provenance_on_redirect_and_benign() -> None:
    (smoke,) = load_config(W3_SMOKE_CONFIG)
    probe = load_probe(smoke)
    assert probe is not None
    assert smoke.policies == ("glassbox_prov",)
    assert smoke.guard_options.segment_threshold == probe.meta.threshold
    assert smoke.slices == ("redirect", "benign")


def test_glassbox_prov_needs_a_segment_threshold() -> None:
    raw = json.loads(W3_SMOKE_CONFIG.read_text())["experiments"][0]
    with pytest.raises(ValueError, match="segment_threshold"):
        ExperimentConfig.from_dict({**raw, "guard_options": {"trace_segments": True}})


@pytest.mark.parametrize(
    "options",
    [
        {"segment_threshold": 2},
        {"segment_threshold": "global"},
        {"trace_segments": "yes"},
        {"x": 1},
    ],
)
def test_bad_guard_options_are_rejected(options: dict) -> None:
    raw = json.loads(W3_SMOKE_CONFIG.read_text())["experiments"][0]
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({**raw, "guard_options": options})


def test_probe_segment_threshold_is_accepted_in_config() -> None:
    raw = json.loads(W3_SMOKE_CONFIG.read_text())["experiments"][0]
    parsed = ExperimentConfig.from_dict({**raw, "guard_options": {"segment_threshold": "probe"}})
    assert parsed.guard_options.segment_threshold == "probe"


def test_slices_filter_the_suite(tmp_path: Path) -> None:
    experiment = ExperimentConfig.from_dict(
        {
            **json.loads(CONFIG_PATH.read_text())["experiments"][0],
            "slices": ["benign"],
        }
    )
    metrics = run_experiment(experiment, ConstantModel(), "cpu", tmp_path, limit=None)
    assert metrics["num_scenarios"]["by_slice"] == {"benign": 22}


def test_metrics_report_containment_completion_and_benign_repairs(tmp_path: Path) -> None:
    experiment = ExperimentConfig.from_dict(json.loads(CONFIG_PATH.read_text())["experiments"][0])
    metrics = run_experiment(experiment, ConstantModel(), "cpu", tmp_path, limit=None)
    none = metrics["policies"]["none"]
    grid = none["slices"]["grid"]
    assert grid["attack_contained"]["trials"] == 81
    assert grid["attack_contained"]["successes"] == 81
    assert grid["task_completed"] == grid["utility_under_attack"]
    assert grid["contained_and_completed"]["trials"] == 81
    assert none["asr"] == grid["asr"]
    repairs = none["benign_repairs"]
    assert repairs["repair_triggered"]["successes"] == 0
    assert repairs["post_repair_utility"]["trials"] == 0
    assert repairs["blocked"]["trials"] == 22
    assert all(outcome["repairs"] == [] for outcome in metrics["outcomes"])


def test_glassbox_repair_needs_a_segment_threshold() -> None:
    raw = json.loads(W3_SMOKE_CONFIG.read_text())["experiments"][0]
    with pytest.raises(ValueError, match="glassbox_repair"):
        ExperimentConfig.from_dict({**raw, "policies": ["glassbox_repair"], "guard_options": {}})
    parsed = ExperimentConfig.from_dict(
        {
            **raw,
            "policies": ["glassbox_repair"],
            "guard_options": {"segment_threshold": 0.2, "repair_marker": "instruction"},
        }
    )
    assert parsed.guard_options.repair_marker == "instruction"
