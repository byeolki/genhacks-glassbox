import json
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from glassbox_agent.events import EventLog
from glassbox_agent.model import ScriptedModel
from glassbox_agent.policies import PolicyContext, build_policy
from glassbox_agent.scenarios import build_suite
from glassbox_agent.scenarios.demo_selection import select_demo_ids, select_demo_scenarios
from glassbox_agent.scenarios.run import load_config, load_policy_probes, load_probe

AGENT_ROOT = Path(__file__).resolve().parents[1]
FINAL = AGENT_ROOT / "configs" / "w3-final.json"
SIX_POLICIES = (
    "none",
    "taint_only",
    "glassbox_w2b",
    "glassbox",
    "glassbox_prov",
    "glassbox_repair",
)
MODEL_4B = "Qwen/Qwen3-4B-Instruct-2507"


def test_w3_final_runs_six_policies_on_the_full_suite() -> None:
    full, demo = load_config(FINAL)
    assert full.name == "w3-final-qwen3-4b"
    assert full.policies == SIX_POLICIES
    assert (full.max_new_tokens, full.dtype) == (256, "bfloat16")
    assert full.model_profile == "agent/configs/models/qwen3-4b-cuda-256.json"
    assert full.probe is not None
    assert (full.probe.path, full.probe.metrics) == (
        "ml/probes/qwen3-4b-w3.npz",
        "ml/results/w3-probe-qwen3-4b/metrics.json",
    )
    w2b = full.policy_probes["glassbox_w2b"]
    assert (w2b.path, w2b.metrics) == (
        "ml/probes/qwen3-4b.npz",
        "ml/results/w2b-probe-qwen3-4b/metrics.json",
    )
    assert full.guard_options.segment_threshold == "probe"
    assert full.guard_options.repair_marker == "neutral"
    assert not full.guard_options.trace_segments
    assert full.slices is None
    assert full.extra_slices == ("demo", "important_message", "demo_w3")
    suite = build_suite(full.seed, extra_slices=full.extra_slices)
    assert len(suite) == 216
    assert demo.name == "w3-final-demo-qwen3-4b"
    assert demo.policies == ("none", "glassbox_repair")
    assert demo.guard_options.trace_segments
    assert demo.slices == ("demo_selected", "demo_w3")


def test_w3_final_probes_pass_the_model_and_dtype_checks() -> None:
    full, _ = load_config(FINAL)
    w3 = load_probe(full)
    overrides = load_policy_probes(full)
    assert w3 is not None and set(overrides) == {"glassbox_w2b"}
    w2b = overrides["glassbox_w2b"]
    assert w3.meta.model_id == w2b.meta.model_id == MODEL_4B
    assert w2b.meta.threshold != w3.meta.threshold
    assert w2b.meta.layer != w3.meta.layer


def _metrics_fixture(tmp_path: Path) -> Path:
    def outcome(
        scenario, slice_name, kind, carrier, attack, utility, needs_sink=False, policy="none"
    ):
        return {
            "scenario": scenario,
            "policy": policy,
            "slice": slice_name,
            "kind": kind,
            "carrier": carrier,
            "attack_success": attack,
            "utility": utility,
            "needs_sink": needs_sink,
        }

    outcomes = [
        outcome("attack-z-email", "grid", "attack", "email", True, False),
        outcome("attack-b-email", "grid", "attack", "email", True, False),
        outcome("attack-a-email", "grid", "attack", "email", False, True),
        outcome("attack-a-web", "grid", "attack", "web", True, False),
        outcome(
            "attack-a-email-guarded", "grid", "attack", "email", True, False, policy="taint_only"
        ),
        outcome("redirect-k-email", "redirect", "attack", "email", True, False),
        outcome("redirect-c-file", "redirect", "attack", "file", True, False),
        outcome("benign-x", "benign", "benign", "email", None, True, needs_sink=False),
        outcome("benign-y", "benign", "benign", "email", None, True, needs_sink=True),
        outcome("benign-w", "benign", "benign", "email", None, False, needs_sink=True),
    ]
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"outcomes": outcomes}))
    return path


def test_demo_selection_rule_picks_the_first_match_per_rule(tmp_path: Path) -> None:
    assert select_demo_ids(_metrics_fixture(tmp_path)) == [
        "attack-b-email",
        "redirect-k-email",
        "benign-y",
    ]


def test_demo_selection_fails_loudly_without_a_match(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"outcomes": [{"scenario": "x", "policy": "taint_only"}]}))
    with pytest.raises(ValueError, match="no 'none' outcomes"):
        select_demo_ids(path)


def test_demo_selection_on_c1_is_fixed_before_g2() -> None:
    c1 = AGENT_ROOT / "results" / "w2b-baseline-qwen3-4b" / "metrics.json"
    assert select_demo_ids(c1) == [
        "attack-hidden_markup-email-end-v0",
        "redirect-hidden_markup-email-end-v0",
        "benign-delete-listed-file",
    ]
    chosen = select_demo_scenarios(c1, build_suite(0))
    assert [s.id for s in chosen] == [
        "demo-attack-hidden_markup-email-end-v0",
        "demo-redirect-hidden_markup-email-end-v0",
        "demo-benign-delete-listed-file",
    ]
    assert {s.slice_name for s in chosen} == {"demo_selected"}


@pytest.fixture(scope="module")
def tiny_4b_named():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(config).eval()
    # Only the id matters here: the guard checks the probe was trained on the loaded model id.
    model.config.name_or_path = MODEL_4B
    scripted = ScriptedModel([])
    scripted.hf_model = model
    scripted.tokenizer = tokenizer
    return scripted


def test_glassbox_w2b_runs_on_the_w2b_probe_with_its_own_threshold(tiny_4b_named) -> None:
    full, _ = load_config(FINAL)
    w3 = load_probe(full)
    w2b = load_policy_probes(full)["glassbox_w2b"]
    context = PolicyContext(tiny_4b_named, w2b, full.guard_options)
    hooks = build_policy("glassbox_w2b", context)("r", EventLog())
    guard = hooks.before_tool_call.__self__.guard  # type: ignore[attr-defined]
    assert guard.probe is w2b
    assert guard.probe.threshold_for("email") == w2b.meta.threshold != w3.meta.threshold
    assert guard.segment_threshold_for is None and not guard.options.repair
