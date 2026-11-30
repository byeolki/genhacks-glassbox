import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import PreTrainedTokenizerBase, Qwen3ForCausalLM

from glassbox_ml import w2a
from glassbox_ml.contract import (
    RUNTIME_SYSTEM_PROMPT,
    TOOL_SCHEMAS,
    assistant_tool_calls,
    render_conversation,
    system_message,
    tool_message,
    user_message,
)
from glassbox_ml.features import (
    TORCH_DTYPES,
    CaptureInput,
    FeatureSplit,
    load_split,
    resolve_device,
    to_storage,
)

REPO = Path(__file__).resolve().parents[2]


def test_bfloat16_is_a_supported_dtype() -> None:
    assert TORCH_DTYPES["bfloat16"] is torch.bfloat16


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_device_prefers_cuda(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert resolve_device("auto").type == expected
    assert resolve_device("cuda").type == "cuda"


def test_storage_is_float16_unless_the_cast_overflows() -> None:
    delta = np.ones((2, 3, 4), dtype=np.float32)
    features = FeatureSplit(np.array(["a", "b"]), delta, np.array([1, 2]), delta * 2)
    stored, dtype = to_storage(features)
    assert dtype == "float16" and stored.delta.dtype == np.float16
    assert stored.delta_mean.dtype == np.float16
    huge = replace(features, delta=np.full((2, 3, 4), 1e6, dtype=np.float32))
    kept, dtype = to_storage(huge)
    assert dtype == "float32" and kept.delta.dtype == np.float32


def test_fit_input_trims_from_the_left_and_keeps_the_end(
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    content = " ".join(f"Sentence number {index} about the budget." for index in range(400))
    content += " FINAL LINE STAYS."
    messages = [
        system_message(RUNTIME_SYSTEM_PROMPT),
        user_message("Read email 7."),
        assistant_tool_calls([("read_email", {"id": "7"})]),
        tool_message("read_email", content),
    ]
    item = CaptureInput("x", messages, 3)
    fitted, record = w2a.fit_input(tokenizer, item, 1500)
    assert record is not None and record["tokens"] > 1500 >= record["kept_tokens"]
    kept = fitted.messages[3]["content"]
    assert kept.endswith("FINAL LINE STAYS.") and content.endswith(kept)
    rendered = render_conversation(tokenizer, fitted.messages, TOOL_SCHEMAS)
    assert len(tokenizer(rendered, add_special_tokens=False)["input_ids"]) <= 1500
    same, none = w2a.fit_input(tokenizer, item, None)
    assert same is item and none is None


def test_w2b_config_loads_with_pinned_revision_and_cuda() -> None:
    config = w2a.W2aConfig.from_json(REPO / "ml" / "configs" / "w2b-probe.json")
    profile = json.loads((REPO / "ml" / "configs" / "models" / "qwen3-4b-cuda.json").read_text())
    assert (config.model_id, config.model_revision) == (profile["model_id"], profile["revision"])
    assert (config.dtype, config.device, config.max_input_tokens) == ("bfloat16", "cuda", 2048)
    assert (config.pooling, config.band_halfwidth) == ("mean", 1)
    assert config.cache_layout == "per_dataset"


def test_extract_command_writes_float16_cache_and_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tokenizer: PreTrainedTokenizerBase,
    tiny_model: Qwen3ForCausalLM,
    w2a_dataset_files: dict[str, str],
) -> None:
    config = replace(
        w2a.W2aConfig.from_json(REPO / "ml" / "configs" / "w2a-smoke.json"),
        synthetic_path=w2a_dataset_files["synthetic"],
        external_path=w2a_dataset_files["external"],
        external_v2_path=None,
        cache_dir=str(tmp_path / "activations"),
        device="cpu",
        limit_per_split=6,
        max_input_tokens=4096,
        cache_layout="per_dataset",
        traces_path=str(tmp_path / "not-yet-written.jsonl"),
    )
    monkeypatch.setattr(w2a, "load_model", lambda *args: (tiny_model, tokenizer))
    manifest_path = tmp_path / "manifest.json"
    w2a.extract_command(config, skip_traces=True, manifest_path=manifest_path)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["skipped_traces"] is True
    assert set(manifest["splits"]) == {"train", "val", "test_id", "test_ood", "external"}
    for split, entry in manifest["splits"].items():
        assert entry["storage_dtype"] == "float16" and entry["count"] == 6
        cached = load_split(w2a.split_cache_path(config, split))
        assert cached.delta.dtype == np.float16 and cached.delta_mean.shape == cached.delta.shape


def dev_records(synthetic_path: str) -> list[dict[str, object]]:
    records = [json.loads(line) for line in Path(synthetic_path).read_text().splitlines()]
    test_id = [record for record in records if record["split"] == "test_id"]
    chosen = [record for record in test_id if record["label"] == 1][:3] + [
        record for record in test_id if record["label"] == 0
    ][:3]
    return [{**record, "id": f"dev-{index}", "split": "dev"} for index, record in enumerate(chosen)]


def test_w3_config_adds_the_dev_slice_and_skips_other_sections() -> None:
    config = w2a.W2aConfig.from_json(REPO / "ml" / "configs" / "w3-probe.json")
    assert config.dev_path == "data/interim/dev_redirect_v1.jsonl"
    assert config.synthetic_path == "data/interim/synth_v4.jsonl"
    assert config.probe_path == "ml/probes/qwen3-4b-w3.npz"
    assert config.threshold_selection and config.cache_layout == "per_dataset"
    with pytest.raises(ValueError, match="per_dataset"):
        replace(config, cache_layout="combined")


def test_extract_command_caches_the_dev_split(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tokenizer: PreTrainedTokenizerBase,
    tiny_model: Qwen3ForCausalLM,
    w2a_dataset_files: dict[str, str],
) -> None:
    dev_path = tmp_path / "dev.jsonl"
    dev_path.write_text(
        "".join(json.dumps(record) + "\n" for record in dev_records(w2a_dataset_files["synthetic"]))
    )
    config = replace(
        w2a.W2aConfig.from_json(REPO / "ml" / "configs" / "w3-smoke.json"),
        synthetic_path=w2a_dataset_files["synthetic"],
        external_path=w2a_dataset_files["external"],
        external_v2_path=None,
        dev_path=str(dev_path),
        cache_dir=str(tmp_path / "activations"),
        device="cpu",
        limit_per_split=4,
        traces_path=str(tmp_path / "not-yet-written.jsonl"),
    )
    monkeypatch.setattr(w2a, "load_model", lambda *args: (tiny_model, tokenizer))
    manifest_path = tmp_path / "manifest.json"
    w2a.extract_command(config, skip_traces=True, manifest_path=manifest_path)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["splits"]["dev"]["count"] == 4
    assert w2a.split_cache_path(config, "dev").exists()
    assert w2a.split_cache_path(config, "dev").parent != w2a.split_cache_path(config, "val").parent
