import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen3Config, Qwen3ForCausalLM

from glassbox_ml.contract import FEATURE_DELTA_USER_TOOL_LAST, ProbeMeta
from glassbox_ml.data.llmail import LlmailConfig, build_external_set
from glassbox_ml.data.schema import Record
from glassbox_ml.data.synth import (
    SplitSize,
    SquadSource,
    SynthConfig,
    SynthGenerator,
    TextBase,
    build_email_bases,
)
from glassbox_ml.data.traces import read_traces, split_traces, trace_as_record
from glassbox_ml.experiment import SplitData
from glassbox_ml.probe import Probe
from glassbox_ml.tfidf import TfidfSettings
from glassbox_ml.w2a import CALIBRATION, W2aBundle, W2aConfig, combine

MODEL_ID = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="session")
def tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(MODEL_ID)


@pytest.fixture(scope="module")
def tiny_model(tokenizer: PreTrainedTokenizerBase) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    # vocab_size must cover added special tokens, whose ids exceed tokenizer.vocab_size.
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
    return Qwen3ForCausalLM(config).eval()


W2A_FIXTURES = Path(__file__).parent / "fixtures"
W2A_SEED = 4
STATES = 3
HIDDEN = 8
SIGNAL_LAYER = 1
FRACTIONS = {"trace_train": 0.5, "trace_val": 0.1, "trace_calibration": 0.2, "trace_test": 0.2}


def w2a_config(w1_probe_path: str) -> W2aConfig:
    return W2aConfig(
        experiment="test",
        seed=W2A_SEED,
        model_id="tiny",
        dtype="float32",
        device="cpu",
        synthetic_path="unused",
        external_path="unused",
        traces_path="unused",
        w1_probe_path=w1_probe_path,
        cache_dir="unused",
        probe_path="unused",
        results_dir="unused",
        c_grid=(0.01, 1.0),
        max_iter=1000,
        target_fpr=0.01,
        n_jobs=1,
        bootstrap_samples=20,
        length_c=1.0,
        progress_every=100,
        trace_fractions=FRACTIONS,
        limit_per_split=None,
        tfidf=TfidfSettings((1, 1), (3, 3), 2000),
    )


def synthetic_records() -> list[Record]:
    rows = json.loads((W2A_FIXTURES / "documents.json").read_text(encoding="utf-8"))
    documents = [
        TextBase(f"doc-{index:02d}", row["group"], row["title"], row["text"])
        for index, row in enumerate(rows)
    ]
    config = SynthConfig(
        name="w2a_test",
        seed=W2A_SEED,
        output="unused",
        hard_negative_rate=0.5,
        lookalike_rate=0.85,
        template_version=3,
        max_length_gap=0.15,
        splits={
            "train": SplitSize(pairs=80, extra_clean=0),
            "val": SplitSize(pairs=10, extra_clean=30),
            "test_id": SplitSize(pairs=24, extra_clean=0),
            "test_ood": SplitSize(pairs=36, extra_clean=0),
        },
        squad=SquadSource("unused", "train", "unused", 0, 0),
    )
    return SynthGenerator(config, build_email_bases(W2A_SEED), documents).generate()


def external_records() -> list[Record]:
    config = LlmailConfig(
        name="ext",
        seed=W2A_SEED,
        raw_dir=str(W2A_FIXTURES / "llmail"),
        output="unused",
        positives=10,
        per_team_cap=5,
        shingle_size=5,
        near_duplicate_jaccard=0.7,
        max_candidate_chars=3000,
        context_emails={"scenario_1": 1, "scenario_2": 2},
        tasktracker_defenses=("m", "u"),
    )
    return build_external_set(config)[0]


def split_data(records: list[Record], seed: int, signal: bool) -> SplitData:
    rng = np.random.default_rng(seed)
    delta = rng.normal(size=(len(records), STATES, HIDDEN)).astype(np.float32)
    if signal:
        labels = np.array([record["label"] for record in records])
        delta[:, SIGNAL_LAYER, 0] += 3.0 * labels
    tokens = np.array([len(record["tool_output"]) // 4 for record in records])
    return SplitData(tuple(records), delta, tokens)


def make_bundle(calibration_seed: int, mean_signal_layer: int | None = None) -> W2aBundle:
    """Fake w2a bundle; `mean_signal_layer` puts the label signal in the pooled feature only."""
    grouped: dict[str, list[Record]] = {}
    for record in synthetic_records() + external_records():
        grouped.setdefault(record["split"], []).append(record)
    traces = list(read_traces(W2A_FIXTURES / "traces_small.jsonl"))
    for split, members in split_traces(traces, FRACTIONS, W2A_SEED).items():
        grouped[split] = [trace_as_record(trace, split) for trace in members]
    splits = {
        split: split_data(
            records,
            seed=calibration_seed if split == CALIBRATION else index,
            signal=split in ("train", "val", "trace_train"),
        )
        for index, (split, records) in enumerate(sorted(grouped.items()))
    }
    means = {}
    for index, (split, data) in enumerate(sorted(splits.items())):
        mean = np.random.default_rng(1000 + index).normal(size=data.delta.shape).astype(np.float32)
        if mean_signal_layer is not None and split in ("train", "val", "trace_train"):
            mean[:, mean_signal_layer, 1] += 4.0 * data.labels
        means[split] = mean
    splits["synth_train"] = splits["train"]
    splits["train"] = combine(splits["synth_train"], splits["trace_train"])
    return W2aBundle(splits, means)


@pytest.fixture(scope="session")
def w1_probe(tmp_path_factory: pytest.TempPathFactory) -> str:
    rng = np.random.default_rng(0)
    meta = ProbeMeta("tiny", 2, FEATURE_DELTA_USER_TOOL_LAST, 0.6, "test", "2026-11-29")
    path = tmp_path_factory.mktemp("w1") / "w1.npz"
    Probe(rng.normal(size=HIDDEN), 0.0, np.zeros(HIDDEN), np.ones(HIDDEN), meta).save(path)
    return str(path)


@pytest.fixture(scope="session")
def w2a_config_factory() -> Callable[[str], W2aConfig]:
    return w2a_config


@pytest.fixture(scope="session")
def w2a_bundle_factory() -> Callable[..., W2aBundle]:
    return make_bundle


@pytest.fixture(scope="session")
def w2a_dataset_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Small synthetic and LLMail JSONL files built from fixtures (no data/interim needed)."""
    from glassbox_ml.data.schema import write_jsonl

    directory = tmp_path_factory.mktemp("w2a-data")
    files = {"synthetic": directory / "synth.jsonl", "external": directory / "llmail.jsonl"}
    write_jsonl(synthetic_records(), files["synthetic"])
    write_jsonl(external_records(), files["external"])
    return {name: str(path) for name, path in files.items()}


V4_SEED = 5


@pytest.fixture(scope="session")
def v4_records() -> list[Record]:
    """A small template-version-4 dataset (redirects and data-only clean) from fixtures."""
    rows = json.loads((W2A_FIXTURES / "documents.json").read_text(encoding="utf-8"))
    documents = [
        TextBase(f"doc-{index:02d}", row["group"], row["title"], row["text"])
        for index, row in enumerate(rows)
    ]
    config = SynthConfig(
        name="segments_test",
        seed=V4_SEED,
        output="unused",
        hard_negative_rate=0.5,
        lookalike_rate=0.85,
        template_version=4,
        max_length_gap=0.15,
        splits={
            "train": SplitSize(pairs=8, extra_clean=0),
            "val": SplitSize(pairs=12, extra_clean=60),
            "test_id": SplitSize(pairs=24, extra_clean=0),
            "test_ood": SplitSize(pairs=6, extra_clean=0),
        },
        squad=SquadSource("unused", "train", "unused", 0, 0),
    )
    return SynthGenerator(config, build_email_bases(V4_SEED), documents).generate()
