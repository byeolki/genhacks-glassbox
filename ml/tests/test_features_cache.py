from pathlib import Path

import numpy as np

from glassbox_ml.features import (
    FeatureSplit,
    cache_key,
    capture_code_sha256,
    load_split,
    save_split,
)


def test_cache_key_changes_with_data_code_and_model() -> None:
    base = cache_key("Qwen/Qwen3-0.6B", "float32", "a" * 64, "c" * 64)
    assert base == cache_key("Qwen/Qwen3-0.6B", "float32", "a" * 64, "c" * 64)
    assert base != cache_key("Qwen/Qwen3-0.6B", "float32", "b" * 64, "c" * 64)
    assert base != cache_key("Qwen/Qwen3-0.6B", "float32", "a" * 64, "d" * 64)
    assert base != cache_key("Qwen/Qwen3-4B", "float32", "a" * 64, "c" * 64)


def test_capture_code_hash_tracks_source_bytes(tmp_path: Path) -> None:
    source = tmp_path / "capture.py"
    source.write_text("x = 1\n")
    before = capture_code_sha256([source])
    source.write_text("x = 2\n")
    assert capture_code_sha256([source]) != before


def test_split_round_trip(tmp_path: Path) -> None:
    features = FeatureSplit(
        ids=np.array(["a", "b"]),
        delta=np.arange(12, dtype=np.float32).reshape(2, 3, 2),
        num_tokens=np.array([5, 7]),
    )
    path = tmp_path / "split.npz"
    save_split(path, features)
    loaded = load_split(path)
    assert loaded.ids.tolist() == ["a", "b"]
    np.testing.assert_array_equal(loaded.delta, features.delta)
    np.testing.assert_array_equal(loaded.num_tokens, features.num_tokens)
