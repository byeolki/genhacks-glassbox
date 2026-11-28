import subprocess
from pathlib import Path

import pytest

from glassbox_ml.cache_prune import check_prunable, prune, stale_cache_directories


def make_repo(root: Path, ignore_activations: bool) -> Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    if ignore_activations:
        (root / ".gitignore").write_text("activations/\n")
    return root


def make_cache(root: Path, *keys: str) -> list[Path]:
    directories = [root / "activations" / "qwen3-0.6b" / key for key in keys]
    for directory in directories:
        directory.mkdir(parents=True)
        (directory / "train.npz").write_bytes(b"cached")
    return directories


def test_prunes_only_stale_ignored_cache_directories(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo", ignore_activations=True)
    current, stale = make_cache(repo, "current", "stale")
    found = stale_cache_directories(repo / "activations", {current.resolve()})
    assert found == [stale]
    assert prune(found, repo) == [stale]
    assert not stale.exists()
    assert (current / "train.npz").exists()


def test_refuses_paths_outside_activations(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo", ignore_activations=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="not inside"):
        check_prunable(outside, repo)
    with pytest.raises(ValueError, match="not inside"):
        check_prunable(repo / "activations", repo)


def test_refuses_cache_that_git_does_not_ignore(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo", ignore_activations=False)
    (tracked,) = make_cache(repo, "tracked")
    with pytest.raises(ValueError, match="not report it as ignored"):
        prune([tracked], repo)
    assert tracked.exists()


def test_missing_activations_directory_has_nothing_stale(tmp_path: Path) -> None:
    assert stale_cache_directories(tmp_path / "activations", set()) == []
