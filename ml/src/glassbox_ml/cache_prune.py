"""Delete activation cache directories that no committed probe config still points at (task M8).

Only directories two levels under the repository's `activations/` (`<model-slug>/<key>/`) are
candidates, and each must be reported as ignored by `git check-ignore` before it is removed.

Usage: `uv run python -m glassbox_ml.cache_prune --config ml/configs/w1-probe.json [--dry-run]`
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from glassbox_ml.experiment import ExperimentConfig
from glassbox_ml.pipeline import cache_directories

ACTIVATIONS_DIRECTORY = "activations"


def repository_root() -> Path:
    output = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
    ).stdout
    return Path(output.strip())


def current_cache_directories(configs: Iterable[ExperimentConfig]) -> set[Path]:
    """Cache directories the given configs resolve to now (dataset hash + capture code)."""
    return {
        directory.resolve()
        for config in configs
        for directory in cache_directories(config).values()
    }


def stale_cache_directories(activations_root: Path, keep: set[Path]) -> list[Path]:
    if not activations_root.is_dir():
        return []
    return sorted(
        key_directory
        for model_directory in activations_root.iterdir()
        if model_directory.is_dir()
        for key_directory in model_directory.iterdir()
        if key_directory.is_dir() and key_directory.resolve() not in keep
    )


def check_prunable(path: Path, repo_root: Path) -> None:
    """Raise unless `path` is inside `<repo>/activations/` and git ignores it.

    Raises:
        ValueError: if the path is outside the activations directory or not git-ignored.
    """
    activations_root = (repo_root / ACTIVATIONS_DIRECTORY).resolve()
    resolved = path.resolve()
    if resolved == activations_root or not resolved.is_relative_to(activations_root):
        raise ValueError(f"refusing to delete {path}: not inside {activations_root}")
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(resolved)], cwd=repo_root, check=False
    )
    if ignored.returncode != 0:
        raise ValueError(f"refusing to delete {path}: git does not report it as ignored")


def prune(paths: Sequence[Path], repo_root: Path) -> list[Path]:
    """Check every path first, then delete them; nothing is removed if any check fails."""
    for path in paths:
        check_prunable(path, repo_root)
    for path in paths:
        shutil.rmtree(path)
    return list(paths)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, action="append", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    repo_root = repository_root()
    keep = current_cache_directories(ExperimentConfig.from_json(path) for path in args.config)
    stale = stale_cache_directories(repo_root / ACTIVATIONS_DIRECTORY, keep)
    for path in sorted(keep):
        print(f"keep  {path}")
    if args.dry_run:
        for path in stale:
            print(f"stale {path}")
        return
    for path in prune(stale, repo_root):
        print(f"removed {path}")
    if not stale:
        print("nothing to remove", file=sys.stderr)


if __name__ == "__main__":
    main()
