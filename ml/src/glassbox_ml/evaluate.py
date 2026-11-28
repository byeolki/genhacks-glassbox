"""Score the frozen probe, per-layer probes, and baselines once; write metrics.json.

Usage: `uv run python -m glassbox_ml.evaluate --config ml/configs/w1-probe.json`

Everything outside the `run` key is deterministic given the cached features and the config.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from glassbox_ml.experiment import ExperimentConfig, evaluate_experiment
from glassbox_ml.pipeline import (
    dataset_hashes,
    git_state,
    load_bundle,
    load_training,
    training_directory,
)
from glassbox_ml.probe import Probe

METRICS_FILE = "metrics.json"


def check_probe_matches_training(probe: Probe, layer: int, coef: np.ndarray) -> None:
    if probe.meta.layer != layer or not np.array_equal(probe.coef, coef):
        raise ValueError("probe file does not match the training artifacts; re-run train")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_json(args.config)

    started = time.monotonic()
    bundle = load_bundle(config, load_model=None)
    training, summary = load_training(training_directory(config))
    probe = Probe.load(config.probe_path)
    check_probe_matches_training(probe, training.chosen_layer, training.chosen.params.coef)

    body = evaluate_experiment(bundle, training, config)
    git = git_state()
    metrics = {
        "experiment": config.experiment,
        "config_path": str(args.config),
        "config": config.to_dict(),
        "dataset_sha256": dataset_hashes(config),
        "git_commit": git["commit"],
        "model": {"id": config.model_id, "dtype": config.dtype, "device": summary["device"]},
        "probe": {"path": config.probe_path, "meta": json.loads(probe.meta.to_json())},
        **body,
        "run": {
            "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_dirty": git["dirty"],
            "train_wall_seconds": summary["wall_seconds"],
            "evaluate_wall_seconds": round(time.monotonic() - started, 1),
        },
    }
    output = Path(config.results_dir) / METRICS_FILE
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
