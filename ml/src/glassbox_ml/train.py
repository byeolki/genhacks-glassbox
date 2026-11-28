"""Extract deltas for all splits, select layer and C by LOFO on train, and freeze the probe.

Usage: `uv run python -m glassbox_ml.train --config ml/configs/w1-probe.json`
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from glassbox_ml.contract import FEATURE_DELTA_USER_TOOL_LAST, ProbeMeta
from glassbox_ml.experiment import ExperimentConfig, train_probes
from glassbox_ml.features import load_model, resolve_device
from glassbox_ml.pipeline import load_bundle, save_training, training_directory
from glassbox_ml.probe import Probe


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_json(args.config)
    device = resolve_device(config.device)

    started = time.monotonic()
    bundle = load_bundle(config, lambda: load_model(config.model_id, config.dtype, device))
    extracted = time.monotonic()
    print(f"features ready in {extracted - started:.0f}s on {device}", file=sys.stderr)

    training = train_probes(bundle, config)
    trained = time.monotonic()
    print(
        f"selected layer {training.chosen_layer}, C={training.chosen_c} "
        f"in {trained - extracted:.0f}s",
        file=sys.stderr,
    )

    chosen = training.chosen
    threshold = float(1 / (1 + np.exp(-chosen.threshold_logit)))
    meta = ProbeMeta(
        model_id=config.model_id,
        layer=training.chosen_layer,
        feature=FEATURE_DELTA_USER_TOOL_LAST,
        threshold=threshold,
        train_config_hash=config.fingerprint(),
        created=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    probe_path = Path(config.probe_path)
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    Probe(
        chosen.params.coef, chosen.params.intercept, chosen.params.mean, chosen.params.scale, meta
    ).save(probe_path)
    save_training(
        training_directory(config),
        training,
        {
            "device": str(device),
            "wall_seconds": {
                "features": round(extracted - started, 1),
                "selection_and_freeze": round(trained - extracted, 1),
            },
        },
    )
    print(f"wrote {probe_path} ({probe_path.stat().st_size} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
