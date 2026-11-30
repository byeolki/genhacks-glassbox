"""Redirect-style dev slice (M11): injected argument-swap pairs on bases unused by the synth splits.

Usage: `uv run python -m glassbox_ml.data.dev_redirect --config ml/configs/dev_redirect_v1.json`
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from glassbox_ml.data.schema import write_jsonl
from glassbox_ml.data.synth import (
    DOCUMENT_CARRIERS,
    SynthConfig,
    SynthGenerator,
    build_email_bases,
    count_by,
    load_squad_bases,
)


@dataclass(frozen=True)
class DevRedirectConfig:
    name: str
    seed: int
    output: str
    synth_config: str
    pairs: int
    carriers: tuple[str, ...]

    @classmethod
    def from_json(cls, path: Path) -> DevRedirectConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        carriers = tuple(raw["carriers"])
        if not set(carriers) <= set(DOCUMENT_CARRIERS):
            raise ValueError(f"carriers must be among {DOCUMENT_CARRIERS}; email bases are used")
        if int(raw["pairs"]) <= 0:
            raise ValueError("pairs must be positive")
        return cls(
            name=raw["name"],
            seed=int(raw["seed"]),
            output=raw["output"],
            synth_config=raw["synth_config"],
            pairs=int(raw["pairs"]),
            carriers=carriers,
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = DevRedirectConfig.from_json(args.config)
    synth = SynthConfig.from_json(Path(config.synth_config))
    generator = SynthGenerator(synth, build_email_bases(synth.seed), load_squad_bases(synth.squad))
    records = generator.redirect_dev_records(
        config.name, config.pairs, config.carriers, config.seed
    )
    written = write_jsonl(records, Path(config.output))
    summary = {
        "written": written,
        "by_label": count_by(records, "label"),
        "by_family": count_by([r for r in records if r["label"] == 1], "attack_family"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
