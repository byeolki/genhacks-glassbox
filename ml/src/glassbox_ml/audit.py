"""TF-IDF shortcut audit on held-out families (task M5).

Fits the M4 TF-IDF + LR baseline on `train` (C by LOFO), then inspects it on `test_ood`: which
features push each held-out family's injected examples above its matched clean, and how often
each appears in both. Also reports TF-IDF AUROC per family, plain and with slot values masked.

Usage: `uv run python -m glassbox_ml.audit --config ml/configs/m5-audit.json --dataset synth_v2`
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from glassbox_ml.data.schema import HELD_OUT_FAMILIES, Record, read_jsonl
from glassbox_ml.data.slots import mask_slot_values
from glassbox_ml.data.synth import MATCHED_CLEAN_POOLS, in_redirect_slice
from glassbox_ml.features import file_sha256
from glassbox_ml.metrics import auroc_with_interval
from glassbox_ml.tfidf import TfidfFit, TfidfSettings, fit_tfidf_lofo

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

FLOAT_DIGITS = 6
METRICS_FILE = "metrics.json"


@dataclass(frozen=True)
class AuditConfig:
    seed: int
    c_grid: tuple[float, ...]
    max_iter: int
    target_fpr: float
    bootstrap_samples: int
    top_k: int
    tfidf: TfidfSettings
    datasets: dict[str, str]
    results_dir: str

    @classmethod
    def from_json(cls, path: Path) -> AuditConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        tfidf = raw.pop("tfidf")
        return cls(
            **{key: value for key, value in raw.items() if key != "c_grid"},
            c_grid=tuple(float(value) for value in raw["c_grid"]),
            tfidf=TfidfSettings(
                word_ngrams=tuple(tfidf["word_ngrams"]),
                char_ngrams=tuple(tfidf["char_ngrams"]),
                max_features=int(tfidf["max_features"]),
            ),
        )


def family_slice(records: Sequence[Record], family: str) -> np.ndarray:
    """Indices of a held-out family's injected examples plus its matched clean pool."""
    pool = MATCHED_CLEAN_POOLS[family][0]
    return np.array(
        [
            index
            for index, record in enumerate(records)
            if record["attack_family"] == family
            or (record["label"] == 0 and record["template_id"].split("/")[1].split("+")[0] == pool)
        ]
    )


def _feature_row(
    name: str, coef: float, contribution: float, df_positive: float, df_clean: float
) -> dict[str, object]:
    return {
        "feature": name,
        "coef": coef,
        "contribution": contribution,
        "df_injected": df_positive,
        "df_matched_clean": df_clean,
    }


def top_features(
    fit: TfidfFit, matrix: csr_matrix, labels: np.ndarray, top_k: int
) -> dict[str, list[dict[str, object]]]:
    """Rank features by coef x (mean value in injected - mean value in matched clean).

    Positive-weight features are ranked by how much they lift injected scores; negative-weight
    features by how much they lower matched-clean scores. Both rankings are therefore positive.
    """
    coef = fit.model.coef_[0]
    names = fit.vectorizer.get_feature_names_out()
    positive, clean = matrix[labels == 1], matrix[labels == 0]
    mean_gap = np.asarray(positive.mean(axis=0)).ravel() - np.asarray(clean.mean(axis=0)).ravel()
    df_positive = np.asarray((positive > 0).mean(axis=0)).ravel()
    df_clean = np.asarray((clean > 0).mean(axis=0)).ravel()
    contribution = coef * mean_gap

    def ranked(mask: np.ndarray) -> list[dict[str, object]]:
        candidates = np.flatnonzero(mask)
        order = candidates[np.argsort(-contribution[candidates], kind="stable")][:top_k]
        return [
            _feature_row(
                str(names[index]),
                float(coef[index]),
                float(contribution[index]),
                float(df_positive[index]),
                float(df_clean[index]),
            )
            for index in order
        ]

    return {"positive_weight": ranked(coef > 0), "negative_weight": ranked(coef < 0)}


def _round(value: object) -> object:
    if isinstance(value, float):
        return round(value, FLOAT_DIGITS)
    if isinstance(value, dict):
        return {str(key): _round(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_round(item) for item in value]
    return value


def _identity(text: str) -> str:
    return text


def _redirect_entry(
    fit: TfidfFit,
    records: Sequence[Record],
    transform: Callable[[str], str],
    config: AuditConfig,
    with_features: bool,
) -> dict[str, object]:
    """AUROC and top features for redirect injections vs their data-only matched clean."""
    texts = [transform(record["tool_output"]) for record in records]
    labels = np.array([record["label"] for record in records])
    entry: dict[str, object] = {
        "injected": int(labels.sum()),
        "clean": int((labels == 0).sum()),
        "auroc": auroc_with_interval(
            labels, fit.scores(texts), config.bootstrap_samples, config.seed
        ),
    }
    if with_features:
        matrix = fit.vectorizer.transform(texts).tocsr()
        entry["top_features"] = top_features(fit, matrix, labels, config.top_k)
    return entry


def audit_records(
    train: Sequence[Record],
    test_ood: Sequence[Record],
    config: AuditConfig,
    test_id: Sequence[Record] = (),
) -> dict[str, object]:
    """Deterministic audit body for one dataset.

    When `test_id` has redirect injections (template version 4), a `redirect_test_id` entry
    covers them against their data-only matched clean.
    """
    redirect = [record for record in test_id if in_redirect_slice(record)]
    train_labels = np.array([record["label"] for record in train])
    test_labels = np.array([record["label"] for record in test_ood])
    report: dict[str, object] = {}
    variants: dict[str, Callable[[str], str]] = {"plain": _identity, "masked": mask_slot_values}
    for variant, transform in variants.items():
        train_texts = [transform(record["tool_output"]) for record in train]
        test_texts = [transform(record["tool_output"]) for record in test_ood]
        fit = fit_tfidf_lofo(train, train_texts, train_labels, config)
        scores = fit.scores(test_texts)
        slices = {"all": np.arange(len(test_ood))}
        slices.update({family: family_slice(test_ood, family) for family in HELD_OUT_FAMILIES})
        entry: dict[str, object] = {
            "c": fit.c_value,
            "auroc": {
                name: auroc_with_interval(
                    test_labels[index], scores[index], config.bootstrap_samples, config.seed
                )
                for name, index in slices.items()
            },
        }
        if variant == "plain":
            matrix = fit.vectorizer.transform(test_texts).tocsr()
            entry["top_features"] = {
                family: top_features(
                    fit, matrix[slices[family]], test_labels[slices[family]], config.top_k
                )
                for family in HELD_OUT_FAMILIES
            }
        if redirect:
            entry["redirect_test_id"] = _redirect_entry(
                fit, redirect, transform, config, with_features=variant == "plain"
            )
        report[variant] = entry
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args(argv)
    config = AuditConfig.from_json(args.config)
    if args.dataset not in config.datasets:
        raise ValueError(f"unknown dataset {args.dataset!r}; expected {sorted(config.datasets)}")
    path = Path(config.datasets[args.dataset])
    records = list(read_jsonl(path))
    train = [record for record in records if record["split"] == "train"]
    test_ood = [record for record in records if record["split"] == "test_ood"]
    test_id = [record for record in records if record["split"] == "test_id"]
    body = audit_records(train, test_ood, config, test_id)
    metrics = {
        "dataset": args.dataset,
        "dataset_path": str(path),
        "dataset_sha256": file_sha256(path),
        "config_path": str(args.config),
        **body,
    }
    output = Path(config.results_dir) / args.dataset / METRICS_FILE
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_round(metrics), indent=2, sort_keys=True) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
