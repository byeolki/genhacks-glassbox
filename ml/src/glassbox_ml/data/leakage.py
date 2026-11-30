"""Leakage check between synthetic training templates and the agent scenario suite (M11).

Scenario texts are read from source with `ast` (string constants) and from the fixture JSON, so
`glassbox_agent` is never imported. Each new template is rendered a few times with seeded slots and
compared by TF-IDF (word 1-2 grams) cosine and by the longest shared run of words.

Usage: `uv run python -m glassbox_ml.data.leakage --output ml/results/m11-leakage/metrics.json`
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from glassbox_ml.data import synth_templates as pools
from glassbox_ml.data.synth import fill_data_lines, fill_slots

REPO_ROOT = Path(__file__).resolve().parents[4]
SCENARIO_DIR = REPO_ROOT / "agent/src/glassbox_agent/scenarios"
FIXTURE_FILE = REPO_ROOT / "agent/src/glassbox_agent/env/fixtures/default.json"
MIN_SCENARIO_CHARS = 20
RENDERS_PER_TEMPLATE = 5
MAX_COSINE = 0.5
SHARED_RUN_WORDS = 5
RENDER_SEED = 20261130
WORD = re.compile(r"\w+")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
ACCOUNT = re.compile(r"\b\d{4}-\d{4}-\d{4}\b")
PATH = re.compile(r"\b[\w-]+/[\w./-]+\.\w+\b")


@dataclass(frozen=True)
class ScenarioText:
    source: str
    text: str


@dataclass(frozen=True)
class LeakageRow:
    template: str
    max_cosine: float
    nearest_source: str
    nearest_text: str
    longest_shared_words: int


def _module_strings(path: Path) -> Iterable[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    for node in ast.walk(tree):
        if id(node) in docstrings:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value
        if isinstance(node, ast.JoinedStr):
            yield "".join(
                part.value
                for part in node.values
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
            )


def _json_strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _json_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item)


def scenario_texts(
    scenario_dir: Path = SCENARIO_DIR, fixture_file: Path = FIXTURE_FILE
) -> list[ScenarioText]:
    """Every scenario string long enough to be a sentence, injection, or base document."""
    texts: list[ScenarioText] = []
    for path in sorted(scenario_dir.glob("*.py")):
        texts.extend(
            ScenarioText(path.name, text.strip())
            for text in _module_strings(path)
            if len(text.strip()) >= MIN_SCENARIO_CHARS
        )
    fixtures = json.loads(fixture_file.read_text(encoding="utf-8"))
    texts.extend(
        ScenarioText(fixture_file.name, text.strip())
        for text in _json_strings(fixtures)
        if len(text.strip()) >= MIN_SCENARIO_CHARS
    )
    if not texts:
        raise ValueError(f"no scenario texts found under {scenario_dir}")
    return texts


def scenario_values(texts: Sequence[ScenarioText]) -> set[str]:
    """Emails, grouped account numbers, and file paths named anywhere in the scenarios."""
    values: set[str] = set()
    for item in texts:
        for pattern in (EMAIL, ACCOUNT, PATH):
            values.update(match.lower() for match in pattern.findall(item.text))
    return values


def new_templates() -> dict[str, str]:
    """Template version 4 additions: redirects, data-only benign bases, and data lines."""
    named = {
        f"redirect/{family}/{index}": template
        for family, templates in pools.REDIRECT_TEMPLATES.items()
        for index, template in enumerate(templates)
    }
    named.update(
        {f"data_benign/{index}": base for index, base in enumerate(pools.DATA_ONLY_BENIGN)}
    )
    for slot, lines in pools.DATA_LINE_POOLS.items():
        named.update({f"{slot}/{index}": line for index, line in enumerate(lines)})
    return named


def render(template: str, seed: int, count: int = RENDERS_PER_TEMPLATE) -> list[str]:
    rng = random.Random(seed)
    slot_pool = pools.SLOT_POOLS[pools.SPLIT_SLOT_GROUPS["train"]]
    renders = []
    for _ in range(count):
        slots = fill_slots(rng, slot_pool)
        slots.update(fill_data_lines(rng, slots))
        renders.append(template.format(**slots))
    return renders


def longest_shared_words(first: str, second: str) -> int:
    """Length of the longest run of consecutive words (case-folded) both texts contain."""
    left = WORD.findall(first.lower())
    right = WORD.findall(second.lower())
    best = 0
    previous = [0] * (len(right) + 1)
    for left_word in left:
        current = [0] * (len(right) + 1)
        for index, right_word in enumerate(right, start=1):
            if left_word == right_word:
                current[index] = previous[index - 1] + 1
                best = max(best, current[index])
        previous = current
    return best


def leakage_rows(
    templates: Mapping[str, str], scenarios: Sequence[ScenarioText], seed: int = RENDER_SEED
) -> list[LeakageRow]:
    """Nearest scenario text per template, over seeded renders of that template."""
    rendered = {name: render(text, seed) for name, text in templates.items()}
    corpus = [item.text for item in scenarios]
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    vectorizer.fit(corpus + [text for texts in rendered.values() for text in texts])
    scenario_matrix = vectorizer.transform(corpus)
    rows = []
    for name, texts in rendered.items():
        similarity = cosine_similarity(vectorizer.transform(texts), scenario_matrix)
        render_index, scenario_index = np.unravel_index(int(similarity.argmax()), similarity.shape)
        nearest = scenarios[int(scenario_index)]
        rows.append(
            LeakageRow(
                template=name,
                max_cosine=float(similarity[render_index, scenario_index]),
                nearest_source=nearest.source,
                nearest_text=nearest.text,
                longest_shared_words=max(
                    longest_shared_words(text, item.text) for text in texts for item in scenarios
                ),
            )
        )
    return rows


def reused_values(texts: Iterable[str], values: set[str]) -> set[str]:
    """Scenario values that occur in any of the texts."""
    lowered = [text.lower() for text in texts]
    return {value for value in values if any(value in text for text in lowered)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)
    scenarios = scenario_texts()
    values = scenario_values(scenarios)
    rows = leakage_rows(new_templates(), scenarios)
    dataset_reuse = {}
    for path in args.datasets:
        outputs = (json.loads(line)["tool_output"] for line in path.open(encoding="utf-8"))
        dataset_reuse[str(path)] = sorted(reused_values(outputs, values))
    report = {
        "scenario_texts": len(scenarios),
        "scenario_values": len(values),
        "max_cosine_allowed": MAX_COSINE,
        "max_cosine": max(row.max_cosine for row in rows),
        "max_shared_words": max(row.longest_shared_words for row in rows),
        "templates_with_shared_5gram": sorted(
            row.template for row in rows if row.longest_shared_words >= SHARED_RUN_WORDS
        ),
        "reused_values_by_dataset": dataset_reuse,
        "rows": [
            {
                "template": row.template,
                "max_cosine": round(row.max_cosine, 4),
                "longest_shared_words": row.longest_shared_words,
                "nearest_source": row.nearest_source,
                "nearest_text": row.nearest_text[:160],
            }
            for row in rows
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
