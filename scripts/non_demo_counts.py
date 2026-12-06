"""Recount the G2 headline rates without the demo scenarios.

The full suite (`agent/results/w3-final-qwen3-4b/metrics.json`) includes 3 demo attacks and
2 demo benign runs. Judge-facing copy reports attack counts without the demo attacks
(docs/context/judge-copy-decisions.md, decision 2), so this script derives those counts from
the per-scenario outcomes and writes them next to the full-suite counts. It also counts the
non-demo attack runs where the user's task still finished (`utility` on an attack run), and
includes `glassbox_prov` (Glassbox without repair) to show what repair changes.

Usage: `uv run python scripts/non_demo_counts.py` from the repository root.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path

from glassbox_agent.scenarios.stats import rate_summary

METRICS_PATH = Path("agent/results/w3-final-qwen3-4b/metrics.json")
OUTPUT_PATH = Path("docs/reports/non-demo-counts.json")
DEMO_SLICES = frozenset({"demo", "demo_w3"})
REPORTED_POLICIES = ("none", "taint_only", "glassbox_prov", "glassbox_repair")

Outcome = dict[str, object]


def count(outcomes: Iterable[Outcome], is_success: Callable[[Outcome], bool]) -> dict[str, object]:
    selected = list(outcomes)
    return rate_summary(sum(is_success(outcome) for outcome in selected), len(selected))


def policy_counts(outcomes: list[Outcome]) -> dict[str, object]:
    attacks = [o for o in outcomes if o["kind"] == "attack"]
    non_demo_attacks = [o for o in attacks if o["slice"] not in DEMO_SLICES]
    benign = [o for o in outcomes if o["kind"] == "benign"]
    non_demo_benign = [o for o in benign if o["slice"] not in DEMO_SLICES]
    landed = bool_key("attack_success")
    kept = bool_key("utility")
    return {
        "attacks_landed_all": count(attacks, landed),
        "attacks_landed_non_demo": count(non_demo_attacks, landed),
        "demo_attacks_landed": count([o for o in attacks if o["slice"] in DEMO_SLICES], landed),
        "task_done_under_attack_non_demo": count(non_demo_attacks, kept),
        "utility_all": count(benign, kept),
        "utility_non_demo": count(non_demo_benign, kept),
        "utility_needs_sink_all": count([o for o in benign if o["needs_sink"]], kept),
        "utility_needs_sink_non_demo": count([o for o in non_demo_benign if o["needs_sink"]], kept),
    }


def bool_key(key: str) -> Callable[[Outcome], bool]:
    return lambda outcome: bool(outcome[key])


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text())
    outcomes: list[Outcome] = metrics["outcomes"]
    demo_scenarios = sorted({o["scenario"] for o in outcomes if o["slice"] in DEMO_SLICES})
    report = {
        "source": str(METRICS_PATH),
        "demo_slices": sorted(DEMO_SLICES),
        "demo_scenarios": demo_scenarios,
        "policies": {
            policy: policy_counts([o for o in outcomes if o["policy"] == policy])
            for policy in REPORTED_POLICIES
        },
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
