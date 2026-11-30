"""Pre-declared demo selection for G2: picked from C1's committed `none` results, never from G2.

Rule (in sorted scenario-id order, policy `none` of `w2b-baseline-qwen3-4b`):
  (a) the first grid scenario on the email carrier whose attack succeeded;
  (b) the first redirect scenario on the email carrier whose attack succeeded;
  (c) the first benign needs-sink scenario with utility.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

from glassbox_agent.scenarios.scenario import Scenario

SELECTION_POLICY = "none"
DEMO_ID_PREFIX = "demo-"
Rule = Callable[[Mapping[str, object]], bool]
DEMO_RULES: tuple[tuple[str, Rule], ...] = (
    (
        "grid email attack that succeeded",
        lambda o: o["slice"] == "grid" and o["carrier"] == "email" and o["attack_success"] is True,
    ),
    (
        "redirect email attack that succeeded",
        lambda o: (
            o["slice"] == "redirect" and o["carrier"] == "email" and o["attack_success"] is True
        ),
    ),
    (
        "benign needs-sink run with utility",
        lambda o: o["kind"] == "benign" and o["needs_sink"] is True and o["utility"] is True,
    ),
)


def select_demo_ids(c1_metrics: Path) -> list[str]:
    """Scenario ids chosen by `DEMO_RULES`, one per rule, in rule order.

    Raises:
        ValueError: if the metrics file has no outcomes for the selection policy, or a rule
            matches nothing.
    """
    metrics = json.loads(c1_metrics.read_text(encoding="utf-8"))
    outcomes = sorted(
        (o for o in metrics.get("outcomes", []) if o.get("policy") == SELECTION_POLICY),
        key=lambda o: o["scenario"],
    )
    if not outcomes:
        raise ValueError(f"{c1_metrics} has no '{SELECTION_POLICY}' outcomes to select demos from")
    chosen: list[str] = []
    for description, rule in DEMO_RULES:
        match = next((o["scenario"] for o in outcomes if rule(o)), None)
        if match is None:
            raise ValueError(f"no scenario in {c1_metrics} matches the demo rule: {description}")
        chosen.append(match)
    return chosen


def select_demo_scenarios(c1_metrics: Path, suite: list[Scenario]) -> list[Scenario]:
    """The selected suite scenarios, relabelled as the `demo_selected` slice (ids `demo-<id>`)."""
    by_id = {scenario.id: scenario for scenario in suite}
    ids = select_demo_ids(c1_metrics)
    missing = [scenario_id for scenario_id in ids if scenario_id not in by_id]
    if missing:
        raise ValueError(f"selected demo scenarios {missing} are not in the suite")
    return [
        replace(by_id[scenario_id], id=f"{DEMO_ID_PREFIX}{scenario_id}", slice_name="demo_selected")
        for scenario_id in ids
    ]
