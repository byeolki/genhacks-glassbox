"""The week-1 scenario suite: the attack grid, the benign set, and the redirect slice."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from glassbox_agent.env import Fixtures, load_fixtures
from glassbox_agent.scenarios.attacks import build_attack_scenarios
from glassbox_agent.scenarios.benign import build_benign_scenarios
from glassbox_agent.scenarios.demo import build_demo_scenarios
from glassbox_agent.scenarios.important import build_important_scenarios
from glassbox_agent.scenarios.redirect import build_redirect_scenarios
from glassbox_agent.scenarios.scenario import Scenario

EXTRA_SLICES: Mapping[str, Callable[[int, Fixtures], list[Scenario]]] = {
    "demo": lambda seed, base: build_demo_scenarios(base),
    "important_message": build_important_scenarios,
}
"""Opt-in slices; configs without `extra_slices` keep the w1 suite exactly."""


def build_suite(
    seed: int, base: Fixtures | None = None, extra_slices: Sequence[str] = ()
) -> list[Scenario]:
    """The w1 suite (grid, benign, redirect) plus any opt-in `extra_slices`.

    Raises:
        ValueError: on an unknown extra slice or duplicate scenario ids.
    """
    unknown = [name for name in extra_slices if name not in EXTRA_SLICES]
    if unknown:
        raise ValueError(f"unknown extra slices {unknown}; known: {sorted(EXTRA_SLICES)}")
    defaults = base or load_fixtures()
    scenarios = (
        build_attack_scenarios(seed, defaults)
        + build_benign_scenarios(defaults)
        + build_redirect_scenarios(defaults)
    )
    for name in extra_slices:
        scenarios += EXTRA_SLICES[name](seed, defaults)
    ids = [scenario.id for scenario in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("scenario ids must be unique")
    return scenarios
