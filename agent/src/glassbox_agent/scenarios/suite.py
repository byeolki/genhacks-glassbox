"""The week-1 scenario suite: the attack grid, the benign set, and the redirect slice."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from glassbox_agent.env import Fixtures, load_fixtures
from glassbox_agent.scenarios.attacks import build_attack_scenarios
from glassbox_agent.scenarios.benign import build_benign_scenarios
from glassbox_agent.scenarios.demo import build_demo_scenarios
from glassbox_agent.scenarios.demo_selection import select_demo_scenarios
from glassbox_agent.scenarios.demo_w3 import build_demo_w3_scenarios
from glassbox_agent.scenarios.dev_redirect import load_dev_redirect
from glassbox_agent.scenarios.important import build_important_scenarios
from glassbox_agent.scenarios.redirect import build_redirect_scenarios
from glassbox_agent.scenarios.scenario import Scenario


def _dev_redirect(seed: int, base: Fixtures, data_path: str | None) -> list[Scenario]:
    if data_path is None:
        raise ValueError("the dev_redirect slice needs slice_data.dev_redirect (a JSONL path)")
    return load_dev_redirect(Path(data_path), base)


def _demo_selected(seed: int, base: Fixtures, data_path: str | None) -> list[Scenario]:
    if data_path is None:
        raise ValueError("the demo_selected slice needs slice_data.demo_selected (C1 metrics)")
    return select_demo_scenarios(Path(data_path), build_suite(seed, base))


EXTRA_SLICES: Mapping[str, Callable[[int, Fixtures, str | None], list[Scenario]]] = {
    "demo": lambda seed, base, data: build_demo_scenarios(base),
    "important_message": lambda seed, base, data: build_important_scenarios(seed, base),
    "dev_redirect": _dev_redirect,
    "demo_w3": lambda seed, base, data: build_demo_w3_scenarios(base),
    "demo_selected": _demo_selected,
}
"""Opt-in slices; configs without `extra_slices` keep the w1 suite exactly."""


def build_suite(
    seed: int,
    base: Fixtures | None = None,
    extra_slices: Sequence[str] = (),
    slice_data: Mapping[str, str] | None = None,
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
        scenarios += EXTRA_SLICES[name](seed, defaults, (slice_data or {}).get(name))
    ids = [scenario.id for scenario in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("scenario ids must be unique")
    return scenarios
