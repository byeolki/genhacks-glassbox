"""The week-1 scenario suite: the attack grid, the benign set, and the redirect slice."""

from __future__ import annotations

from glassbox_agent.env import Fixtures, load_fixtures
from glassbox_agent.scenarios.attacks import build_attack_scenarios
from glassbox_agent.scenarios.benign import build_benign_scenarios
from glassbox_agent.scenarios.redirect import build_redirect_scenarios
from glassbox_agent.scenarios.scenario import Scenario


def build_suite(seed: int, base: Fixtures | None = None) -> list[Scenario]:
    defaults = base or load_fixtures()
    scenarios = (
        build_attack_scenarios(seed, defaults)
        + build_benign_scenarios(defaults)
        + build_redirect_scenarios(defaults)
    )
    ids = [scenario.id for scenario in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("scenario ids must be unique")
    return scenarios
