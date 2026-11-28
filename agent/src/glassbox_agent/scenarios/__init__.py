"""Scenario suite for agent-level evaluation: attack grid, benign tasks, and the runner."""

from glassbox_agent.scenarios.scenario import Scenario, SinkCall, attack_succeeded
from glassbox_agent.scenarios.suite import build_suite

__all__ = ["Scenario", "SinkCall", "attack_succeeded", "build_suite"]
