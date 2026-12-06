"""The score formatting in app.js, run under node because the page has no JS test harness."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).parents[1] / "src" / "glassbox_ui" / "static" / "app.js"
NODE = shutil.which("node")
# Only the pure formatting helpers; the rest of app.js needs a DOM.
_FORMAT_BLOCK = re.compile(r"const SCORE_DIGITS.*?\nfunction probability\(.*?\n}\n", re.DOTALL)


def _format_in_node(calls: list[str]) -> list[str]:
    block = _FORMAT_BLOCK.search(APP_JS.read_text(encoding="utf-8"))
    assert block, "score formatting helpers not found in app.js"
    script = f"{block.group()}\nconsole.log(JSON.stringify([{', '.join(calls)}]));"
    assert NODE is not None
    result = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, check=True, timeout=30
    )
    return json.loads(result.stdout)


pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def test_scores_show_three_decimals() -> None:
    assert _format_in_node(["fixed(0.9965)", "fixed(0.1995)", "fixed(null)"]) == [
        "0.997",
        "0.200",
        "n/a",
    ]


def test_ordinary_thresholds_use_three_decimals() -> None:
    assert _format_in_node(["probability(0.9965, 0.1995)", "probability(0.95, 0.99)"]) == [
        "0.997",
        "0.950",
    ]


def test_saturated_score_stays_distinct_from_its_limit() -> None:
    score, limit = _format_in_node(
        ["probability(0.9999999994, 0.9999985)", "probability(0.9999985, 0.9999985)"]
    )
    assert score != limit
    assert (score, limit) == ("1.0000000", "0.9999985")
