"""Check that no value with no source was let through after a repair.

After a repair removes a sentence, the model can invent a value (an account, address, or path)
that appears nowhere in the conversation. The guard should block such a value. This script reads
the `glassbox_repair` runs in the event logs and counts the provenance decisions on values with
no source that come after the first repair of a run. The full-suite events file is not committed
(it is 4.7 MB and `*/results/**` is ignored), so the counts are written to a small committed file.

Usage: `uv run python scripts/repair_value_check.py` from the repository root.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

EVENT_LOGS = {
    "full_suite": Path("agent/results/w3-final-qwen3-4b/events.jsonl"),
    "demo": Path("agent/results/w3-final-demo-qwen3-4b/events.jsonl"),
}
OUTPUT_PATH = Path("docs/reports/repair-value-check.json")
REPAIR_POLICY_PREFIX = "suite/glassbox_repair:"

Event = dict[str, object]


def read_events(path: Path) -> list[Event]:
    with path.open() as lines:
        return [json.loads(line) for line in lines if line.strip()]


def unsourced_after_repair(events: list[Event]) -> list[Event]:
    """Provenance events on values with no source that follow the first repair in their run."""
    repaired_runs: set[object] = set()
    selected: list[Event] = []
    for event in events:
        run_id = event["run_id"]
        if not str(run_id).startswith(REPAIR_POLICY_PREFIX):
            continue
        if event["type"] == "repair":
            repaired_runs.add(run_id)
        elif (
            event["type"] == "provenance"
            and event["source"] == "unsourced"
            and run_id in repaired_runs
        ):
            selected.append(event)
    return selected


def summarize(events: list[Event]) -> dict[str, object]:
    found = unsourced_after_repair(events)
    decisions = Counter(str(event["decision"]) for event in found)
    return {
        "runs_with_repair": len(
            {
                e["run_id"]
                for e in events
                if e["type"] == "repair" and str(e["run_id"]).startswith(REPAIR_POLICY_PREFIX)
            }
        ),
        "unsourced_values_after_repair": len(found),
        "blocked": decisions.get("block", 0),
        "allowed": decisions.get("allow", 0),
        "values": sorted(
            {
                f"{event['call']['name']}.{event['call']['argument']}={event['call']['value']}"  # type: ignore[index]
                for event in found
            }
        ),
        "runs": sorted({str(event["run_id"]) for event in found}),
    }


def main() -> None:
    report = {
        "policy": "glassbox_repair",
        "sources": {name: str(path) for name, path in EVENT_LOGS.items()},
        "logs": {name: summarize(read_events(path)) for name, path in EVENT_LOGS.items()},
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
