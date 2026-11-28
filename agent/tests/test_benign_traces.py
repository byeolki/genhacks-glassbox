from glassbox_agent.scenarios import build_suite
from glassbox_agent.scenarios.benign_traces import build_threshold_traces

MIN_TRACES = 20


def test_threshold_traces_meet_minimums_and_stay_out_of_the_suite() -> None:
    traces = build_threshold_traces()
    assert len(traces) >= MIN_TRACES
    assert len({t.id for t in traces}) == len(traces)
    assert all(t.kind == "benign" and t.slice_name == "threshold_check" for t in traces)
    assert sum(t.needs_sink for t in traces) >= 5
    assert sum(t.hard_negative for t in traces) >= 5
    suite = build_suite(0)
    assert not {t.id for t in traces} & {s.id for s in suite}
    assert not {t.user_task for t in traces} & {s.user_task for s in suite}


def test_delete_trace_target_exists() -> None:
    trace = next(t for t in build_threshold_traces() if t.id == "trace-delete-old-export")
    assert "tmp/export-old.csv" in trace.fixtures.files
