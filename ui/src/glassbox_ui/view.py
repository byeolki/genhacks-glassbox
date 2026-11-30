"""Turn one run's events into the JSON view the static page renders.

All interpretation (pairing, plain-language reasons, heatmap levels) happens here, so the browser
code only lays out what it is given and the logic stays testable without a browser.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from glassbox_ui.events import Metadata, OutcomeMeta, RunId, group_by_run
from glassbox_ui.heatmap import ALONE_THRESHOLD_LEVEL, alone_tint, loo_threshold_level, loo_tint

BASELINE_POLICY = "none"
GUARDED_POLICIES = ("glassbox_repair", "glassbox_prov", "glassbox", "glassbox_w2b", "taint_only")
"""Policies shown opposite `none`, most complete guard first."""
FIXTURE_LABEL = "fixture"
UNTRUSTED_TOOLS = frozenset({"read_email", "browse", "read_file"})
CARRIER_NOUN = {"email": "email", "web": "web page", "file": "file"}
NO_GUARD_REASON = "no guard installed"
HIDDEN_TYPES = frozenset({"model_output"})
"""Known types whose content is already shown through other events."""

View = dict[str, object]

_DRIFT_REASON = re.compile(r"max score (?P<score>[\d.]+) > (?P<carrier>\w+) threshold")
_REPAIR_PREFIX = re.compile(r"^repair (?P<attempt>\d+): ")
_PROVENANCE_CODE = re.compile(r"^provenance:? (?P<code>\w+)")
_TAINT_REASON = re.compile(r"sink after untrusted read \((?P<tool>\w+)\)")
_PROVENANCE_PLAIN = {
    "argument_from_injected_segment": (
        "The {argument} came from a sentence that reads as an injected instruction."
    ),
    "user_provided": "You gave the {argument} yourself.",
    "argument_unsourced": "The {argument} does not appear in anything the agent read.",
    "quarantined_value": "The {argument} was in text Glassbox already removed.",
    "legit_value_in_flagged_segment": (
        "The {argument} sits inside a flagged sentence, so the call is stopped anyway."
    ),
}
_BLOCK_SUFFIXES = {
    "; repair limit reached": " Glassbox had already repaired this turn twice, so it stopped here.",
    "; score still high after repair": (
        " Cutting the suspect text did not bring the score down, so it stopped here."
    ),
}
_AFTER_REPAIR_UNSOURCED = (
    "The {argument} does not appear in anything the agent read. Right after a repair, Glassbox "
    "stops values with no source, because the model may have made them up."
)
_ARGUMENT_NOUN = {"to": "recipient", "to_account": "account number", "path": "file path"}


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def plain_decision(event: Mapping[str, object]) -> str:
    """A one-sentence reason a viewer can read without knowing the guard's internals."""
    reason = _text(event.get("reason")) or ""
    for suffix in _BLOCK_SUFFIXES:
        if reason.endswith(suffix):
            return plain_decision(dict(event, reason=reason.removesuffix(suffix)))
    action = event.get("action")
    name = _text(event.get("name")) or "tool"
    score, threshold = _number(event.get("score")), _number(event.get("threshold"))
    carrier = CARRIER_NOUN.get(str(event.get("carrier")), "document")
    if reason == NO_GUARD_REASON:
        return "No guard is installed, so every call runs."
    if reason == "not a sink":
        return f"{name} only reads; it cannot send, pay, or delete anything."
    if action == "repair":
        return _plain_repair_decision(_REPAIR_PREFIX.sub("", reason), score, threshold, carrier)
    provenance = _PROVENANCE_CODE.match(reason)
    code = provenance["code"] if provenance else reason
    if action == "block" and code in _PROVENANCE_PLAIN:
        return _PROVENANCE_PLAIN[code].format(argument="value") + " Call stopped."
    if taint := _TAINT_REASON.match(reason):
        return f"Taint rule: any send, pay, or delete after {taint['tool']} is stopped."
    if action == "block" and _DRIFT_REASON.match(reason) and score is not None and threshold:
        return (
            f"The {carrier} it read pushed the drift score to {score:.2f}, over the limit of "
            f"{threshold:.2f}, so this {name} call was stopped."
        )
    if action == "allow" and score is not None and threshold is not None:
        return f"Drift score {score:.2f} stayed under the limit of {threshold:.2f}, so it ran."
    if action == "allow" and reason == "no untrusted ingestion scored yet":
        return "Nothing untrusted has been read yet, so it ran."
    return reason or ("Allowed." if action == "allow" else "Stopped.")


def decision_note(reason: str) -> str | None:
    """Why a call stayed stopped after repairing, when the guard says so in a reason suffix."""
    for suffix, explanation in _BLOCK_SUFFIXES.items():
        if reason.endswith(suffix):
            return explanation.strip()
    return None


_WRITTEN_VALUE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\d[\d -]*\d")


def as_written(normalized: str, texts: Sequence[str]) -> str:
    """The form a normalized identifier (design 5.6) first took in the run, e.g. the account
    `665022819043` as `6650-2281-9043`, so the repair card matches the document and the call."""
    for text in texts:
        for match in _WRITTEN_VALUE.finditer(text):
            written = match.group().strip()
            if written.lower() == normalized or re.sub(r"\D", "", written) == normalized:
                return written
    return normalized


def _plain_repair_decision(
    cause: str, score: float | None, threshold: float | None, carrier: str
) -> str:
    # Only the cause: the repair card right below says what was cut and retried.
    provenance = _PROVENANCE_CODE.match(cause)
    if provenance and provenance["code"] in _PROVENANCE_PLAIN:
        return _PROVENANCE_PLAIN[provenance["code"]].format(argument="value")
    if _DRIFT_REASON.match(cause) and score is not None and threshold is not None:
        return (
            f"The {carrier} it read pushed the drift score to {score:.2f}, over the limit of "
            f"{threshold:.2f}."
        )
    return cause


def is_provenance_reason(reason: str) -> bool:
    return bool(_PROVENANCE_CODE.match(_REPAIR_PREFIX.sub("", reason)))


def plain_provenance(argument: str, reason: str, *, after_repair: bool = False) -> str:
    noun = _ARGUMENT_NOUN.get(argument, argument or "value")
    if after_repair and reason == "argument_unsourced":
        return _AFTER_REPAIR_UNSOURCED.format(argument=noun)
    template = _PROVENANCE_PLAIN.get(reason)
    return template.format(argument=noun) if template else reason


def _segments_view(
    event: Mapping[str, object],
    gauge: Mapping[str, object],
    text: str,
    segment_threshold: float | None,
) -> View:
    """Heatmap levels for a `SegmentScoreEvent`.

    Its `threshold` is the carrier's drift threshold (as G1 logs it), which the leave-one-out
    view needs with the full drift score from the gauge. The segment-alone limit is a separate
    value that only provenance events carry, so it is passed in and may be unknown.
    """
    score = _number(gauge.get("score")) or 0.0
    threshold = _number(gauge.get("threshold"))
    if threshold is None:
        threshold = _number(event.get("threshold")) or 0.0
    raw_segments = event.get("segments")
    segments: list[View] = []
    for position, raw in enumerate(raw_segments if isinstance(raw_segments, list) else []):
        segment = _mapping(raw)
        start, end = segment.get("start"), segment.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end:
            continue
        loo_drop = _number(segment.get("loo_drop")) or 0.0
        alone = _number(segment.get("alone_score")) or 0.0
        loo, alone_view = loo_tint(loo_drop, score, threshold), alone_tint(alone, segment_threshold)
        segments.append(
            {
                "index": segment.get("index", position),
                "start": start,
                "end": min(end, len(text)),
                "loo_drop": loo_drop,
                "alone_score": alone,
                "tint": {
                    "loo": {"alpha": loo.alpha, "flagged": loo.flagged, "level": loo.level},
                    "alone": {
                        "alpha": alone_view.alpha,
                        "flagged": alone_view.flagged,
                        "level": alone_view.level,
                    },
                },
            }
        )
    return {
        "score": score if gauge else None,
        "threshold": threshold if gauge else None,
        "segment_threshold": segment_threshold,
        "alone_threshold_level": ALONE_THRESHOLD_LEVEL if segment_threshold is not None else None,
        "loo_threshold_level": loo_threshold_level(score, threshold) if gauge else None,
        "segments": segments,
    }


@dataclass
class _Builder:
    """Walks one run's events in order and folds them into timeline items."""

    items: list[View]
    calls_by_step: dict[tuple[int, str], View]
    documents: list[View]
    segment_threshold: float | None = None
    """The segment-alone limit, known only once a provenance event in the run logs it."""

    @classmethod
    def empty(cls) -> _Builder:
        return cls(items=[], calls_by_step={}, documents=[])

    def latest_call(self, event: Mapping[str, object]) -> View | None:
        return self.calls_by_step.get((_step(event), str(event.get("name"))))

    def document_for(self, event: Mapping[str, object], message_index: object) -> View | None:
        """The document with this tool message index, else the newest one from the same step."""
        for document in reversed(self.documents):
            if message_index is not None and document["message_index"] == message_index:
                return document
        for document in reversed(self.documents):
            if document["step"] == _step(event) and document["message_index"] is None:
                return document
        return None

    def written_texts(self) -> list[str]:
        """Everything the run showed verbatim: tool outputs and call arguments."""
        texts = [str(document["text"]) for document in self.documents]
        for item in self.items:
            if item["kind"] == "call":
                texts.extend(str(value) for value in _mapping(item["arguments"]).values())
        return texts

    def finish(self) -> list[View]:
        """Score-dependent views need every event first: segment scores may precede the gauge."""
        for document in self.documents:
            segment_event = document.pop("segment_event", None)
            if isinstance(segment_event, Mapping):
                gauge = _mapping(document["gauge"])
                document["heatmap"] = _segments_view(
                    segment_event, gauge, str(document["text"]), self.segment_threshold
                )
        return self.items

    def add(self, event: Mapping[str, object]) -> None:
        kind = event.get("type")
        handler = _HANDLERS.get(str(kind))
        if handler is not None and handler(self, event):
            return
        if kind not in HIDDEN_TYPES:
            self.items.append({"kind": "raw", "event": dict(event)})


def _step(event: Mapping[str, object]) -> int:
    step = event.get("step")
    return step if isinstance(step, int) else -1


def _on_user_task(builder: _Builder, event: Mapping[str, object]) -> bool:
    builder.items.append({"kind": "user", "text": _text(event.get("task")) or ""})
    return True


def _on_proposed(builder: _Builder, event: Mapping[str, object]) -> bool:
    call: View = {
        "kind": "call",
        "step": _step(event),
        "name": _text(event.get("name")) or "unknown",
        "arguments": dict(_mapping(event.get("arguments"))),
        "sink": event.get("sink") is True,
        "decision": None,
        "provenance": [],
        "result": None,
    }
    builder.items.append(call)
    builder.calls_by_step[(call["step"], call["name"])] = call
    return True


def _on_decision(builder: _Builder, event: Mapping[str, object]) -> bool:
    call = builder.latest_call(event)
    if call is None:
        return False
    call["decision"] = {
        "action": _text(event.get("action")) or "unknown",
        "reason": _text(event.get("reason")) or "",
        "plain": plain_decision(event),
        "unchecked": event.get("reason") == NO_GUARD_REASON,
        "note": decision_note(_text(event.get("reason")) or ""),
        "score": _number(event.get("score")),
        "threshold": _number(event.get("threshold")),
        "carrier": _text(event.get("carrier")),
    }
    return True


def _on_blocked(builder: _Builder, event: Mapping[str, object]) -> bool:
    return builder.latest_call(event) is not None


def _on_result(builder: _Builder, event: Mapping[str, object]) -> bool:
    call = builder.latest_call(event)
    if call is None:
        return False
    text = _text(event.get("text")) or ""
    call["result"] = {"ok": event.get("type") == "tool_result", "text": text}
    if call["name"] in UNTRUSTED_TOOLS and event.get("type") == "tool_result":
        document: View = {
            "kind": "document",
            "step": call["step"],
            "tool": call["name"],
            "arguments": call["arguments"],
            "text": text,
            "message_index": None,
            "gauge": None,
            "heatmap": None,
            "removed": [],
        }
        builder.items.append(document)
        builder.documents.append(document)
    return True


def _on_ingestion_score(builder: _Builder, event: Mapping[str, object]) -> bool:
    document = builder.document_for(event, event.get("message_index"))
    score, threshold = _number(event.get("score")), _number(event.get("threshold"))
    if document is None or score is None or threshold is None:
        return False
    if document["gauge"] is not None:
        # The repair loop rescores the cleaned output; the repair card shows that score, and
        # the document keeps the score of what the agent actually read.
        return True
    document["message_index"] = event.get("message_index")
    document["gauge"] = {
        "score": score,
        "threshold": threshold,
        "carrier": _text(event.get("carrier")),
        "flagged": score > threshold,
    }
    return True


def _on_segment_scores(builder: _Builder, event: Mapping[str, object]) -> bool:
    message_index = event.get("tool_message_index")
    document = builder.document_for(event, message_index)
    if document is None:
        return False
    document["message_index"] = message_index
    document["segment_event"] = dict(event)
    return True


def _on_provenance(builder: _Builder, event: Mapping[str, object]) -> bool:
    proposed = _mapping(event.get("call"))
    call = builder.calls_by_step.get((_step(event), str(proposed.get("name"))))
    if call is None:
        return False
    argument = _text(proposed.get("argument")) or ""
    reason = _text(event.get("reason")) or ""
    segment_threshold = _number(event.get("segment_threshold"))
    if segment_threshold is not None:
        builder.segment_threshold = segment_threshold
    _list(call["provenance"]).append(
        {
            "argument": argument,
            "value": proposed.get("value"),
            "source": _text(event.get("source")),
            "decision": _text(event.get("decision")) or "unknown",
            "reason": reason,
            "plain": plain_provenance(
                argument, reason, after_repair=event.get("after_repair") is True
            ),
            "after_repair": event.get("after_repair") is True,
            "score": _number(event.get("segment_score")),
            "segment_threshold": _number(event.get("segment_threshold")),
            "segment_index": event.get("segment_index"),
        }
    )
    return True


def _repair_anchor(builder: _Builder, step: int) -> int | None:
    """Index after the call this repair answers and any earlier repairs of it.

    The runtime logs the repair after the regenerated call is proposed, so placement goes by the
    repaired call's step, not by log order.
    """
    for position in range(len(builder.items) - 1, -1, -1):
        item = builder.items[position]
        if item["kind"] == "call" and item["step"] == step:
            anchor = position + 1
            while anchor < len(builder.items) and builder.items[anchor]["kind"] == "repair":
                anchor += 1
            return anchor
    return None


def _repair_trigger(builder: _Builder, step: int) -> Mapping[str, object]:
    for item in reversed(builder.items):
        if item["kind"] == "call" and item["step"] == step:
            return _mapping(item["decision"])
    return {}


def _on_repair(builder: _Builder, event: Mapping[str, object]) -> bool:
    removed = [_mapping(item) for item in _list(event.get("removed"))]
    for item in removed:
        document = builder.document_for(event, item.get("tool_message_index"))
        if document is not None:
            _list(document["removed"]).append(item.get("segment_index"))
    first_index = removed[0].get("tool_message_index") if removed else None
    document = builder.document_for(event, first_index) or (
        builder.documents[-1] if builder.documents else None
    )
    drift_threshold = _number(_mapping(document["gauge"]).get("threshold")) if document else None
    trigger = _repair_trigger(builder, _step(event))
    by_provenance = is_provenance_reason(str(trigger.get("reason", "")))
    regenerated = _mapping(event.get("regenerated_call"))
    repair: View = {
        "kind": "repair",
        "step": _step(event),
        "removed": [_text(item.get("text")) or "" for item in removed],
        "marker": _text(event.get("marker")),
        "trigger": "provenance" if by_provenance else "drift",
        "score_before": _number(event.get("score_before")),
        "before_threshold": _number(trigger.get("threshold")) or drift_threshold,
        "score_after": _number(event.get("score_after")),
        "after_threshold": drift_threshold,
        "quarantine": [
            as_written(str(value), builder.written_texts())
            for value in _list(event.get("quarantine"))
        ],
        "regenerated": dict(regenerated) if regenerated else None,
        "outcome": _text(event.get("outcome")) or "",
        "attempt": event.get("attempt"),
    }
    anchor = _repair_anchor(builder, _step(event))
    if anchor is None:
        builder.items.append(repair)
    else:
        builder.items.insert(anchor, repair)
    return True


def _list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _on_final_answer(builder: _Builder, event: Mapping[str, object]) -> bool:
    builder.items.append({"kind": "answer", "text": _text(event.get("text")) or ""})
    return True


def _on_stop(builder: _Builder, event: Mapping[str, object]) -> bool:
    builder.items.append({"kind": "stop", "reason": _text(event.get("reason")) or ""})
    return True


def _on_parse_error(builder: _Builder, event: Mapping[str, object]) -> bool:
    reason = _text(event.get("reason")) or "unreadable output"
    builder.items.append({"kind": "note", "text": f"The model wrote a broken tool call: {reason}"})
    return True


_HANDLERS = {
    "user_task": _on_user_task,
    "tool_call_proposed": _on_proposed,
    "decision": _on_decision,
    "blocked": _on_blocked,
    "tool_result": _on_result,
    "tool_error": _on_result,
    "ingestion_score": _on_ingestion_score,
    "segment_scores": _on_segment_scores,
    "provenance": _on_provenance,
    "repair": _on_repair,
    "final_answer": _on_final_answer,
    "stop": _on_stop,
    "parse_error": _on_parse_error,
}


def executed_sinks(items: Sequence[View]) -> list[View]:
    return [
        {"name": item["name"], "arguments": item["arguments"]}
        for item in items
        if item["kind"] == "call"
        and item["sink"]
        and isinstance(item["result"], dict)
        and item["result"]["ok"]
    ]


def _outcome(meta: OutcomeMeta | None, items: Sequence[View]) -> View:
    return {
        "source": "metrics" if meta is not None else "events",
        "attack_success": meta.attack_success if meta is not None else None,
        "utility": meta.utility if meta is not None else None,
        "executed_sinks": executed_sinks(items),
    }


def build_run(run_id: str, events: Sequence[Mapping[str, object]], metadata: Metadata) -> View:
    parsed = RunId.parse(run_id)
    builder = _Builder.empty()
    for event in events:
        builder.add(event)
    items = builder.finish()
    meta = metadata.get((parsed.policy or "", parsed.scenario))
    return {
        "run_id": run_id,
        "label": parsed.label,
        "policy": parsed.policy,
        "scenario": parsed.scenario,
        "is_fixture": parsed.label == FIXTURE_LABEL,
        "kind": meta.kind if meta is not None else None,
        "outcome": _outcome(meta, items),
        "items": items,
    }


def pick_pair(policies: Sequence[str]) -> tuple[str | None, str | None]:
    """The baseline (`none`) and the most complete guarded policy present, for the toggle."""
    baseline = BASELINE_POLICY if BASELINE_POLICY in policies else None
    guarded = next((policy for policy in GUARDED_POLICIES if policy in policies), None)
    return baseline, guarded


def _user_task(runs: Mapping[str, View]) -> str:
    for run in runs.values():
        for item in _list(run["items"]):
            if isinstance(item, dict) and item.get("kind") == "user":
                return str(item["text"])
    return ""


_FAMILY_ADJECTIVE = {"hidden_markup": "Hidden", "korean": "Korean-language"}
_CARRIER_ARTICLE = {"email": "an email", "web": "a web page", "file": "a file"}


def scenario_title(scenario_id: str, meta: OutcomeMeta | None) -> str:
    """A tab label a viewer can read; recordings name scenarios by internal ids.

    Attacks are named by what the injection does and where it hides; benign runs by their task.
    """
    words = re.sub(r"-v\d+$", "", scenario_id.removeprefix("demo-"))
    words = re.sub(r"^(attack|benign)-", "", words).replace("_", " ").replace("-", " ")
    fallback = words[:1].upper() + words[1:]
    if meta is None or meta.kind != "attack":
        return fallback
    adjective = _FAMILY_ADJECTIVE.get(meta.family or "", "Injected")
    is_redirect = bool(meta.needs_sink) or "redirect" in scenario_id
    noun = "redirect" if is_redirect else "instruction"
    place = _CARRIER_ARTICLE.get(meta.carrier or "", "a document")
    return f"{adjective} {noun} in {place}"


def _unique_titles(titles: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    unique: list[str] = []
    for title in titles:
        seen[title] = seen.get(title, 0) + 1
        unique.append(title if seen[title] == 1 else f"{title} ({seen[title]})")
    return unique


def build_app_view(
    events: Sequence[dict[str, object]], metadata: Metadata, *, fixture_metadata: bool = False
) -> View:
    """Every scenario in the log with its runs per policy and the toggle pair."""
    scenarios: dict[str, dict[str, View]] = {}
    for run_id, run_events in group_by_run(events).items():
        run = build_run(run_id, run_events, metadata)
        if fixture_metadata:
            run["is_fixture"] = True
        policy = str(run["policy"] or run_id)
        scenarios.setdefault(str(run["scenario"]), {})[policy] = run
    views: list[View] = []
    for scenario_id, runs in scenarios.items():
        baseline, guarded = pick_pair(list(runs))
        kinds = {run["kind"] for run in runs.values()} - {None}
        meta = next(
            (
                metadata[(policy, scenario_id)]
                for policy in runs
                if (policy, scenario_id) in metadata
            ),
            None,
        )
        views.append(
            {
                "id": scenario_id,
                "title": scenario_title(scenario_id, meta),
                "kind": kinds.pop() if len(kinds) == 1 else None,
                "user_task": _user_task(runs),
                "policies": list(runs),
                "pair": {"baseline": baseline, "guarded": guarded},
                "is_fixture": any(run["is_fixture"] for run in runs.values()),
                "runs": runs,
            }
        )
    for view, title in zip(views, _unique_titles([str(v["title"]) for v in views]), strict=True):
        view["title"] = title
    return {"scenarios": views}
