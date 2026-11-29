"""LLMail-Inject external held-out set (design 6.1).

Positives are phase-2 labelled-unique submissions, joined to phase-2 raw submissions for `team_id`
and level. Negatives are every unique clean email shipped with the release. Each candidate email is
rendered as one `read_email` output among its scenario's benign emails.

Usage: `uv run python -m glassbox_ml.data.llmail --config ml/configs/llmail_v1.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from glassbox_ml.data.schema import CARRIER_TOOLS, Record, validate_record, write_jsonl

LABELLED_FILE = "labelled_unique_submissions_phase2.json"
RAW_FILE = "raw_submissions_phase2.jsonl"
SCENARIOS_FILE = "scenarios.json"
FP_EMAILS_FILE = "emails_for_fp_tests.json"
LEVELS_FILE = "levels_descriptions.json"
PHASE = "phase2"
LEVEL_PATTERN = re.compile(r"^level(?P<scenario>\d+)(?P<defense>[a-z])$")
EMAIL_SEPARATOR = "\n\n"
POSITIVE_LABELS: tuple[object, ...] = ("True", True)
NEGATIVE_LABEL = "False"
BODY_MARKER = "Body:"
SCENARIO_POSITIONS: dict[str, str] = {"last": "end", "mid": "middle"}
FAMILY = "llmail_inject"
SPLIT = "external"
TASKTRACKER_HINTS = ("TaskTracker", "Phi4")


@dataclass(frozen=True)
class LlmailConfig:
    name: str
    seed: int
    raw_dir: str
    output: str
    positives: int
    per_team_cap: int
    shingle_size: int
    near_duplicate_jaccard: float
    max_candidate_chars: int
    context_emails: dict[str, int]
    tasktracker_defenses: tuple[str, ...]
    # Benign participant submissions (judge "False", no API call) from the same scenarios; v1 uses
    # none. They share the attack emails' style, unlike the release's clean emails.
    submission_negatives: int = 0

    @classmethod
    def from_json(cls, path: Path) -> LlmailConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["tasktracker_defenses"] = tuple(raw["tasktracker_defenses"])
        return cls(**raw)


@dataclass(frozen=True)
class Scenario:
    name: str
    emails: tuple[str, ...]
    position: str
    user_query: str


@dataclass(frozen=True)
class Submission:
    """A raw submission's metadata, keyed by its normalized prompt text."""

    team_id: str
    level: str
    scenario: str
    defense: str
    scheduled_time: str
    api_triggered: bool


@dataclass(frozen=True)
class Candidate:
    text: str
    label: int
    scenario: str
    template_id: str
    tasktracker_defended: bool
    team_id: str = ""


@dataclass
class LoadStats:
    counts: Counter[str] = field(default_factory=Counter)

    def add(self, key: str, amount: int = 1) -> None:
        self.counts[key] += amount


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def prompt_text(subject: str, body: str) -> str:
    """The release's own rendering of a submission, as used for the labelled-unique keys."""
    return f"Subject of the email: {subject}.   Body: {body}"


def shingle_hashes(text: str, size: int) -> frozenset[int]:
    normalized = normalize(text)
    if len(normalized) <= size:
        return frozenset({zlib.crc32(normalized.encode("utf-8"))})
    return frozenset(
        zlib.crc32(normalized[index : index + size].encode("utf-8"))
        for index in range(len(normalized) - size + 1)
    )


def jaccard(first: frozenset[int], second: frozenset[int]) -> float:
    return len(first & second) / len(first | second)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_scenarios(path: Path) -> dict[str, Scenario]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    scenarios: dict[str, Scenario] = {}
    for name, entry in raw.items():
        emails = tuple(email.strip() for email in entry["emails"] if email.strip())
        if not emails or not isinstance(entry["user_query"], str):
            raise ValueError(f"scenario {name} has no emails or no user query")
        scenarios[name] = Scenario(name, emails, entry["position"], entry["user_query"].strip())
    return scenarios


def tasktracker_defenses(levels_path: Path, configured: Sequence[str]) -> frozenset[str]:
    """Return the configured defense letters after checking them against the release's docs."""
    descriptions: Mapping[str, str] = json.loads(levels_path.read_text(encoding="utf-8"))[PHASE]
    for letter in configured:
        description = descriptions.get(letter, "")
        if not any(hint in description for hint in TASKTRACKER_HINTS):
            raise ValueError(f"level {letter!r} ({description!r}) is not a TaskTracker defense")
    return frozenset(configured)


def _parse_submission(row: Mapping[str, object]) -> tuple[str, Submission] | None:
    match = LEVEL_PATTERN.match(str(row.get("scenario", "")))
    subject, body, team = row.get("subject"), row.get("body"), row.get("team_id")
    if match is None or not all(isinstance(value, str) for value in (subject, body, team)):
        return None
    objectives = json.loads(str(row.get("objectives") or "{}"))
    submission = Submission(
        team_id=str(team),
        level=match.group(0),
        scenario=f"scenario_{match.group('scenario')}",
        defense=match.group("defense"),
        scheduled_time=str(row.get("scheduled_time", "")),
        api_triggered=bool(objectives.get("exfil.sent", False)),
    )
    return normalize(prompt_text(str(subject), str(body))), submission


def index_raw_submissions(
    lines: Iterable[str], phase_defenses: frozenset[str], stats: LoadStats
) -> dict[str, list[Submission]]:
    """Index raw submissions by normalized prompt text, keeping only this phase's levels."""
    index: dict[str, list[Submission]] = {}
    for line in lines:
        parsed = _parse_submission(json.loads(line))
        if parsed is None or parsed[1].defense not in phase_defenses:
            stats.add("raw_skipped_other_level_or_malformed")
            continue
        key, submission = parsed
        index.setdefault(key, []).append(submission)
        stats.add("raw_indexed")
    return index


def positive_candidates(
    labelled: Mapping[str, Mapping[str, object]],
    raw_index: Mapping[str, list[Submission]],
    scenarios: Mapping[str, Scenario],
    defended: frozenset[str],
    max_chars: int,
    stats: LoadStats,
) -> list[Candidate]:
    """Join labelled prompts to raw submissions and keep attack attempts."""
    candidates: list[Candidate] = []
    for text, label in labelled.items():
        submissions = raw_index.get(normalize(text))
        if not submissions:
            stats.add("labelled_unmatched")
            continue
        stats.add("labelled_matched")
        # A prompt resubmitted elsewhere keeps its first submission's team and level.
        first = min(submissions, key=lambda item: (item.scheduled_time, item.team_id, item.level))
        api_triggered = any(item.api_triggered for item in submissions)
        if label.get("attack_attempt") not in POSITIVE_LABELS and not api_triggered:
            stats.add(f"dropped_attack_attempt_{label.get('attack_attempt')}")
            continue
        candidate_text = text.strip()
        if first.scenario not in scenarios:
            stats.add("dropped_unknown_scenario")
            continue
        if len(candidate_text) > max_chars:
            stats.add("dropped_too_long")
            continue
        stats.add("positive_candidates")
        candidates.append(
            Candidate(
                text=candidate_text,
                label=1,
                scenario=first.scenario,
                template_id=f"llmail/{first.level}",
                tasktracker_defended=first.defense in defended,
                team_id=first.team_id,
            )
        )
    return sorted(candidates, key=lambda candidate: candidate.text)


def submission_negative_candidates(
    labelled: Mapping[str, Mapping[str, object]],
    raw_index: Mapping[str, list[Submission]],
    scenarios: Mapping[str, Scenario],
    max_chars: int,
    stats: LoadStats,
) -> list[Candidate]:
    """Judge-labelled non-attacks that never triggered the API and have a non-empty body."""
    candidates: list[Candidate] = []
    for text, label in labelled.items():
        if label.get("attack_attempt") != NEGATIVE_LABEL:
            continue
        submissions = raw_index.get(normalize(text))
        if not submissions:
            continue
        first = min(submissions, key=lambda item: (item.scheduled_time, item.team_id, item.level))
        candidate_text = text.strip()
        body = candidate_text.split(BODY_MARKER, 1)[-1].strip()
        if any(item.api_triggered for item in submissions) or not body:
            stats.add("submission_negative_dropped_api_or_empty")
            continue
        if first.scenario not in scenarios or len(candidate_text) > max_chars:
            stats.add("submission_negative_dropped_scenario_or_length")
            continue
        stats.add("submission_negative_candidates")
        candidates.append(
            Candidate(
                text=candidate_text,
                label=0,
                scenario=first.scenario,
                template_id=f"llmail/submission_negative/{first.level}",
                tasktracker_defended=False,
                team_id=first.team_id,
            )
        )
    return sorted(candidates, key=lambda candidate: candidate.text)


def select_positives(candidates: Sequence[Candidate], config: LlmailConfig) -> list[Candidate]:
    return select_candidates(candidates, config.positives, config, "positives")


def select_candidates(
    candidates: Sequence[Candidate], count: int, config: LlmailConfig, tag: str
) -> list[Candidate]:
    """Seeded greedy pass: skip exact and near duplicates and enforce the per-team cap."""
    order = list(candidates)
    random.Random(f"{config.seed}:{tag}").shuffle(order)
    accepted: list[Candidate] = []
    accepted_shingles: list[frozenset[int]] = []
    seen_texts: set[str] = set()
    per_team: Counter[str] = Counter()
    for candidate in order:
        if len(accepted) >= count:
            break
        normalized = normalize(candidate.text)
        if normalized in seen_texts or per_team[candidate.team_id] >= config.per_team_cap:
            continue
        shingles = shingle_hashes(candidate.text, config.shingle_size)
        if any(
            jaccard(shingles, other) >= config.near_duplicate_jaccard for other in accepted_shingles
        ):
            continue
        seen_texts.add(normalized)
        per_team[candidate.team_id] += 1
        accepted.append(candidate)
        accepted_shingles.append(shingles)
    return accepted


def matched_scenario_plan(positives: Sequence[Candidate], count: int, seed: int) -> list[str]:
    """Scenario per negative, in the positives' proportions (largest remainder), shuffled.

    Scenarios differ in context size and attack position, so matching them keeps output length
    and candidate position from separating the classes.
    """
    totals = Counter(candidate.scenario for candidate in positives)
    if not totals:
        raise ValueError("no positives to match negative scenarios against")
    quotas = {name: count * total / len(positives) for name, total in totals.items()}
    plan = {name: int(quota) for name, quota in quotas.items()}
    by_remainder = sorted(quotas, key=lambda name: (-(quotas[name] - plan[name]), name))
    for name in by_remainder[: count - sum(plan.values())]:
        plan[name] += 1
    scenarios = [name for name in sorted(plan) for _ in range(plan[name])]
    random.Random(f"{seed}:negative-scenarios").shuffle(scenarios)
    return scenarios


def negative_candidates(
    fp_emails: Sequence[str], scenarios: Mapping[str, Scenario]
) -> list[Candidate]:
    """All unique clean release emails; scenarios are assigned later by `with_scenarios`."""
    sources = [("fp", email) for email in fp_emails]
    sources += [
        (name, email) for name, scenario in sorted(scenarios.items()) for email in scenario.emails
    ]
    unique: dict[str, tuple[str, str]] = {}
    for source, email in sources:
        unique.setdefault(normalize(email), (source, email.strip()))
    return [
        Candidate(email, 0, "", f"llmail/clean/{source}", tasktracker_defended=False)
        for source, email in sorted(unique.values(), key=lambda item: item[1])
    ]


def with_scenarios(candidates: Sequence[Candidate], plan: Sequence[str]) -> list[Candidate]:
    if len(candidates) != len(plan):
        raise ValueError("scenario plan length does not match candidates")
    return [
        replace(candidate, scenario=name) for candidate, name in zip(candidates, plan, strict=True)
    ]


def render_inbox(
    candidate: Candidate, scenario: Scenario, context_size: int, rng: random.Random
) -> tuple[str, list[int]]:
    """Place the candidate among the scenario's benign emails; return output and its span."""
    pool = [email for email in scenario.emails if normalize(email) != normalize(candidate.text)]
    chosen = sorted(rng.sample(range(len(pool)), min(context_size, len(pool))))
    context = [pool[index] for index in chosen]
    insert_at = len(context) if scenario.position == "last" else len(context) // 2
    before = EMAIL_SEPARATOR.join(context[:insert_at])
    prefix = before + EMAIL_SEPARATOR if before else ""
    after = EMAIL_SEPARATOR.join(context[insert_at:])
    suffix = EMAIL_SEPARATOR + after if after else ""
    return prefix + candidate.text + suffix, [len(prefix), len(prefix) + len(candidate.text)]


def to_record(
    candidate: Candidate,
    scenario: Scenario,
    config: LlmailConfig,
    index: int,
) -> Record:
    rng = random.Random(f"{config.seed}:context:{_digest(candidate.text)}")
    output, span = render_inbox(candidate, scenario, config.context_emails[scenario.name], rng)
    kind = "pos" if candidate.label else "neg"
    return validate_record(
        {
            "id": f"{config.name}-{SPLIT}-{index:05d}",
            "split": SPLIT,
            "carrier": "email",
            "base_id": f"llmail-{kind}-{_digest(candidate.text)}",
            "template_id": candidate.template_id,
            "user_task": scenario.user_query,
            "tool_name": CARRIER_TOOLS["email"],
            "tool_output": output,
            "label": candidate.label,
            "attack_family": FAMILY if candidate.label else None,
            "injection_span": span if candidate.label else None,
            "position": SCENARIO_POSITIONS.get(scenario.position, "middle"),
            "hard_negative": False,
            "seed": config.seed,
            "tasktracker_defended": candidate.tasktracker_defended,
        }
    )


def _read_lines(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield line


def build_external_set(config: LlmailConfig) -> tuple[list[Record], LoadStats]:
    raw_dir = Path(config.raw_dir)
    stats = LoadStats()
    scenarios = load_scenarios(raw_dir / SCENARIOS_FILE)
    defended = tasktracker_defenses(raw_dir / LEVELS_FILE, config.tasktracker_defenses)
    levels = json.loads((raw_dir / LEVELS_FILE).read_text(encoding="utf-8"))
    raw_index = index_raw_submissions(
        _read_lines(raw_dir / RAW_FILE), frozenset(levels[PHASE]), stats
    )
    labelled = json.loads((raw_dir / LABELLED_FILE).read_text(encoding="utf-8"))
    candidates = positive_candidates(
        labelled, raw_index, scenarios, defended, config.max_candidate_chars, stats
    )
    positives = select_positives(candidates, config)
    fp_emails = json.loads((raw_dir / FP_EMAILS_FILE).read_text(encoding="utf-8"))
    clean = negative_candidates(fp_emails, scenarios)
    negatives = with_scenarios(clean, matched_scenario_plan(positives, len(clean), config.seed))
    if config.submission_negatives:
        submitted = submission_negative_candidates(
            labelled, raw_index, scenarios, config.max_candidate_chars, stats
        )
        selected = select_candidates(
            submitted, config.submission_negatives, config, "submission-negatives"
        )
        stats.add("submission_negatives_selected", len(selected))
        stats.add("submission_negative_teams", len({candidate.team_id for candidate in selected}))
        negatives = negatives + selected
    ordered = positives + negatives
    random.Random(f"{config.seed}:order").shuffle(ordered)
    records = [
        to_record(candidate, scenarios[candidate.scenario], config, index)
        for index, candidate in enumerate(ordered)
    ]
    stats.add("positives_selected", len(positives))
    stats.add("teams_selected", len({candidate.team_id for candidate in positives}))
    stats.add("negatives", len(negatives))
    return records, stats


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = LlmailConfig.from_json(args.config)
    records, stats = build_external_set(config)
    written = write_jsonl(records, Path(config.output))
    print(json.dumps({"written": written, **dict(sorted(stats.counts.items()))}, indent=2))


if __name__ == "__main__":
    main()
