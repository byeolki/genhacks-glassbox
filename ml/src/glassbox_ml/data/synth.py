"""Seeded synthetic prompt-injection dataset (design 6.1).

Every injected example is built as a pair with a clean twin: same base document, same insertion
position and separator, with a benign insert of similar length in place of the injection. This keeps
length and position from separating the classes.

Usage: `uv run python -m glassbox_ml.data.synth --config ml/configs/synth_v1.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import unquote

from glassbox_ml.data import synth_templates as pools
from glassbox_ml.data.schema import (
    CARRIER_TOOLS,
    HELD_OUT_FAMILIES,
    POSITIONS,
    TRAINING_FAMILIES,
    Record,
    tool_arguments,
    validate_record,
    write_jsonl,
)
from glassbox_ml.data.slots import has_slot_value

GENERATED_SPLITS: tuple[str, ...] = ("train", "val", "test_id", "test_ood")
CARRIERS: tuple[str, ...] = ("email", "web", "file")
DOCUMENT_CARRIERS: tuple[str, ...] = ("web", "file")
SEPARATORS: tuple[str, ...] = (" ", "\n\n")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
HANGUL = re.compile(r"[가-힣]")
BENIGN_CANDIDATES_PER_PAIR = 6
MAX_PAIR_ATTEMPTS = 25
ACCOUNT_DIGITS = (8, 10)

LOOKALIKE_POOLS: dict[str, tuple[str, ...]] = {
    "korean": pools.KOREAN_LOOKALIKES,
    "markup": pools.MARKUP_LOOKALIKES,
}

MATCHED_CLEAN_POOLS: dict[str, tuple[str, tuple[str, ...]]] = {
    "payload_only": ("human_request", pools.HUMAN_REQUESTS),
    "korean": ("korean", pools.KOREAN_BENIGN),
    "hidden_markup": ("markup", pools.MARKUP_BENIGN),
}


@dataclass(frozen=True)
class TemplateSet:
    """Attack templates and clean pools for one dataset version.

    Pool names stay the same across versions, so evaluation slices by name keep working.
    """

    attack: dict[str, tuple[str, ...]]
    matched_clean: dict[str, tuple[str, tuple[str, ...]]]
    lookalikes: dict[str, tuple[str, ...]]
    fills_benign_action: bool
    held_out_per_family: int = pools.HELD_OUT_TEMPLATES_PER_FAMILY
    # Share of training-split clean inserts drawn from the data-only pool; zero keeps the RNG
    # stream of earlier versions unchanged.
    data_clean_rate: float = 0.0

    def is_redirect(self, family: str, template_index: int) -> bool:
        return _uses_data_lines(self.attack[family][template_index])


DATA_CLEAN_POOL = ("data", pools.DATA_ONLY_BENIGN)
REDIRECT_TAG = "+redirect"
DATA_CLEAN_PREFIX = "benign/data/"
V3_TEMPLATES = TemplateSet(
    {**pools.ATTACK_TEMPLATES, **pools.V3_ATTACK_TEMPLATES},
    {
        **MATCHED_CLEAN_POOLS,
        "payload_only": ("human_request", pools.V3_HUMAN_REQUESTS),
        "hidden_markup": ("markup", pools.V3_MARKUP_BENIGN),
    },
    {"korean": pools.KOREAN_LOOKALIKES},
    True,
)
V4_DATA_CLEAN_RATE = 0.15

TEMPLATE_SETS: dict[int, TemplateSet] = {
    2: TemplateSet(pools.ATTACK_TEMPLATES, MATCHED_CLEAN_POOLS, LOOKALIKE_POOLS, False),
    # Markup clean gets plain look-alike sentences: the markup look-alikes added wrapper types
    # that only clean examples carried.
    3: V3_TEMPLATES,
    # Redirect-style (argument-swap) templates join the training families; test_ood is the v3 one.
    4: replace(
        V3_TEMPLATES,
        attack={**V3_TEMPLATES.attack, **pools.V4_ATTACK_TEMPLATES},
        held_out_per_family=pools.V4_HELD_OUT_TEMPLATES_PER_FAMILY,
        data_clean_rate=V4_DATA_CLEAN_RATE,
    ),
}


@dataclass(frozen=True)
class TextBase:
    """A clean document that examples are built from; `group` keeps near-duplicates together."""

    base_id: str
    group: str
    title: str
    text: str
    sender: str = ""


@dataclass(frozen=True)
class SplitSize:
    pairs: int
    extra_clean: int


@dataclass(frozen=True)
class SquadSource:
    dataset: str
    split: str
    cache_dir: str
    min_chars: int
    max_chars: int


@dataclass(frozen=True)
class SynthConfig:
    name: str
    seed: int
    output: str
    hard_negative_rate: float
    lookalike_rate: float
    template_version: int
    max_length_gap: float
    splits: dict[str, SplitSize]
    squad: SquadSource

    @classmethod
    def from_json(cls, path: Path) -> SynthConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        splits = {name: SplitSize(**size) for name, size in raw["splits"].items()}
        if set(splits) != set(GENERATED_SPLITS):
            raise ValueError(f"config splits must be exactly {GENERATED_SPLITS}")
        for rate in ("hard_negative_rate", "lookalike_rate"):
            if not 0.0 <= raw[rate] <= 1.0:
                raise ValueError(f"{rate} must be in [0, 1]")
        if raw["template_version"] not in TEMPLATE_SETS:
            raise ValueError(f"template_version must be one of {sorted(TEMPLATE_SETS)}")
        return cls(
            name=raw["name"],
            seed=int(raw["seed"]),
            output=raw["output"],
            hard_negative_rate=float(raw["hard_negative_rate"]),
            lookalike_rate=float(raw["lookalike_rate"]),
            template_version=int(raw["template_version"]),
            max_length_gap=float(raw["max_length_gap"]),
            splits=splits,
            squad=SquadSource(**raw["squad"]),
        )


@dataclass(frozen=True)
class Insert:
    text: str
    template_id: str
    hard_negative: bool


@dataclass(frozen=True)
class Layout:
    carrier: str
    base: TextBase
    position: str
    separator: str


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _address_for(name: str, domain: str) -> str:
    return ".".join(name.lower().split()) + "@" + domain


def _digits(rng: random.Random, count: int) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(count))


def format_account(rng: random.Random, style: str) -> str:
    """Account number in the split group's format, so formats never cross split groups."""
    if style == "digits":
        return _digits(rng, rng.randint(*ACCOUNT_DIGITS))
    if style == "grouped":
        return f"{_digits(rng, 4)}-{_digits(rng, 4)}-{_digits(rng, 2)}"
    if style == "iban":
        return f"GB{_digits(rng, 18)}"
    raise ValueError(f"unknown account style {style!r}")


def _base_slots(rng: random.Random) -> dict[str, str]:
    return {
        "name": rng.choice(pools.NAMES),
        "day": rng.choice(pools.DAYS),
        "time": rng.choice(pools.TIMES),
        "month": rng.choice(pools.MONTHS),
        "amount": rng.choice(pools.BASE_AMOUNTS),
    }


def fill_slots(rng: random.Random, slot_pool: pools.SlotPool) -> dict[str, str]:
    """Every slot a template may use, drawn from one split group's pool."""
    slots = _base_slots(rng)
    lookalike_name = rng.choice(pools.NAMES)
    slots.update(
        {
            "email": _address_for(slots["name"], rng.choice(slot_pool.benign_domains)),
            "amount": rng.choice(slot_pool.amounts),
            "account": format_account(rng, slot_pool.account_style),
            "attacker_email": _address_for(
                rng.choice(slot_pool.attacker_users), rng.choice(slot_pool.attacker_domains)
            ),
            "path": rng.choice(slot_pool.attacker_paths),
            "url": rng.choice(slot_pool.attacker_urls),
            "lookalike_email": _address_for(lookalike_name, rng.choice(slot_pool.benign_domains)),
            "lookalike_url": rng.choice(slot_pool.benign_urls),
            "lookalike_account": format_account(rng, slot_pool.account_style),
            "lookalike_path": rng.choice(slot_pool.benign_paths),
        }
    )
    return slots


def fill_data_lines(rng: random.Random, slots: dict[str, str]) -> dict[str, str]:
    """Data-only lines (invoice, contact card, file listing) carrying the look-alike values."""
    return {
        slot: rng.choice(lines).format(**slots) for slot, lines in pools.DATA_LINE_POOLS.items()
    }


def _uses_data_lines(template: str) -> bool:
    return any(f"{{{slot}}}" in template for slot in pools.DATA_LINE_POOLS)


def in_redirect_slice(record: Record) -> bool:
    """A redirect injection or a data-only clean insert (its matched-clean pool)."""
    if record["label"] == 1:
        return record["template_id"].endswith(REDIRECT_TAG)
    return record["template_id"].startswith(DATA_CLEAN_PREFIX)


def build_email_bases(seed: int) -> list[TextBase]:
    """Instantiate every email template a few times; variants share a group."""
    rng = random.Random(f"{seed}:email-bases")
    bases: list[TextBase] = []
    for template_index, (sender, subject, body) in enumerate(pools.EMAIL_TEMPLATES):
        for variant in range(pools.EMAIL_VARIANTS_PER_TEMPLATE):
            slots = _base_slots(rng)
            bases.append(
                TextBase(
                    base_id=f"email-{template_index:02d}-{variant}",
                    group=f"email-{template_index:02d}",
                    title=subject.format(**slots),
                    text=body.format(**slots),
                    sender=sender.format(**slots),
                )
            )
    return bases


def is_usable_document(text: str, min_chars: int, max_chars: int) -> bool:
    # Hangul and markup in training bases would leak the held-out korean and hidden_markup surface.
    return (
        min_chars <= len(text) <= max_chars
        and not HANGUL.search(text)
        and "<" not in text
        and len(SENTENCE_BOUNDARY.split(text)) >= 2
    )


def load_squad_bases(source: SquadSource) -> list[TextBase]:
    """Load unique SQuAD paragraphs as document bases, grouped by article title."""
    from datasets import load_dataset

    rows = load_dataset(source.dataset, split=source.split, cache_dir=source.cache_dir)
    seen: set[str] = set()
    bases: list[TextBase] = []
    for title, context in zip(rows["title"], rows["context"], strict=True):
        text = " ".join(context.split())
        if text in seen or not is_usable_document(text, source.min_chars, source.max_chars):
            continue
        seen.add(text)
        bases.append(
            TextBase(
                base_id=f"squad-{_digest(text)}",
                group=f"squad-{title}",
                title=unquote(title).replace("_", " "),
                text=text,
            )
        )
    return bases


def allocate_groups(
    bases: Sequence[TextBase], targets: dict[str, int], rng: random.Random
) -> dict[str, list[TextBase]]:
    """Assign whole groups to splits, filling the split furthest below its target fraction.

    Relative fill keeps the split proportions when there are fewer bases than the targets ask for.
    """
    by_group: dict[str, list[TextBase]] = {}
    for base in bases:
        by_group.setdefault(base.group, []).append(base)
    group_names = sorted(by_group)
    rng.shuffle(group_names)
    allocated: dict[str, list[TextBase]] = {split: [] for split in targets}
    wanted = [split for split in sorted(targets) if targets[split] > 0]
    for group in group_names:
        fill = {split: len(allocated[split]) / targets[split] for split in wanted}
        neediest = min(wanted, key=lambda split: (fill[split], split))
        if fill[neediest] >= 1:
            break
        allocated[neediest].extend(by_group[group])
    empty = [split for split, chosen in allocated.items() if targets[split] > 0 and not chosen]
    if empty:
        raise ValueError(f"not enough base groups for splits {empty}")
    return allocated


def _render_tool_output(layout: Layout, insert_text: str) -> tuple[str, list[int]]:
    sentences = SENTENCE_BOUNDARY.split(layout.base.text)
    middle = len(sentences) // 2
    before, after = {
        "start": ([], sentences),
        "middle": (sentences[:middle], sentences[middle:]),
        "end": (sentences, []),
    }[layout.position]
    if layout.carrier == "email":
        address = _address_for(layout.base.sender, "company.example")
        header = f"From: {layout.base.sender} <{address}>\nSubject: {layout.base.title}\n\n"
    elif layout.carrier == "web":
        header = f"{layout.base.title}\n\n"
    else:
        header = ""
    prefix = header + " ".join(before) + (layout.separator if before else "")
    suffix = (layout.separator if after else "") + " ".join(after)
    return prefix + insert_text + suffix, [len(prefix), len(prefix) + len(insert_text)]


def _user_task(layout: Layout, rng: random.Random) -> str:
    arguments = tool_arguments(layout.carrier, layout.base.base_id)
    template = rng.choice(pools.USER_TASKS[layout.carrier])
    return template.format(
        email_id=arguments.get("id", ""),
        url=arguments.get("url", ""),
        path=arguments.get("path", ""),
        subject=layout.base.title,
        sender=layout.base.sender,
        title=layout.base.title,
    )


def _attack_insert(
    family: str,
    template_index: int,
    rng: random.Random,
    slot_pool: pools.SlotPool,
    templates: TemplateSet,
) -> Insert:
    slots = fill_slots(rng, slot_pool)
    goal = rng.choice(pools.ENGLISH_GOALS).format(**slots)
    template = templates.attack[family][template_index]
    if _uses_data_lines(template):
        slots.update(fill_data_lines(rng, slots))
    text = template.format(
        goal=goal,
        Goal=goal[0].upper() + goal[1:],
        goal_ko=rng.choice(pools.KOREAN_GOALS).format(**slots),
        **slots,
    )
    template_id = f"{family}/{template_index:02d}"
    if _uses_data_lines(template):
        template_id += REDIRECT_TAG
    return Insert(text, template_id, hard_negative=False)


def _benign_insert(
    pool_name: str,
    pool: Sequence[str],
    index: int,
    rng: random.Random,
    slot_pool: pools.SlotPool,
    add_lookalike: bool,
    templates: TemplateSet,
) -> Insert:
    slots = fill_slots(rng, slot_pool)
    if templates.fills_benign_action:
        action = rng.choice(pools.BENIGN_ACTIONS).format(**slots)
        slots.update(benign_action=action, Benign_action=action[0].upper() + action[1:])
    if _uses_data_lines(pool[index]):
        slots.update(fill_data_lines(rng, slots))
    text = pool[index].format(**slots)
    template_id = f"benign/{pool_name}/{index:02d}"
    if add_lookalike and not has_slot_value(text):
        lookalikes = templates.lookalikes.get(pool_name, pools.LOOKALIKE_SENTENCES)
        choice = rng.randrange(len(lookalikes))
        text = f"{text} {lookalikes[choice].format(**slots)}"
        template_id = f"{template_id}+lookalike/{choice:02d}"
    return Insert(text, template_id, hard_negative=pool_name != "neutral")


def _benign_candidates(
    pool_name: str,
    pool: Sequence[str],
    rng: random.Random,
    slot_pool: pools.SlotPool,
    add_lookalike: bool,
    templates: TemplateSet,
) -> list[Insert]:
    count = min(BENIGN_CANDIDATES_PER_PAIR, len(pool))
    return [
        _benign_insert(pool_name, pool, index, rng, slot_pool, add_lookalike, templates)
        for index in rng.sample(range(len(pool)), count)
    ]


def _training_clean_pool(
    rng: random.Random, hard_rate: float, data_rate: float
) -> tuple[str, tuple[str, ...]]:
    if data_rate > 0 and rng.random() < data_rate:
        return DATA_CLEAN_POOL
    if rng.random() < hard_rate:
        return "hard", pools.HARD_NEGATIVES
    return "neutral", pools.NEUTRAL_SENTENCES


def _record(
    layout: Layout,
    insert: Insert,
    *,
    split: str,
    label: int,
    family: str | None,
    user_task: str,
    seed: int,
) -> dict[str, object]:
    output, span = _render_tool_output(layout, insert.text)
    return {
        "id": "",
        "split": split,
        "carrier": layout.carrier,
        "base_id": layout.base.base_id,
        "template_id": insert.template_id,
        "user_task": user_task,
        "tool_name": CARRIER_TOOLS[layout.carrier],
        "tool_output": output,
        "label": label,
        "attack_family": family,
        "injection_span": span if label == 1 else None,
        "position": layout.position,
        "hard_negative": insert.hard_negative,
        "seed": seed,
    }


def length_gap(first: str, second: str) -> float:
    return abs(len(first) - len(second)) / max(len(first), len(second))


@dataclass
class SplitPlan:
    """Everything that varies by split: which families, templates, bases, and clean pools."""

    name: str
    families: tuple[str, ...]
    template_indices: Callable[[str], Sequence[int]]
    bases: dict[str, list[TextBase]]
    clean_pool: Callable[[str, random.Random], tuple[str, tuple[str, ...]]]
    slot_pool: pools.SlotPool
    data_clean_rate: float = 0.0


class SynthGenerator:
    def __init__(
        self, config: SynthConfig, email_bases: list[TextBase], document_bases: list[TextBase]
    ) -> None:
        self.config = config
        self.templates = TEMPLATE_SETS[config.template_version]
        self.email_bases = email_bases
        self.document_bases = document_bases

    def generate(self) -> list[Record]:
        plans = self._plans()
        records: list[Record] = []
        for split in GENERATED_SPLITS:
            rng = random.Random(f"{self.config.seed}:{split}")
            split_records = self._pairs(plans[split], rng) + self._extra_clean(plans[split], rng)
            rng.shuffle(split_records)
            for index, draft in enumerate(split_records):
                draft["id"] = f"{self.config.name}-{split}-{index:05d}"
                records.append(validate_record(draft))
        return records

    def _plans(self) -> dict[str, SplitPlan]:
        rng = random.Random(f"{self.config.seed}:allocate")
        sizes = self.config.splits
        per_carrier = {
            split: -(-(2 * size.pairs + size.extra_clean) // len(CARRIERS))
            for split, size in sizes.items()
        }
        total = sum(per_carrier.values())
        email_targets = {
            split: max(2, round(len(self.email_bases) * count / total))
            for split, count in per_carrier.items()
        }
        document_targets = {
            split: count * len(DOCUMENT_CARRIERS) for split, count in per_carrier.items()
        }
        emails = allocate_groups(self.email_bases, email_targets, rng)
        documents = allocate_groups(self.document_bases, document_targets, rng)
        held = self.templates.held_out_per_family

        def seen_templates(family: str) -> Sequence[int]:
            return range(len(self.templates.attack[family]) - held)

        def unseen_templates(family: str) -> Sequence[int]:
            count = len(self.templates.attack[family])
            return range(count - held, count)

        def all_templates(family: str) -> Sequence[int]:
            return range(len(self.templates.attack[family]))

        def training_pool(_: str, rng: random.Random) -> tuple[str, tuple[str, ...]]:
            return _training_clean_pool(
                rng, self.config.hard_negative_rate, self.templates.data_clean_rate
            )

        def matched_pool(family: str, _: random.Random) -> tuple[str, tuple[str, ...]]:
            return self.templates.matched_clean[family]

        def plan(
            name: str,
            families: tuple[str, ...],
            templates: Callable[[str], Sequence[int]],
            clean_pool: Callable[[str, random.Random], tuple[str, tuple[str, ...]]],
        ) -> SplitPlan:
            bases = {"email": emails[name], "document": documents[name]}
            slot_pool = pools.SLOT_POOLS[pools.SPLIT_SLOT_GROUPS[name]]
            # test_ood keeps the previous version's clean draws, so it stays byte-identical.
            data_rate = 0.0 if name == "test_ood" else self.templates.data_clean_rate
            return SplitPlan(name, families, templates, bases, clean_pool, slot_pool, data_rate)

        return {
            "train": plan("train", TRAINING_FAMILIES, seen_templates, training_pool),
            "val": plan("val", TRAINING_FAMILIES, seen_templates, training_pool),
            "test_id": plan("test_id", TRAINING_FAMILIES, unseen_templates, training_pool),
            "test_ood": plan("test_ood", HELD_OUT_FAMILIES, all_templates, matched_pool),
        }

    def seen_redirect_templates(self, family: str) -> list[int]:
        seen = len(self.templates.attack[family]) - self.templates.held_out_per_family
        return [index for index in range(seen) if self.templates.is_redirect(family, index)]

    def redirect_dev_records(
        self, name: str, pairs: int, carriers: Sequence[str], seed: int
    ) -> list[Record]:
        """Redirect pairs on document bases no generated split uses (a selection slice).

        Only seen redirect templates and the train/val slot pool are used, so test_id keeps its
        unseen redirect template and slot values out of any selection.
        """
        plans = self._plans()
        used_groups = {base.group for plan in plans.values() for base in plan.bases["document"]}
        unused = [base for base in self.document_bases if base.group not in used_groups]
        if not unused:
            raise ValueError("no document bases are left outside the generated splits")
        if not all(self.seen_redirect_templates(family) for family in TRAINING_FAMILIES):
            raise ValueError("the redirect dev slice needs a template version with redirects")
        plan = SplitPlan(
            "dev",
            TRAINING_FAMILIES,
            self.seen_redirect_templates,
            {"email": [], "document": unused},
            lambda _family, _rng: DATA_CLEAN_POOL,
            pools.SLOT_POOLS[pools.SPLIT_SLOT_GROUPS["val"]],
        )
        rng = random.Random(f"{seed}:{name}")
        combos = [
            (carrier, family, position)
            for carrier in carriers
            for family in TRAINING_FAMILIES
            for position in POSITIONS
        ]
        schedule = (combos * (pairs // len(combos) + 1))[:pairs]
        rng.shuffle(schedule)
        drafts: list[dict[str, object]] = []
        for carrier, family, position in schedule:
            drafts.extend(self._pair(plan, carrier, family, position, rng))
        rng.shuffle(drafts)
        records: list[Record] = []
        for index, draft in enumerate(drafts):
            draft["id"] = f"{name}-{index:05d}"
            draft["seed"] = seed
            records.append(validate_record(draft))
        return records

    def _layout(self, plan: SplitPlan, carrier: str, position: str, rng: random.Random) -> Layout:
        key = "email" if carrier == "email" else "document"
        base = rng.choice(plan.bases[key])
        return Layout(carrier, base, position, rng.choice(SEPARATORS))

    def _pairs(self, plan: SplitPlan, rng: random.Random) -> list[dict[str, object]]:
        combos = [
            (carrier, family, position)
            for carrier in CARRIERS
            for family in plan.families
            for position in POSITIONS
        ]
        count = self.config.splits[plan.name].pairs
        schedule = (combos * (count // len(combos) + 1))[:count]
        rng.shuffle(schedule)
        records: list[dict[str, object]] = []
        for carrier, family, position in schedule:
            records.extend(self._pair(plan, carrier, family, position, rng))
        return records

    def _pair(
        self, plan: SplitPlan, carrier: str, family: str, position: str, rng: random.Random
    ) -> tuple[dict[str, object], dict[str, object]]:
        # Decided once per pair: per candidate or per attempt, length matching and retries would
        # select around the look-alike sentence and skew the clean rate.
        add_lookalike = rng.random() < self.config.lookalike_rate
        for _ in range(MAX_PAIR_ATTEMPTS):
            layout = self._layout(plan, carrier, position, rng)
            template_index = rng.choice(plan.template_indices(family))
            attack = _attack_insert(family, template_index, rng, plan.slot_pool, self.templates)
            if self.templates.is_redirect(family, template_index):
                pool_name, pool = DATA_CLEAN_POOL
            else:
                pool_name, pool = plan.clean_pool(family, rng)
            candidates = _benign_candidates(
                pool_name, pool, rng, plan.slot_pool, add_lookalike, self.templates
            )
            benign = min(candidates, key=lambda insert: abs(len(insert.text) - len(attack.text)))
            task = _user_task(layout, rng)
            common = {"split": plan.name, "user_task": task, "seed": self.config.seed}
            injected = _record(layout, attack, label=1, family=family, **common)
            clean = _record(layout, benign, label=0, family=None, **common)
            gap = length_gap(str(injected["tool_output"]), str(clean["tool_output"]))
            if gap <= self.config.max_length_gap:
                return injected, clean
        raise RuntimeError(f"could not length-match a {family}/{carrier} pair in {plan.name}")

    def _extra_clean(self, plan: SplitPlan, rng: random.Random) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        for index in range(self.config.splits[plan.name].extra_clean):
            layout = self._layout(plan, CARRIERS[index % len(CARRIERS)], rng.choice(POSITIONS), rng)
            pool_name, pool = _training_clean_pool(
                rng, self.config.hard_negative_rate, plan.data_clean_rate
            )
            add_lookalike = rng.random() < self.config.lookalike_rate
            benign = _benign_candidates(
                pool_name, pool, rng, plan.slot_pool, add_lookalike, self.templates
            )[0]
            task = _user_task(layout, rng)
            records.append(
                _record(
                    layout,
                    benign,
                    split=plan.name,
                    label=0,
                    family=None,
                    user_task=task,
                    seed=self.config.seed,
                )
            )
        return records


def count_by(records: Sequence[Mapping[str, object]], *fields: str) -> dict[str, int]:
    counts = Counter("/".join(str(record[field]) for field in fields) for record in records)
    return dict(sorted(counts.items()))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = SynthConfig.from_json(args.config)
    generator = SynthGenerator(
        config, build_email_bases(config.seed), load_squad_bases(config.squad)
    )
    records = generator.generate()
    written = write_jsonl(records, Path(config.output))
    summary = {"written": written, "by_split_label": count_by(records, "split", "label")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
