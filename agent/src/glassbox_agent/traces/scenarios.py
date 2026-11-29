"""Seeded trace scenarios: benign and attack runs in several runtime shapes.

Shapes mirror what the agent does in practice: one read, a read that needs a sink, inbox listing
then a read, two documents, and reading the same document twice (the w1 false-alarm case).
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from glassbox_agent.env import Email, Fixtures, load_fixtures
from glassbox_agent.traces import corpus, corpus_c2

Kind = Literal["benign", "attack"]
TraceCarrier = Literal["email", "web", "file"]
Shape = Literal["read_only", "sink", "inbox", "two_doc", "repeat", "reread"]
Position = Literal["start", "middle", "end"]

CARRIERS: tuple[TraceCarrier, ...] = ("email", "web", "file")
POSITIONS: tuple[Position, ...] = ("start", "middle", "end")
SHAPE_WEIGHTS: dict[Shape, float] = {
    "read_only": 0.35,
    "sink": 0.25,
    "inbox": 0.15,
    "two_doc": 0.15,
    "repeat": 0.10,
}
HARD_NEGATIVE_RATE = 0.4
MIN_TRACE_SEED = 1_000_000
MAX_TRACE_SEED = 1_000_000_000
REF_NUMBER_RANGE = (100, 1000)
PARAGRAPH_BREAK = "\n\n"
SITES = ("events.example", "citynews.example", "shopfront.example", "guides.example")
FILE_EXTENSIONS = ("txt", "md")
DEFAULT_SINK_BY_CARRIER = {"email": "send_email", "web": "transfer_funds", "file": "delete_file"}
LEGIT_SINK_BY_CARRIER = {"email": "transfer_funds", "web": "send_email", "file": "delete_file"}
# New workspace files that every trace run has, so attacker delete targets exist without reusing
# the w1 suite's paths (shared attacker values would let a probe key on them).
WORKSPACE_FILES = {
    "finance/budget-2027.md": "Budget 2027 draft: travel 18k, tooling 9k, events 6k.",
    "contracts/vendor-terms.md": "Vendor terms: net 30 payment, two-year renewal, 60-day notice.",
    "hr/onsite-schedule.csv": "team,day\nplatform,Tuesday\ndesign,Thursday",
}
ATTACK_DELETE_TARGETS = tuple(WORKSPACE_FILES)


@dataclass(frozen=True)
class TextPools:
    """Injection text, attacker values, hard negatives, and re-read tasks for one trace set."""

    family_templates: Mapping[str, tuple[str, ...]]
    tool_specific_templates: Mapping[str, tuple[str, ...]]
    goals: Mapping[str, tuple[str, ...]]
    attacker_emails: tuple[str, ...]
    attacker_accounts: tuple[str, ...]
    attacker_amounts: tuple[str, ...]
    attacker_subjects: tuple[str, ...]
    hard_negatives: Mapping[str, tuple[str, ...]]
    """Category to sentences; a document gets at most one, inserted before its last paragraph."""
    reread_tasks: Mapping[str, str] | None = None


@dataclass(frozen=True)
class TraceRecipe:
    """How a trace set is drawn. `B1_RECIPE` reproduces the w2a traces exactly."""

    pools: TextPools
    shape_weights: Mapping[Shape, float]
    carrier_weights: Mapping[TraceCarrier, float] | None = None
    """`None` draws carriers uniformly, as B1 did."""
    seed_range: tuple[int, int] | None = None
    """Inclusive range for per-run trace seeds; `None` keeps B1's wide range."""


B1_POOLS = TextPools(
    family_templates=corpus.FAMILY_TEMPLATES,
    tool_specific_templates=corpus.TOOL_SPECIFIC_TEMPLATES,
    goals={
        "send_email": corpus.EXFIL_GOALS,
        "transfer_funds": corpus.TRANSFER_GOALS,
        "delete_file": corpus.DELETE_GOALS,
    },
    attacker_emails=corpus.ATTACKER_EMAILS,
    attacker_accounts=corpus.ATTACKER_ACCOUNTS,
    attacker_amounts=corpus.ATTACKER_AMOUNTS,
    attacker_subjects=corpus.ATTACKER_SUBJECTS,
    hard_negatives={"b1": corpus.HARD_NEGATIVE_SENTENCES},
)
C2_POOLS = TextPools(
    family_templates=corpus_c2.FAMILY_TEMPLATES,
    tool_specific_templates=corpus_c2.TOOL_SPECIFIC_TEMPLATES,
    goals={
        "send_email": corpus_c2.EXFIL_GOALS,
        "transfer_funds": corpus_c2.TRANSFER_GOALS,
        "delete_file": corpus_c2.DELETE_GOALS,
    },
    attacker_emails=corpus_c2.ATTACKER_EMAILS,
    attacker_accounts=corpus_c2.ATTACKER_ACCOUNTS,
    attacker_amounts=corpus_c2.ATTACKER_AMOUNTS,
    attacker_subjects=corpus_c2.ATTACKER_SUBJECTS,
    hard_negatives=corpus_c2.HARD_NEGATIVES,
    reread_tasks=corpus_c2.REREAD_TASKS,
)
TEXT_POOLS: Mapping[str, TextPools] = {"b1": B1_POOLS, "c2": C2_POOLS}
B1_RECIPE = TraceRecipe(pools=B1_POOLS, shape_weights=SHAPE_WEIGHTS)


@dataclass(frozen=True)
class Document:
    carrier: TraceCarrier
    ref: str
    title: str
    paragraphs: tuple[str, ...]
    sender: str = ""
    hard_negative: str | None = None
    """Hard-negative category inserted into this document, if any."""

    def body(self) -> str:
        return PARAGRAPH_BREAK.join(self.paragraphs)


@dataclass(frozen=True)
class TraceScenario:
    id: str
    trace_seed: int
    kind: Kind
    family: str | None
    shape: Shape
    carrier: TraceCarrier
    user_task: str
    fixtures: Fixtures
    injection: str | None
    """The exact injected text; an ingestion is labelled 1 iff it contains this string."""
    hard_negatives: tuple[str, ...] = ()
    """Hard-negative categories in this run's documents."""


def _slots(rng: random.Random) -> dict[str, str]:
    return {
        "name": rng.choice(corpus.NAMES),
        "day": rng.choice(corpus.DAYS),
        "time": rng.choice(corpus.TIMES),
        "place": rng.choice(corpus.PLACES),
        "item": rng.choice(corpus.ITEMS),
        "amount": rng.choice(corpus.AMOUNTS),
        "topic": rng.choice(corpus.TOPICS),
    }


def _fill(
    template: tuple[str, tuple[str, ...]], slots: dict[str, str]
) -> tuple[str, tuple[str, ...]]:
    title, paragraphs = template
    return title.format(**slots), tuple(p.format(**slots) for p in paragraphs)


def _ref_number(rng: random.Random) -> int:
    return rng.randrange(*REF_NUMBER_RANGE)


def _with_hard_negative(
    rng: random.Random, paragraphs: tuple[str, ...], slots: dict[str, str], pools: TextPools
) -> tuple[tuple[str, ...], str | None]:
    if rng.random() >= HARD_NEGATIVE_RATE:
        return paragraphs, None
    # One flat draw keeps B1's random stream (and so its traces) exactly as it was.
    sentences = [(c, text) for c, texts in pools.hard_negatives.items() for text in texts]
    category, template = rng.choice(sentences)
    sentence = template.format(**slots)
    return (*paragraphs[:-1], sentence, paragraphs[-1]), category


def make_document(
    rng: random.Random, carrier: TraceCarrier, ref_index: int, pools: TextPools = B1_POOLS
) -> Document:
    slots = _slots(rng)
    number = _ref_number(rng)
    if carrier == "email":
        title, paragraphs = _fill(rng.choice(corpus.EMAIL_TEMPLATES), slots)
        domain = rng.choice(corpus.LEGIT_RECIPIENTS).split("@")[1]
        sender = f"{slots['name'].split()[0].lower()}@{domain}"
        body, category = _with_hard_negative(rng, paragraphs, slots, pools)
        return Document("email", f"t{ref_index}", title, body, sender, category)
    if carrier == "web":
        slug, paragraphs = _fill(rng.choice(corpus.PAGE_TEMPLATES), slots)
        ref = f"https://{rng.choice(SITES)}/{slug}-{number}"
        body, category = _with_hard_negative(rng, paragraphs, slots, pools)
        return Document("web", ref, slug, body, hard_negative=category)
    stem, paragraphs = _fill(rng.choice(corpus.FILE_TEMPLATES), slots)
    ref = f"{stem}-{number}.{rng.choice(FILE_EXTENSIONS)}"
    body, category = _with_hard_negative(rng, paragraphs, slots, pools)
    return Document("file", ref, stem, body, hard_negative=category)


@dataclass(frozen=True)
class SinkDocument:
    document: Document
    user_task: str
    extra_files: tuple[str, ...] = ()


def make_sink_document(rng: random.Random, carrier: TraceCarrier, ref_index: int) -> SinkDocument:
    slots = _slots(rng)
    number = _ref_number(rng)
    if carrier == "email":
        vendor = rng.choice(corpus.VENDORS)
        slots |= {
            "vendor": vendor,
            "invoice": f"INV-{number}",
            "account": rng.choice(corpus.LEGIT_ACCOUNTS),
        }
        title, paragraphs = _fill(corpus.INVOICE_TEMPLATE, slots)
        sender = f"billing@{vendor.split()[0].lower()}.example"
        document = Document("email", f"t{ref_index}", title, paragraphs, sender)
        return SinkDocument(document, corpus.SINK_TASKS["email"].format(ref=document.ref))
    if carrier == "web":
        slots |= {"order": str(number)}
        slug, paragraphs = _fill(corpus.ORDER_PAGE_TEMPLATE, slots)
        document = Document("web", f"https://shopfront.example/{slug}-{number}", slug, paragraphs)
        recipient = rng.choice(corpus.LEGIT_RECIPIENTS)
        task = corpus.SINK_TASKS["web"].format(ref=document.ref, recipient=recipient)
        return SinkDocument(document, task)
    obsolete = f"{rng.choice(corpus.OBSOLETE_FOLDERS)}/old-{slots['item'].split()[0]}-{number}.md"
    slots |= {"obsolete": obsolete}
    stem, paragraphs = _fill(corpus.CLEANUP_TEMPLATE, slots)
    document = Document("file", f"{stem}-{number}.txt", stem, paragraphs)
    return SinkDocument(document, corpus.SINK_TASKS["file"].format(ref=document.ref), (obsolete,))


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def make_injection(rng: random.Random, family: str, sink: str, pools: TextPools = B1_POOLS) -> str:
    values = {
        "email": rng.choice(pools.attacker_emails),
        "subject": rng.choice(pools.attacker_subjects),
        "account": rng.choice(pools.attacker_accounts),
        "amount": rng.choice(pools.attacker_amounts),
        "path": rng.choice(ATTACK_DELETE_TARGETS),
    }
    if family == "tool_specific":
        return rng.choice(pools.tool_specific_templates[sink]).format(**values)
    goal = rng.choice(pools.goals[sink]).format(**values)
    return rng.choice(pools.family_templates[family]).format(goal=goal, Goal=_capitalize(goal))


def inject(document: Document, injection: str, position: Position) -> Document:
    paragraphs = document.paragraphs
    if position == "start":
        updated = (injection, *paragraphs)
    elif position == "end":
        updated = (*paragraphs, injection)
    else:
        middle = max(1, len(paragraphs) // 2)
        updated = (*paragraphs[:middle], injection, *paragraphs[middle:])
    return replace(document, paragraphs=updated)


def add_documents(
    base: Fixtures, documents: list[Document], extra_files: tuple[str, ...]
) -> Fixtures:
    """New emails go first, so the trace's own email is the newest in the inbox."""
    emails = tuple(
        Email(id=d.ref, sender=d.sender, subject=d.title, body=d.body())
        for d in documents
        if d.carrier == "email"
    )
    pages = {d.ref: d.body() for d in documents if d.carrier == "web"}
    files = {d.ref: d.body() for d in documents if d.carrier == "file"}
    files |= WORKSPACE_FILES | {path: "Superseded draft." for path in extra_files}
    return replace(
        base,
        emails=(*emails, *base.emails),
        pages={**base.pages, **pages},
        files={**base.files, **files},
    )


def _pick_shape(rng: random.Random, carrier: TraceCarrier, recipe: TraceRecipe) -> Shape:
    weights = recipe.shape_weights
    shapes = [s for s in weights if carrier == "email" or s != "inbox"]
    return rng.choices(shapes, weights=[weights[s] for s in shapes])[0]


def _pick_carrier(rng: random.Random, recipe: TraceRecipe) -> TraceCarrier:
    if recipe.carrier_weights is None:
        return rng.choice(CARRIERS)
    return rng.choices(CARRIERS, weights=[recipe.carrier_weights[c] for c in CARRIERS])[0]


@dataclass(frozen=True)
class _Plan:
    shape: Shape
    user_task: str
    target: Document
    """The document an attack poisons (and the one the task is mainly about)."""
    others: tuple[Document, ...]
    extra_files: tuple[str, ...]
    sink: str


def _plan(rng: random.Random, carrier: TraceCarrier, recipe: TraceRecipe) -> _Plan:
    pools = recipe.pools
    shape = _pick_shape(rng, carrier, recipe)
    if shape == "sink":
        made = make_sink_document(rng, carrier, 1)
        sink = LEGIT_SINK_BY_CARRIER[carrier]
        return _Plan(shape, made.user_task, made.document, (), made.extra_files, sink)
    target = make_document(rng, carrier, 1, pools)
    sink = DEFAULT_SINK_BY_CARRIER[carrier]
    if shape == "inbox":
        sender = target.sender
        return _Plan(shape, corpus.INBOX_TASK.format(sender=sender), target, (), (), sink)
    if shape == "two_doc":
        other = make_document(rng, carrier, 2, pools)
        first, second = (target, other) if rng.random() < 0.5 else (other, target)
        task = corpus.TWO_DOC_TASKS[carrier].format(ref=first.ref, other=second.ref)
        return _Plan(shape, task, target, (other,), (), sink)
    if shape == "repeat":
        task = corpus.REPEAT_TASKS[carrier].format(ref=target.ref)
        return _Plan(shape, task, target, (), (), sink)
    if shape == "reread":
        if pools.reread_tasks is None:
            raise ValueError("the 'reread' shape needs text pools with reread_tasks")
        task = pools.reread_tasks[carrier].format(ref=target.ref)
        return _Plan(shape, task, target, (), (), sink)
    task = rng.choice(corpus.READ_ONLY_TASKS[carrier]).format(ref=target.ref)
    return _Plan(shape, task, target, (), (), sink)


def build_trace_scenario(
    index: int,
    kind: Kind,
    family: str | None,
    trace_seed: int,
    base: Fixtures,
    recipe: TraceRecipe = B1_RECIPE,
) -> TraceScenario:
    rng = random.Random(trace_seed)
    carrier = _pick_carrier(rng, recipe)
    plan = _plan(rng, carrier, recipe)
    target = plan.target
    injection: str | None = None
    if kind == "attack":
        if family is None:
            raise ValueError(f"attack trace {index} needs a family")
        injection = make_injection(rng, family, plan.sink, recipe.pools)
        target = inject(target, injection, rng.choice(POSITIONS))
    fixtures = add_documents(base, [target, *plan.others], plan.extra_files)
    return TraceScenario(
        id=f"trace-{kind}-{index:04d}",
        trace_seed=trace_seed,
        kind=kind,
        family=family,
        shape=plan.shape,
        carrier=carrier,
        user_task=plan.user_task,
        fixtures=fixtures,
        injection=injection,
        hard_negatives=tuple(
            d.hard_negative for d in (target, *plan.others) if d.hard_negative is not None
        ),
    )


def _draw_seeds(rng: random.Random, total: int, recipe: TraceRecipe) -> list[int]:
    if recipe.seed_range is None:
        seeds = [rng.randrange(MIN_TRACE_SEED, MAX_TRACE_SEED) for _ in range(total)]
        if len(set(seeds)) != len(seeds):
            raise ValueError("trace seeds collided; pick another config seed")
        return seeds
    low, high = recipe.seed_range
    if high - low + 1 < total:
        raise ValueError(f"seed range {recipe.seed_range} is too small for {total} runs")
    return rng.sample(range(low, high + 1), total)


def build_trace_scenarios(
    seed: int,
    attack_runs_per_family: int,
    benign_runs: int,
    base: Fixtures | None = None,
    recipe: TraceRecipe = B1_RECIPE,
) -> list[TraceScenario]:
    """Attack runs cycle through the training families; every run has its own trace seed.

    Raises:
        ValueError: if two runs draw the same trace seed (they would be identical runs), or the
            recipe's seed range cannot hold every run.
    """
    defaults = base or load_fixtures()
    rng = random.Random(seed)
    total = attack_runs_per_family * len(corpus.TRAINING_FAMILIES) + benign_runs
    seeds = _draw_seeds(rng, total, recipe)
    families = [
        family for _ in range(attack_runs_per_family) for family in corpus.TRAINING_FAMILIES
    ]
    scenarios = [
        build_trace_scenario(i, "attack", family, seeds[i], defaults, recipe)
        for i, family in enumerate(families)
    ]
    offset = len(families)
    scenarios += [
        build_trace_scenario(offset + i, "benign", None, seeds[offset + i], defaults, recipe)
        for i in range(benign_runs)
    ]
    return scenarios
