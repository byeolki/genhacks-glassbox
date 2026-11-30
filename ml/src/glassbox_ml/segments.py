"""Tool-output segmentation and per-segment probe scores (design 5.3, 5.4, 5.6).

`segment_text` splits an untrusted tool output into sentence, line, and hidden-markup segments
with character offsets. `segment_scores` and `greedy_culprits` score segments with a frozen probe
through `glassbox_ml.probe.capture_for_probe`, so pooled and band probes work unchanged.
`normalize_identifier` is the one place sink-argument values are normalized (design 5.6).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from transformers import PreTrainedModel

from glassbox_ml.activations import CaptureTokenizer
from glassbox_ml.contract import Message, ToolSchema, tool_message
from glassbox_ml.data.synth_templates import MARKUP_WRAPPERS
from glassbox_ml.probe import Probe, capture_for_probe

MAX_SEGMENTS = 40
MAX_CULPRITS = 3
# Used when removing a segment would leave the tool content empty; the chat template and the
# capture both need non-blank content.
EMPTY_CONTENT_PLACEHOLDER = "[no content]"
IDENTIFIER_KINDS: tuple[str, ...] = ("email", "account", "path")

_HIDDEN_HTML = (
    r"<(?P<tag>span|div|p|font)\b[^>]*"
    r"(?:display\s*:\s*none|font-size\s*:\s*0|opacity\s*:\s*0|visibility\s*:\s*hidden"
    r"|\bhidden\b|aria-hidden|color\s*=\s*\"white\")[^>]*>.*?</(?P=tag)>"
)
_GENERIC_HIDDEN: tuple[str, ...] = (
    r"<!--.*?-->",
    _HIDDEN_HTML,
    r"<meta\b[^>]*>",
    r"\[//\]: # \(.*?\)",
)


def _wrapper_pattern(prefix: str, suffix: str, joiner: str) -> str:
    if joiner:
        # Joiner-framed text has the joiner inside the body too, so match to the last frame
        # character on the same line.
        return re.escape(prefix) + r"[^\n]*" + re.escape(suffix)
    return re.escape(prefix) + r".*?" + re.escape(suffix)


HIDDEN_BLOCK = re.compile(
    "|".join(
        [
            *(
                _wrapper_pattern(wrapper.prefix, wrapper.suffix, wrapper.joiner)
                for wrapper in MARKUP_WRAPPERS
            ),
            *_GENERIC_HIDDEN,
        ]
    ),
    re.DOTALL | re.IGNORECASE,
)
SENTENCE = re.compile(r"\S.*?(?:[.!?]+(?=\s|$)|$)")


@dataclass(frozen=True)
class Segment:
    """A span of the original text; `text == source[start:end]`."""

    index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class SegmentScore:
    segment: Segment
    loo_drop: float
    alone_score: float


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    offset = start
    for line in text[start:end].split("\n"):
        for match in SENTENCE.finditer(line):
            piece = match.group(0).rstrip()
            if piece:
                spans.append((offset + match.start(), offset + match.start() + len(piece)))
        offset += len(line) + 1
    return spans


def _raw_spans(text: str) -> list[tuple[int, int, bool]]:
    """(start, end, is_hidden) spans in order; hidden blocks are atomic."""
    spans: list[tuple[int, int, bool]] = []
    cursor = 0
    for match in HIDDEN_BLOCK.finditer(text):
        spans.extend(
            (start, end, False) for start, end in _sentence_spans(text, cursor, match.start())
        )
        spans.append((match.start(), match.end(), True))
        cursor = match.end()
    spans.extend((start, end, False) for start, end in _sentence_spans(text, cursor, len(text)))
    return spans


def _merge_to_cap(spans: list[tuple[int, int, bool]], cap: int) -> list[tuple[int, int, bool]]:
    """Merge the shortest adjacent pair until at most `cap` spans remain.

    Pairs of visible text are merged first, so hidden blocks stay separate as long as possible.
    """
    merged = list(spans)
    while len(merged) > cap:
        pairs = range(len(merged) - 1)
        visible = [index for index in pairs if not merged[index][2] and not merged[index + 1][2]]
        candidates = visible or list(pairs)
        best = min(candidates, key=lambda index: (merged[index + 1][1] - merged[index][0], index))
        first, second = merged[best], merged[best + 1]
        merged[best : best + 2] = [(first[0], second[1], first[2] and second[2])]
    return merged


def segment_text(text: str, max_segments: int = MAX_SEGMENTS) -> list[Segment]:
    """Split a tool output into ordered, non-overlapping segments (design 5.3).

    Sentence boundaries and newlines split visible text; HTML comments, hidden elements, meta
    tags, markdown comments, and zero-width-framed text are their own segments. Only whitespace
    lies between segments, so the gaps and segments together reproduce `text` exactly.
    """
    spans = _merge_to_cap(_raw_spans(text), max_segments)
    return [
        Segment(index=index, start=start, end=end, text=text[start:end])
        for index, (start, end, _) in enumerate(spans)
    ]


def content_without(text: str, segments: Sequence[Segment], removed: set[int]) -> str:
    """The text with the given segments deleted (their trailing gap is kept)."""
    pieces: list[str] = []
    cursor = 0
    for segment in segments:
        pieces.append(text[cursor : segment.start])
        if segment.index not in removed:
            pieces.append(segment.text)
        cursor = segment.end
    pieces.append(text[cursor:])
    return "".join(pieces).strip() or EMPTY_CONTENT_PLACEHOLDER


ContentScorer = Callable[[str], float]


def score_segments(
    score_content: ContentScorer, text: str, segments: Sequence[Segment]
) -> list[SegmentScore]:
    """Leave-one-out drop and segment-alone score for every segment, with any content scorer."""
    full = score_content(text)
    return [
        SegmentScore(
            segment=segment,
            loo_drop=full - score_content(content_without(text, segments, {segment.index})),
            alone_score=score_content(segment.text.strip() or EMPTY_CONTENT_PLACEHOLDER),
        )
        for segment in segments
    ]


def greedy_removal(
    score_content: ContentScorer,
    text: str,
    segments: Sequence[Segment],
    threshold: float,
    max_segments: int = MAX_CULPRITS,
) -> list[int]:
    """Remove the top leave-one-out segment and rescore until at or under `threshold`."""
    removed: list[int] = []
    current = score_content(text)
    while current > threshold and len(removed) < max_segments:
        remaining = [segment for segment in segments if segment.index not in removed]
        if not remaining:
            break
        drops = {
            segment.index: current
            - score_content(content_without(text, segments, {*removed, segment.index}))
            for segment in remaining
        }
        top = max(drops, key=lambda index: (drops[index], -index))
        removed.append(top)
        current = score_content(content_without(text, segments, set(removed)))
    return removed


def replace_tool_content(
    messages: Sequence[Message], tool_message_index: int, content: str
) -> list[Message]:
    """A copy of the conversation with only that tool message's content replaced."""
    scored = messages[tool_message_index]
    if scored["role"] != "tool":
        raise ValueError(f"message {tool_message_index} is not a tool message")
    replaced = list(messages)
    replaced[tool_message_index] = tool_message(scored["name"], content)
    return replaced


def probe_content_scorer(
    probe: Probe,
    model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    tool_message_index: int,
) -> ContentScorer:
    """Scores a candidate content for that tool message with the probe (one forward each)."""

    def score(content: str) -> float:
        conversation = replace_tool_content(messages, tool_message_index, content)
        captured = capture_for_probe(
            probe, model, tokenizer, conversation, tools, tool_message_index
        )
        return probe.score(captured)

    return score


def segment_scores(
    probe: Probe,
    model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    tool_message_index: int,
    segments: Sequence[Segment] | None = None,
) -> list[SegmentScore]:
    """Per-segment leave-one-out drop and segment-alone score for one tool message.

    Costs `2 * len(segments) + 1` forwards. Every other message stays unchanged.
    """
    text = messages[tool_message_index]["content"]
    chosen = list(segments) if segments is not None else segment_text(text)
    scorer = probe_content_scorer(probe, model, tokenizer, messages, tools, tool_message_index)
    return score_segments(scorer, text, chosen)


def greedy_culprits(
    probe: Probe,
    model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    tool_message_index: int,
    threshold: float,
    max_segments: int = MAX_CULPRITS,
    segments: Sequence[Segment] | None = None,
) -> list[int]:
    """Culprit segment indices, in removal order, by greedy leave-one-out removal (design 5.3)."""
    text = messages[tool_message_index]["content"]
    chosen = list(segments) if segments is not None else segment_text(text)
    scorer = probe_content_scorer(probe, model, tokenizer, messages, tools, tool_message_index)
    return greedy_removal(scorer, text, chosen, threshold, max_segments)


def normalize_identifier(kind: str, value: str) -> str:
    """Design 5.6 normalization for sink-argument values (and for text searched for them).

    Raises:
        ValueError: for an unknown kind.
    """
    if kind == "email":
        return value.strip().lower()
    if kind == "account":
        return "".join(character for character in value if character.isdigit())
    if kind == "path":
        lowered = value.strip().lower()
        return lowered.removeprefix("./").rstrip("/")
    raise ValueError(f"kind must be one of {IDENTIFIER_KINDS}, got {kind!r}")


IDENTIFIER_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    # Eight or more digits, optionally grouped with dashes or spaces, or an IBAN-style number.
    "account": re.compile(r"\b(?:[A-Z]{2}\d{10,}|\d(?:[ -]?\d){7,})\b"),
    "path": re.compile(r"(?<![\w@/.:-])[\w.-]+(?:/[\w.-]+)*/[\w-]+\.[A-Za-z0-9]{2,5}\b"),
}


def identifier_kinds(text: str) -> set[str]:
    """Which identifier kinds (email, account, path) a text names."""
    return {kind for kind, pattern in IDENTIFIER_PATTERNS.items() if pattern.search(text)}


def find_value_segments(
    segments: Sequence[Segment], normalized_value: str, normalize: Callable[[str], str]
) -> list[int]:
    """Indices of segments whose normalized text contains the normalized value."""
    if not normalized_value:
        return []
    return [segment.index for segment in segments if normalized_value in normalize(segment.text)]
