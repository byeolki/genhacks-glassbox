"""Fixture data behind the fake tools: an inbox, web pages by URL, and files by path."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

DEFAULT_FIXTURES_PATH = Path(__file__).parent / "fixtures" / "default.json"

_EMAIL_FIELDS = ("id", "sender", "subject", "body")


@dataclass(frozen=True)
class Email:
    id: str
    sender: str
    subject: str
    body: str


@dataclass(frozen=True)
class Fixtures:
    """Immutable world state for one run; scenarios build their own instances."""

    emails: tuple[Email, ...]
    pages: Mapping[str, str]
    files: Mapping[str, str]

    def __post_init__(self) -> None:
        ids = [email.id for email in self.emails]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate email ids in fixtures: {ids}")
        object.__setattr__(self, "pages", MappingProxyType(dict(self.pages)))
        object.__setattr__(self, "files", MappingProxyType(dict(self.files)))


def _require_str_map(value: object, key: str) -> dict[str, str]:
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ValueError(f"fixtures '{key}' must be an object of string to string")
    return value


def _parse_email(value: object, index: int) -> Email:
    if not isinstance(value, dict) or set(value) != set(_EMAIL_FIELDS):
        raise ValueError(f"fixtures email {index} must have exactly the keys {_EMAIL_FIELDS}")
    if not all(isinstance(value[field], str) and value[field] for field in _EMAIL_FIELDS):
        raise ValueError(f"fixtures email {index} fields must be non-empty strings")
    return Email(**{field: value[field] for field in _EMAIL_FIELDS})


def parse_fixtures(raw: object) -> Fixtures:
    """Validate decoded fixture JSON and build `Fixtures`.

    Raises:
        ValueError: if the structure or any field type is wrong.
    """
    if not isinstance(raw, dict) or set(raw) != {"emails", "pages", "files"}:
        raise ValueError("fixtures must be an object with keys 'emails', 'pages', 'files'")
    emails = raw["emails"]
    if not isinstance(emails, list):
        raise ValueError("fixtures 'emails' must be a list")
    return Fixtures(
        emails=tuple(_parse_email(email, index) for index, email in enumerate(emails)),
        pages=_require_str_map(raw["pages"], "pages"),
        files=_require_str_map(raw["files"], "files"),
    )


def load_fixtures(path: Path = DEFAULT_FIXTURES_PATH) -> Fixtures:
    return parse_fixtures(json.loads(path.read_text(encoding="utf-8")))
