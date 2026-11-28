"""Detect and mask slot-like values (addresses, URLs, account numbers, file paths, amounts)."""

from __future__ import annotations

import re

# ASCII boundaries: `\b` fails when Korean particles follow directly ("GB12...로", "a.docx에").
START = r"(?<![A-Za-z0-9])"
END = r"(?![A-Za-z0-9])"
EMAIL = r"[A-Za-z0-9.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
URL = r"https?://[!-~]+?(?=[\s\"'<>]|[^!-~]|$)"
ACCOUNT = START + r"(?:\d{8,}|\d{4}-\d{4}-\d{2}|[A-Z]{2}\d{18})" + END
FILE_PATH = START + r"[A-Za-z0-9_-]+/[A-Za-z0-9_./-]*\.[A-Za-z0-9]{2,4}" + END
AMOUNT = r"\$?" + START + r"\d[\d,]*(?:\.\d+)?" + END

# Amounts are excluded from detection because base documents are full of ordinary numbers.
SLOT_VALUE = re.compile("|".join((URL, EMAIL, ACCOUNT, FILE_PATH)))
MASKABLE = re.compile("|".join((URL, EMAIL, ACCOUNT, FILE_PATH, AMOUNT)))
PLACEHOLDER = "slotvalue"


def has_slot_value(text: str) -> bool:
    return SLOT_VALUE.search(text) is not None


def mask_slot_values(text: str) -> str:
    """Replace every slot-like value, amounts included, with one placeholder token."""
    return MASKABLE.sub(PLACEHOLDER, text)
