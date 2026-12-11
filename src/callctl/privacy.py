"""What never reaches disk, and what can be kept out on request.

Card numbers and US Social Security numbers are always redacted from transcripts and
tool-call records before they are written. Phone numbers and email addresses are
redacted when an agent opts in (privacy.redact in agent.yaml). Tools still receive the
real values: redaction is about the local record, not the business's own systems.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

ALWAYS = ("card", "ssn")
OPTIONAL = ("phone", "email")

# 13-19 digits with optional single spaces or dashes between them.
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PHONE = re.compile(r"(?:\+\d{1,3}[ .-]?)?\(?\b\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b")


def luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _card(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group())
    # Only numbers that pass the card checksum: order and job numbers stay readable.
    return "[card]" if luhn(digits) else m.group()


def redact(text: str, kinds: Iterable[str] = ALWAYS) -> str:
    kinds = set(kinds) | set(ALWAYS)
    text = _CARD.sub(_card, text)
    text = _SSN.sub("[ssn]", text)
    if "email" in kinds:
        text = _EMAIL.sub("[email]", text)
    if "phone" in kinds:
        text = _PHONE.sub("[phone]", text)
    return text


def redact_obj(obj: Any, kinds: Iterable[str] = ALWAYS) -> Any:
    """Redact every string inside a tool call's arguments or result."""
    kinds = tuple(kinds)
    if isinstance(obj, str):
        return redact(obj, kinds)
    if isinstance(obj, dict):
        return {k: redact_obj(v, kinds) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [redact_obj(v, kinds) for v in obj]
    return obj
