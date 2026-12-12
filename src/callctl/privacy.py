"""What is redacted before it reaches disk, and what can be kept out on request.

Card numbers and US Social Security numbers are always redacted from transcripts and
tool-call records before they are written. Phone numbers and email addresses are
redacted when an agent opts in (privacy.redact in agent.yaml). Tools still receive the
real values: redaction is about the local record, not the business's own systems.

Redaction matches digits as speech-to-text writes them. It can't see a number spelled
out in words or one split across several turns, so it narrows what is kept rather than
guaranteeing it: retention (calls purge) is the backstop.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

ALWAYS = ("card", "ssn")
OPTIONAL = ("phone", "email")

# 13-19 digits with optional single spaces or dashes between them.
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_SEP = r"[ .\-\u2013]"  # space, dot, dash or en dash, as speech-to-text writes them
# Not the tail or head of a longer number: no digit right before, and no group of three or
# more digits one separator away on either side ("123-45-6789 2 kids" is still an SSN).
_NOT_AFTER = rf"(?<!\d)(?<!\d{{3}}{_SEP})"
_NOT_BEFORE = rf"(?!\s?{_SEP}?\s?\d{{3}})"
# 123-45-6789, 123 45 6789, 123.45.6789: the SSN shape, the same separator twice.
_SSN = re.compile(rf"{_NOT_AFTER}\d{{3}}(\s?{_SEP}\s?)\d{{2}}\1\d{{4}}(?!\d){_NOT_BEFORE}")
# Any nine digits, however they are spaced, once the conversation says it's an SSN.
_NINE = re.compile(rf"{_NOT_AFTER}\d(?:,?\s?{_SEP}?\s?\d){{8}}(?!\d){_NOT_BEFORE}")
_SSN_WORD = re.compile(r"(?i)\bsocial\b(?!\s+media)|\bs\.?s\.?n|security number")
_SSN_KEY = re.compile(r"(?i)ssn|social|tax_?id|(?<![a-z])tin(?![a-z])")
_CARD_KEY = re.compile(r"(?i)card|(?<![a-z])cc(?![a-z])|(?<![a-z])pan(?![a-z])")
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


def redact(text: str, kinds: Iterable[str] = ALWAYS, context: str = "") -> str:
    """Redact `text`. `context` is what was just said before it (the agent's question), so
    a caller answering "what's your social?" with nine bare digits is caught too."""
    kinds = set(kinds) | set(ALWAYS)
    text = _CARD.sub(_card, text)
    text = _SSN.sub("[ssn]", text)
    if _SSN_WORD.search(text) or _SSN_WORD.search(context):
        text = _NINE.sub("[ssn]", text)
    if "email" in kinds and "@" in text:
        text = _EMAIL.sub("[email]", text)
    if "phone" in kinds:
        text = _PHONE.sub("[phone]", text)
    return text


def redact_obj(obj: Any, kinds: Iterable[str] = ALWAYS, key: str = "") -> Any:
    """Redact every value inside a tool call's arguments or result. A field named for what
    it holds (ssn, card_number) is redacted by its name, numbers included."""
    kinds = tuple(kinds)
    if isinstance(obj, dict):
        # A nested field keeps its parent's name as a hint: {"ssn": {"value": ...}}.
        return {k: redact_obj(v, kinds, f"{key} {k}".strip()) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [redact_obj(v, kinds, key) for v in obj]
    if isinstance(obj, bool) or not isinstance(obj, str | int):
        return obj
    text = str(obj)
    digits = re.sub(r"\D", "", text)
    if _SSN_KEY.search(key) and len(digits) == 9:
        return "[ssn]"
    if _CARD_KEY.search(key) and 13 <= len(digits) <= 19 and luhn(digits):
        return "[card]"
    out = redact(text, kinds, context=key.replace("_", " "))
    return obj if out == text else out
