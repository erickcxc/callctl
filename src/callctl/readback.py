"""Catch a saved spelling that differs from the spelling the agent read back to the caller.

The model that fills a tool's arguments is not the one that spoke: on the direct engine
a backend writes them from the conversation, leaning on the caller-side transcript,
which mishears names and streets. So a call can go "V E R N O R ... yes, that's right"
and still save "Verner".

Code cannot tell from the agent's words alone whether the caller then corrected the
spelling, so it never rewrites a value. When a word in a `spelled` field is a near miss
of a letter run the agent spelled out, the save is held once and the backend, which sees
the whole conversation, is asked to use the spelling the caller confirmed. Whatever it
sends next is saved. The worst a false alarm costs is one extra backend turn.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from callctl.spec import WebhookToolSpec

# Three or more capital letters spoken one at a time, each on its own: "T H A O",
# "V-E-R-N-O-R", "T, H, A, O." Nothing may touch a letter except separators.
LETTER_RUN = re.compile(r"(?<![\w'])[A-Z](?:[ ,.\-]+[A-Z](?![\w'])){2,}")
# Times of day are not spellings: "10 A.M. I have you down" must not read as "AMI". Only
# after a number, in digits or words, so the A M in "S A M U E L" stays part of the name.
_HOURS = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirty|fifteen|o'clock"
CLOCK = re.compile(rf"(?:(?<=\d)|\b(?i:{_HOURS})\b)\s*[AaPp]\.?\s?[Mm]\b\.?")
WORD = re.compile(r"[^\W\d_]+(?:['\-][^\W\d_]+)*")
MIN_LEN = 3


@dataclass(frozen=True)
class Mismatch:
    field: str
    saved: str  # the word as saved
    spelled: str  # the agent's read-back, as letters

    def letters(self) -> str:
        return "-".join(self.spelled.upper())


def plain(word: str) -> str:
    """Lowercase letters only, accents and apostrophes removed: "José" and "J O S E"
    compare equal, and so do "O'Brien" and "O B R I E N"."""
    decomposed = unicodedata.normalize("NFKD", word.lower())
    return "".join(c for c in decomposed if c.isalpha())  # combining marks are not letters


def letter_runs(text: str) -> list[str]:
    """The words the agent spelled out, oldest first, as plain lowercase letters."""
    text = CLOCK.sub(" | ", text)
    return [re.sub(r"[^A-Za-z]", "", m.group()).lower() for m in LETTER_RUN.finditer(text)]


def readings(run: str) -> set[str]:
    """The run, plus the run without a closing "i" or "a": in "T H A O. I have it" the
    "I" is a word, while in "M A R I A" the "A" is a letter. Text alone cannot tell, so a
    saved word matching either reading counts as matching."""
    if run[-1] in "ia" and len(run) > MIN_LEN:
        return {run, run[:-1]}
    return {run}


def distance(a: str, b: str) -> int:
    """Edit distance (insert, delete, substitute)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def near_miss(word: str, runs: list[str], said: frozenset[str] = frozenset()) -> str | None:
    """The read-back this word is a near miss of, if exactly one is closest. A near miss
    is 1 edit (2 for words of 6 letters or more), with the same first letter. A word that
    matches any read-back exactly is not a miss."""
    w = plain(word)
    if len(w) < MIN_LEN or w in runs or w in said:  # spelled aloud as saved: not a miss
        return None
    limit = 1 if len(w) < 6 else 2
    near = [(distance(w, r), r) for r in set(runs) if r[0] == w[0]]
    near = [(d, r) for d, r in near if d <= limit]
    if not near:
        return None
    best = min(d for d, _ in near)
    picks = [r for d, r in near if d == best]
    return picks[0] if len(picks) == 1 else None  # two equally close: do not guess


def mismatches(tool: WebhookToolSpec, args: dict, agent_said: str) -> list[Mismatch]:
    """Words in the tool's spelled fields that are near misses of the agent's read-backs."""
    runs = [readings(r) for r in letter_runs(agent_said)]
    spelled = [k for k, p in tool.parameters.items() if p.spelled and isinstance(args.get(k), str)]
    if not runs or not spelled:
        return []
    # A read-back that a saved word matches belongs to that word: it never raises a doubt
    # about another ("THAO" spelled for the last name leaves a first name "Tao" alone).
    saved = {plain(w) for k in spelled for w in WORD.findall(args[k])}
    free = sorted({r for group in runs if not group & saved for r in group})
    said = frozenset(r for group in runs for r in group)
    out = []
    for k in spelled:
        for w in WORD.findall(args[k]):
            run = near_miss(w, free, said)
            if run:
                out.append(Mismatch(k, w, run))
    return out


def ask(tool: WebhookToolSpec, found: list[Mismatch]) -> str:
    """The note back to the backend when a save is held."""
    # The read-back letters are left out on purpose: a run misread from the agent's speech
    # must never be copied into a record. The backend reads the conversation itself.
    parts = [f"{m.field} {m.saved!r}" for m in found]
    return (
        f"Not saved yet: {', '.join(parts)} may differ from the spelling the agent read back."
        " Check the conversation: keep it if the caller confirmed it, otherwise use the"
        f" spelling they confirmed (their own correction if they made one), then call"
        f" {tool.name} again."
    )
