"""Group transcript fragments into turns.

The Live API sends transcript deltas with no item id and no end-of-turn event. Splitting
on a pause breaks a caller who spells a name ("T ... H ... A ... O") into pieces, which
then reach graders and the simulated caller as separate turns. Here a turn ends only
when the other side speaks, or when the log is flushed at the end of the call.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from callctl.store import now


@dataclass
class Turn:
    role: str  # "caller" or "agent"
    text: str = ""
    start_ms: int | None = None
    end_ms: int | None = None
    at: str = field(default_factory=now)  # wall clock when the turn began


Sink = Callable[[Turn], None]


class TurnLog:
    """Feed it deltas as they arrive; it emits whole turns to `sink`."""

    def __init__(self, sink: Sink) -> None:
        self._sink = sink
        self._open: Turn | None = None
        self.turns: list[Turn] = []

    def add(self, role: str, delta: str, start_ms: int | None, end_ms: int | None) -> None:
        if not delta:
            return
        if self._open and self._open.role != role:
            self._close()
        if self._open is None:
            self._open = Turn(role=role, start_ms=start_ms)
        # Deltas carry their own spacing; append them exactly as received.
        self._open.text += delta
        if end_ms is not None:
            self._open.end_ms = end_ms
        if self._open.start_ms is None:
            self._open.start_ms = start_ms

    @property
    def speaking(self) -> str | None:
        """Who holds the open turn, if anyone."""
        return self._open.role if self._open else None

    def open_text(self) -> str:
        return self._open.text.strip() if self._open else ""

    def flush(self) -> None:
        if self._open:
            self._close()

    def _close(self) -> None:
        turn, self._open = self._open, None
        assert turn is not None
        turn.text = turn.text.strip()
        if turn.text:
            self.turns.append(turn)
            self._sink(turn)

    def reply_gaps_ms(self) -> list[int]:
        """Agent reply gaps on the session's audio timeline (not delta arrival time, which
        comes in bursts): from the end of each caller turn to the start of the next
        agent turn."""
        gaps = []
        for prev, cur in zip(self.turns, self.turns[1:], strict=False):
            if (
                prev.role == "caller"
                and cur.role == "agent"
                and prev.end_ms is not None
                and cur.start_ms is not None
            ):
                gaps.append(max(cur.start_ms - prev.end_ms, 0))
        return gaps
