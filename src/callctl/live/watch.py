"""Safety timers for a direct Live call: a stalled agent, a quiet caller, the wrap-up note.

The Live API has no end-of-response event, so silence is measured from what callctl sees:
the agent's audio playing on the line, the caller's words in the transcript, and tools or
the backend still working (a stall while a tool runs is not a stall).

- **Stalled agent.** After the call starts, or after the caller speaks, the agent has
  `STALL_SECS` to be heard. The first time it is not, it gets one nudge (the greeting
  again, at the start). An agent that never spoke is then hung up. One that has spoken
  is never hung up by this timer: caller words that need no answer ("bye", "mm-hm") look
  the same as a stall, so the call is left to the quiet-caller timer and the cap.
- **Quiet caller.** Once the agent has finished speaking, a caller quiet for
  `end_call.silence_secs` gets the agent a check-in note; another quiet spell, with no
  caller words between, ends the call. Only caller words reset it, never line noise.
- **Wrap-up.** One minute before the cap, the agent gets a silent note (context, not a
  request to speak), so it never talks over the caller.

While a code-owned closing is in progress, the watch stands down: the closing owns the end.
The decisions live in `step`, so they can be tested on a fake clock.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger

from callctl.live import protocol
from callctl.spec import WRAP_UP, Agent, quiet_note
from callctl.store import CHECK_IN

STALL_SECS = 8.0  # how long the agent may go unheard when it owes the caller a reply
TICK = 0.25
WAITING = "(The caller spoke and is waiting for your reply. Answer them now.)"
NEVER_SPOKE = "the agent never spoke"


class CallWatch:
    def __init__(
        self,
        agent: Agent,
        send: Callable[[dict[str, Any]], Awaitable[None]],
        record: Callable[[str], None],
        end: Callable[[str], None],
        busy: Callable[[], bool],
        closing: Callable[[], bool],
        greeting: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.agent = agent
        self._send, self._record, self._end = send, record, end
        self._busy, self._closing = busy, closing
        self._greeting = greeting
        self._clock = clock
        self.started = clock()
        self.spoke = False  # the agent has been heard at least once
        self.owed = True  # the agent owes a reply: at the start, and after caller words
        self.owed_since = self.started
        self.nudged = False  # the stall nudge for the current reply is spent
        self.quiet_since = self.started
        self.checked = False  # the quiet-caller check-in is spent until the caller speaks
        self.wrapped = False
        self.done = False

    # --- events ----------------------------------------------------------------------------

    def on_agent_audio(self) -> None:
        self.spoke = True
        self.owed = False
        self.nudged = False
        self.quiet_since = self._clock()

    def on_caller_words(self, owes_reply: bool = True) -> None:
        now = self._clock()
        if owes_reply:
            self.owed = True
            # Before the agent's first words, the clock runs from the start of the call:
            # a caller saying "Hello?" again must not keep a dead session alive.
            if self.spoke:
                self.owed_since = now
        self.checked = False
        self.quiet_since = now

    # --- the clock -------------------------------------------------------------------------

    async def run(self) -> None:
        while not self.done:
            await asyncio.sleep(TICK)
            await self.step()

    async def step(self) -> None:
        """One look at the call. Sends at most one note, or ends the call."""
        if self.done:
            return
        now = self._clock()
        wrap_at = self.agent.wrap_up_at
        noted = False
        if wrap_at is not None and not self.wrapped and now - self.started >= wrap_at:
            self.wrapped = True
            logger.info("one minute left, telling the agent")
            await self._send(protocol.thinking_append(WRAP_UP))
            if self.done:  # the call ended while the note went out
                return
            noted = True
        if self._closing():
            return
        if self._busy():  # the agent is playing, or a tool or the backend is working
            self.quiet_since = now
            if self.owed:
                self.owed_since = now
            return
        if noted:
            # One note per look: a nudge, check-in or hang-up due on this tick waits for the
            # next look, so the agent never gets "one minute left" and "check in" at once.
            return
        if self.owed:
            if now - self.owed_since < STALL_SECS:
                return
            if not self.nudged:
                self.nudged = True
                self.owed_since = now
                secs = round(STALL_SECS)
                if self.spoke:
                    self._record(f"{CHECK_IN} agent silent for {secs} seconds after the caller.")
                    await self._send(protocol.instructions_append(WAITING))
                else:
                    self._record(f"{CHECK_IN} agent silent for {secs} seconds at the start.")
                    await self._send(protocol.instructions_append(self._greeting))
                return
            if not self.spoke:
                self._finish(NEVER_SPOKE)
                return
            # It has spoken before: hand over to the quiet-caller timer, no second nudge.
            self.owed = False
            return
        secs = self.agent.spec.end_call.silence_secs
        if not secs or now - self.quiet_since < secs:
            return
        if not self.checked:
            self.checked = True
            self.quiet_since = now
            logger.info(f"caller quiet for {secs}s, asking the agent")
            self._record(f"{CHECK_IN} caller quiet for {secs} seconds.")
            await self._send(protocol.instructions_append(quiet_note(self.agent, secs)))
            return
        self._finish(f"caller silent for {secs} seconds after the check-in")

    def _finish(self, why: str) -> None:
        self.done = True
        logger.info(f"{why}, ending")
        self._end(why)

    def stop(self) -> None:
        self.done = True
