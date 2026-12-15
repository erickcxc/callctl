"""The code-owned ending on the direct GPT-Live path.

A voice model asked to hang up by calling a tool often doesn't: it says goodbye and the
line stays open. Here the platform decides when the call is over, and only on settled
facts: a turn is judged once the agent has stopped talking, and any caller words cancel
whatever that turn had started.

- Outcome recorded, then the conversation goes quiet: the platform says the closing
  line and hangs up once it has played. If the caller is still talking, it waits.
- The agent finished a turn with a goodbye and the outcome is recorded: that goodbye is
  the closing. Hang up once it has played.
- The agent finished a turn with a goodbye or a "one moment" and nothing is recorded:
  nudge the backend (at most twice per call). A goodbye that still stands, with nothing
  recorded and no tool running, ends the call on the fallback line. A "one moment" never
  ends a call.
- A line plays from an audio clip when one exists (`session.output_audio.fixture.play`),
  so the words are exact. If the clip is not accepted, the agent is cued to read the line
  instead, and cued again through commentary if it does not.

Every ending records what actually happened: a line read is checked against the words
the agent said, and a clip counts as played only when the server reports it played.
"""

from __future__ import annotations

import asyncio
import base64
import re
import time
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

from loguru import logger

from callctl.live import clips, protocol
from callctl.live.session import LiveSession
from callctl.spec import CLIP_RATE, Agent, ClosingSpec, load_clip

SETTLE = 0.8  # no new agent words this long: the agent's turn is finished
CUE_DELAY = 4.0  # outcome recorded: this long with nobody talking before the closing
RETRY_AFTER = 3.0  # no agent words this long after a cue: cue again through commentary
NEVER_STARTED = 8.0  # a cued line that has not started by now is given up on
STARTED_BOUND = 10.0  # a cued line that started is given this long to finish
LINE_QUIET = 1.5  # no new agent words this long: a cued line is done
NUDGE_AFTER = 2.5  # a settled goodbye with nothing recorded this long after: nudge
MAX_NUDGES = 2
WRAP_UP_BOUND = 10.0  # a standing goodbye, still nothing recorded: end on the fallback
AUDIO_GRACE = 10.0  # queued agent audio holds the closing back at most this long
BUSY_MAX = 50.0  # the longest the wrap-up waits on a running tool (tools cap at 45 s)
FIXTURE_ACCEPT = 2.0  # a clip not accepted this fast falls back to a cue
FIXTURE_MARGIN = 3.0  # fixture.played never comes on cancel or failure: always time out
READ_MATCH = 0.8  # share of the line's words the agent must say for it to count as read

# Reasons written to the trace: what happened, never what was hoped.
CLOSING_SPOKEN = "closing spoken"
CLOSING_NOT_READ = "closing cued, not read"
CLOSING_NEVER_STARTED = "closing never started"
CLOSING_INTERRUPTED = "closing interrupted by the caller"
CLIP_UNCONFIRMED = "closing clip sent, playback unconfirmed"
AGENT_GOODBYE = "agent said goodbye"
WRAP_UP_NOTHING = "wrap-up: nothing recorded"
WRAP_UP_LATE = "wrap-up: recorded during the fallback"
# Every ending the closing decides. A call ended with one of these was closed on purpose
# by the business side, not caught by a safety net (the call cap or the silence limit).
ENDINGS = frozenset(
    {
        CLOSING_SPOKEN,
        CLOSING_NOT_READ,
        CLOSING_NEVER_STARTED,
        CLOSING_INTERRUPTED,
        CLIP_UNCONFIRMED,
        AGENT_GOODBYE,
        WRAP_UP_NOTHING,
        WRAP_UP_LATE,
    }
)

_WORD = re.compile(r"[a-z0-9']+")
_SENTENCES = re.compile(r"(?<=[.!?])\s+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def was_read(line: str, spoken: str) -> bool:
    """The agent said (nearly) every word of the line."""
    want = words(line)
    have = set(words(spoken))
    return bool(want) and sum(w in have for w in want) / len(want) >= READ_MATCH


def clip_secs(pcm: bytes) -> float:
    return len(pcm) / 2 / CLIP_RATE


class Closer:
    def __init__(
        self,
        agent: Agent,
        spec: ClosingSpec,
        session: LiveSession,
        outcome_recorded: Callable[[], bool],
        tools_busy: Callable[[], bool],
        nudge: Callable[[], Awaitable[bool]],
        play_out: Callable[[], Awaitable[None]],
        agent_playing: Callable[[], bool],
        end: Callable[[str], None],
    ) -> None:
        self.spec = spec
        self.session = session
        self._outcome_recorded = outcome_recorded
        self._tools_busy = tools_busy
        self._nudge = nudge
        self._play_out_fn = play_out
        self._agent_playing = agent_playing
        self._end = end
        self._goodbye = re.compile(spec.goodbye, re.IGNORECASE)
        self._hold = re.compile(spec.hold, re.IGNORECASE)
        # A clip of the agent's own, else one rendered for this exact line and voice
        # (`callctl agents clips`), else none: the agent is cued to read the line.
        model = agent.spec.realtime.model or protocol.DEFAULT_MODEL
        voice = agent.spec.realtime.voice
        self.clips = {
            name: load_clip(agent.path, own)
            if own
            else (clips.cached(agent.path, model, voice, line) if line else None)
            for name, own, line in (
                ("outcome", spec.outcome_audio, spec.outcome),
                ("fallback", spec.fallback_audio, spec.fallback),
            )
        }
        self.stopped = False
        self.closing = False  # the closing is decided: start no other path
        self.played_out = False  # the closing already waited for playback
        self.agent_turn = ""  # the agent's words since the caller last spoke
        self.agent_log = ""  # everything the agent said, across turns (for checking a cue)
        self.goodbye_stands = False  # the agent's finished turn ends on a goodbye
        self.nudges = 0
        self._last_agent = 0.0
        self._last_caller = 0.0
        self._words = asyncio.Event()
        self._interrupted = False
        self._fixture_id = ""
        self._accepted = asyncio.Event()
        self._played = asyncio.Event()
        self._fixture_failed = False
        self.tasks: set[asyncio.Task] = set()
        self._settle_task: asyncio.Task | None = None
        self._nudge_task: asyncio.Task | None = None
        self._deadline_task: asyncio.Task | None = None
        self._outcome_task: asyncio.Task | None = None

    # --- task bookkeeping ----------------------------------------------------------------

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task | None:
        if self.stopped:
            coro.close()
            return None
        task = asyncio.ensure_future(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    @staticmethod
    def _live(task: asyncio.Task | None) -> bool:
        return task is not None and not task.done()

    @staticmethod
    def _cancel(task: asyncio.Task | None) -> None:
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def stop(self) -> None:
        """The call is over: cancel everything, and start nothing new from here on."""
        self.stopped = True
        for t in list(self.tasks):
            self._cancel(t)

    # --- signals from the call -----------------------------------------------------------

    def on_agent_words(self, turn_text: str) -> None:
        """Called with the agent's open turn each time it grows."""
        if self.stopped:
            return
        if turn_text.startswith(self.agent_turn):
            new = turn_text[len(self.agent_turn) :]
        else:
            new = turn_text
        if not self.agent_turn and self.agent_log:
            new = " " + new  # a new turn: keep words of different turns apart
        self.agent_log += new
        self.agent_turn = turn_text
        self._last_agent = time.monotonic()
        self._words.set()
        self.goodbye_stands = False  # judged again once the turn settles
        self._cancel(self._settle_task)
        self._settle_task = self._spawn(self._settle())

    def on_caller_words(self) -> None:
        """The caller spoke: whatever the agent's last turn started no longer stands."""
        if self.stopped:
            return
        self._last_caller = time.monotonic()
        self.agent_turn = ""
        self.goodbye_stands = False
        if self.closing:
            return  # a closing under way finishes: the caller answering it must not stop it
        self._cancel(self._settle_task)
        self._cancel(self._nudge_task)
        self._cancel(self._deadline_task)

    def on_barge_in(self) -> None:
        """The caller cut into the agent's audio (it was cleared from the line)."""
        if self.closing:
            self._interrupted = True

    def on_tool_done(self) -> None:
        """A backend tool call finished; close if it recorded the outcome."""
        if self.stopped or self.closing or not self._outcome_recorded():
            return
        if self.goodbye_stands:  # the nudge got it recorded after the agent's goodbye
            self._close_on_goodbye()
        elif self.spec.outcome and not self._live(self._outcome_task):
            self._outcome_task = self._spawn(self._close_after_outcome())

    def on_fixture_playing(self, event: dict[str, Any]) -> None:
        if event.get("client_event_id") in (None, self._fixture_id):
            self._accepted.set()

    def on_fixture_played(self, event: dict[str, Any]) -> None:
        if event.get("client_event_id") in (None, self._fixture_id):
            self._played.set()

    def on_error(self, error: dict[str, Any]) -> None:
        if self._fixture_id and error.get("client_event_id") == self._fixture_id:
            self._fixture_failed = True
            self._accepted.set()  # wake the wait; it reads the failure

    # --- judging a finished turn ---------------------------------------------------------

    def _ends_on(self, rx: re.Pattern[str], text: str) -> bool:
        """The turn ends on this kind of line: in its last two sentences, and not with a
        question (a goodbye followed by "what's the address?" is not a goodbye)."""
        text = text.strip()
        if not text or text.endswith("?"):
            return False
        tail = " ".join(_SENTENCES.split(text)[-2:])
        return bool(rx.search(tail))

    async def _settle(self) -> None:
        await asyncio.sleep(SETTLE)
        if self.closing:
            return
        turn = self.agent_turn
        if self._ends_on(self._goodbye, turn):
            self.goodbye_stands = True
            if self._outcome_recorded():
                self._close_on_goodbye()
                return
            self._arm_nudge()
            if not self._live(self._deadline_task):
                self._deadline_task = self._spawn(self._wrap_up_deadline())
        elif self._ends_on(self._hold, turn):
            self._arm_nudge()  # a "one moment" only nudges; it never ends the call

    def _arm_nudge(self) -> None:
        if self.nudges < MAX_NUDGES and not self._live(self._nudge_task):
            self._nudge_task = self._spawn(self._wrap_up_nudge())

    # --- paths ---------------------------------------------------------------------------

    def _close_on_goodbye(self) -> None:
        self.closing = True
        self._cancel(self._outcome_task)
        self._cancel(self._deadline_task)
        self._spawn(self._hang_up_after_goodbye())

    async def _hang_up_after_goodbye(self) -> None:
        await self._play_out()
        self._end(AGENT_GOODBYE)

    async def _close_after_outcome(self) -> None:
        # Wait for a real lull: nobody talking for CUE_DELAY and no agent audio queued.
        # A caller still asking holds the closing back; a goodbye in the lull closes it.
        # However long the conversation runs, the line is never cued over it: it waits
        # for a lull, and a goodbye from the agent before then closes the call instead.
        recorded_at = time.monotonic()
        while True:
            quiet = time.monotonic() - max(self._last_agent, self._last_caller, recorded_at)
            # Queued audio counts only for a while: a lost Twilio mark must not hold the
            # closing back forever.
            playing = self._agent_playing() and quiet < CUE_DELAY + AUDIO_GRACE
            if quiet >= CUE_DELAY and not playing:
                break
            await asyncio.sleep(0.1)
        if self.closing or self.stopped:
            return
        self.closing = True
        assert self.spec.outcome
        self._end(await self.say(self.spec.outcome, self.clips["outcome"]))

    async def _wrap_up_nudge(self) -> None:
        await asyncio.sleep(NUDGE_AFTER)
        if self.closing or self._outcome_recorded() or self.nudges >= MAX_NUDGES:
            return
        if await self._nudge():
            self.nudges += 1
            logger.info(
                f"wrap-up nudge {self.nudges}: turn ended on goodbye or hold, nothing recorded"
            )

    async def _wrap_up_deadline(self) -> None:
        await asyncio.sleep(WRAP_UP_BOUND)
        waited = time.monotonic()
        while self._tools_busy() and time.monotonic() - waited < BUSY_MAX:
            await asyncio.sleep(0.25)  # a tool still running may be the outcome
        if self.closing or self._outcome_recorded() or not self.goodbye_stands:
            if self.goodbye_stands and self._outcome_recorded() and not self.closing:
                self._close_on_goodbye()
            return
        self.closing = True
        if self.spec.fallback:
            reason = await self.say(self.spec.fallback, self.clips["fallback"])
            logger.info(f"fallback line: {reason}")
        else:
            await self._play_out()
        self._end(WRAP_UP_LATE if self._outcome_recorded() else WRAP_UP_NOTHING)

    # --- saying a line -------------------------------------------------------------------

    async def _play_out(self) -> None:
        await self._play_out_fn()
        self.played_out = True

    async def say(self, text: str, clip: bytes | None) -> str:
        """Say one line and wait until it has played. Returns what happened."""
        self._interrupted = False
        if clip is not None:
            reason = await self._play_clip(clip)
            if reason is not None:
                return reason
            logger.warning("closing clip not accepted; cueing the line instead")
        reason = await self._cue(text)
        return CLOSING_INTERRUPTED if self._interrupted else reason

    async def _play_clip(self, clip: bytes) -> str | None:
        self._fixture_id = protocol.event_id("fx")
        self._accepted.clear()
        self._played.clear()
        self._fixture_failed = False
        await self.session.send(
            {
                "type": "session.output_audio.fixture.play",
                "event_id": self._fixture_id,
                "audio": base64.b64encode(clip).decode(),
            }
        )
        try:
            await asyncio.wait_for(self._accepted.wait(), FIXTURE_ACCEPT)
        except TimeoutError:
            return None
        if self._fixture_failed:
            return None
        try:
            await asyncio.wait_for(self._played.wait(), clip_secs(clip) + FIXTURE_MARGIN)
            played = True
        except TimeoutError:
            played = False
        await self._play_out()  # fixture.played is the server's mixer, not the caller's ear
        return CLOSING_SPOKEN if played else CLIP_UNCONFIRMED

    async def _cue(self, text: str) -> str:
        cued_at = time.monotonic()
        base = len(self.agent_log)
        self._words.clear()
        await self.session.send(protocol.instructions_append(protocol.say_exactly(text)))
        retried = False
        if not await self._words_within(RETRY_AFTER):
            # The cue alone is often not spoken: commentary is the documented lever.
            await self.session.send(protocol.commentary_append(text))
            retried = True
            if not await self._words_within(NEVER_STARTED - (time.monotonic() - cued_at)):
                return CLOSING_NEVER_STARTED
        await self._until_quiet()
        if not was_read(text, self.agent_log[base:]) and not retried:
            # It spoke, but not the line (for example "anything else?"): one more try.
            base = len(self.agent_log)
            self._words.clear()
            await self.session.send(protocol.commentary_append(text))
            if await self._words_within(RETRY_AFTER):
                await self._until_quiet()
        spoken = self.agent_log[base:]
        await self._play_out()
        return CLOSING_SPOKEN if was_read(text, spoken) else CLOSING_NOT_READ

    async def _until_quiet(self) -> None:
        started = time.monotonic()
        while time.monotonic() - started < STARTED_BOUND:
            await asyncio.sleep(0.1)
            if time.monotonic() - self._last_agent >= LINE_QUIET:
                return

    async def _words_within(self, secs: float) -> bool:
        try:
            await asyncio.wait_for(self._words.wait(), max(0.0, secs))
            return True
        except TimeoutError:
            return False
