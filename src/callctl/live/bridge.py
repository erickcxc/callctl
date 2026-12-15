"""A Twilio media stream wired straight to a GPT-Live session.

Both sides carry 8 kHz mu-law, so caller audio is forwarded as received and agent audio
is played back as received. callctl keeps the parts the API leaves to the client:

- Playback tracking. GPT-Live has no end-of-speech event, so every chunk of agent audio
  is followed by a Twilio `mark`; Twilio echoes a mark once that audio has played.
- Barge-in. There is no server event to drop queued audio. When the caller is heard
  while agent audio is still queued, Twilio is told to `clear` it.
- The turn log, split only on speaker change, with audio-timeline timestamps.
- The call cap, and a record of how and why the call ended.

- Tools, run on the backend model GPT-Live delegates to (see tools.py).
- With `end_call.closing`, the code-owned ending (see closing.py).

The safety timers build on this (see `watch.py`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from typing import Any

from loguru import logger

from callctl.live import protocol
from callctl.live.closing import Closer
from callctl.live.session import LiveError, LiveSession
from callctl.live.tools import DEFAULT_BACKEND, LiveTools
from callctl.live.turns import Turn, TurnLog
from callctl.live.watch import CallWatch
from callctl.spec import Agent, SpecError
from callctl.store import PLATFORM_HANGUP, Store
from callctl.tools import ToolConfigError, build_tools

DEFAULT_MODEL = protocol.DEFAULT_MODEL
AGENT_ENDED = "agent ended the call"
TRANSFERRED = "transferred to a person"
PLAYOUT_QUIET = 0.7  # no new agent audio for this long: the last words are done
# Endings that are not the platform closing the line. Everything else is recorded with
# the platform hang-up prefix; graders credit only the closing's own reasons
# (closing.ENDINGS) to the agent, never a safety net.
CALL_ENDINGS = {"caller hung up", TRANSFERRED, AGENT_ENDED}
GREET_NOW = "(The call has connected. Greet the caller now.)"
PCMU_RATE = 8000  # bytes of 8 kHz mu-law audio per second
PLAYBACK_GRACE = 5.0  # how long past the audio's length a missing mark is believed
BARGE_SLACK = 0.5  # audio streamed in real time ends just as it is sent: allow for that
PLAYOUT_TIMEOUT = 10.0  # longest wait for the agent's last words to finish playing


AGENT_TURN_GAP_MS = 1500  # a pause this long in the agent's speech starts a new turn

# Calls running in this process, by run id. A turn is saved only when the other side
# speaks (see turns.py), so the simulated caller reads the agent's open turn here: the
# words a phone caller has already heard.
_OPEN_TURNS: dict[str, TurnLog] = {}


def open_turn(run_id: str) -> tuple[str, str] | None:
    """The current, not yet saved turn of a running call: (role, text), or None."""
    log = _OPEN_TURNS.get(run_id)
    if log is None or log.speaking is None:
        return None
    return log.speaking, log.open_text()


class TwilioLine:
    """The Twilio side of one call: send agent audio, track what has played."""

    def __init__(self, ws: Any, stream_sid: str, end_call=None) -> None:
        self.ws = ws
        self.stream_sid = stream_sid
        self._end_call = end_call  # async () -> bool: carrier-side hang-up, phone only
        self._sent = 0  # marks sent
        self._played = 0  # marks echoed back by Twilio
        self._drained = asyncio.Event()
        self._drained.set()
        self.closed = False

    @property
    def playing(self) -> bool:
        """Agent audio has been sent that the caller has not heard yet."""
        return self._played < self._sent

    async def _send(self, msg: dict[str, Any]) -> None:
        if self.closed:
            return
        try:
            await self.ws.send_text(json.dumps(msg))
        except Exception as e:
            logger.debug(f"twilio send failed: {e}")
            self.closed = True

    async def play(self, payload_b64: str) -> None:
        self._sent += 1
        self._drained.clear()
        await self._send(
            {"event": "media", "streamSid": self.stream_sid, "media": {"payload": payload_b64}}
        )
        await self._send(
            {"event": "mark", "streamSid": self.stream_sid, "mark": {"name": f"a{self._sent}"}}
        )

    def marked(self, name: str) -> None:
        try:
            n = int(name.removeprefix("a"))
        except ValueError:
            return
        self._played = max(self._played, n)
        if not self.playing:
            self._drained.set()

    def gone(self) -> None:
        """The caller left: nothing queued will ever play, so nothing waits for it."""
        self._played = self._sent
        self._drained.set()

    async def clear(self) -> None:
        """Drop agent audio Twilio has queued but not played."""
        await self._send({"event": "clear", "streamSid": self.stream_sid})
        self._played = self._sent
        self._drained.set()

    async def wait_played(self, timeout: float) -> bool:
        """Wait until every chunk sent so far has played. False on timeout."""
        try:
            await asyncio.wait_for(self._drained.wait(), timeout)
            return True
        except TimeoutError:
            return False

    async def hang_up(self, carrier: bool = True) -> None:
        """Close the media stream; with <Connect><Stream> and nothing after it in the
        TwiML, Twilio then ends the call. With carrier=True, also end it through Twilio's
        API in case the stream is half open. Never after a transfer: the same call now
        rings a person, and ending it would drop them."""
        if self.closed:
            return
        self.closed = True
        with contextlib.suppress(Exception):
            await self.ws.close()
        if carrier and self._end_call:
            with contextlib.suppress(Exception):
                await self._end_call()


class LiveCall:
    """One phone or simulated call on the direct GPT-Live path."""

    def __init__(
        self,
        agent: Agent,
        line: TwilioLine,
        store: Store,
        channel: str,
        caller: str | None = None,
        carrier: list[str] | None = None,
        session: LiveSession | None = None,
        do_transfer=None,
    ) -> None:
        # This runner delivers mid-call notes, so the agent's instructions say they come.
        self.agent = agent.model_copy(update={"runs_direct": True})
        self.do_transfer = do_transfer
        self.line = line
        self.store = store
        self.channel = channel
        self.caller = caller
        self.carrier = carrier or []
        self.session = session or LiveSession()
        self.model = agent.spec.realtime.model or DEFAULT_MODEL
        self.run_id = ""
        self.turns = TurnLog(self._save_turn)
        self.ended_by: str | None = None  # why the call ended, for the trace
        # Every agent turn, " | " between them. Only the read-back check reads it, so the
        # spacing it adds (" " before a run-on sentence) never reaches the turn log.
        self.agent_said = ""
        self._agent_turn_open = False
        self._agent_last_ms: float | None = None
        self._done = asyncio.Event()
        self._agent_spoke = asyncio.Event()
        self._audio_until = 0.0  # when the agent audio sent so far should finish playing
        self.tools: LiveTools | None = None
        self.closer: Closer | None = None
        self.watch: CallWatch | None = None
        self._mcp_clients: list = []

    def config(self) -> dict[str, Any]:
        rt = self.agent.spec.realtime
        delegation = None
        if self.tools and self.tools.schemas:
            # The backend records; it does not talk. Its recording rules come from the
            # agent file; the voice prompt follows only as background.
            delegation = self.tools.delegation(
                self.agent.recorder_instruction(caller=self.caller), rt.backend_reasoning
            )
        return protocol.session_config(
            model=self.model,
            instructions=self.agent.system_instruction(with_greeting=True, caller=self.caller),
            voice=rt.voice,
            delegation=delegation,
        )

    def fingerprint(self) -> str:
        """Hash of what defines this agent's behaviour (model, voice, prompt and settings),
        not of the rendered instructions, which carry the clock and the caller's number
        and so differ on every call."""
        return protocol.fingerprint(
            {
                "engine": "direct",
                "model": self.model,
                "backend": self.backend_model,
                "prompt": self.agent.prompt_text,
                "spec": self.agent.spec.model_dump(mode="json"),
            }
        )

    @property
    def backend_model(self) -> str:
        return self.agent.spec.realtime.backend_model or DEFAULT_BACKEND

    def _save_turn(self, turn: Turn) -> None:
        self.store.add_turn(self.run_id, turn.role, turn.text, at=turn.at)

    def end(self, why: str) -> None:
        """Ask the call to end; the first reason given is the one recorded."""
        if self.ended_by is None:
            self.ended_by = why
        if self.tools:
            self.tools.ending = True
        if self.watch:
            self.watch.stop()  # no nudge or check-in during the play-out after an ending
        self._done.set()

    # --- Live events -------------------------------------------------------------------

    async def _on_audio(self, event: dict[str, Any]) -> None:
        delta = event.get("delta")
        if delta:
            self._agent_spoke.set()
            # Any agent audio counts as heard. The tail of a reply cut off by a barge-in
            # counts too: telling it from a fast answer by timing hung up healthy calls, so
            # a caller left waiting after a tail is caught by the quiet-caller timer instead.
            if self.watch:
                self.watch.on_agent_audio()
            now = time.monotonic()
            secs = len(delta) * 3 / 4 / PCMU_RATE  # base64 length to bytes to seconds
            self._audio_until = max(now, self._audio_until) + secs
            await self.line.play(delta)

    async def _on_caller_words(self, event: dict[str, Any]) -> None:
        # The caller is talking. Anything of the agent's still queued is stale: drop it,
        # as a person would stop mid-sentence.
        # Cut off: the agent's audio could still be playing, not just unconfirmed by a mark.
        barged_in = self.line.playing and time.monotonic() < self._audio_until + BARGE_SLACK
        if self.line.playing:
            await self.line.clear()
            self._audio_until = time.monotonic()  # the dropped audio will never play
            if self.closer:
                self.closer.on_barge_in()
        self.turns.add("caller", event.get("delta", ""), event.get("start_ms"), event.get("end_ms"))
        # Caller words end the agent's turn only if they began after the agent's last
        # words: a late transcript or an "mm-hm" over a spelling must not split it.
        start = event.get("start_ms")
        late = (
            isinstance(start, (int, float))
            and self._agent_last_ms is not None
            and start < self._agent_last_ms
        )
        if event.get("delta") and not late:
            self._agent_turn_open = False
        if event.get("delta") and self.watch:
            # Words that ended before the agent's last words were already answered, unless
            # they cut the agent off: then the reply they interrupted never finished. Timing
            # is approximate, so words that overlap the agent's last ones still owe a reply.
            end = event.get("end_ms")
            answered = (
                isinstance(end, (int, float))
                and self._agent_last_ms is not None
                and end <= self._agent_last_ms
            )
            # Words after the agent's standing goodbye ("Bye!") need no answer either,
            # unless they cut it off ("Wait, one more thing").
            after_goodbye = bool(self.closer and self.closer.goodbye_stands)
            self.watch.on_caller_words(owes_reply=barged_in or not (after_goodbye or answered))
        if self.closer and event.get("delta"):
            self.closer.on_caller_words()

    def _on_agent_words(self, event: dict[str, Any]) -> None:
        self.turns.add("agent", event.get("delta", ""), event.get("start_ms"), event.get("end_ms"))
        delta = event.get("delta") or ""
        start, end = event.get("start_ms"), event.get("end_ms")
        # Keep the agent's turns apart, so "...T H A O" then "Is that right?" never reads
        # as one letter run. There is no end-of-turn event: a turn ends when the caller
        # speaks, or after a pause in the agent's speech.
        if (
            isinstance(start, (int, float))
            and self._agent_last_ms is not None
            and start - self._agent_last_ms > AGENT_TURN_GAP_MS
        ):
            self._agent_turn_open = False
        if delta and not self._agent_turn_open:
            self.agent_said += " | "
            self._agent_turn_open = True
        elif re.match(r"[A-Z][a-z]", delta) and re.search(r"\w$", self.agent_said):
            self.agent_said += " "  # a new sentence with no space before it
        self.agent_said += delta
        if isinstance(end, (int, float)):
            self._agent_last_ms = end
        if self.closer and event.get("delta"):
            self.closer.on_agent_words(self.turns.open_text())

    def _on_closed(self, event: dict[str, Any]) -> None:
        self.end(f"session closed: {event.get('reason', 'unknown')}")

    # --- Twilio events -----------------------------------------------------------------

    async def _pump_caller(self) -> None:
        """Read the Twilio stream until the call is torn down. Caller audio is forwarded
        only while the call is live; marks and `stop` are handled to the very end, so the
        wait for the agent's last words sees playback finish or the caller leave."""
        try:
            while True:
                raw = await self.line.ws.receive_text()
                msg = json.loads(raw)
                kind = msg.get("event")
                if kind == "media":
                    payload = msg.get("media", {}).get("payload")
                    if payload and not self._done.is_set():
                        # Already base64 mu-law at 8 kHz: forward without re-encoding.
                        await self.session.send(
                            {"type": "session.input_audio.append", "audio": payload}
                        )
                elif kind == "mark":
                    self.line.marked(msg.get("mark", {}).get("name", ""))
                elif kind == "stop":
                    self._caller_left()
                    return
        except asyncio.CancelledError:
            raise
        except Exception as e:  # the socket closed under us
            logger.debug(f"twilio stream ended: {e}")
            self._caller_left()

    def _caller_left(self) -> None:
        """The caller is gone: end the call, and stop waiting for audio nobody will hear."""
        self.end(TRANSFERRED if self._transferred() else "caller hung up")
        self.line.gone()

    async def _cap(self) -> None:
        await asyncio.sleep(self.agent.spec.end_call.max_duration_secs)
        self.end("call cap reached")

    # --- the call ----------------------------------------------------------------------

    async def run(self) -> str:
        """Run the call to the end. Whatever fails, the session is closed, the run is
        ended with a reason, and the caller is not left on an open line."""
        try:
            return await self._run()
        finally:
            _OPEN_TURNS.pop(self.run_id, None)  # even if the cleanup below raised

    async def _run(self) -> str:
        agent = self.agent
        self.run_id = self.store.start_run(
            agent.spec.name,
            self.channel,
            redact=tuple(agent.spec.privacy.redact),
            flags=agent.spec.flags,
        )
        self.store.set_run_config(self.run_id, self.fingerprint())
        logger.info(f"run {self.run_id} started (direct live): agent={agent.spec.name}")

        s = self.session
        s.on("session.output_audio.delta", self._on_audio)
        s.on("session.input_transcript.delta", self._on_caller_words)
        s.on("session.output_transcript.delta", self._on_agent_words)
        s.on("session.closed", self._on_closed)

        status = "completed"
        started_at: float | None = None
        tasks: list[asyncio.Task] = []
        _OPEN_TURNS[self.run_id] = self.turns
        try:
            try:
                schemas, self._mcp_clients = await build_tools(
                    agent,
                    self.store,
                    self.run_id,
                    self.channel,
                    self.do_transfer,
                    self.caller,
                    agent_said=lambda: self.agent_said,
                    backend_turn=lambda: self.tools.responses if self.tools else 0,
                )
            except (ToolConfigError, OSError) as e:
                status = "error"
                self.end(f"tools: {e}")
                raise LiveError(f"tools: {e}") from e
            if schemas:
                self.tools = LiveTools(
                    s,
                    schemas,
                    self.store,
                    self.run_id,
                    self.backend_model,
                    on_end_call=lambda: self.end(AGENT_ENDED),
                    on_backend_failed=lambda: self.end("backend error"),
                    on_tool_done=lambda: self.closer.on_tool_done() if self.closer else None,
                )
                s.on("response.event", self.tools.on_response_event)
                tools = self.tools

                async def _on_error(event: dict[str, Any]) -> None:
                    await tools.on_error(event.get("error") or event)

                s.on("error", _on_error)
            closing = agent.spec.end_call.closing
            if closing:
                try:
                    self.closer = Closer(
                        agent,
                        closing,
                        s,
                        outcome_recorded=self._outcome_recorded,
                        tools_busy=lambda: bool(self.tools and self.tools.busy),
                        nudge=self.tools.nudge if self.tools else _no_nudge,
                        play_out=self._play_out,
                        agent_playing=lambda: self.line.playing,
                        end=self.end,
                    )
                except (SpecError, OSError) as e:
                    status = "error"
                    self.end(f"closing: {e}")
                    raise LiveError(f"closing: {e}") from e
                closer = self.closer
                s.on("session.output_audio.fixture.playing", closer.on_fixture_playing)
                s.on("session.output_audio.fixture.played", closer.on_fixture_played)
                s.on("error", lambda e: closer.on_error(e.get("error") or e))
            try:
                await s.start(self.config())
            except LiveError as e:
                status = "error"
                self.end(f"could not connect: {e}")
                raise
            started_at = time.monotonic()
            self.store.add_usage(self.run_id, model=self.model, kind="session")
            for line in self.carrier:
                self.store.add_usage(self.run_id, model=line, kind="carrier")
            # Greet first: it starts the session timeline, and a caller who hears silence
            # after "hello" hangs up. The greeting itself is in the instructions.
            await s.send(protocol.instructions_append(GREET_NOW))
            self.watch = CallWatch(
                agent,
                send=s.send,
                record=lambda text: self.store.add_turn(self.run_id, "system", text),
                end=self.end,
                busy=self._busy,
                closing=lambda: bool(self.closer and self.closer.closing),
                greeting=GREET_NOW,
            )
            tasks = [
                asyncio.create_task(self._pump_caller()),
                asyncio.create_task(self._cap()),
                asyncio.create_task(self._watch_session()),
                asyncio.create_task(self.watch.run()),
            ]
            await self._done.wait()
            played = bool(self.closer and self.closer.played_out)
            if (
                self.ended_by
                and not self.ended_by.startswith("caller")
                and not s.lost
                and not played
            ):
                # Let the agent's last words play out. The caller pump is still running,
                # so Twilio's mark echoes arrive and this returns as soon as they do.
                await self._play_out()
        except LiveError:
            raise
        except Exception as e:
            status = "error"
            self.end(f"platform error: {e}")
            raise
        finally:
            if self.closer:
                self.closer.stop()
                tasks.extend(self.closer.tasks)
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self.tools:
                # A platform ending (cap, lost connection, backend error) with no transfer
                # in flight: close the line first, so the caller does not sit in silence
                # while tools finish.
                if self.ended_by not in CALL_ENDINGS and not self.tools.transfer_started:
                    await self.line.hang_up()
                await self.tools.drain()
                if self.closer:
                    self.closer.stop()  # a tool finishing in the drain must not reopen it
                # Decide only now: Twilio can end the stream before the transfer request
                # returns, so the stop looked like the caller hanging up.
                if self._transferred():
                    self.ended_by = TRANSFERRED
            closed = await s.close()
            for client in self._mcp_clients:
                with contextlib.suppress(Exception):
                    await client.close()
            # Flush only now: transcript deltas for the last words arrive until close.
            self.turns.flush()
            _OPEN_TURNS.pop(self.run_id, None)  # saved now: nothing is open
            # A transfer that may have reached Twilio (succeeded, or cut off mid-request)
            # keeps the call open; one that cleanly failed does not.
            in_flight = (
                bool(self.tools and self.tools.transfer_started) and not self._transfer_refused()
            )
            await self.line.hang_up(carrier=self.ended_by != TRANSFERRED and not in_flight)
            if started_at is not None:
                seconds = ((closed or {}).get("usage") or {}).get("seconds")
                if seconds is None:
                    seconds = time.monotonic() - started_at
                self.store.add_usage(
                    self.run_id, model=self.model, kind="session_seconds", audio_seconds=seconds
                )
            if s.errors and not self._agent_spoke.is_set():
                status = "error"
            why = self.ended_by or "unknown"
            if why in CALL_ENDINGS:
                self.store.add_turn(self.run_id, "system", f"Call ended: {why}.")
            else:
                # The business side closed the line: a closing reason, or a safety net.
                self.store.add_turn(self.run_id, "system", f"{PLATFORM_HANGUP} {why}.")
            self.store.end_run(self.run_id, status)
            logger.info(f"run {self.run_id} ended: {why}")
        return self.run_id

    def _busy(self) -> bool:
        """Someone is still at work: the agent's audio is playing, or a tool or the
        backend is running. The safety timers do not count this time as silence."""
        # A lost Twilio mark leaves the line "playing" forever, so trust it only until the
        # audio sent could have played, plus a grace period.
        playing = self.line.playing and time.monotonic() < self._audio_until + PLAYBACK_GRACE
        return playing or bool(self.tools and self.tools.busy)

    def _outcome_recorded(self) -> bool:
        oc = self.agent.spec.outcome
        if oc is None:
            return False
        return any(c["name"] == oc.tool and c["ok"] for c in self.store.tool_calls(self.run_id))

    def _transferred(self) -> bool:
        return any(
            c["name"] == "transfer_call" and c["ok"] for c in self.store.tool_calls(self.run_id)
        )

    def _transfer_refused(self) -> bool:
        calls = [c for c in self.store.tool_calls(self.run_id) if c["name"] == "transfer_call"]
        return bool(calls) and all(
            not c["ok"] and isinstance(c["result"], dict) and c["result"].get("ok") is False
            for c in calls
        )

    async def _play_out(self) -> None:
        """Wait for the agent's last words to play. Audio can still be arriving when the
        queue first drains, so wait for a short quiet spell with nothing new queued."""
        deadline = time.monotonic() + PLAYOUT_TIMEOUT
        while time.monotonic() < deadline:
            await self.line.wait_played(timeout=max(0.0, deadline - time.monotonic()))
            await asyncio.sleep(PLAYOUT_QUIET)
            if not self.line.playing:
                return

    async def _watch_session(self) -> None:
        """End the call if the Live connection drops without session.closed."""
        await self.session.wait_closed()
        if self.session.lost:
            self.end("live connection lost")


async def _no_nudge() -> bool:
    return False


async def run_live_call(
    agent: Agent,
    ws: Any,
    stream_sid: str,
    store: Store,
    channel: str,
    caller: str | None = None,
    carrier: list[str] | None = None,
    session: LiveSession | None = None,
    end_call=None,
    do_transfer=None,
) -> str | None:
    """Run one call on an accepted Twilio media-stream websocket. Returns the run id, also
    when the call failed (the run then ends with status "error" and says why)."""
    line = TwilioLine(ws, stream_sid, end_call)
    call = LiveCall(agent, line, store, channel, caller, carrier, session, do_transfer)
    try:
        return await call.run()
    except Exception as e:
        logger.error(f"run {call.run_id or '?'} failed: {e}")
        return call.run_id or None
