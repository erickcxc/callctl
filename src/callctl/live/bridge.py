"""A Twilio media stream wired straight to a GPT-Live session.

Both sides carry 8 kHz mu-law, so caller audio is forwarded as received and agent audio
is played back as received. callctl keeps the parts the API leaves to the client:

- Playback tracking. GPT-Live has no end-of-speech event, so every chunk of agent audio
  is followed by a Twilio `mark`; Twilio echoes a mark once that audio has played.
- Barge-in. There is no server event to drop queued audio. When the caller is heard
  while agent audio is still queued, Twilio is told to `clear` it.
- The turn log, split only on speaker change, with audio-timeline timestamps.
- The call cap, and a record of how and why the call ended.

Tools, the code-owned closing and the safety timers build on this (see the plan).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from typing import Any

from loguru import logger

from callctl.live import protocol
from callctl.live.session import LiveError, LiveSession
from callctl.live.turns import Turn, TurnLog
from callctl.spec import Agent
from callctl.store import PLATFORM_HANGUP, Store

DEFAULT_MODEL = "gpt-live-1"


class TwilioLine:
    """The Twilio side of one call: send agent audio, track what has played."""

    def __init__(self, ws: Any, stream_sid: str) -> None:
        self.ws = ws
        self.stream_sid = stream_sid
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

    async def hang_up(self) -> None:
        """Close the media stream; with <Connect><Stream> and nothing after it in the
        TwiML, Twilio then ends the call."""
        if self.closed:
            return
        self.closed = True
        with contextlib.suppress(Exception):
            await self.ws.close()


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
    ) -> None:
        self.agent = agent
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
        self._done = asyncio.Event()
        self._agent_spoke = asyncio.Event()

    def config(self) -> dict[str, Any]:
        rt = self.agent.spec.realtime
        return protocol.session_config(
            model=self.model,
            instructions=self.agent.system_instruction(with_greeting=False, caller=self.caller),
            voice=rt.voice,
        )

    def _save_turn(self, turn: Turn) -> None:
        self.store.add_turn(self.run_id, turn.role, turn.text, at=turn.at)

    def end(self, why: str) -> None:
        """Ask the call to end; the first reason given is the one recorded."""
        if self.ended_by is None:
            self.ended_by = why
        self._done.set()

    # --- Live events -------------------------------------------------------------------

    async def _on_audio(self, event: dict[str, Any]) -> None:
        delta = event.get("delta")
        if delta:
            self._agent_spoke.set()
            await self.line.play(delta)

    async def _on_caller_words(self, event: dict[str, Any]) -> None:
        # The caller is talking. Anything of the agent's still queued is stale: drop it,
        # as a person would stop mid-sentence.
        if self.line.playing:
            await self.line.clear()
        self.turns.add("caller", event.get("delta", ""), event.get("start_ms"), event.get("end_ms"))

    def _on_agent_words(self, event: dict[str, Any]) -> None:
        self.turns.add("agent", event.get("delta", ""), event.get("start_ms"), event.get("end_ms"))

    def _on_closed(self, event: dict[str, Any]) -> None:
        self.end(f"session closed: {event.get('reason', 'unknown')}")

    # --- Twilio events -----------------------------------------------------------------

    async def _pump_caller(self) -> None:
        """Forward caller audio to the session until Twilio stops the stream."""
        try:
            while not self._done.is_set():
                raw = await self.line.ws.receive_text()
                msg = json.loads(raw)
                kind = msg.get("event")
                if kind == "media":
                    payload = msg.get("media", {}).get("payload")
                    if payload:
                        # Already base64 mu-law at 8 kHz: forward without re-encoding.
                        await self.session.send(
                            {"type": "session.input_audio.append", "audio": payload}
                        )
                elif kind == "mark":
                    self.line.marked(msg.get("mark", {}).get("name", ""))
                elif kind == "stop":
                    self.end("caller hung up")
                    return
        except Exception as e:  # the socket closed under us
            logger.debug(f"twilio stream ended: {e}")
            self.end("caller hung up")

    async def _cap(self) -> None:
        await asyncio.sleep(self.agent.spec.end_call.max_duration_secs)
        self.end("call cap reached")

    # --- the call ----------------------------------------------------------------------

    async def run(self) -> str:
        agent = self.agent
        self.run_id = self.store.start_run(
            agent.spec.name,
            self.channel,
            redact=tuple(agent.spec.privacy.redact),
            flags=agent.spec.flags,
        )
        self.store.add_usage(self.run_id, model=self.model, kind="session")
        for line in self.carrier:
            self.store.add_usage(self.run_id, model=line, kind="carrier")
        config = self.config()
        self.store.set_run_config(self.run_id, protocol.fingerprint(config))
        logger.info(f"run {self.run_id} started (direct live): agent={agent.spec.name}")

        s = self.session
        s.on("session.output_audio.delta", self._on_audio)
        s.on("session.input_transcript.delta", self._on_caller_words)
        s.on("session.output_transcript.delta", self._on_agent_words)
        s.on("session.closed", self._on_closed)

        status = "completed"
        started_at = time.monotonic()
        try:
            await s.start(config)
        except LiveError as e:
            self.store.add_turn(self.run_id, "system", f"The platform could not connect: {e}")
            self.store.end_run(self.run_id, "error")
            await self.line.hang_up()
            raise
        # Greet first: the greeting starts the session timeline, and a caller who hears
        # silence after "hello" hangs up.
        await s.send(protocol.instructions_append(protocol.say_exactly(agent.spec.greeting)))

        tasks = [asyncio.create_task(self._pump_caller()), asyncio.create_task(self._cap())]
        try:
            await self._done.wait()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.turns.flush()
            if self.ended_by and not self.ended_by.startswith("caller"):
                # Let what the agent was saying finish before the line drops.
                await self.line.wait_played(timeout=5)
            closed = await s.close()
            await self.line.hang_up()
            seconds = ((closed or {}).get("usage") or {}).get("seconds")
            if seconds is None:
                seconds = time.monotonic() - started_at
            self.store.add_usage(
                self.run_id, model=self.model, kind="session_seconds", audio_seconds=seconds
            )
            if s.errors and not self._agent_spoke.is_set():
                status = "error"
            why = self.ended_by or "unknown"
            if why.startswith("caller"):
                self.store.add_turn(self.run_id, "system", f"Call ended: {why}.")
            else:
                # The business side closed the line; graders must never credit the agent.
                self.store.add_turn(self.run_id, "system", f"{PLATFORM_HANGUP} {why}.")
            self.store.end_run(self.run_id, status)
            logger.info(f"run {self.run_id} ended: {self.ended_by}")
        return self.run_id


async def run_live_call(
    agent: Agent,
    ws: Any,
    stream_sid: str,
    store: Store,
    channel: str,
    caller: str | None = None,
    carrier: list[str] | None = None,
    session: LiveSession | None = None,
) -> str:
    """Run one call on an accepted Twilio media-stream websocket. Returns the run id."""
    line = TwilioLine(ws, stream_sid)
    call = LiveCall(agent, line, store, channel, caller, carrier, session)
    return await call.run()
