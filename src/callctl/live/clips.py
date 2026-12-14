"""Closing clips rendered in the agent's own voice, cached by line.

A closing line plays from a clip so the caller hears the exact words. `render` speaks each
line in a GPT-Live session with the agent's model and voice, so the clip sounds like the
rest of the call, and keeps it only when the session's transcript of what it said matches
the line word for word. Clips are cached in the agent's `clips/` folder under a hash of
model, voice and line: editing a line can never play an old clip, it only falls back to
the spoken cue until the clips are rendered again.

Live sessions speak 8 kHz mu-law (phone audio); fixtures take 24 kHz PCM16. The clip is
converted up, which loses nothing a phone caller could hear, since the call is 8 kHz.
"""

from __future__ import annotations

import array
import asyncio
import base64
import contextlib
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from callctl.live import protocol
from callctl.live.session import LiveSession
from callctl.spec import CLIP_MAX_SECS, CLIP_RATE, Agent, SpecError, load_clip

CLIPS_DIR = "clips"
RENDER_TRIES = 3  # per line; the model does not always read a line exactly
SESSION_CAP = 60.0  # seconds: one render run never keeps a session open longer
CLOSE_ALLOW = 5.0  # of the cap, kept back for closing the session cleanly
LINE_WAIT = 12.0  # the longest one try waits for the line to be spoken
LINE_QUIET = 1.2  # this long with no new audio or words after speech: the line is done
SETTLE_GAP = 2.0  # before a new try, this long with nothing arriving from the last one
FIXTURE_MARGIN = 3.0
FRAME = b"\xff" * 160  # 20 ms of mu-law silence: the session hears a quiet line
RENDER_PROMPT = (
    "You read lines aloud for recordings on a phone line. Say only the exact words you are "
    "given, in a calm, friendly voice, then stop. Never add, drop or change a word, and "
    "never speak unless you are given a line."
)

_WORD = re.compile(r"[\w']+")


def words(text: str) -> list[str]:
    """Lowercased words, with typographic apostrophes and Unicode forms made uniform, so a
    transcript's "You’re" matches a line's "You're". Works for any script."""
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    return _WORD.findall(text.casefold())


def exact(line: str, heard: str) -> bool:
    """The transcript has the line's words, in order, and nothing else."""
    want = words(line)
    return bool(want) and words(heard) == want


def clip_key(model: str, voice: str | None, line: str) -> str:
    canon = json.dumps([model, voice or "", line], ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def clip_rel(model: str, voice: str | None, line: str) -> str:
    return f"{CLIPS_DIR}/{clip_key(model, voice, line)}.wav"


def cached(agent_dir: Path, model: str, voice: str | None, line: str) -> bytes | None:
    """The rendered clip for this exact line, model and voice, if there is a usable one.
    A rendered clip only saves a cue, so a damaged one is skipped, never fatal to a call."""
    rel = clip_rel(model, voice, line)
    if not (agent_dir / rel).is_file():
        return None
    try:
        return load_clip(agent_dir, rel)
    except SpecError as e:
        logger.warning(f"{e}; the line will be cued (render it again with --force)")
        return None


def lines_to_render(agent: Agent) -> dict[str, str]:
    """Closing lines with no clip of their own: these are the ones rendered."""
    c = agent.spec.end_call.closing
    if c is None:
        return {}
    out = {}
    if c.outcome and not c.outcome_audio:
        out["outcome"] = c.outcome
    if c.fallback and not c.fallback_audio:
        out["fallback"] = c.fallback
    return out


# --- audio ------------------------------------------------------------------------------


def _ulaw_sample(b: int) -> int:
    b = ~b & 0xFF
    exp, mant = (b >> 4) & 7, b & 0x0F
    s = (((mant << 3) + 0x84) << exp) - 0x84
    return -s if b & 0x80 else s


_ULAW = [_ulaw_sample(i) for i in range(256)]


def _pcm(samples: array.array) -> bytes:
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def ulaw_to_pcm24k(ulaw: bytes) -> bytes:
    """8 kHz mu-law to 24 kHz PCM16 (little-endian), by linear interpolation."""
    x = [_ULAW[b] for b in ulaw]
    out = array.array("h")
    for i, a in enumerate(x):
        b = x[i + 1] if i + 1 < len(x) else a
        out.extend((a, a + (b - a) // 3, a + 2 * (b - a) // 3))
    return _pcm(out)


def trim(pcm: bytes, floor: int = 300, pad: float = 0.1) -> bytes:
    """Cut silence before and after the speech, keeping a short pad."""
    s = array.array("h")
    s.frombytes(pcm)
    if sys.byteorder == "big":
        s.byteswap()
    loud = [i for i, v in enumerate(s) if abs(v) > floor]
    if not loud:
        return b""
    keep = int(pad * CLIP_RATE)
    return _pcm(s[max(loud[0] - keep, 0) : loud[-1] + keep])


def write_wav(path: Path, pcm: bytes, root: Path | None = None) -> None:
    """Write a clip atomically: a half-written file never sits under the cached name.
    With `root`, refuse to write anywhere outside it (for example through a symlink)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if root is not None and not path.parent.resolve().is_relative_to(root.resolve()):
        raise SpecError(f"clips folder {path.parent} is outside the agent's folder")
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f, wave.open(f, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(CLIP_RATE)
            w.writeframes(pcm)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


# --- rendering --------------------------------------------------------------------------


@dataclass
class LineResult:
    name: str  # "outcome" or "fallback"
    line: str
    status: str  # "cached", "rendered" or "failed"
    path: str = ""
    tries: int = 0
    heard: list[str] = field(default_factory=list)  # transcripts of tries that missed
    why: str = ""
    noisy: bool = False  # output never went quiet between two tries


@dataclass
class RenderReport:
    lines: list[LineResult]
    seconds: float | None = None  # billable session seconds, from session.closed
    opened: bool = False  # a session was opened (so it was billed, even if seconds is None)
    fixture: dict[str, Any] | None = None  # how the API handled one clip played back


class Renderer:
    def __init__(self, agent: Agent, model: str, session: LiveSession | None = None) -> None:
        self.agent = agent
        self.model = model
        self.voice = agent.spec.realtime.voice
        self.session = session or LiveSession()
        self._audio = bytearray()
        self._heard = ""
        self._last_audio = 0.0
        self._last_event = 0.0  # last audio or words from the session
        self._fixture: dict[str, Any] = {}
        self._fixture_id = ""
        self._fixture_events: dict[str, asyncio.Event] = {}

    async def render(self, force: bool = False, check_fixture: bool = True) -> RenderReport:
        results, todo = [], []
        for name, line in lines_to_render(self.agent).items():
            rel = clip_rel(self.model, self.voice, line)
            if not force and cached(self.agent.path, self.model, self.voice, line) is not None:
                results.append(LineResult(name, line, "cached", rel))  # a damaged one renders
            else:
                todo.append(LineResult(name, line, "failed", rel))
        report = RenderReport(results + todo)
        if not todo:
            return report  # nothing to render: no session, no cost
        s = self.session
        s.on("session.output_audio.delta", self._on_audio)
        s.on("session.output_transcript.delta", self._on_words)
        for kind in ("playing", "played"):
            s.on(f"session.output_audio.fixture.{kind}", self._on_fixture)
        s.on("error", self._on_error)
        await s.start(
            protocol.session_config(model=self.model, instructions=RENDER_PROMPT, voice=self.voice)
        )
        report.opened = True
        opened = time.monotonic()
        deadline = opened + SESSION_CAP - CLOSE_ALLOW  # closing fits inside the cap
        pump = asyncio.create_task(self._silence())
        try:
            for r in todo:
                await self._render_line(r, deadline=deadline)
            first = next((r for r in todo if r.status == "rendered"), None)
            if check_fixture and first:
                clip = load_clip(self.agent.path, first.path)
                playback = len(clip) / 2 / CLIP_RATE + FIXTURE_MARGIN
                quiet = await self._settle(deadline - playback)
                # On a session still talking, the check could not tell its audio apart.
                if quiet and time.monotonic() + playback < deadline:
                    report.fixture = await self._check_fixture(clip)
        finally:
            pump.cancel()
            closed = await s.close(timeout=CLOSE_ALLOW)
        if closed:
            report.seconds = float((closed.get("usage") or {}).get("seconds") or 0)
        return report

    async def _render_line(self, r: LineResult, deadline: float) -> None:
        await self._render_tries(r, deadline)
        if r.status == "failed" and r.noisy:
            r.why += "; the session never went quiet between tries"

    async def _render_tries(self, r: LineResult, deadline: float) -> None:
        while r.tries < RENDER_TRIES:
            # Settle first (nothing late from an earlier try lands in this one), then make
            # sure a whole try still fits: both waits count against the cap.
            quiet = await self._settle(deadline - LINE_WAIT)
            r.noisy = r.noisy or not quiet
            if time.monotonic() + LINE_WAIT > deadline:
                r.why = f"stopped at the {SESSION_CAP:.0f} s session cap"
                return
            r.tries += 1
            self._audio.clear()
            self._heard = ""
            self._last_audio = 0.0
            await self.session.send(protocol.instructions_append(protocol.say_exactly(r.line)))
            await self._wait_spoken()
            if not self.session.open:
                r.why = "the Live session closed"
                return
            if not self._audio:
                r.heard.append(self._heard.strip())
                r.why = "no audio came back"
            elif exact(r.line, self._heard):
                pcm = trim(ulaw_to_pcm24k(bytes(self._audio)))
                if not pcm:
                    r.why = "the audio was silent"
                elif len(pcm) / 2 / CLIP_RATE > CLIP_MAX_SECS:
                    r.why = f"longer than {CLIP_MAX_SECS} seconds"
                    return
                else:
                    write_wav(self.agent.path / r.path, pcm, root=self.agent.path)
                    r.status, r.why = "rendered", ""
                    return
            else:
                r.heard.append(self._heard.strip())
                r.why = "the words did not match the line"

    async def _wait_spoken(self) -> None:
        start = time.monotonic()
        while time.monotonic() - start < LINE_WAIT and self.session.open:
            if self._last_audio and time.monotonic() - self._last_event >= LINE_QUIET:
                return
            await asyncio.sleep(0.05)

    async def _settle(self, until: float) -> bool:
        """Wait until nothing has arrived for SETTLE_GAP, so a slow tail of the previous
        response is not taken for the start of the next. Never waits past `until` or for
        longer than LINE_WAIT. Returns whether it went quiet."""
        if not self._last_event:
            return True
        stop = min(time.monotonic() + LINE_WAIT, until)
        while self.session.open:
            if time.monotonic() - self._last_event >= SETTLE_GAP:
                return True
            if time.monotonic() >= stop:
                return False
            await asyncio.sleep(0.05)
        return False

    async def _check_fixture(self, clip: bytes) -> dict[str, Any]:
        """Play a clip back and record what the API reports. Fixture audio is documented
        as 24 kHz PCM16 whatever the session's format; this shows it on a phone session."""
        self._fixture_id = protocol.event_id("fx")
        self._fixture = {"accepted": False, "played": False, "error": None}
        self._fixture_events = {k: asyncio.Event() for k in ("playing", "played", "error")}
        self._audio.clear()
        await self.session.send(
            {
                "type": "session.output_audio.fixture.play",
                "event_id": self._fixture_id,
                "audio": base64.b64encode(clip).decode(),
            }
        )
        secs = len(clip) / 2 / CLIP_RATE
        wait = {asyncio.ensure_future(self._fixture_events[k].wait()) for k in ("played", "error")}
        await asyncio.wait(wait, timeout=secs + FIXTURE_MARGIN, return_when="FIRST_COMPLETED")
        for t in wait:
            t.cancel()
        self._fixture["clip_secs"] = round(secs, 2)
        # Any output audio during playback: the fixture, plus anything the model said.
        self._fixture["audio_during_playback_secs"] = round(len(self._audio) / 8000, 2)
        return self._fixture

    # --- events --------------------------------------------------------------------------

    def _on_audio(self, event: dict[str, Any]) -> None:
        chunk = protocol.decode_audio(event)
        if chunk:
            self._audio.extend(chunk)
            self._last_audio = self._last_event = time.monotonic()

    def _on_words(self, event: dict[str, Any]) -> None:
        self._heard += event.get("delta") or ""
        self._last_event = time.monotonic()

    def _on_fixture(self, event: dict[str, Any]) -> None:
        if not self._fixture_id or event.get("client_event_id") not in (None, self._fixture_id):
            return
        kind = event.get("type", "").rsplit(".", 1)[-1]
        self._fixture["accepted"] = True
        if kind == "played":
            self._fixture["played"] = True
        self._fixture_events[kind].set()

    def _on_error(self, event: dict[str, Any]) -> None:
        error = event.get("error") or {}
        if self._fixture_id and error.get("client_event_id") == self._fixture_id:
            self._fixture["error"] = error.get("code") or error.get("message") or "error"
            self._fixture_events["error"].set()

    async def _silence(self) -> None:
        """Feed the session a quiet line, the way a phone call would, while it renders."""
        while self.session.open:
            await self.session.send(protocol.input_audio(FRAME))
            await asyncio.sleep(0.02)
