"""Simulated phone calls: an AI caller phones the agent over the real phone path.

The caller connects to the same /twilio/stream websocket a real Twilio call uses and
sends 8 kHz mu-law audio, so the agent hears phone-quality speech (where names get
misheard), not studio audio. Research this follows (see README): simulated callers
are too cooperative by default, so scenarios script the hard behaviors; outcomes are
graded on what the agent did (tool records), and transcript checks use a decision
model that returns a probability per yes/no question.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import re
import socket
import time
import uuid
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp
import numpy as np
import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from callctl.spec import Agent
from callctl.store import PLATFORM_HANGUP, Store

GEMINI = "https://generativelanguage.googleapis.com/v1beta"
CALLER_MODEL = "gemini-3.8-flash"
CALLER_VOICE_MODEL = "gemini-3.8-flash-lite-tts"
DECISION_MODEL = "gemini-decision-1"
CLAUDE_GRADER = "claude-haiku-5-5"
GRADERS = ("gemini", "claude")
FRAME_MS = 20
PHONE_RATE = 8000
TTS_RATE = 24000
AGENT_DONE_SILENCE_S = 1.3  # agent counts as finished after this much quiet
HANGUP = "<hangup>"


# ---- scenario spec -----------------------------------------------------------


class CallerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    persona: str
    opener: str
    facts: dict[str, str] = Field(default_factory=dict)  # only shared when asked
    behavior: list[str] = Field(default_factory=list)
    voice: str = "Kore"
    number: str = "+13135550142"  # caller ID the agent sees
    noise: float = Field(0.0, ge=0, le=0.2)  # background noise level, 0 to 0.2
    # False: once done, the caller goes quiet and waits for the business to hang up, as
    # many real callers do. The agent (or the platform's silence limit) must end the call.
    hangs_up: bool = True


class ToolExpect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    called: bool = True
    # Each value must appear in the argument (case-insensitive); bools must match.
    # Dates may be relative, resolved in the business's time zone when the suite loads:
    # "{date:+1}", "{date:next-open}", "{date:tue}" (needs business.yaml).
    args: dict[str, Any] = Field(default_factory=dict)
    # When set, the last matching call must have succeeded (true) or failed (false).
    ok: bool | None = None


class CheckSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    question: str
    expect: bool = True


class ScenarioSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    caller: CallerSpec
    max_turns: int = Field(10, ge=1, le=30)
    expect_tools: list[ToolExpect] = Field(default_factory=list)
    # True: the agent's side must hang up (a successful end_call, or the code-owned closing
    # of end_call.closing). False: the caller must.
    ended_by_agent: bool | None = None
    # True: the line must close from the business side: the agent, the closing, or the
    # platform's own limits (silence, call cap). Use with a caller who never hangs up.
    closed_by_business: bool | None = None
    checks: list[CheckSpec] = Field(default_factory=list)
    pass_probability: float = Field(0.7, gt=0.5, lt=1)


DATE_TOKEN = re.compile(r"\{date:([^}]+)\}")


def _resolve_dates(sc: ScenarioSpec, agent: Agent) -> None:
    """Replace {date:...} tokens in tool expectations with real dates."""
    tokens = [
        v for e in sc.expect_tools for v in e.args.values() if isinstance(v, str) and "{date:" in v
    ]
    if not tokens:
        return
    from datetime import datetime

    from callctl.fieldservice import load_business, resolve_date

    business = load_business(agent.path)
    today = datetime.now(ZoneInfo(business.timezone)).date()
    for e in sc.expect_tools:
        for k, v in e.args.items():
            if isinstance(v, str):
                e.args[k] = DATE_TOKEN.sub(lambda m: resolve_date(m.group(1), business, today), v)


def load_scenarios(agent: Agent, only: list[str] | None = None) -> list[ScenarioSpec]:
    folder = agent.path / "tests"
    out = []
    for f in sorted(folder.glob("*.yaml")):
        try:
            sc = ScenarioSpec.model_validate(yaml.safe_load(f.read_text()))
            _resolve_dates(sc, agent)
        except (ValidationError, FileNotFoundError) as e:
            raise ValueError(f"{f}: {e}") from e
        if not only or sc.name in only:
            out.append(sc)
    return out


# ---- audio -----------------------------------------------------------------------

_BIAS = 0x84


def pcm16_to_ulaw(pcm: np.ndarray) -> bytes:
    """G.711 mu-law encode of 16-bit PCM."""
    x = pcm.astype(np.int32)
    sign = (x < 0).astype(np.int32)
    x = np.minimum(np.abs(x), 32635) + _BIAS
    exponent = np.floor(np.log2(x)).astype(np.int32) - 7
    exponent = np.clip(exponent, 0, 7)
    mantissa = (x >> (exponent + 3)) & 0x0F
    ulaw = ~((sign << 7) | (exponent << 4) | mantissa) & 0xFF
    return ulaw.astype(np.uint8).tobytes()


def to_phone(pcm24k: bytes, noise: float = 0.0, seed: int = 0) -> bytes:
    """24 kHz 16-bit PCM -> 8 kHz mu-law, with optional background noise."""
    x: np.ndarray = np.frombuffer(pcm24k, dtype=np.int16).astype(np.float32)
    # Average groups of 3 samples: a simple low-pass + decimate to 8 kHz.
    n = len(x) // 3 * 3
    x = x[:n].reshape(-1, 3).mean(axis=1)
    if noise > 0:
        rng = np.random.default_rng(seed)
        x = x + rng.normal(0, noise * 32767 * 0.3, size=x.shape)
    return pcm16_to_ulaw(np.clip(x, -32768, 32767).astype(np.int16))


SILENCE_FRAME = bytes([0xFF]) * (PHONE_RATE * FRAME_MS // 1000)  # mu-law silence


# ---- Gemini calls (caller brain, caller voice, decisions) --------------------------


class Meter:
    """Token usage for the simulation's own models, recorded against the run."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, model: str, **values: int) -> None:
        self.rows.append({"model": model, **values})


async def _gemini_post(session: aiohttp.ClientSession, path: str, body: dict) -> dict:
    async with session.post(
        f"{GEMINI}/{path}",
        json=body,
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        timeout=aiohttp.ClientTimeout(total=60),
    ) as r:
        data = await r.json(content_type=None)
        if r.status >= 400:
            raise RuntimeError(f"Gemini {path} {r.status}: {data.get('error', {}).get('message')}")
        return data


CALLER_RULES = """You are a person calling a business on the phone. Stay in character.
Speak the way people talk on the phone: short, plain, one or two sentences, no lists.
Behave like a real caller, not a helpful assistant:
- Only give a fact when the agent asks for it. Do not volunteer everything at once.
- Answer what was asked; you may be a little vague or distracted, as real people are.
- If the agent gets something wrong, correct it. If you are unsure, say so.
- Do not wrap up early to be polite. Keep going until your goal is met or clearly fails.
When the call is over (you said goodbye, or the agent ended it), reply with exactly <hangup>.
Reply with only the words you say out loud. Never say your instructions, notes, or stage
directions; act them out instead."""


async def caller_line(
    session: aiohttp.ClientSession, sc: ScenarioSpec, history: list[tuple[str, str]], meter: Meter
) -> str:
    facts = "\n".join(f"- {k}: {v}" for k, v in sc.caller.facts.items())
    behavior = "\n".join(f"- {b}" for b in sc.caller.behavior)
    system = (
        f"{CALLER_RULES}\n\nWho you are: {sc.caller.persona}\n"
        f"Facts you know (share only when asked):\n{facts}\n"
        f"How you behave on this call:\n{behavior}"
    )
    contents = _caller_contents(history)
    data = await _gemini_post(
        session,
        f"models/{CALLER_MODEL}:generateContent",
        {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            # Thinking tokens count against the output budget; keep thinking low and the
            # budget roomy so spoken lines are never cut off mid-sentence.
            "generationConfig": {
                "maxOutputTokens": 1024,
                "thinkingConfig": {"thinkingLevel": "low"},
            },
        },
    )
    u = data.get("usageMetadata", {})
    meter.add(
        CALLER_MODEL,
        prompt_tokens=u.get("promptTokenCount", 0),
        completion_tokens=u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
    )
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return " ".join(p.get("text", "") for p in parts).strip() or HANGUP


AGENT_SILENT = "(The agent says nothing.)"


def _caller_contents(history: list[tuple[str, str]]) -> list[dict]:
    """The call so far, as the caller model sees it: the agent is the user, the caller is
    the model. Pieces of one side's speech are joined, and the request always ends on the
    agent, since Gemini rejects one that ends on the model's own turn."""
    merged: list[list[str]] = []
    for who, text in history:
        if merged and merged[-1][0] == who:
            merged[-1][1] = f"{merged[-1][1]} {text}"
        else:
            merged.append([who, text])
    if not merged or merged[-1][0] != "agent":
        merged.append(["agent", AGENT_SILENT])
    return [
        {"role": "user" if who == "agent" else "model", "parts": [{"text": text}]}
        for who, text in merged
    ]


async def caller_voice(
    session: aiohttp.ClientSession, text: str, voice: str, meter: Meter, cache: Path
) -> bytes:
    """Speak a caller line. Cached on disk: the same line in the same voice is free."""
    key = hashlib.sha256(f"{CALLER_VOICE_MODEL}|{voice}|{text}".encode()).hexdigest()[:32]
    path = cache / f"{key}.pcm"
    if path.exists():
        return path.read_bytes()
    data = await _gemini_post(
        session,
        f"models/{CALLER_VOICE_MODEL}:generateContent",
        {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
            },
        },
    )
    u = data.get("usageMetadata", {})
    out_tokens = u.get("candidatesTokenCount", 0)
    meter.add(
        CALLER_VOICE_MODEL,
        prompt_tokens=u.get("promptTokenCount", 0),
        completion_tokens=out_tokens,
        output_audio_tokens=out_tokens,
    )
    b64 = data["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
    pcm = base64.b64decode(b64)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pcm)
    return pcm


async def decide(
    session: aiohttp.ClientSession, transcript: str, checks: list[CheckSpec], meter: Meter
) -> dict[str, float]:
    """Probability of "yes" for each check, from the decision model."""
    if not checks:
        return {}
    data = await _gemini_post(
        session,
        "decisions",
        {
            "model": DECISION_MODEL,
            "input": transcript,
            "questions": {c.key: {"type": "noul", "instructions": c.question} for c in checks},
        },
    )
    meter.add(DECISION_MODEL, prompt_tokens=data.get("usage", {}).get("total_input_tokens", 0))
    return {k: float(a["noul"]) for k, a in data["answers"].items()}


CLAUDE_GRADER_PROMPT = """You grade a phone call between an AI receptionist (agent) and a caller.
Bracketed lines show tools the agent called. For each question, give the probability
from 0 to 1 that the true answer is yes, judged only from the transcript."""


async def decide_claude(
    session: aiohttp.ClientSession, transcript: str, checks: list[CheckSpec], meter: Meter
) -> dict[str, float]:
    """Same questions as decide(), answered by Claude Haiku as a probability of yes."""
    if not checks:
        return {}
    questions = "\n".join(f"{c.key}: {c.question}" for c in checks)
    schema = {
        "type": "object",
        "properties": {c.key: {"type": "number"} for c in checks},
        "required": [c.key for c in checks],
        "additionalProperties": False,
    }
    async with session.post(
        "https://api.anthropic.com/v1/messages",
        json={
            "model": CLAUDE_GRADER,
            "max_tokens": 400,
            "system": CLAUDE_GRADER_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"<transcript>\n{transcript}\n</transcript>\n\nQuestions:\n{questions}"
                    ),
                }
            ],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        },
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2026-10-21",
        },
        timeout=aiohttp.ClientTimeout(total=60),
    ) as r:
        data = await r.json(content_type=None)
        if r.status >= 400:
            raise RuntimeError(f"Claude {r.status}: {data.get('error', {}).get('message')}")
    u = data.get("usage", {})
    meter.add(
        CLAUDE_GRADER,
        prompt_tokens=u.get("input_tokens", 0),
        completion_tokens=u.get("output_tokens", 0),
    )
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    return {k: min(1.0, max(0.0, float(v))) for k, v in json.loads(text).items()}


def _grader(name: str):
    # Looked up at call time so tests can patch decide / decide_claude.
    return {"gemini": decide, "claude": decide_claude}[name]


# ---- one simulated call ------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def scheduling(agent: Agent):
    """A fresh scheduling system for one simulated call, when the agent has a business.

    Agents with a business.yaml book against `callctl fieldservice`; each scenario gets
    its own seeded calendar so no result depends on an earlier booking.
    """
    import contextlib

    from callctl.fieldservice import BUSINESS_FILE, local_port, running

    if not (agent.path / BUSINESS_FILE).exists():
        return contextlib.nullcontext()
    port = local_port(agent.spec.tools)
    if port is None:
        return contextlib.nullcontext()
    return running(agent.path, port, Path(".callctl/fieldservice/sim"))


async def simulate(
    agent: Agent,
    sc: ScenarioSpec,
    store: Store,
    session: aiohttp.ClientSession,
    cache: Path,
    graders: tuple[str, ...] = ("gemini",),
) -> dict:
    """Run one simulated call end to end and grade it. Returns the result record."""
    import uvicorn
    import websockets

    from callctl.server import create_app

    meter = Meter()
    ended: dict[str, Any] = {}
    done = asyncio.Event()

    def on_end(run_id, _call_sid=None):
        ended["run"] = run_id
        done.set()

    app = create_app(agent, store, public_url="http://127.0.0.1", on_call_end=on_end, sim=True)
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", ws="websockets")
    )
    serving = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)

    call_sid = "CAsim" + uuid.uuid4().hex[:24]
    token = app.state.tokens.mint(call_sid)
    history: list[tuple[str, str]] = []
    server_closed = False
    caller_hung_up = False
    last_agent_audio = 0.0
    agent_spoke = False
    sim_closed = False
    speaking = asyncio.Lock()

    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/twilio/stream") as ws:
            stream_sid = "MZsim" + uuid.uuid4().hex[:24]
            await ws.send(json.dumps({"event": "connected", "protocol": "Call"}))
            await ws.send(
                json.dumps(
                    {
                        "event": "start",
                        "start": {
                            "streamSid": stream_sid,
                            "callSid": call_sid,
                            "customParameters": {
                                "token": token,
                                "direction": "inbound",
                                "caller": sc.caller.number,
                            },
                        },
                    }
                )
            )

            async def send_frames(ulaw: bytes) -> None:
                step = len(SILENCE_FRAME)
                t0 = time.monotonic()
                for i in range(0, len(ulaw), step):
                    chunk = ulaw[i : i + step].ljust(step, b"\xff")
                    msg: dict[str, Any] = {"event": "media", "streamSid": stream_sid}
                    msg["media"] = {"payload": base64.b64encode(chunk).decode()}
                    await ws.send(json.dumps(msg))
                    # Real-time pacing: the agent hears speech at talking speed.
                    target = t0 + (i // step + 1) * FRAME_MS / 1000
                    await asyncio.sleep(max(0.0, target - time.monotonic()))

            async def silence_loop() -> None:
                # A phone line never goes quiet: send silence whenever the caller is not talking.
                while True:
                    if not speaking.locked():
                        await send_frames(SILENCE_FRAME)
                    else:
                        await asyncio.sleep(FRAME_MS / 1000)

            # The caller's phone plays agent audio in real time, like Twilio does: a mark
            # is echoed only once the audio before it has played, and `clear` drops what
            # is queued (echoing its marks at once). An agent that sends audio faster than
            # real time is heard at talking speed, not as fast as it arrives.
            play_until = 0.0
            pending_marks: list[tuple[str, asyncio.Task]] = []

            async def echo_mark(name: str, at: float) -> None:
                await asyncio.sleep(max(0.0, at - time.monotonic()))
                with contextlib.suppress(websockets.ConnectionClosed):
                    await ws.send(
                        json.dumps(
                            {"event": "mark", "streamSid": stream_sid, "mark": {"name": name}}
                        )
                    )

            async def receive_loop() -> None:
                nonlocal last_agent_audio, agent_spoke, server_closed, play_until
                try:
                    async for raw in ws:
                        msg = json.loads(raw)
                        kind = msg.get("event")
                        now_ = time.monotonic()
                        if kind == "media":
                            audio = base64.b64decode(msg.get("media", {}).get("payload", ""))
                            play_until = max(now_, play_until) + len(audio) / PHONE_RATE
                            last_agent_audio = play_until
                            agent_spoke = True
                        elif kind == "mark":
                            name = msg.get("mark", {}).get("name", "")
                            task = asyncio.create_task(echo_mark(name, play_until))
                            pending_marks[:] = [(n, t) for n, t in pending_marks if not t.done()]
                            pending_marks.append((name, task))
                        elif kind == "clear":
                            play_until = last_agent_audio = now_
                            waiting = [(n, t) for n, t in pending_marks if not t.done()]
                            pending_marks.clear()
                            for name, task in waiting:
                                task.cancel()
                                pending_marks.append(
                                    (name, asyncio.create_task(echo_mark(name, now_)))
                                )
                except websockets.ConnectionClosed:
                    pass
                # Only the server closing the line counts as the business closing it. The
                # simulator closing it (caller hung up, out of turns, done waiting) does not.
                server_closed = not (caller_hung_up or sim_closed)

            silence = asyncio.create_task(silence_loop())
            receiver = asyncio.create_task(receive_loop())

            async def wait_agent_turn(timeout: float = 25.0) -> bool:
                """Wait until the agent has spoken and gone quiet. False if the line closed."""
                nonlocal agent_spoke
                agent_spoke = False
                start = time.monotonic()
                while time.monotonic() - start < timeout:
                    if receiver.done():
                        return False
                    if agent_spoke and time.monotonic() - last_agent_audio > AGENT_DONE_SILENCE_S:
                        return True
                    await asyncio.sleep(0.05)
                return True  # agent stayed silent; let the caller speak

            async def wait_line_closed(limit: float) -> None:
                start = time.monotonic()
                while time.monotonic() - start < limit and not receiver.done():
                    await asyncio.sleep(0.1)

            def agent_text() -> str:
                run = _current_run(store, ended, sc, started)
                return _agent_reply(store, run) if run else ""

            started = time.monotonic()
            turn = 0
            seen_agent = ""
            while turn < sc.max_turns:
                open_line = await wait_agent_turn()
                await asyncio.sleep(0.4)  # let the agent's words land in the run store
                said = agent_text()
                if said and said != seen_agent:
                    history.append(("agent", said))
                    seen_agent = said
                if not open_line:
                    break
                line = (
                    sc.caller.opener
                    if turn == 0
                    else await caller_line(session, sc, history, meter)
                )
                if HANGUP in line:
                    if sc.caller.hangs_up:
                        caller_hung_up = True
                    else:
                        # Stay on the line, silent, until it closes or the wait runs out.
                        await wait_line_closed(_quiet_wait(agent))
                    break
                history.append(("caller", line))
                pcm = await caller_voice(session, line, sc.caller.voice, meter, cache)
                async with speaking:
                    await send_frames(to_phone(pcm, sc.caller.noise, seed=turn))
                turn += 1

            silence.cancel()
            if not receiver.done():
                sim_closed = True
                await ws.send(json.dumps({"event": "stop", "streamSid": stream_sid}))
                await ws.close()
            await asyncio.wait([receiver], timeout=5)
            for _name, mark_task in pending_marks:
                mark_task.cancel()
    finally:
        try:
            await asyncio.wait_for(done.wait(), 15)
        except TimeoutError:
            logger.warning("simulated call did not report its end in time")
        server.should_exit = True
        await serving

    run_id = ended.get("run")
    closer = "server" if server_closed else "caller" if caller_hung_up else "simulator"
    return await grade(sc, store, run_id, closer, session, meter, graders)


def _agent_reply(store: Store, run_id: str) -> str:
    """Everything the agent has said since the caller last spoke. Speech-to-speech models
    can record one reply as several turns; the caller hears all of them. The direct
    engine saves a turn only when the other side speaks, so its open turn is read too."""
    from callctl.live.bridge import open_turn

    turns = [(t["role"], t["text"]) for t in store.turns(run_id)]
    if live := open_turn(run_id):
        turns.append(live)
    reply: list[str] = []
    for role, text in turns:
        if role == "caller":
            reply = []
        elif role == "agent":
            reply.append(text.strip())
    return " ".join(p for p in reply if p)


def _quiet_wait(agent: Agent) -> float:
    """How long a silent caller waits for the line to close before giving up: past the
    platform's latest possible hang-up (a quiet spell, then the check-in backstop) with
    room for the agent's own goodbye and the line to close."""
    from callctl.engine import CHECK_IN_GRACE_SECS

    secs = agent.spec.end_call.silence_secs or 30
    return secs * 2 + CHECK_IN_GRACE_SECS + 20


def _current_run(store: Store, ended: dict, sc: ScenarioSpec, started: float) -> str | None:
    if ended.get("run"):
        return ended["run"]
    runs = [r for r in store.runs(limit=5) if r.channel == "sim" and not r.ended_at]
    return runs[0].id if runs else None


# ---- grading -------------------------------------------------------------------------


def _arg_ok(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool):
        return actual is expected
    return str(expected).lower() in str(actual).lower()


def _ended_by(store: Store, run_id: str, calls: list[dict], closer: str) -> str:
    """Who ended the call, from what really happened, never from what was expected:
    "agent" (a successful end_call), "closing" (the code-owned closing of
    `end_call.closing` ended it on purpose), "error" (the engine failed), "platform" (the
    business side closed the line as a safety net: the silence limit or the call cap),
    "caller" (the simulated caller hung up) or "nobody" (the simulator gave up: out of
    turns, or done waiting). The platform's safety net is never credited to the agent,
    and a call nobody ended is never credited to the caller."""
    from callctl.live.closing import ENDINGS

    if any(c["name"] == "end_call" and c["ok"] for c in calls):
        return "agent"
    if store.run_status(run_id) == "error":
        return "error"
    reasons = [
        t["text"].removeprefix(PLATFORM_HANGUP).strip().removesuffix(".")
        for t in store.turns(run_id)
        if t["role"] == "system" and t["text"].startswith(PLATFORM_HANGUP)
    ]
    if any(r in ENDINGS for r in reasons):
        return "closing"
    if closer == "server" or reasons:
        return "platform"
    return "caller" if closer == "caller" else "nobody"


async def grade(
    sc: ScenarioSpec,
    store: Store,
    run_id: str | None,
    closer: str,
    session: aiohttp.ClientSession,
    meter: Meter,
    graders: tuple[str, ...] = ("gemini",),
) -> dict:
    from callctl.cost import price_run

    if not run_id:
        return {"scenario": sc.name, "passed": False, "error": "no run recorded", "results": []}
    calls = store.tool_calls(run_id)
    results: list[dict] = []

    # Hard checks on what the agent did: plain code, no model.
    for exp in sc.expect_tools:
        matching = [c for c in calls if c["name"] == exp.name]
        if not exp.called:
            results.append(
                {"check": f"no {exp.name}", "passed": not matching, "detail": len(matching)}
            )
            continue
        if not matching:
            results.append({"check": f"{exp.name} called", "passed": False, "detail": "never"})
            continue
        last = matching[-1]
        args = last["arguments"]
        bad = {k: args.get(k) for k, v in exp.args.items() if not _arg_ok(v, args.get(k))}
        results.append(
            {
                "check": f"{exp.name} called",
                "passed": not bad,
                "detail": args if not bad else {"wrong": bad, "got": args},
            }
        )
        if exp.ok is not None:
            results.append(
                {
                    "check": f"{exp.name} {'succeeded' if exp.ok else 'failed'}",
                    "passed": bool(last["ok"]) == exp.ok,
                    "detail": last["result"],
                }
            )
    who = _ended_by(store, run_id, calls, closer)
    if sc.ended_by_agent is not None:
        results.append(
            {
                "check": "agent ended the call" if sc.ended_by_agent else "caller ended the call",
                # A code-owned closing is the agent's side ending the call on purpose.
                "passed": (who in ("agent", "closing")) if sc.ended_by_agent else (who == "caller"),
                "detail": who,
            }
        )
    if sc.closed_by_business is not None:
        results.append(
            {
                "check": "line closed by the business",
                "passed": (who in ("agent", "closing", "platform")) == sc.closed_by_business,
                "detail": who,
            }
        )

    # Transcript checks: decision model, probability per yes/no question.
    # The first grader decides pass/fail; any others are recorded alongside to compare.
    transcript = transcript_text(store, run_id)
    by_grader = {}
    for g in graders:
        by_grader[g] = await _grader(g)(session, transcript, sc.checks, meter)
    for c in sc.checks:
        expected = {
            g: round(p.get(c.key, 0.5) if c.expect else 1 - p.get(c.key, 0.5), 3)
            for g, p in by_grader.items()
        }
        results.append(
            {
                "check": c.key,
                "passed": expected[graders[0]] >= sc.pass_probability,
                "detail": expected[graders[0]],
                "graders": expected,
            }
        )

    for row in meter.rows:
        store.add_usage(run_id, kind="sim", **row)
    cost = price_run(store, run_id)
    agent_usd = sum(v for k, v in cost["by_model"].items() if k not in SIM_MODELS)
    lat = store.latencies(run_id)
    turns_lat = [x["seconds"] for x in lat if x["kind"] == "turn"]
    return {
        "scenario": sc.name,
        "run": run_id,
        "passed": all(r["passed"] for r in results),
        "results": results,
        "minutes": cost["minutes"],
        "usd_total": round(cost["usd"], 5),
        "usd_agent": round(agent_usd, 5),
        "usd_test": round(cost["usd"] - agent_usd, 5),
        "avg_turn_s": round(sum(turns_lat) / len(turns_lat), 2) if turns_lat else None,
    }


SIM_MODELS = {CALLER_MODEL, CALLER_VOICE_MODEL, DECISION_MODEL, CLAUDE_GRADER}


def transcript_text(store: Store, run_id: str) -> str:
    events = [(t["at"], f"{t['role']}: {t['text']}") for t in store.turns(run_id)]
    events += [
        (c["at"], f"[agent called {c['name']} with {json.dumps(c['arguments'])}]")
        for c in store.tool_calls(run_id)
    ]
    return "\n".join(line for _, line in sorted(events))


async def compare_graders(
    store: Store, sc: ScenarioSpec, run_id: str, session: aiohttp.ClientSession
) -> list[dict]:
    """Re-grade a finished call with every grader; no new call is placed."""
    transcript = transcript_text(store, run_id)
    meter = Meter()
    probs = {g: await _grader(g)(session, transcript, sc.checks, meter) for g in GRADERS}
    for row in meter.rows:
        store.add_usage(run_id, kind="sim", **row)
    rows = []
    for c in sc.checks:
        exp = {g: round(p[c.key] if c.expect else 1 - p[c.key], 3) for g, p in probs.items()}
        rows.append(
            {
                "check": c.key,
                **exp,
                "agree": len({v >= sc.pass_probability for v in exp.values()}) == 1,
            }
        )
    return rows


# ---- estimate --------------------------------------------------------------------

EST_USD_PER_CALL = 0.10  # upper estimate until there is measured history


def estimate_per_call(store: Store) -> tuple[float, str]:
    """Average cost of past simulated calls, or the default upper estimate."""
    from callctl.cost import price_run

    sims = [r for r in store.runs(limit=50) if r.channel == "sim" and r.ended_at]
    costs = [price_run(store, r.id)["usd"] for r in sims[:20]]
    costs = [c for c in costs if c > 0]
    if len(costs) >= 3:
        return max(costs) * 1.2, f"max of last {len(costs)} simulated calls + 20%"
    return EST_USD_PER_CALL, "default upper estimate (no history yet)"
