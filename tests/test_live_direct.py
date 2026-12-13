"""The direct GPT-Live path, against a scripted fake of the Live API (no network, no cost).

What matters on a real call: the greeting goes first, caller audio reaches the model
untouched, agent audio is played and its playback tracked, stale agent audio is dropped
when the caller talks, turns are not split by pauses, and every ending is recorded with
who closed the line.
"""

import asyncio
import base64

import pytest
from fake_live import FakeLive, FakeTwilio
from pydantic import ValidationError

from callctl.live import protocol
from callctl.live.bridge import LiveCall, TwilioLine
from callctl.live.session import LiveError, LiveSession
from callctl.live.turns import TurnLog
from callctl.spec import Agent, AgentSpec
from callctl.store import PLATFORM_HANGUP, Store

GREETING = "Thanks for calling Northside Heating, this is Sam."


def live_agent(tmp_path, **end_call) -> Agent:
    spec = AgentSpec(
        name="desk",
        greeting=GREETING,
        mode="realtime",
        realtime={"provider": "openai-live", "engine": "direct", "voice": "marin"},
        end_call=end_call or {},
    )
    return Agent(spec=spec, path=tmp_path, prompt_text="You answer the phone.")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "c.db")


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")


# --- protocol ---------------------------------------------------------------------------


def test_session_config_is_phone_audio_and_fingerprint_tracks_changes():
    a = protocol.session_config(model="gpt-live-1", instructions="hi", voice="marin")
    assert a["audio"] == {
        "format": {"type": "audio/pcmu", "rate": 8000},
        "output": {"voice": "marin"},
    }
    b = protocol.session_config(model="gpt-live-1", instructions="hi", voice="marin")
    c = protocol.session_config(model="gpt-live-1", instructions="hi!", voice="marin")
    assert protocol.fingerprint(a) == protocol.fingerprint(b)
    assert protocol.fingerprint(a) != protocol.fingerprint(c)


def test_appends_carry_null_delegation_and_refuse_oversized_content():
    e = protocol.instructions_append("Say hello.")
    assert e["type"] == "session.instructions.append"
    assert e["delegation_id"] is None  # required, and must be null with Responses delegation
    assert e["event_id"]
    with pytest.raises(ValueError):
        protocol.thinking_append("x" * (protocol.APPEND_MAX_CHARS + 1))


def test_direct_engine_only_for_openai_live(tmp_path):
    with pytest.raises(ValidationError):
        AgentSpec(
            name="a",
            greeting="hi",
            mode="realtime",
            realtime={"provider": "gemini-live", "engine": "direct"},
        )


# --- turns ------------------------------------------------------------------------------


def test_a_spelled_name_with_pauses_stays_one_turn():
    saved = []
    log = TurnLog(saved.append)
    log.add("agent", "Can you spell that?", 1000, 2000)
    for i, part in enumerate(["T", " ... H", " ... A", " ... O"]):
        log.add("caller", part, 3000 + i * 1500, 3400 + i * 1500)  # 1.1 s gaps
    log.add("agent", "Thanks, T H A O.", 9000, 10500)
    log.flush()
    assert [(t.role, t.text) for t in saved] == [
        ("agent", "Can you spell that?"),
        ("caller", "T ... H ... A ... O"),
        ("agent", "Thanks, T H A O."),
    ]
    assert saved[1].start_ms == 3000 and saved[1].end_ms == 7900
    assert log.reply_gaps_ms() == [1100]  # on the audio timeline, not delta arrival


def test_empty_deltas_make_no_turns():
    saved = []
    log = TurnLog(saved.append)
    log.add("caller", "", 0, 0)
    log.flush()
    assert saved == []


# --- session ----------------------------------------------------------------------------


async def test_session_starts_with_bearer_key_and_closes_with_usage():
    async with FakeLive(seconds=37) as fake:
        s = LiveSession(url=fake.url)
        got = []
        s.on("session.output_transcript.delta", got.append)
        session = await s.start(protocol.session_config(model="gpt-live-1", instructions="i"))
        assert session["id"] == "live_test"
        assert fake.auth == "Bearer test-not-a-real-key"
        await fake.emit({"type": "session.output_transcript.delta", "delta": "Hi"})
        await asyncio.sleep(0.05)
        assert got and got[0]["delta"] == "Hi"
        closed = await s.close()
        assert closed["reason"] == "close_requested"
        assert closed["usage"]["seconds"] == 37
        assert fake.types()[0] == "session.start"


async def test_session_refuses_to_start_without_a_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(LiveError, match="OPENAI_API_KEY"):
        await LiveSession(url="ws://127.0.0.1:9").start({})


async def test_session_start_error_is_reported():
    async with FakeLive(start_error={"code": "invalid_model", "message": "no"}) as fake:
        with pytest.raises(LiveError, match="invalid_model"):
            await LiveSession(url=fake.url).start({}, timeout=2)


# --- the call ---------------------------------------------------------------------------


async def start_call(tmp_path, store, fake, cap: float | None = None):
    twilio = FakeTwilio()
    agent = live_agent(tmp_path)
    if cap is not None:
        agent.spec.end_call.max_duration_secs = cap  # type: ignore[assignment]
    call = LiveCall(
        agent,
        TwilioLine(twilio, "MZtest"),
        store,
        channel="sim",
        caller="+13135550100",
        session=LiveSession(url=fake.url),
    )
    task = asyncio.create_task(call.run())
    await fake.connected.wait()
    for _ in range(100):  # wait for the greeting to arrive
        if fake.of("session.instructions.append"):
            break
        await asyncio.sleep(0.01)
    return call, twilio, task


async def test_call_greets_first_forwards_audio_and_records_a_caller_hang_up(tmp_path, store):
    async with FakeLive(seconds=12) as fake:
        call, twilio, task = await start_call(tmp_path, store, fake)

        # The greeting is the first thing after session.start, read verbatim.
        assert fake.types()[:2] == ["session.start", "session.instructions.append"]
        greet = fake.of("session.instructions.append")[0]["content"]
        assert GREETING in greet and "exactly" in greet

        # Caller audio reaches the model byte for byte (mu-law in, mu-law out).
        ulaw = bytes(range(160))
        payload = base64.b64encode(ulaw).decode()
        twilio.push({"event": "media", "media": {"payload": payload}})
        for _ in range(100):
            if fake.of("session.input_audio.append"):
                break
            await asyncio.sleep(0.01)
        assert base64.b64decode(fake.of("session.input_audio.append")[0]["audio"]) == ulaw

        # Agent audio is played to the caller, each chunk followed by a mark.
        await fake.emit({"type": "session.output_audio.delta", "delta": payload})
        await fake.emit(
            {
                "type": "session.output_transcript.delta",
                "delta": "Hi, how can I help?",
                "start_ms": 100,
                "end_ms": 1500,
            }
        )
        await asyncio.sleep(0.05)
        assert twilio.of("media")[0]["media"]["payload"] == payload
        assert twilio.of("mark")[0]["mark"]["name"] == "a1"
        assert call.line.playing
        twilio.push({"event": "mark", "mark": {"name": "a1"}})
        await asyncio.sleep(0.05)
        assert not call.line.playing

        await fake.emit(
            {
                "type": "session.input_transcript.delta",
                "delta": "My AC is out.",
                "start_ms": 2000,
                "end_ms": 3200,
            }
        )
        await asyncio.sleep(0.05)
        twilio.push({"event": "stop"})
        run_id = await asyncio.wait_for(task, 5)

    turns = store.turns(run_id)
    assert [(t["role"], t["text"]) for t in turns] == [
        ("agent", "Hi, how can I help?"),
        ("caller", "My AC is out."),
        ("system", "Call ended: caller hung up."),
    ]
    assert store.run_status(run_id) == "completed"
    assert store.run_config(run_id) == protocol.fingerprint(call.config())
    seconds = [u for u in store.usage(run_id) if u["kind"] == "session_seconds"]
    assert seconds[0]["audio_seconds"] == 12  # billed seconds reported by the server
    assert twilio.closed


async def test_caller_talking_over_queued_agent_audio_clears_it(tmp_path, store):
    async with FakeLive() as fake:
        call, twilio, task = await start_call(tmp_path, store, fake)
        await fake.emit({"type": "session.output_audio.delta", "delta": "AAAA"})
        await asyncio.sleep(0.05)
        assert call.line.playing
        await fake.emit({"type": "session.input_transcript.delta", "delta": "Wait,"})
        await asyncio.sleep(0.05)
        assert twilio.of("clear") == [{"event": "clear", "streamSid": "MZtest"}]
        assert not call.line.playing
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)


async def test_call_cap_is_a_platform_hang_up(tmp_path, store):
    async with FakeLive() as fake:
        call, twilio, task = await start_call(tmp_path, store, fake, cap=0.2)
        run_id = await asyncio.wait_for(task, 5)  # nobody ends it: the timer must
    last = store.turns(run_id)[-1]
    assert last["role"] == "system" and last["text"].startswith(PLATFORM_HANGUP)
    assert "call cap" in last["text"]
    assert twilio.closed


async def test_server_closing_the_session_ends_the_call(tmp_path, store):
    async with FakeLive() as fake:
        call, twilio, task = await start_call(tmp_path, store, fake)
        await fake.emit({"type": "session.closed", "reason": "expired", "usage": {"seconds": 5}})
        run_id = await asyncio.wait_for(task, 5)
    assert "session closed: expired" in store.turns(run_id)[-1]["text"]
    assert store.turns(run_id)[-1]["text"].startswith(PLATFORM_HANGUP)


async def test_live_api_unreachable_is_an_error_run(tmp_path, store):
    twilio = FakeTwilio()
    call = LiveCall(
        live_agent(tmp_path),
        TwilioLine(twilio, "MZtest"),
        store,
        channel="sim",
        session=LiveSession(url="ws://127.0.0.1:9"),
    )
    with pytest.raises(LiveError):
        await call.run()
    assert store.run_status(call.run_id) == "error"
    assert "could not connect" in store.turns(call.run_id)[-1]["text"]
    assert twilio.closed  # the caller is not left on a dead line


async def test_phone_route_sends_direct_agents_to_the_live_bridge(tmp_path, store, monkeypatch):
    # The real /twilio/stream route over a real socket, with a real one-time token.
    import json
    import socket

    import uvicorn
    from websockets.asyncio.client import connect

    from callctl.server import create_app

    ended: list[tuple] = []
    async with FakeLive(seconds=3) as fake:
        monkeypatch.setattr(protocol, "LIVE_URL", fake.url)
        app = create_app(
            live_agent(tmp_path), store, sim=True, on_call_end=lambda r, c: ended.append((r, c))
        )
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", ws="websockets")
        )
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        token = app.state.tokens.mint("CAlive")
        async with connect(f"ws://127.0.0.1:{port}/twilio/stream") as ws:
            await ws.send(json.dumps({"event": "connected", "protocol": "Call"}))
            start = {
                "streamSid": "MZlive",
                "callSid": "CAlive",
                "customParameters": {"token": token, "direction": "inbound"},
            }
            await ws.send(json.dumps({"event": "start", "start": start}))
            for _ in range(300):
                if fake.of("session.instructions.append"):
                    break
                await asyncio.sleep(0.01)
            await ws.send(json.dumps({"event": "stop", "streamSid": "MZlive"}))
            for _ in range(300):
                if ended:
                    break
                await asyncio.sleep(0.01)
        server.should_exit = True
        await serving

    assert fake.types()[:2] == ["session.start", "session.instructions.append"]
    assert fake.of("session.start")[0]["session"]["audio"]["format"]["type"] == "audio/pcmu"
    ((run_id, call_sid),) = ended
    assert call_sid == "CAlive"
    assert store.resolve(run_id).channel == "sim"
    assert store.turns(run_id)[-1]["text"] == "Call ended: caller hung up."
