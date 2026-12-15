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
from callctl.live.bridge import GREET_NOW, LiveCall, TwilioLine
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
        assert fake.of("session.instructions.append")[0]["content"] == GREET_NOW
        # The greeting itself is in the instructions, with no contradicting line.
        instructions = fake.of("session.start")[0]["session"]["instructions"]
        assert f'Open the call by saying exactly: "{GREETING}"' in instructions
        assert "already greeted" not in instructions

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
    assert store.run_config(run_id) == call.fingerprint()
    seconds = [u for u in store.usage(run_id) if u["kind"] == "session_seconds"]
    assert seconds[0]["audio_seconds"] == 12  # billed seconds reported by the server
    assert twilio.closed


async def test_simulated_caller_hears_the_agent_before_the_turn_is_saved(tmp_path, store):
    # A turn is saved only when the other side speaks. The simulated caller reads the
    # agent's reply mid-call, so it must see the open turn, or it hears silence and says
    # "hello?" forever (seen on the first paid run of the direct engine).
    from callctl.live.bridge import open_turn
    from callctl.sim import _agent_reply

    async def say(kind: str, text: str, start: int, end: int) -> None:
        await fake.emit({"type": kind, "delta": text, "start_ms": start, "end_ms": end})
        await asyncio.sleep(0.05)

    async with FakeLive() as fake:
        call, twilio, task = await start_call(tmp_path, store, fake)
        agent, caller = "session.output_transcript.delta", "session.input_transcript.delta"

        await say(agent, "Hi, how can I help?", 100, 1500)
        assert store.turns(call.run_id) == []  # not saved yet
        assert _agent_reply(store, call.run_id) == "Hi, how can I help?"

        await say(caller, "My furnace is out.", 2000, 3200)
        assert _agent_reply(store, call.run_id) == ""  # the caller holds the turn

        await say(agent, "Sorry to hear that. ", 3600, 4800)
        await say(agent, "Tomorrow at ten works.", 5000, 6400)
        assert _agent_reply(store, call.run_id) == "Sorry to hear that. Tomorrow at ten works."

        twilio.push({"event": "stop"})
        run_id = await asyncio.wait_for(task, 5)

    # Once the call ends, everything is saved and nothing is left open.
    assert open_turn(run_id) is None
    assert _agent_reply(store, run_id) == "Sorry to hear that. Tomorrow at ten works."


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


async def test_dropped_live_connection_ends_the_call(tmp_path, store):
    # OpenAI can drop the socket without session.closed. The caller must not sit in dead
    # air until the cap, and the reason must not be "caller hung up".
    async with FakeLive() as fake:
        call, twilio, task = await start_call(tmp_path, store, fake)
        await fake.drop()
        run_id = await asyncio.wait_for(task, 3)
    last = store.turns(run_id)[-1]["text"]
    assert last.startswith(PLATFORM_HANGUP) and "live connection lost" in last
    assert twilio.closed


@pytest.mark.parametrize("status", [401, 429, 500])
async def test_refused_connection_is_an_error_run_and_hangs_up(tmp_path, store, status):
    async with FakeLive(refuse=status) as fake:
        twilio = FakeTwilio()
        call = LiveCall(
            live_agent(tmp_path),
            TwilioLine(twilio, "MZ"),
            store,
            channel="sim",
            session=LiveSession(url=fake.url),
        )
        with pytest.raises(LiveError, match=str(status)):
            await call.run()
    assert store.run_status(call.run_id) == "error"
    assert f"HTTP {status}" in store.turns(call.run_id)[-1]["text"]
    assert twilio.closed
    # Nothing billed for a session that never started.
    assert not [u for u in store.usage(call.run_id) if u["model"] == "gpt-live-1"]


async def test_ending_waits_for_the_last_words_then_records_them(tmp_path, store):
    # The cap fires while the agent is mid-goodbye: the line stays up until Twilio says
    # the audio played (not a fixed wait), and words that arrive late are still saved.
    async with FakeLive() as fake:
        call, twilio, task = await start_call(tmp_path, store, fake)
        await fake.emit({"type": "session.output_audio.delta", "delta": "AAAA"})
        await fake.emit(
            {
                "type": "session.output_transcript.delta",
                "delta": "Thanks for",
                "start_ms": 0,
                "end_ms": 500,
            }
        )
        await asyncio.sleep(0.05)
        call.end("call cap reached")
        await asyncio.sleep(0.1)
        assert not task.done()  # holding for playback
        await fake.emit(
            {
                "type": "session.output_transcript.delta",
                "delta": " calling.",
                "start_ms": 500,
                "end_ms": 900,
            }
        )
        twilio.push({"event": "mark", "mark": {"name": "a1"}})
        t0 = asyncio.get_running_loop().time()
        run_id = await asyncio.wait_for(task, 5)
        assert asyncio.get_running_loop().time() - t0 < 1  # ended on the mark, not a timer
    agent_turns = [t["text"] for t in store.turns(run_id) if t["role"] == "agent"]
    assert agent_turns == ["Thanks for calling."]


async def test_fingerprint_is_the_same_on_every_call_of_one_version(tmp_path, store):
    # The instructions carry the clock and the caller's number; the fingerprint must not.
    runs = []
    for caller in ("+13135550100", "+13135550111"):
        async with FakeLive() as fake:
            call, twilio, task = await start_call(tmp_path, store, fake)
            call.caller = caller
            twilio.push({"event": "stop"})
            runs.append(await asyncio.wait_for(task, 5))
    assert store.run_config(runs[0]) == store.run_config(runs[1])
    other = live_agent(tmp_path)
    other.prompt_text = "You answer the phone politely."
    changed = LiveCall(other, TwilioLine(FakeTwilio(), "MZ"), store, channel="sim").fingerprint()
    assert changed != store.run_config(runs[0])


async def test_a_platform_failure_mid_call_still_closes_everything(tmp_path, store, monkeypatch):
    # Any exception in the call loop: the paid session is closed, the run says error, and
    # the caller is not left on the line.
    async with FakeLive() as fake:
        call, twilio, task = await start_call(tmp_path, store, fake)

        async def boom(**_kw):
            raise RuntimeError("disk full")

        monkeypatch.setattr(call.line, "wait_played", boom)
        call.end("call cap reached")  # the end path calls wait_played
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(task, 5)
        assert fake.of("session.close")
    assert store.run_status(call.run_id) == "error"
    assert twilio.closed


async def feed_media(twilio: FakeTwilio, stop: asyncio.Event) -> None:
    """A real line: a 20 ms media frame every 20 ms, whatever else is going on."""
    frame = base64.b64encode(b"\xff" * 160).decode()
    while not stop.is_set():
        twilio.push({"event": "media", "media": {"payload": frame}})
        await asyncio.sleep(0.02)


async def test_playout_ends_on_the_mark_while_media_keeps_flowing(tmp_path, store):
    async with FakeLive() as fake:
        call, twilio, task = await start_call(tmp_path, store, fake)
        stop = asyncio.Event()
        feeder = asyncio.create_task(feed_media(twilio, stop))
        await fake.emit({"type": "session.output_audio.delta", "delta": "AAAA"})
        await asyncio.sleep(0.1)
        call.end("call cap reached")
        await asyncio.sleep(0.3)  # several media frames arrive during the wait
        forwarded = len(fake.of("session.input_audio.append"))
        twilio.push({"event": "mark", "mark": {"name": "a1"}})
        t0 = asyncio.get_running_loop().time()
        await asyncio.wait_for(task, 5)
        assert asyncio.get_running_loop().time() - t0 < 1
        stop.set()
        await feeder
    # Once the call is ending, caller audio is no longer sent (and billed) to the model.
    assert len(fake.of("session.input_audio.append")) == forwarded


async def test_caller_leaving_during_playout_ends_the_call_at_once(tmp_path, store):
    async with FakeLive() as fake:
        call, twilio, task = await start_call(tmp_path, store, fake)
        stop = asyncio.Event()
        feeder = asyncio.create_task(feed_media(twilio, stop))
        await fake.emit({"type": "session.output_audio.delta", "delta": "AAAA"})
        await asyncio.sleep(0.1)
        call.end("call cap reached")
        await asyncio.sleep(0.2)
        stop.set()
        await feeder
        twilio.push({"event": "stop"})
        t0 = asyncio.get_running_loop().time()
        run_id = await asyncio.wait_for(task, 5)
        assert asyncio.get_running_loop().time() - t0 < 1  # no 10 s of billing after hang-up
    assert "call cap reached" in store.turns(run_id)[-1]["text"]  # first reason stands
