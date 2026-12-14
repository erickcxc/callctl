"""The code-owned ending on the direct GPT-Live path, against the fake Live API.

The platform, not the model, decides when a call is over, and only on settled facts: a
turn is judged once the agent stops talking, and caller words cancel what it started.
Every ending records what actually happened.
"""

import asyncio
import base64
import socket
import wave
from types import SimpleNamespace

import pytest
import uvicorn
from fake_live import FakeLive, FakeTwilio, fn_call, until

from callctl.live import bridge, closing
from callctl.live.bridge import LiveCall, TwilioLine
from callctl.live.closing import was_read
from callctl.live.protocol import say_exactly
from callctl.live.session import LiveSession
from callctl.spec import Agent, AgentSpec, SpecError, load_agent
from callctl.store import PLATFORM_HANGUP, Store
from callctl.stub import create_stub_app

OUTCOME_LINE = "You're all set for Friday. Thanks for calling, goodbye."
FALLBACK_LINE = "Thanks for calling. Goodbye."


@pytest.fixture(autouse=True)
def fast_clock(monkeypatch):
    """The real timers are seconds long; the same logic runs on a short clock here."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    for name, value in {
        "SETTLE": 0.1,
        "CUE_DELAY": 0.3,
        "RETRY_AFTER": 0.25,
        "NEVER_STARTED": 0.6,
        "STARTED_BOUND": 1.0,
        "LINE_QUIET": 0.15,
        "NUDGE_AFTER": 0.1,
        "WRAP_UP_BOUND": 0.6,
        "FIXTURE_ACCEPT": 0.2,
        "FIXTURE_MARGIN": 0.3,
        "AUDIO_GRACE": 0.3,
        "BUSY_MAX": 3.0,
    }.items():
        monkeypatch.setattr(closing, name, value)
    monkeypatch.setattr(bridge, "PLAYOUT_QUIET", 0.05)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    yield s
    s.close()


@pytest.fixture
async def stub(tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_SECRET", "test-secret")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            create_stub_app(tmp_path / "stub.jsonl", "test-secret"), port=port, log_level="error"
        )
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    await task


def spec_dict(url: str, **closing_spec) -> dict:
    return {
        "name": "desk",
        "greeting": "Thanks for calling.",
        "mode": "realtime",
        "realtime": {"provider": "openai-live", "engine": "direct"},
        "tools": [
            {
                "name": "book_visit",
                "description": "Book the visit.",
                "url": url + "/hooks/book_visit",
                "secret_env": "STUB_SECRET",
                "parameters": {"day": {"type": "string"}},
                "required": ["day"],
            }
        ],
        "outcome": {"tool": "book_visit", "name": "booked visit"},
        "end_call": {
            "closing": {"outcome": OUTCOME_LINE, "fallback": FALLBACK_LINE, **closing_spec}
        },
    }


def make_agent(tmp_path, url: str, **closing_spec) -> Agent:
    spec = AgentSpec.model_validate(spec_dict(url, **closing_spec))
    return Agent(spec=spec, path=tmp_path, prompt_text="You answer the phone.")


async def start(agent, store, fake):
    twilio = FakeTwilio()
    call = LiveCall(
        agent, TwilioLine(twilio, "MZ"), store, "sim", session=LiveSession(url=fake.url)
    )
    task = asyncio.create_task(call.run())
    await until(lambda: fake.of("session.instructions.append"))
    return call, twilio, task


def says(text: str) -> dict:
    return {"type": "session.output_transcript.delta", "delta": text}


def caller(text: str) -> dict:
    return {"type": "session.input_transcript.delta", "delta": text}


def cues(fake) -> list[str]:
    return [e["content"] for e in fake.of("session.instructions.append")]


def ended(store, run_id) -> str:
    return store.turns(run_id)[-1]["text"]


async def stop(twilio, task):
    twilio.push({"event": "stop"})
    return await asyncio.wait_for(task, 5)


# --- after the outcome --------------------------------------------------------------------


async def test_after_the_outcome_and_a_lull_the_line_is_said_and_checked(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))
        assert not task.done()
        await fake.emit(says(OUTCOME_LINE))
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing spoken."
    assert not fake.of("session.commentary.append")


async def test_other_words_instead_of_the_line_are_not_recorded_as_the_line(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))
        await fake.emit(says("Is there anything else I can help you with today."))
        await until(lambda: fake.of("session.commentary.append"))  # one more try
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing cued, not read."


async def test_a_cued_line_never_spoken_is_retried_then_given_up(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        run_id = await asyncio.wait_for(task, 5)
    (retry,) = fake.of("session.commentary.append")
    assert retry["content"] == OUTCOME_LINE
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing never started."


async def test_a_caller_still_asking_holds_the_closing_back(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        for _ in range(5):  # talking well past the closing delay
            await asyncio.sleep(0.15)
            await fake.emit(caller("and what does the visit cost "))
        assert say_exactly(OUTCOME_LINE) not in cues(fake)
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))  # once it goes quiet
        await fake.emit(says(OUTCOME_LINE))
        await asyncio.wait_for(task, 5)


async def test_a_goodbye_in_the_lull_is_the_closing(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: store.tool_calls(call.run_id))
        # A stuttered goodbye split across deltas is judged once, when the turn settles.
        await fake.emit(says("Booked for Friday. Thanks, good"))
        await fake.emit(says("bye!"))
        run_id = await asyncio.wait_for(task, 5)
    assert say_exactly(OUTCOME_LINE) not in cues(fake)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} agent said goodbye."


async def test_without_an_outcome_line_only_a_goodbye_ends_the_call(tmp_path, store, stub):
    spec = spec_dict(stub)
    spec["end_call"]["closing"].pop("outcome")
    agent = Agent(spec=AgentSpec.model_validate(spec), path=tmp_path, prompt_text="x")
    async with FakeLive() as fake:
        call, twilio, task = await start(agent, store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await asyncio.sleep(0.8)
        assert not task.done()  # recorded, but nobody said goodbye: the call goes on
        await fake.emit(says("All booked. Have a good day."))
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} agent said goodbye."


async def test_the_closing_waits_for_its_audio_to_play(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))
        await fake.emit({"type": "session.output_audio.delta", "delta": "QUFB"})
        await fake.emit(says(OUTCOME_LINE))
        await asyncio.sleep(0.6)
        assert not task.done()  # Twilio has not confirmed the audio played
        twilio.push({"event": "mark", "mark": {"name": "a1"}})
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing spoken."


async def test_a_caller_cutting_into_the_closing_is_recorded(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))
        await fake.emit({"type": "session.output_audio.delta", "delta": "QUFB"})
        await fake.emit(says(OUTCOME_LINE))
        await fake.emit(caller("thanks bye"))  # over the line: Twilio is told to clear it
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing interrupted by the caller."


# --- clips --------------------------------------------------------------------------------


def write_clip(path, rate=24000, secs=0.2):
    frames = b"\x01\x00" * int(rate * secs)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return frames


async def clip_call(tmp_path, store, stub, fake):
    write_clip(tmp_path / "booked.wav")
    call, twilio, task = await start(
        make_agent(tmp_path, stub, outcome_audio="booked.wav"), store, fake
    )
    await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
    await until(lambda: fake.of("session.output_audio.fixture.play"))
    return call, twilio, task, fake.of("session.output_audio.fixture.play")[0]


async def test_a_clip_plays_the_exact_line_and_counts_once_played(tmp_path, store, stub):
    frames = write_clip(tmp_path / "expect.wav")
    async with FakeLive() as fake:
        call, twilio, task, play = await clip_call(tmp_path, store, stub, fake)
        assert base64.b64decode(play["audio"]) == frames
        eid = play["event_id"]
        await fake.emit({"type": "session.output_audio.fixture.playing", "client_event_id": eid})
        await asyncio.sleep(0.1)
        assert not task.done()
        await fake.emit({"type": "session.output_audio.fixture.played", "client_event_id": eid})
        run_id = await asyncio.wait_for(task, 5)
    assert say_exactly(OUTCOME_LINE) not in cues(fake)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing spoken."


async def test_a_clip_accepted_but_never_reported_played_says_so(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task, play = await clip_call(tmp_path, store, stub, fake)
        await fake.emit(
            {"type": "session.output_audio.fixture.playing", "client_event_id": play["event_id"]}
        )
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing clip sent, playback unconfirmed."


@pytest.mark.parametrize("rejected", [True, False])
async def test_a_clip_not_accepted_falls_back_to_a_cue(
    tmp_path, store, stub, rejected, monkeypatch
):
    if rejected:  # a rejection must not wait out the accept window
        monkeypatch.setattr(closing, "FIXTURE_ACCEPT", 3.0)
    async with FakeLive() as fake:
        call, twilio, task, play = await clip_call(tmp_path, store, stub, fake)
        if rejected:
            await fake.emit(
                {
                    "type": "error",
                    "error": {"code": "invalid_audio", "client_event_id": play["event_id"]},
                }
            )
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake), timeout=1.0)
        await fake.emit(says(OUTCOME_LINE))
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing spoken."


# --- wrap-up ------------------------------------------------------------------------------


async def test_a_standing_goodbye_with_nothing_recorded_nudges_then_ends_on_the_fallback(
    tmp_path, store, stub
):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(says("Okay, take care!"))
        await until(lambda: fake.of("response.create"))
        await until(lambda: say_exactly(FALLBACK_LINE) in cues(fake))
        await fake.emit(says(FALLBACK_LINE))
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} wrap-up: nothing recorded."


async def test_one_moment_never_ends_a_call_that_keeps_going(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(says("One moment while I check the schedule."))
        await until(lambda: fake.of("response.create"))  # the hold line nudges
        for _ in range(4):
            await fake.emit(caller("Friday works."))
            await asyncio.sleep(0.15)
            await fake.emit(says("Morning or afternoon?"))
            await asyncio.sleep(0.15)
        await asyncio.sleep(0.8)  # past every wrap-up timer
        assert not task.done()
        assert FALLBACK_LINE not in " ".join(cues(fake))
        await stop(twilio, task)


@pytest.mark.parametrize(
    "turn",
    [
        "Sure, I'll take care of that for you.",
        "Goodbye to the old schedule then. What's the address?",
    ],
)
async def test_lines_that_only_look_like_goodbyes_do_nothing(tmp_path, store, stub, turn):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(says(turn))
        await asyncio.sleep(0.9)
        assert not fake.of("response.create")
        assert not task.done()
        await stop(twilio, task)


async def test_caller_words_cancel_a_pending_wrap_up(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(says("Have a good day!"))
        await asyncio.sleep(0.15)  # settled: the goodbye stands, timers armed
        await fake.emit(caller("Wait, one more thing."))
        await asyncio.sleep(0.9)
        assert not task.done()
        assert FALLBACK_LINE not in " ".join(cues(fake))
        await stop(twilio, task)


async def test_at_most_two_nudges_per_call(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        for _ in range(4):
            await fake.emit(says("One moment please."))
            await asyncio.sleep(0.3)
            await fake.emit(caller("okay"))
        await asyncio.sleep(0.2)
        assert len(fake.of("response.create")) == 2
        await stop(twilio, task)


async def test_no_nudge_while_a_backend_response_is_under_way(tmp_path, store, stub):
    created = {"type": "response.event", "event": {"type": "response.created", "response": {}}}
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(created)
        await fake.emit(says("One moment please."))
        await asyncio.sleep(0.4)
        assert not fake.of("response.create")
        await stop(twilio, task)


async def test_a_nudge_that_gets_the_outcome_recorded_closes_on_the_goodbye(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(says("Great, goodbye!"))
        await until(lambda: fake.of("response.create"))
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        run_id = await asyncio.wait_for(task, 5)
    assert say_exactly(FALLBACK_LINE) not in cues(fake)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} agent said goodbye."


async def test_the_wrap_up_waits_for_a_tool_still_running(tmp_path, store, stub):
    release = asyncio.Event()

    async def slow_booking(params):
        await release.wait()
        call.store.add_tool_call(call.run_id, "book_visit", {}, {"ok": True}, True, 1.0)
        await params.result_callback({"ok": True})

    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        call.tools.schemas["book_visit"] = SimpleNamespace(name="book_visit", handler=slow_booking)
        await fake.emit(says("Perfect, goodbye!"))
        await until(lambda: fake.of("response.create"))
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await asyncio.sleep(1.0)  # well past the wrap-up bound, booking still running
        assert FALLBACK_LINE not in " ".join(cues(fake))
        release.set()
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} agent said goodbye."


# --- teardown -----------------------------------------------------------------------------


async def test_the_caller_hanging_up_mid_closing_is_still_the_caller(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))
        run_id = await stop(twilio, task)
        assert not call.closer.tasks
    assert ended(store, run_id) == "Call ended: caller hung up."


async def test_an_outcome_finishing_after_the_caller_left_opens_nothing(tmp_path, store, stub):
    release = asyncio.Event()

    async def slow_booking(params):
        await release.wait()
        call.store.add_tool_call(call.run_id, "book_visit", {}, {"ok": True}, True, 1.0)
        await params.result_callback({"ok": True})

    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        call.tools.schemas["book_visit"] = SimpleNamespace(name="book_visit", handler=slow_booking)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await asyncio.sleep(0.05)
        twilio.push({"event": "stop"})
        await asyncio.sleep(0.05)
        release.set()  # the booking lands during the drain
        run_id = await asyncio.wait_for(task, 5)
        await asyncio.sleep(0.5)
        assert not call.closer.tasks  # nothing started after the call ended
    assert ended(store, run_id) == "Call ended: caller hung up."


# --- checks -------------------------------------------------------------------------------


def test_a_line_counts_as_read_only_with_its_words():
    assert was_read(OUTCOME_LINE, "You are all set for Friday! Thanks for calling, goodbye.")
    assert not was_read(OUTCOME_LINE, "Is there anything else I can help you with?")


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"realtime": {"provider": "openai-live"}}, "engine: direct"),
        ({"mode": "cascaded"}, "engine: direct"),
        ({"outcome": None}, "need an outcome tool"),
        (
            {"end_call": {"closing": {"outcome": "Bye.", "fallback_audio": "a.wav"}}},
            "fallback_audio needs",
        ),
        (
            {"end_call": {"closing": {"fallback": "Bye.", "outcome_audio": "a.wav"}}},
            "outcome_audio needs",
        ),
        ({"end_call": {"closing": {"goodbye": "("}}}, "regular expression"),
        ({"end_call": {"closing": {"goodbye": ""}}}, "ordinary speech"),
        ({"end_call": {"closing": {"hold": ".*"}}}, "ordinary speech"),
        ({"end_call": {"closing": {"outcome": "x" * 301}}}, "1 to 300"),
        ({"end_call": {"closing": {"outcome": "Bye <now>"}}}, "< or >"),
    ],
)
def test_closing_settings_are_checked(changes, error):
    base = spec_dict("http://127.0.0.1:1")
    base.update(changes)
    with pytest.raises(ValueError, match=error):
        AgentSpec.model_validate(base)


@pytest.mark.parametrize(
    ("clip", "write", "error"),
    [
        ("missing.wav", None, "not found"),
        ("../outside.wav", "../outside.wav", "inside the agent's folder"),
        ("slow.wav", "slow.wav:8000", "24 kHz"),
        ("song.mp3", "song.mp3:raw", "use a .wav"),
    ],
)
def test_bad_clips_fail_when_the_agent_loads(tmp_path, clip, write, error):
    import yaml

    agent_dir = tmp_path / "agents" / "desk"
    agent_dir.mkdir(parents=True)
    if write:
        name, _, kind = write.partition(":")
        target = agent_dir / name
        if kind == "raw":
            target.write_bytes(b"\x00\x01" * 100)
        else:
            write_clip(target, rate=int(kind or 24000))
    spec = spec_dict("http://127.0.0.1:1", outcome_audio=clip)
    (agent_dir / "agent.yaml").write_text(yaml.safe_dump(spec))
    (agent_dir / "prompt.md").write_text("You answer the phone.")
    with pytest.raises(SpecError, match=error):
        load_agent(str(agent_dir))


# --- second review: endings that must always finish --------------------------------------


async def test_a_caller_answering_the_fallback_does_not_stop_the_ending(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(says("Okay, take care!"))
        await until(lambda: say_exactly(FALLBACK_LINE) in cues(fake))
        await fake.emit(caller("thanks, bye"))  # the most common reply to a goodbye
        await fake.emit(says(FALLBACK_LINE))
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} wrap-up: nothing recorded."


async def test_an_outcome_recorded_during_the_fallback_is_recorded_as_late(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(says("Okay, take care!"))
        await until(lambda: say_exactly(FALLBACK_LINE) in cues(fake))
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: store.tool_calls(call.run_id))
        await fake.emit(says(FALLBACK_LINE))
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} wrap-up: recorded during the fallback."


async def test_a_lost_playback_mark_does_not_hold_the_closing_forever(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit({"type": "session.output_audio.delta", "delta": "QUFB"})  # never marked
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake), timeout=2.0)
        await stop(twilio, task)


async def test_a_long_conversation_is_never_cut_into_and_closes_at_the_next_lull(
    tmp_path, store, stub
):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        for _ in range(8):  # gate codes and read-backs, well past the closing delay
            await fake.emit(caller("the gate code is four four one "))
            await asyncio.sleep(0.1)
            await fake.emit(says("Got it, four four one. "))
            await asyncio.sleep(0.1)
        assert say_exactly(OUTCOME_LINE) not in cues(fake)  # never cued over the talk
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))  # the lull comes
        await fake.emit(says(OUTCOME_LINE))
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing spoken."


async def test_turns_are_kept_apart_when_checking_a_short_line(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(says("Okay, take care!"))
        await until(lambda: say_exactly(FALLBACK_LINE) in cues(fake))
        await fake.emit(says(" Talk soon"))  # still mid-sentence when the cue landed
        await fake.emit(caller("bye"))
        await fake.emit(says("Thanks for calling. Goodbye."))
        run_id = await asyncio.wait_for(task, 5)
    assert not fake.of("session.commentary.append")  # read correctly, not retried
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} wrap-up: nothing recorded."


@pytest.mark.parametrize("terminal", ["response.incomplete", "response.cancelled", None])
async def test_a_backend_response_that_never_completes_cannot_block_the_nudge(
    tmp_path, store, stub, monkeypatch, terminal
):
    from callctl.live import tools as live_tools

    monkeypatch.setattr(live_tools, "RESPONDING_MAX", 0.3)
    created = {"type": "response.event", "event": {"type": "response.created", "response": {}}}
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(created)
        if terminal:
            await fake.emit({"type": "response.event", "event": {"type": terminal, "response": {}}})
        else:
            await asyncio.sleep(0.4)  # no terminal event at all: it expires
        await fake.emit(says("One moment please."))
        await until(lambda: fake.of("response.create"))
        await stop(twilio, task)


async def test_caller_words_after_the_cue_do_not_hide_the_line(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(says("Great, I have you down for Friday morning with the technician."))
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))
        await fake.emit(caller("okay"))  # starts a new turn; nothing queued, so no barge-in
        await fake.emit(says(OUTCOME_LINE))
        run_id = await asyncio.wait_for(task, 5)
    assert not fake.of("session.commentary.append")
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing spoken."


async def test_a_played_event_for_another_clip_does_not_count(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task, play = await clip_call(tmp_path, store, stub, fake)
        await fake.emit(
            {"type": "session.output_audio.fixture.playing", "client_event_id": play["event_id"]}
        )
        await fake.emit({"type": "session.output_audio.fixture.played", "client_event_id": "other"})
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing clip sent, playback unconfirmed."


async def test_the_closing_waits_for_playback_once(tmp_path, store, stub):
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        waits = []
        real = call._play_out

        async def counted():
            waits.append(1)
            await real()

        call._play_out = counted
        call.closer._play_out_fn = counted
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))
        await fake.emit(says(OUTCOME_LINE))
        await asyncio.wait_for(task, 5)
    assert len(waits) == 1


# --- rendered clips (callctl agents clips) -----------------------------------------------


def write_rendered(tmp_path, line: str) -> bytes:
    from callctl.live import clips, protocol

    frames = b"\x10\x00" * 2400  # 0.1 s at 24 kHz
    clips.write_wav(tmp_path / clips.clip_rel(protocol.DEFAULT_MODEL, None, line), frames)
    return frames


async def test_a_rendered_clip_for_the_line_plays_with_no_cue(tmp_path, store, stub):
    frames = write_rendered(tmp_path, OUTCOME_LINE)
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: fake.of("session.output_audio.fixture.play"))
        play = fake.of("session.output_audio.fixture.play")[0]
        assert base64.b64decode(play["audio"]) == frames
        for kind in ("playing", "played"):
            await fake.emit(
                {
                    "type": f"session.output_audio.fixture.{kind}",
                    "client_event_id": play["event_id"],
                }
            )
        run_id = await asyncio.wait_for(task, 5)
    assert say_exactly(OUTCOME_LINE) not in cues(fake)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing spoken."


async def test_an_edited_line_never_plays_the_old_clip(tmp_path, store, stub):
    write_rendered(tmp_path, "You're booked. Goodbye.")  # rendered for an older line
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))
        assert not fake.of("session.output_audio.fixture.play")
        await stop(twilio, task)


async def test_the_agents_own_clip_wins_over_a_rendered_one(tmp_path, store, stub):
    write_rendered(tmp_path, OUTCOME_LINE)
    own = write_clip(tmp_path / "booked.wav")
    async with FakeLive() as fake:
        call, twilio, task = await start(
            make_agent(tmp_path, stub, outcome_audio="booked.wav"), store, fake
        )
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: fake.of("session.output_audio.fixture.play"))
        assert base64.b64decode(fake.of("session.output_audio.fixture.play")[0]["audio"]) == own
        await stop(twilio, task)


async def test_a_damaged_rendered_clip_is_cued_instead_of_ending_the_call(tmp_path, store, stub):
    from callctl.live import clips, protocol

    rel = clips.clip_rel(protocol.DEFAULT_MODEL, None, OUTCOME_LINE)
    (tmp_path / "clips").mkdir()
    (tmp_path / rel).write_text("version https://git-lfs.github.com/spec/v1\n")
    async with FakeLive() as fake:
        call, twilio, task = await start(make_agent(tmp_path, stub), store, fake)
        await fake.emit(fn_call("c1", "book_visit", {"day": "Friday"}))
        await until(lambda: say_exactly(OUTCOME_LINE) in cues(fake))
        await fake.emit(says(OUTCOME_LINE))
        run_id = await asyncio.wait_for(task, 5)
    assert ended(store, run_id) == f"{PLATFORM_HANGUP} closing spoken."
