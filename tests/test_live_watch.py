"""Safety timers on the direct Live runner: a stalled agent, a quiet caller, the wrap-up
note. The decisions are tested on a fake clock; one full fake call checks the wiring."""

import asyncio

import pytest
from fake_live import FakeLive, FakeTwilio, until

from callctl.live import watch as watch_mod
from callctl.live.bridge import GREET_NOW, LiveCall, TwilioLine
from callctl.live.session import LiveSession
from callctl.live.watch import NEVER_SPOKE, WAITING, CallWatch
from callctl.spec import WRAP_UP, Agent, AgentSpec, quiet_note
from callctl.store import CHECK_IN, PLATFORM_HANGUP, Store


def agent(tmp_path, direct: bool = True, **end_call) -> Agent:
    spec = AgentSpec(
        name="desk",
        greeting="Thanks for calling.",
        mode="realtime",
        realtime={"provider": "openai-live", "engine": "direct"},
        end_call={"max_duration_secs": 600, "silence_secs": 30, **end_call},
    )
    return Agent(spec=spec, path=tmp_path, prompt_text="Be brief.", runs_direct=direct)


class Rig:
    """A watch on a fake clock, with everything it sends, records and ends kept."""

    def __init__(self, a: Agent) -> None:
        self.now = 0.0
        self.sent: list[dict] = []
        self.notes: list[str] = []
        self.ended: list[str] = []
        self.busy = False
        self.closing = False

        async def send(event):
            self.sent.append(event)

        self.watch = CallWatch(
            a,
            send=send,
            record=self.notes.append,
            end=self.ended.append,
            busy=lambda: self.busy,
            closing=lambda: self.closing,
            greeting=GREET_NOW,
            clock=lambda: self.now,
        )

    async def at(self, t: float) -> None:
        """Move the clock to `t`, looking at the call every quarter second on the way."""
        while self.now < t:
            self.now = min(t, self.now + 0.25)
            await self.watch.step()

    def said(self) -> list[str]:
        return [e["content"] for e in self.sent if e["type"] == "session.instructions.append"]

    def context(self) -> list[str]:
        return [e["content"] for e in self.sent if e["type"] == "session.thinking.append"]


# --- a stalled agent --------------------------------------------------------------------------


async def test_an_agent_that_never_speaks_is_greeted_again_then_the_call_ends(tmp_path):
    rig = Rig(agent(tmp_path))
    await rig.at(7.75)
    assert rig.said() == [] and rig.ended == []
    await rig.at(8)
    assert rig.said() == [GREET_NOW]
    assert rig.notes == [f"{CHECK_IN} agent silent for 8 seconds at the start."]
    await rig.at(15.75)
    assert rig.ended == []
    await rig.at(16)
    assert rig.ended == [NEVER_SPOKE]
    await rig.at(40)
    assert rig.ended == [NEVER_SPOKE] and len(rig.said()) == 1  # ended once, nothing after


async def test_an_agent_silent_after_the_caller_is_nudged_once_then_left_to_the_quiet_timer(
    tmp_path,
):
    rig = Rig(agent(tmp_path))
    await rig.at(1)
    rig.watch.on_agent_audio()
    await rig.at(5)
    rig.watch.on_caller_words()  # the caller asks something; the agent says nothing
    await rig.at(13)
    assert rig.said() == [WAITING]
    assert rig.notes[-1] == f"{CHECK_IN} agent silent for 8 seconds after the caller."
    await rig.at(21)
    assert rig.ended == []  # "Bye!" looks the same: the stall timer never hangs up here
    rig.watch.on_caller_words()  # "Hello?"
    await rig.at(50.75)
    assert rig.said() == [WAITING]  # one nudge per agent reply
    await rig.at(51)  # quiet 30 s since the last words: the check-in
    assert len(rig.said()) == 2 and rig.said()[1] != WAITING
    await rig.at(80.75)
    assert rig.ended == []
    await rig.at(81)
    assert rig.ended == ["caller silent for 30 seconds after the check-in"]


async def test_an_agent_that_answers_the_nudge_gets_a_fresh_one_next_time(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.watch.on_agent_audio()
    rig.watch.on_caller_words()
    await rig.at(8)
    assert rig.said() == [WAITING]
    rig.watch.on_agent_audio()  # it answers
    rig.watch.on_caller_words()
    await rig.at(16)
    assert rig.said() == [WAITING, WAITING] and rig.ended == []


async def test_a_caller_still_talking_keeps_the_stall_clock_at_zero(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.watch.on_agent_audio()
    for t in range(0, 20, 2):  # a long story, words every two seconds
        await rig.at(t)
        rig.watch.on_caller_words()
    assert rig.said() == [] and rig.ended == []


async def test_a_late_transcript_of_words_already_answered_owes_no_reply(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.watch.on_agent_audio()
    rig.watch.on_caller_words(owes_reply=False)
    await rig.at(20)
    assert rig.said() == []  # no stall nudge at 8 s; only the quiet-caller clock restarted


async def test_a_running_tool_is_not_a_stall_or_a_silence(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.watch.on_agent_audio()
    rig.watch.on_caller_words()
    rig.busy = True  # a slow webhook: the agent waits, the caller waits
    await rig.at(45)
    assert rig.said() == [] and rig.ended == []
    rig.busy = False
    await rig.at(52.75)
    assert rig.said() == []  # the clock starts when the work stops
    await rig.at(53)
    assert rig.said() == [WAITING]


# --- a quiet caller ---------------------------------------------------------------------------


async def test_a_quiet_caller_gets_one_check_in_then_the_call_ends(tmp_path):
    a = agent(tmp_path)
    rig = Rig(a)
    await rig.at(2)
    rig.watch.on_agent_audio()  # the greeting starts playing
    rig.busy = True
    await rig.at(5)
    rig.busy = False  # it finished playing at 5 s
    await rig.at(34.75)
    assert rig.said() == []
    await rig.at(35)
    assert rig.said() == [quiet_note(a, 30)]
    assert rig.notes == [f"{CHECK_IN} caller quiet for 30 seconds."]
    rig.watch.on_agent_audio()  # "Are you still there?"
    rig.busy = True
    await rig.at(37)
    rig.busy = False
    await rig.at(66.75)
    assert rig.ended == []
    await rig.at(67)
    assert rig.ended == ["caller silent for 30 seconds after the check-in"]


async def test_the_call_ends_even_if_the_agent_ignores_the_check_in(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.watch.on_agent_audio()
    await rig.at(30)
    assert len(rig.said()) == 1
    await rig.at(59.75)
    assert rig.ended == []  # the note restarts the quiet clock
    await rig.at(60)  # the agent said nothing back: the quiet spell after the note ends it
    assert rig.ended == ["caller silent for 30 seconds after the check-in"]


async def test_the_agent_speaking_restarts_the_quiet_clock(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.watch.on_agent_audio()
    await rig.at(20)
    rig.watch.on_agent_audio()  # the agent says more on its own
    await rig.at(49.75)
    assert rig.said() == []
    await rig.at(50)
    assert len(rig.said()) == 1


async def test_caller_words_restart_the_quiet_clock(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.watch.on_agent_audio()
    await rig.at(29)
    rig.watch.on_caller_words(owes_reply=False)  # "mm-hm"
    await rig.at(58.75)
    assert rig.said() == []
    await rig.at(59)
    assert len(rig.said()) == 1


async def test_caller_words_earn_a_fresh_check_in(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.watch.on_agent_audio()
    await rig.at(30)
    rig.watch.on_caller_words()  # "Yes, sorry, I'm here."
    rig.watch.on_agent_audio()  # the agent answers
    await rig.at(60)
    assert len(rig.said()) == 2 and rig.ended == []  # a second check-in, not a hang-up


async def test_silence_checks_can_be_turned_off(tmp_path):
    rig = Rig(agent(tmp_path, silence_secs=0))
    rig.watch.on_agent_audio()
    await rig.at(300)
    assert rig.said() == [] and rig.ended == []


async def test_a_closing_in_progress_stands_the_watch_down(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.closing = True
    await rig.at(100)
    assert rig.said() == [] and rig.ended == []


# --- the wrap-up note -------------------------------------------------------------------------


async def test_one_minute_before_the_cap_the_agent_gets_a_silent_note_once(tmp_path):
    rig = Rig(agent(tmp_path, max_duration_secs=300, silence_secs=0))
    rig.watch.on_agent_audio()
    await rig.at(239.75)
    assert rig.context() == []
    await rig.at(240)
    assert rig.context() == [WRAP_UP]
    assert rig.said() == []  # context only: it never talks over the caller
    await rig.at(299)
    assert rig.context() == [WRAP_UP]


async def test_the_wrap_up_note_comes_even_during_a_closing(tmp_path):
    rig = Rig(agent(tmp_path, max_duration_secs=300, silence_secs=0))
    rig.closing = True
    await rig.at(240)
    assert rig.context() == [WRAP_UP]


async def test_a_call_that_ends_while_the_wrap_up_goes_out_sends_nothing_more(tmp_path):
    rig = Rig(agent(tmp_path, max_duration_secs=300, silence_secs=0))
    inner = rig.watch._send

    async def send_then_end(event):
        await inner(event)
        rig.watch.stop()  # the call ended (cap, caller hung up) while this note went out

    rig.watch._send = send_then_end
    rig.watch.on_agent_audio()
    await rig.at(232)
    rig.watch.on_caller_words()  # owed a reply, due for a stall nudge at 240 s
    await rig.at(240)
    assert rig.context() == [WRAP_UP]
    assert rig.said() == [] and rig.ended == []  # nothing after the stop


async def test_a_check_in_due_at_the_wrap_up_moment_waits_one_look(tmp_path):
    # Found by the model test in test_live_watch_model.py: the caller's quiet spell ran out on
    # the same tick as the wrap-up, and one look sent both notes at once.
    rig = Rig(agent(tmp_path, max_duration_secs=300, silence_secs=10))
    for t in range(0, 231, 5):  # a normal conversation up to 230 s
        await rig.at(t)
        rig.watch.on_caller_words(owes_reply=False)
        rig.watch.on_agent_audio()
    assert rig.said() == [] and rig.ended == []
    await rig.at(240)  # quiet since 230 s: the check-in falls due on the wrap-up tick
    assert len(rig.context()) == 1 and rig.said() == []  # the wrap-up alone: one note per look
    await rig.at(240.25)
    assert len(rig.said()) == 1  # the check-in, one look later


async def test_a_short_cap_gets_no_wrap_up_note(tmp_path):
    rig = Rig(agent(tmp_path, max_duration_secs=120, silence_secs=0))
    rig.watch.on_agent_audio()
    await rig.at(119)
    assert rig.context() == []


# --- what the agent is told -------------------------------------------------------------------


def test_the_direct_engine_tells_the_agent_about_the_notes_it_now_gets(tmp_path):
    text = agent(tmp_path).system_instruction()
    assert "You will get a note when one minute is left; then wrap up." in text
    assert "If the caller stays quiet for 30 seconds after you speak, you will get a note" in text
    assert "60 seconds" not in text  # the doubled no-note timeout is for Pipecat's Live path


def test_a_direct_agent_run_through_pipecat_keeps_the_no_note_rules(tmp_path):
    # `callctl agents talk` runs a direct agent in the browser on Pipecat, which cannot
    # deliver mid-call notes: it must not be promised them.
    a = agent(tmp_path, direct=False)
    text = a.system_instruction()
    assert "The line closes if the caller stays quiet for 60 seconds" in text
    assert "You will get a note" not in text
    assert (a.silence_timeout, a.silence_checks, a.wrap_up_at) == (60, False, None)


def test_the_direct_runner_marks_its_own_copy_of_the_agent(tmp_path):
    a = agent(tmp_path, direct=False)
    call = LiveCall(a, TwilioLine(FakeTwilio(), "MZ"), None, channel="sim")
    assert call.agent.runs_direct and not a.runs_direct


# --- wiring -----------------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")  # the fake Live server
    s = Store(tmp_path)
    yield s
    s.close()


async def test_a_live_session_that_never_speaks_ends_the_call_with_the_reason(
    tmp_path, store, monkeypatch
):
    monkeypatch.setattr(watch_mod, "STALL_SECS", 0.3)
    monkeypatch.setattr(watch_mod, "TICK", 0.02)
    async with FakeLive() as fake:
        twilio = FakeTwilio()
        call = LiveCall(
            agent(tmp_path),
            TwilioLine(twilio, "MZ"),
            store,
            channel="sim",
            session=LiveSession(url=fake.url),
        )
        run_id = await asyncio.wait_for(call.run(), 5)
    greets = [e for e in fake.of("session.instructions.append") if e["content"] == GREET_NOW]
    assert len(greets) == 2  # the greeting, then one nudge
    assert call.ended_by == NEVER_SPOKE
    texts = [t["text"] for t in store.turns(run_id) if t["role"] == "system"]
    assert f"{CHECK_IN} agent silent for 0 seconds at the start." in texts
    assert f"{PLATFORM_HANGUP} {NEVER_SPOKE}." in texts


async def test_agent_audio_and_caller_words_reach_the_watch(tmp_path, store, monkeypatch):
    monkeypatch.setattr(watch_mod, "STALL_SECS", 0.3)
    monkeypatch.setattr(watch_mod, "TICK", 0.02)
    async with FakeLive() as fake:
        twilio = FakeTwilio()
        call = LiveCall(
            agent(tmp_path),
            TwilioLine(twilio, "MZ"),
            store,
            channel="sim",
            session=LiveSession(url=fake.url),
        )
        task = asyncio.create_task(call.run())
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit({"type": "session.output_audio.delta", "delta": "QUFB"})  # greeting
        await asyncio.sleep(0.8)
        assert not task.done()  # the agent was heard: no stall, no greeting nudge
        await fake.emit({"type": "session.input_transcript.delta", "delta": "Is it open today?"})
        await until(
            lambda: any(e["content"] == WAITING for e in fake.of("session.instructions.append"))
        )
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    greets = [e for e in fake.of("session.instructions.append") if e["content"] == GREET_NOW]
    assert len(greets) == 1
    assert call.ended_by == "caller hung up"


# Wiring through a full fake call. FakeTwilio never echoes marks, so the line reports
# "playing" until the audio's length plus the grace period has passed.


@pytest.fixture
def fast(monkeypatch):
    from callctl.live import bridge

    monkeypatch.setattr(watch_mod, "STALL_SECS", 0.3)
    monkeypatch.setattr(watch_mod, "TICK", 0.02)
    monkeypatch.setattr(bridge, "PLAYBACK_GRACE", 0.1)


def live_call(a: Agent, store, fake):
    twilio = FakeTwilio()
    call = LiveCall(
        a, TwilioLine(twilio, "MZ"), store, channel="sim", session=LiveSession(url=fake.url)
    )
    return call, twilio, asyncio.create_task(call.run())


def audio(secs: float) -> dict:
    import base64

    return {
        "type": "session.output_audio.delta",
        "delta": base64.b64encode(b"\xff" * int(8000 * secs)).decode(),
    }


def check_ins(fake) -> list[dict]:
    return [
        e
        for e in fake.of("session.instructions.append")
        if e["content"].startswith("(The caller has said nothing")
    ]


async def test_a_lost_twilio_mark_does_not_switch_the_timers_off(tmp_path, store, fast):
    a = agent(tmp_path)
    a.spec.end_call.silence_secs = 1  # under the 5 s minimum, for a fast test
    async with FakeLive() as fake:
        call, twilio, task = live_call(a, store, fake)
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(audio(0.2))  # its mark never comes back
        await until(lambda: check_ins(fake), timeout=4)
        assert call.line.playing  # still "playing" by the line's count, yet the check-in came
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)


async def test_a_long_reply_still_playing_is_not_counted_as_silence(tmp_path, store, fast):
    a = agent(tmp_path)
    a.spec.end_call.silence_secs = 1
    async with FakeLive() as fake:
        call, twilio, task = live_call(a, store, fake)
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(audio(3.0))  # three seconds of speech, sent at once
        await asyncio.sleep(2.0)
        assert check_ins(fake) == []  # it is still playing
        await until(lambda: check_ins(fake), timeout=5)
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)


async def test_a_closing_in_progress_stands_the_watch_down_in_a_call(tmp_path, store, fast):
    from types import SimpleNamespace

    async with FakeLive() as fake:
        call, twilio, task = live_call(agent(tmp_path), store, fake)
        await until(lambda: fake.of("session.instructions.append"))
        # A closing under way (the Closer's own flag); the agent says nothing meanwhile.
        call.closer = SimpleNamespace(closing=True, played_out=False, tasks=[], stop=lambda: None)
        await asyncio.sleep(1.0)
        assert not task.done()
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    greets = [e for e in fake.of("session.instructions.append") if e["content"] == GREET_NOW]
    assert len(greets) == 1  # no stall nudge during the closing


async def test_a_late_transcript_owes_no_reply_in_a_call(tmp_path, store, fast):
    async with FakeLive() as fake:
        call, twilio, task = live_call(agent(tmp_path), store, fake)
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(
            {
                "type": "session.output_transcript.delta",
                "delta": "We're open until five.",
                "start_ms": 0,
                "end_ms": 5000,
            }
        )
        await fake.emit(audio(0.1))
        await asyncio.sleep(0.8)  # the reply has played
        # The caller's earlier words, transcribed after the agent already answered them.
        await fake.emit(
            {
                "type": "session.input_transcript.delta",
                "delta": "Are you open today?",
                "start_ms": 1000,
                "end_ms": 1500,
            }
        )
        await asyncio.sleep(1.0)
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert not [e for e in fake.of("session.instructions.append") if e["content"] == WAITING]


async def test_ending_the_call_stops_the_watch_before_the_play_out(tmp_path, store, fast):
    async with FakeLive() as fake:
        call, twilio, task = live_call(agent(tmp_path), store, fake)
        await until(lambda: call.watch is not None)
        call.end("call cap reached")  # the last words may play out for up to 10 seconds
        assert call.watch.done  # no nudge or check-in lands in that window
        await asyncio.wait_for(task, 5)


async def test_a_barge_in_question_owes_a_reply_even_when_transcribed_late(tmp_path, store, fast):
    async with FakeLive() as fake:
        call, twilio, task = live_call(agent(tmp_path), store, fake)
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(
            {
                "type": "session.output_transcript.delta",
                "delta": "Our hours today are from eight in the morning until",
                "start_ms": 0,
                "end_ms": 5000,
            }
        )
        await fake.emit(audio(5.0))
        # The caller cuts in mid-answer; the transcript is timed inside the agent's turn.
        await fake.emit(
            {
                "type": "session.input_transcript.delta",
                "delta": "Wait, what time do you close today?",
                "start_ms": 2000,
                "end_ms": 3000,
            }
        )
        await until(
            lambda: any(e["content"] == WAITING for e in fake.of("session.instructions.append"))
        )
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert twilio.of("clear")  # the agent was cut off


def line_call(tmp_path):
    return LiveCall(agent(tmp_path), TwilioLine(FakeTwilio(), "MZ"), None, channel="sim")


async def test_streamed_audio_adds_up_to_its_real_length(tmp_path):
    import time

    call = line_call(tmp_path)
    start = time.monotonic()
    for _ in range(100):  # two seconds of speech as 20 ms chunks
        await call._on_audio(audio(0.02))
    window = call._audio_until - start
    assert 1.95 < window < 2.1


async def test_audio_cut_off_by_a_barge_in_stops_counting(tmp_path):
    import time

    call = line_call(tmp_path)
    await call._on_audio(audio(6.0))
    await call._on_caller_words({"delta": "Wait,"})
    assert call._audio_until <= time.monotonic()


def test_a_running_tool_keeps_the_call_busy(tmp_path):
    from types import SimpleNamespace

    call = line_call(tmp_path)
    assert not call._busy()
    call.tools = SimpleNamespace(busy=True)  # a slow booking: never a stall or a silence
    assert call._busy()


async def test_caller_words_overlapping_the_agent_s_last_words_owe_a_reply(tmp_path, store, fast):
    async with FakeLive() as fake:
        call, twilio, task = live_call(agent(tmp_path), store, fake)
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(
            {
                "type": "session.output_transcript.delta",
                "delta": "Is there anything else?",
                "start_ms": 3000,
                "end_ms": 5000,
            }
        )
        await fake.emit(audio(0.1))
        await asyncio.sleep(0.3)  # the reply has played
        # The caller starts just before the agent's last word ends (approximate timing).
        await fake.emit(
            {
                "type": "session.input_transcript.delta",
                "delta": "Yes, can I book Friday at ten?",
                "start_ms": 4800,
                "end_ms": 7000,
            }
        )
        await until(
            lambda: any(e["content"] == WAITING for e in fake.of("session.instructions.append"))
        )
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)


async def test_a_fast_answer_to_a_barge_in_counts_as_heard(tmp_path, store, fast):
    async with FakeLive() as fake:
        call, twilio, task = live_call(agent(tmp_path), store, fake)
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(audio(4.0))
        await asyncio.sleep(0.5)
        await fake.emit({"type": "session.input_transcript.delta", "delta": "Wait, Saturdays?"})
        await asyncio.sleep(0.1)  # well inside the (patched) stall limit
        await fake.emit(audio(2.0))  # "Yes, we're open Saturdays until noon."
        await asyncio.sleep(1.5)
        assert not task.done()
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert not [e for e in fake.of("session.instructions.append") if e["content"] == WAITING]


async def test_a_barge_in_between_real_time_frames_still_owes_a_reply(tmp_path):
    from types import SimpleNamespace

    call = line_call(tmp_path)
    call._agent_last_ms = 5000
    seen: list[bool] = []
    call.watch = SimpleNamespace(
        on_agent_audio=lambda: None, on_caller_words=lambda owes_reply: seen.append(owes_reply)
    )
    await call._on_audio(audio(0.02))  # one 20 ms frame, streamed in real time
    await asyncio.sleep(0.03)  # the frame has just finished playing
    await call._on_caller_words({"delta": "Wait,", "start_ms": 2900, "end_ms": 3000})
    assert seen == [True]


async def test_no_check_in_while_the_agent_owes_a_reply(tmp_path):
    rig = Rig(agent(tmp_path, silence_secs=5))
    rig.watch.on_agent_audio()
    await rig.at(1)
    rig.watch.on_caller_words()
    await rig.at(8.75)  # quiet for over 5 s, but the agent owes the caller an answer
    assert rig.said() == []
    await rig.at(9)
    assert rig.said() == [WAITING]


@pytest.mark.parametrize(
    ("end_ms", "owes"), [(4990, False), (5000, False), (5010, True), (None, True)]
)
async def test_words_owe_a_reply_unless_they_ended_before_the_agent_s_last_words(
    tmp_path, end_ms, owes
):
    from types import SimpleNamespace

    call = line_call(tmp_path)
    call._agent_last_ms = 5000
    seen: list[bool] = []
    call.watch = SimpleNamespace(on_caller_words=lambda owes_reply: seen.append(owes_reply))
    await call._on_caller_words({"delta": "Friday.", "start_ms": 4000, "end_ms": end_ms})
    assert seen == [owes]


def recording_watch(seen: list[bool]):
    from types import SimpleNamespace

    return SimpleNamespace(
        on_agent_audio=lambda: None, on_caller_words=lambda owes_reply: seen.append(owes_reply)
    )


async def test_words_after_the_agent_s_goodbye_owe_no_reply(tmp_path):
    from types import SimpleNamespace

    call = line_call(tmp_path)
    seen: list[bool] = []
    call.watch = recording_watch(seen)
    call.closer = SimpleNamespace(
        goodbye_stands=True, closing=False, on_caller_words=lambda: None, on_barge_in=lambda: None
    )
    await call._on_caller_words({"delta": "Bye!", "start_ms": 7500, "end_ms": 7900})
    assert seen == [False]


async def test_empty_caller_words_do_not_reach_the_watch(tmp_path):
    call = line_call(tmp_path)
    seen: list[bool] = []
    call.watch = recording_watch(seen)
    await call._on_caller_words({"delta": "", "start_ms": 9000, "end_ms": 9100})
    assert seen == []


async def test_words_after_the_audio_is_confirmed_played_are_not_a_barge_in(tmp_path):
    call = line_call(tmp_path)
    call._agent_last_ms = 5000
    seen: list[bool] = []
    call.watch = recording_watch(seen)
    await call._on_audio(audio(2.0))
    call.line.marked("a1")  # Twilio confirms it played (sooner than the audio's length)
    await call._on_caller_words({"delta": "Right.", "start_ms": 4000, "end_ms": 4500})
    assert seen == [False]  # already answered, and nothing was cut off


async def test_unconfirmed_audio_is_trusted_for_the_grace_period_only(tmp_path):
    call = line_call(tmp_path)
    await call._on_audio(audio(0.02))  # its mark never comes back
    await asyncio.sleep(0.05)
    assert call._busy()  # past the audio's length, inside the grace period
    call._audio_until -= 5.0
    assert not call._busy()


async def test_a_caller_saying_hello_does_not_keep_a_silent_session_alive(tmp_path):
    rig = Rig(agent(tmp_path))
    for t in range(1, 20, 3):  # "Hello? Hello?" every three seconds; the agent never speaks
        await rig.at(t)
        rig.watch.on_caller_words()
    assert rig.ended == [NEVER_SPOKE]


async def test_words_owing_no_reply_leave_a_reply_already_owed(tmp_path):
    rig = Rig(agent(tmp_path))
    rig.watch.on_agent_audio()
    rig.watch.on_caller_words()  # a question
    await rig.at(2)
    rig.watch.on_caller_words(owes_reply=False)  # then a late transcript of older words
    await rig.at(8)
    assert rig.said() == [WAITING]


def goodbye_closer():
    from types import SimpleNamespace

    closer = SimpleNamespace(goodbye_stands=True, closing=False, on_barge_in=lambda: None)
    # Like the real Closer: caller words clear the standing goodbye.
    closer.on_caller_words = lambda: setattr(closer, "goodbye_stands", False)
    return closer


async def test_the_goodbye_is_read_before_the_closer_clears_it(tmp_path):
    call = line_call(tmp_path)
    seen: list[bool] = []
    call.watch = recording_watch(seen)
    call.closer = goodbye_closer()
    await call._on_caller_words({"delta": "Bye!", "start_ms": 7500, "end_ms": 7900})
    assert seen == [False]


async def test_cutting_off_the_goodbye_with_a_question_owes_a_reply(tmp_path):
    call = line_call(tmp_path)
    call._agent_last_ms = 9000
    seen: list[bool] = []
    call.watch = recording_watch(seen)
    call.closer = goodbye_closer()
    await call._on_audio(audio(3.0))  # the goodbye is still playing
    await call._on_caller_words(
        {"delta": "Wait, what's the address?", "start_ms": 7000, "end_ms": 8000}
    )
    assert seen == [True]
