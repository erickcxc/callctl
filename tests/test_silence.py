"""A caller who goes quiet must not hold the line open (#4).

Agents sometimes say goodbye without calling end_call, and real callers often wait for
the business to hang up. The platform owns the line: after a quiet spell it gives the
agent one chance to close the call itself, then hangs up.
"""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from callctl.spec import Agent, AgentSpec
from callctl.store import CHECK_IN, PLATFORM_HANGUP, Store


def agent(tmp_path, **spec) -> Agent:
    return Agent(spec=AgentSpec(name="a1", greeting="hi", **spec), path=tmp_path, prompt_text="p")


class FakeWorker:
    def __init__(self):
        self.frames: list = []

    async def queue_frame(self, frame):
        self.frames.append(frame)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "c.db")


def test_silence_limit_defaults_and_bounds(tmp_path):
    assert agent(tmp_path).spec.end_call.silence_secs == 30
    assert agent(tmp_path, end_call={"silence_secs": 0}).silence_timeout is None  # off
    with pytest.raises(ValidationError):
        agent(tmp_path, end_call={"silence_secs": 3})
    with pytest.raises(ValidationError):
        agent(tmp_path, end_call={"silence_secs": 121})


def test_agents_that_take_notes_check_once_before_hanging_up(tmp_path):
    a = agent(tmp_path)
    assert a.silence_timeout == 30
    assert a.silence_checks is True
    assert "quiet for 30 seconds" in a.system_instruction()
    assert "you will get a note" in a.system_instruction()


def test_silence_off_leaves_it_out_of_the_prompt(tmp_path):
    a = agent(tmp_path, end_call={"silence_secs": 0})
    assert "quiet" not in a.system_instruction()


def test_openai_live_waits_twice_as_long_with_no_note(tmp_path):
    # It can't take a note mid-call, so there is no check-in: the platform waits two quiet
    # spells and hangs up.
    a = agent(tmp_path, mode="realtime", realtime={"provider": "openai-live"})
    assert a.silence_timeout == 60
    assert a.silence_checks is False
    assert "quiet for 60 seconds" in a.system_instruction()


async def test_first_quiet_spell_asks_the_agent_to_close_or_check(tmp_path, store):
    from pipecat.frames.frames import EndFrame, LLMMessagesAppendFrame

    from callctl.engine import SilenceWatch, quiet_note

    run = store.start_run("a1", "sim")
    worker = FakeWorker()
    watch = SilenceWatch(worker, agent(tmp_path), store, run)

    assert await watch.on_idle() == "checked"
    (note,) = worker.frames
    assert isinstance(note, LLMMessagesAppendFrame)
    assert note.messages == [{"role": "user", "content": quiet_note(watch.agent, 30)}]
    assert note.run_llm is True  # the agent answers now: a goodbye and end_call, or a check

    assert await watch.on_idle() == "ended"
    assert isinstance(worker.frames[-1], EndFrame)
    checked, ended = store.turns(run)  # the trace shows the check-in and why it ended
    assert checked["role"] == ended["role"] == "system"
    assert checked["text"].startswith(CHECK_IN)
    assert ended["text"].startswith(PLATFORM_HANGUP) and "60 seconds" in ended["text"]
    assert await watch.on_idle() == "ended"  # never a second hang-up
    assert sum(isinstance(f, EndFrame) for f in worker.frames) == 1


async def test_caller_speaking_resets_the_check(tmp_path, store):
    from pipecat.frames.frames import EndFrame

    from callctl.engine import SilenceWatch

    run = store.start_run("a1", "sim")
    worker = FakeWorker()
    watch = SilenceWatch(worker, agent(tmp_path), store, run)

    assert await watch.on_idle() == "checked"
    watch.on_caller()  # "yes, I'm here"
    assert await watch.on_idle() == "checked"  # a fresh quiet spell gets a fresh check
    assert not any(isinstance(f, EndFrame) for f in worker.frames)


async def test_no_note_provider_hangs_up_on_the_first_idle(tmp_path, store):
    from pipecat.frames.frames import EndFrame

    from callctl.engine import SilenceWatch

    run = store.start_run("a1", "sim")
    worker = FakeWorker()
    a = agent(tmp_path, mode="realtime", realtime={"provider": "openai-live"})
    watch = SilenceWatch(worker, a, store, run)

    assert await watch.on_idle() == "ended"
    assert [type(f) for f in worker.frames] == [EndFrame]
    assert "60 seconds" in store.turns(run)[0]["text"]


def test_note_never_names_a_tool_the_agent_lacks(tmp_path):
    from callctl.engine import quiet_note

    assert "end_call" in quiet_note(agent(tmp_path), 30)
    assert "end_call" not in quiet_note(agent(tmp_path, end_call={"tool": False}), 30)


async def test_silent_answer_to_the_check_in_still_closes_the_line(tmp_path, store, monkeypatch):
    # The idle timer restarts only when the agent speaks. If the model answers the note
    # with nothing, a backstop must close the line instead of leaving it open to the cap.
    from pipecat.frames.frames import EndFrame

    from callctl import engine

    monkeypatch.setattr(engine, "CHECK_IN_GRACE_SECS", 0)
    run = store.start_run("a1", "sim")
    worker = FakeWorker()
    watch = engine.SilenceWatch(worker, agent(tmp_path, end_call={"silence_secs": 5}), store, run)
    watch.agent.spec.end_call.silence_secs = 0  # backstop delay = silence_secs + grace = 0
    assert await watch.on_idle() == "checked"
    await asyncio.sleep(0.05)
    assert isinstance(worker.frames[-1], EndFrame)
    assert store.turns(run)[-1]["text"].startswith(PLATFORM_HANGUP)


async def test_caller_words_cancel_the_backstop(tmp_path, store, monkeypatch):
    from pipecat.frames.frames import EndFrame

    from callctl import engine

    monkeypatch.setattr(engine, "CHECK_IN_GRACE_SECS", 0)
    run = store.start_run("a1", "sim")
    worker = FakeWorker()
    watch = engine.SilenceWatch(worker, agent(tmp_path, end_call={"silence_secs": 5}), store, run)
    watch.agent.spec.end_call.silence_secs = 0
    assert await watch.on_idle() == "checked"
    watch.on_caller()  # "still here"
    await asyncio.sleep(0.05)
    assert not any(isinstance(f, EndFrame) for f in worker.frames)


def test_quiet_timer_is_set_on_the_caller_side(tmp_path):
    from callctl.engine import user_params

    assert user_params(agent(tmp_path)).user_idle_timeout == 30
    assert user_params(agent(tmp_path, end_call={"silence_secs": 0})).user_idle_timeout == 0


class FakeWatch:
    def __init__(self):
        self.idle = 0
        self.caller = 0
        self.sound = 0

    async def on_idle(self):
        self.idle += 1

    def on_caller(self):
        self.caller += 1

    def on_caller_sound(self):
        self.sound += 1


async def test_aggregator_events_reach_the_watch_and_noise_does_not_reset_it(tmp_path):
    # Wiring, not just the class: deleting a handler must fail a test.
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
    )

    from callctl.engine import CONNECTED, user_params, watch_silence

    user_agg, _ = LLMContextAggregatorPair(LLMContext([]), user_params=user_params(agent(tmp_path)))
    watch = FakeWatch()
    watch_silence(user_agg, watch)

    await user_agg._call_event_handler("on_user_turn_idle")
    await user_agg._call_event_handler("on_user_turn_started", None)  # a cough: no words
    await user_agg._call_event_handler("on_user_turn_message_added", SimpleNamespace(content=""))
    await user_agg._call_event_handler(
        "on_user_turn_message_added", SimpleNamespace(content=CONNECTED)
    )
    await user_agg._call_event_handler(
        "on_user_turn_message_added", SimpleNamespace(content="Yes, I'm here.")
    )
    await asyncio.sleep(0.05)
    assert watch.idle == 1
    assert watch.caller == 1  # only real words reset the check-in
    assert watch.sound == 1  # any turn start stops the backstop


async def test_caller_who_starts_talking_is_never_cut_off_by_the_backstop(
    tmp_path, store, monkeypatch
):
    # The transcript (and so on_caller) arrives only at the end of a turn. A caller who
    # starts a long answer just before the backstop is due must not be hung up on.
    from pipecat.frames.frames import EndFrame

    from callctl import engine

    monkeypatch.setattr(engine, "CHECK_IN_GRACE_SECS", 0)
    run = store.start_run("a1", "sim")
    worker = FakeWorker()
    watch = engine.SilenceWatch(worker, agent(tmp_path, end_call={"silence_secs": 5}), store, run)
    watch.agent.spec.end_call.silence_secs = 0
    assert await watch.on_idle() == "checked"
    watch.on_caller_sound()  # starts talking; words not transcribed yet
    await asyncio.sleep(0.05)
    assert not any(isinstance(f, EndFrame) for f in worker.frames)
    # It was only noise: the check-in stays spent, so the next quiet spell hangs up.
    assert await watch.on_idle() == "ended"
    assert store.turns(run)[-1]["text"].startswith(PLATFORM_HANGUP)


async def test_backstop_hang_up_says_what_happened(tmp_path, store, monkeypatch):
    from callctl import engine

    monkeypatch.setattr(engine, "CHECK_IN_GRACE_SECS", 0)
    run = store.start_run("a1", "sim")
    watch = engine.SilenceWatch(
        FakeWorker(), agent(tmp_path, end_call={"silence_secs": 5}), store, run
    )
    watch.agent.spec.end_call.silence_secs = 0
    await watch.on_idle()
    await asyncio.sleep(0.05)
    assert "after the check-in" in store.turns(run)[-1]["text"]
    assert watch._backstop is None
