"""A caller who goes quiet must not hold the line open (#4).

Agents sometimes say goodbye without calling end_call, and real callers often wait for
the business to hang up. The platform owns the line: after a quiet spell it gives the
agent one chance to close the call itself, then hangs up.
"""

import pytest
from pydantic import ValidationError

from callctl.spec import Agent, AgentSpec
from callctl.store import Store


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
    assert agent(tmp_path).spec.end_call.silence_secs == 15
    assert agent(tmp_path, end_call={"silence_secs": 0}).silence_timeout is None  # off
    with pytest.raises(ValidationError):
        agent(tmp_path, end_call={"silence_secs": 3})
    with pytest.raises(ValidationError):
        agent(tmp_path, end_call={"silence_secs": 121})


def test_agents_that_take_notes_check_once_before_hanging_up(tmp_path):
    a = agent(tmp_path)
    assert a.silence_timeout == 15
    assert a.silence_checks is True
    assert "quiet for 15 seconds" in a.system_instruction()


def test_openai_live_waits_twice_as_long_with_no_note(tmp_path):
    # It can't take a note mid-call, so there is no check-in: the platform waits two quiet
    # spells and hangs up.
    a = agent(tmp_path, mode="realtime", realtime={"provider": "openai-live"})
    assert a.silence_timeout == 30
    assert a.silence_checks is False
    assert "quiet for 30 seconds" in a.system_instruction()


async def test_first_quiet_spell_asks_the_agent_to_close_or_check(tmp_path, store):
    from pipecat.frames.frames import EndFrame, LLMMessagesAppendFrame

    from callctl.engine import QUIET, SilenceWatch

    run = store.start_run("a1", "sim")
    worker = FakeWorker()
    watch = SilenceWatch(worker, agent(tmp_path), store, run)

    assert await watch.on_idle() == "checked"
    (note,) = worker.frames
    assert isinstance(note, LLMMessagesAppendFrame)
    assert note.messages == [{"role": "user", "content": QUIET.format(secs=15)}]
    assert note.run_llm is True  # the agent answers now: a goodbye and end_call, or a check

    assert await watch.on_idle() == "ended"
    assert isinstance(worker.frames[-1], EndFrame)
    (turn,) = store.turns(run)
    assert turn["role"] == "system"
    assert "30 seconds" in turn["text"]  # the trace says why the call ended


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
    assert "30 seconds" in store.turns(run)[0]["text"]
