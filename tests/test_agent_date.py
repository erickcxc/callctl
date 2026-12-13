from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from callctl.spec import Agent, AgentSpec, SpecError, load_agent

# Friday 9:34 PM in Detroit is already Saturday in UTC: the case that broke (#3).
FRIDAY_NIGHT_UTC = datetime(2026, 12, 12, 2, 34, tzinfo=UTC)


def agent(tmp_path, **spec) -> Agent:
    return Agent(spec=AgentSpec(name="a1", greeting="hi", **spec), path=tmp_path, prompt_text="p")


def test_agent_is_told_the_local_date_not_utc(tmp_path):
    text = agent(tmp_path, timezone="America/Detroit").system_instruction(now=FRIDAY_NIGHT_UTC)
    assert "Friday, December 11, 2026, 9:34 PM" in text
    assert "(EST)" in text
    assert "Saturday" not in text


def test_date_comes_before_the_call_rules(tmp_path):
    text = agent(tmp_path, timezone="America/Detroit").system_instruction(now=FRIDAY_NIGHT_UTC)
    assert text.index("Right now it is") < text.index("This is a live voice call")


def write_agent(root, extra_spec: str = "", business: str | None = None):
    folder = root / "agents" / "a1"
    folder.mkdir(parents=True)
    (folder / "agent.yaml").write_text(f"name: a1\ngreeting: hi\n{extra_spec}")
    (folder / "prompt.md").write_text("p")
    if business is not None:
        (folder / "business.yaml").write_text(business)
    return folder


def test_timezone_falls_back_to_business_yaml(tmp_path):
    write_agent(tmp_path, business="name: X\ntimezone: America/Los_Angeles\n")
    a = load_agent("a1", tmp_path)
    assert a.timezone_set
    assert "Friday, December 11, 2026, 6:34 PM" in a.system_instruction(now=FRIDAY_NIGHT_UTC)


@pytest.mark.parametrize(
    "business",
    ["timezone: America/Detriot\n", "timezone: America\n", "- just\n- a list\n", "{oops\n"],
)
def test_bad_business_yaml_fails_at_load_not_mid_call(tmp_path, business):
    write_agent(tmp_path, business=business)
    with pytest.raises(SpecError, match="business.yaml"):
        load_agent("a1", tmp_path)


def test_agent_yaml_timezone_wins_over_business_yaml(tmp_path):
    write_agent(tmp_path, "timezone: America/Detroit\n", "timezone: America/Los_Angeles\n")
    assert "9:34 PM" in load_agent("a1", tmp_path).system_instruction(now=FRIDAY_NIGHT_UTC)


def test_timezone_falls_back_to_this_machine_and_says_so(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from callctl.cli import app

    a = agent(tmp_path)
    assert not a.timezone_set
    assert "Right now it is" in a.system_instruction()
    write_agent(tmp_path)
    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(app, ["agents", "validate", "a1"])
    assert "no timezone" in r.output


@pytest.mark.parametrize("zone", ["Mars/Olympus", "America", "", "../etc"])
def test_unknown_timezone_is_rejected(zone):
    with pytest.raises(ValidationError, match="unknown time zone"):
        AgentSpec(name="a1", greeting="hi", timezone=zone)


def test_new_agents_start_with_a_timezone(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from callctl.cli import app

    monkeypatch.chdir(tmp_path)
    CliRunner().invoke(app, ["agents", "new", "a2"])
    assert load_agent("a2").timezone_set


def test_example_agent_has_a_timezone():
    from pathlib import Path

    a = load_agent("front-desk", Path(__file__).parent.parent)
    assert a.spec.timezone == "America/Detroit"


# The call cap. Models have no clock, so the agent is told the cap up front and warned
# one minute before it, instead of being cut off mid-sentence.


def test_agent_is_told_its_call_limit(tmp_path):
    text = agent(tmp_path, timezone="America/Detroit").system_instruction(now=FRIDAY_NIGHT_UTC)
    assert "This call ends automatically after 10 minutes." in text
    assert "note when one minute is left" in text
    assert text.index("Right now it is") < text.index("This call ends") < text.index("live voice")


@pytest.mark.parametrize(
    ("secs", "said", "warned"),
    [(90, "90 seconds", False), (120, "2 minutes", False), (180, "3 minutes", True)],
)
def test_short_caps_skip_the_warning(tmp_path, secs, said, warned):
    a = agent(tmp_path, timezone="America/Detroit", end_call={"max_duration_secs": secs})
    text = a.system_instruction(now=FRIDAY_NIGHT_UTC)
    assert f"ends automatically after {said}." in text
    assert ("one minute is left" in text) is warned


class FakeWorker:
    def __init__(self):
        self.frames: list = []

    async def queue_frame(self, frame):
        self.frames.append(frame)


async def test_timer_warns_then_ends(tmp_path):
    from pipecat.frames.frames import EndFrame, LLMMessagesAppendFrame

    from callctl.engine import WRAP_UP, call_timer

    slept: list[float] = []

    async def sleep(secs):
        slept.append(secs)

    worker = FakeWorker()
    await call_timer(worker, agent(tmp_path), "r1", sleep=sleep)
    assert slept == [540, 60]  # warned at 9:00, ended at 10:00
    note, end = worker.frames
    assert isinstance(note, LLMMessagesAppendFrame)
    assert note.messages == [{"role": "user", "content": WRAP_UP}]
    assert note.run_llm is False  # never makes the agent talk over the caller
    assert isinstance(end, EndFrame)


async def test_timer_without_warning_just_ends(tmp_path):
    from pipecat.frames.frames import EndFrame

    from callctl.engine import call_timer

    slept: list[float] = []

    async def sleep(secs):
        slept.append(secs)

    worker = FakeWorker()
    await call_timer(worker, agent(tmp_path, end_call={"max_duration_secs": 90}), "r1", sleep)
    assert slept == [90]
    assert [type(f) for f in worker.frames] == [EndFrame]


async def test_openai_live_is_not_promised_a_note_it_cannot_get(tmp_path):
    # Pipecat's OpenAI Live service sends only the starting context, so a mid-call note
    # would never arrive. The agent is told the cap, not promised a warning.
    from pipecat.frames.frames import EndFrame

    from callctl.engine import call_timer

    a = agent(tmp_path, mode="realtime", realtime={"provider": "openai-live"})
    text = a.system_instruction(now=FRIDAY_NIGHT_UTC)
    assert "ends automatically after 10 minutes." in text
    assert "one minute is left" not in text
    slept: list[float] = []

    async def sleep(secs):
        slept.append(secs)

    worker = FakeWorker()
    await call_timer(worker, a, "r1", sleep)
    assert slept == [600]
    assert [type(f) for f in worker.frames] == [EndFrame]


def test_gemini_live_gets_the_note(tmp_path):
    a = agent(tmp_path, mode="realtime", realtime={"provider": "gemini-live"})
    assert a.wrap_up_at == 540
