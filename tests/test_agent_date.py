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
