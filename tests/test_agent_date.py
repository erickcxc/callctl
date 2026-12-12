from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from callctl.spec import Agent, AgentSpec, load_agent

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


def test_timezone_falls_back_to_business_yaml(tmp_path):
    (tmp_path / "business.yaml").write_text("name: X\ntimezone: America/Los_Angeles\n")
    text = agent(tmp_path).system_instruction(now=FRIDAY_NIGHT_UTC)
    assert "Friday, December 11, 2026, 6:34 PM" in text


def test_timezone_falls_back_to_this_machine(tmp_path):
    text = agent(tmp_path).system_instruction()
    assert "Right now it is" in text


def test_unknown_timezone_is_rejected():
    with pytest.raises(ValidationError, match="unknown time zone"):
        AgentSpec(name="a1", greeting="hi", timezone="Mars/Olympus")


def test_example_agent_has_a_timezone():
    from pathlib import Path

    a = load_agent("front-desk", Path(__file__).parent.parent)
    assert a.spec.timezone == "America/Detroit"
