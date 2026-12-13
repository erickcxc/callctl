"""OpenAI Live (gpt-live-1) hands tool work to a backend model and runs its own turns.

Without a backend configured, Pipecat declines every delegation, so the agent can never
check a calendar or book: it tells the caller its system is down. And with callctl's own
voice detection on top of the model's turn detection, one caller sentence lands as two
turns. Found on simulated calls, 2026-12-13.
"""

import pytest

from callctl import providers
from callctl.spec import Agent, AgentSpec


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def live(**realtime):
    return providers.get("openai-live", "realtime").build({**realtime}, "system")


def test_tools_have_a_backend_to_run_on():
    svc = live()
    delegation = svc._delegation
    assert isinstance(delegation, type(svc).ResponsesDelegation)
    assert delegation.settings.model == providers.OPENAI_LIVE_BACKEND


def test_backend_model_can_be_set_per_agent(tmp_path):
    spec = AgentSpec(
        name="a1",
        greeting="hi",
        mode="realtime",
        realtime={"provider": "openai-live", "backend_model": "gpt-5.4"},
    )
    a = Agent(spec=spec, path=tmp_path, prompt_text="p")
    svc = providers.get("openai-live", "realtime").build(a.spec.realtime.model_dump(), "s")
    assert svc._delegation.settings.model == "gpt-5.4"


def test_backend_model_is_only_for_openai_live(tmp_path):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AgentSpec(
            name="a1",
            greeting="hi",
            mode="realtime",
            realtime={"provider": "gemini-live", "backend_model": "gpt-5.4"},
        )


def test_openai_live_runs_its_own_turns():
    assert providers.REGISTRY["openai-live"].own_turns is True
    assert providers.REGISTRY["gemini-live"].own_turns is False


def test_engine_hands_turns_to_the_model(tmp_path):
    from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

    from callctl.engine import user_params

    a = Agent(
        spec=AgentSpec(
            name="a1", greeting="hi", mode="realtime", realtime={"provider": "openai-live"}
        ),
        path=tmp_path,
        prompt_text="p",
    )
    p = user_params(a)
    assert isinstance(p.user_turn_strategies, ExternalUserTurnStrategies)
    assert p.user_turn_strategies.enable_interruptions is False
    assert p.vad_analyzer is None  # no second, competing turn detector
    assert p.user_idle_timeout == a.silence_timeout


def test_other_agents_keep_local_voice_detection(tmp_path):
    from callctl.engine import user_params

    a = Agent(spec=AgentSpec(name="a1", greeting="hi"), path=tmp_path, prompt_text="p")
    p = user_params(a)
    assert p.vad_analyzer is not None
    assert p.user_turn_strategies is None
