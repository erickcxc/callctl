import json

import pytest
import yaml
from typer.testing import CliRunner

from callctl import providers
from callctl.cli import app
from callctl.engine import EngineError, build_services
from callctl.spec import SpecError, load_agent

runner = CliRunner()


@pytest.fixture
def agent_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["agents", "new", "a1"]).exit_code == 0
    return tmp_path / "agents/a1"


def _edit(agent_dir, **changes):
    path = agent_dir / "agent.yaml"
    data = yaml.safe_load(path.read_text())
    data.update(changes)
    path.write_text(yaml.safe_dump(data))


def test_every_provider_has_a_unique_name_and_known_kind() -> None:
    all_p = providers.all_providers()
    assert len({p.name for p in all_p}) == len(all_p)
    assert {p.kind for p in all_p} == {"realtime", "stt", "llm", "tts"}
    assert all(p.env.endswith("_API_KEY") for p in all_p)


def test_cascaded_spec_lists_its_providers(agent_dir) -> None:
    _edit(agent_dir, mode="cascaded")
    agent = load_agent("a1")
    assert agent.providers() == [
        ("stt", "deepgram"),
        ("llm", "openai"),
        ("tts", "cartesia"),
    ]


def test_unknown_provider_is_a_spec_error(agent_dir) -> None:
    _edit(agent_dir, cascaded={"tts": {"provider": "nope"}})
    with pytest.raises(SpecError, match="unknown tts provider 'nope'"):
        load_agent("a1")


def test_provider_kind_must_match(agent_dir) -> None:
    _edit(agent_dir, realtime={"provider": "openai"})
    with pytest.raises(SpecError, match="unknown realtime provider"):
        load_agent("a1")


def test_missing_key_names_the_env_var(agent_dir, monkeypatch) -> None:
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    _edit(agent_dir, mode="cascaded", cascaded={"stt": {"provider": "deepgram"}})
    with pytest.raises(EngineError, match="DEEPGRAM_API_KEY|not installed"):
        build_services(load_agent("a1"))


def test_greeting_handling_differs_by_mode(agent_dir) -> None:
    agent = load_agent("a1")
    assert "Open the call by saying exactly" in agent.system_instruction(with_greeting=True)
    assert "You already greeted" in agent.system_instruction(with_greeting=False)


def test_providers_command_never_prints_key_values(agent_dir, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-value-456")
    r = runner.invoke(app, ["providers", "--json"])
    assert r.exit_code == 0
    assert "not-a-real-value-456" not in r.stdout
    rows = {x["name"]: x for x in json.loads(r.stdout)}
    assert rows["gemini-live"]["status"] == "ready"
    assert "whisper-local" not in rows and "ollama" not in rows


def test_talk_reports_missing_cloud_key(agent_dir, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _edit(agent_dir, mode="cascaded", cascaded={"llm": {"provider": "openai"}})
    r = runner.invoke(app, ["agents", "talk", "a1", "--no-open"])
    assert r.exit_code == 1
    assert "OPENAI_API_KEY" in r.output
