import json

import pytest
from typer.testing import CliRunner

from callctl.cli import app
from callctl.spec import SpecError, load_agent
from callctl.store import Store

runner = CliRunner()


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_new_then_validate_and_list(project) -> None:
    r = runner.invoke(app, ["agents", "new", "front-desk"])
    assert r.exit_code == 0, r.output
    assert (project / "agents/front-desk/agent.yaml").exists()
    assert runner.invoke(app, ["agents", "validate", "front-desk"]).exit_code == 0
    rows = json.loads(runner.invoke(app, ["agents", "list", "--json"]).stdout)
    assert rows == [{"name": "front-desk", "mode": "realtime", "ok": True, "error": None}]


def test_new_rejects_bad_name_and_duplicates(project) -> None:
    assert runner.invoke(app, ["agents", "new", "Front Desk"]).exit_code == 1
    runner.invoke(app, ["agents", "new", "a1"])
    assert runner.invoke(app, ["agents", "new", "a1"]).exit_code == 1


def test_validate_reports_bad_field(project) -> None:
    runner.invoke(app, ["agents", "new", "a1"])
    spec = project / "agents/a1/agent.yaml"
    spec.write_text(spec.read_text() + "unknown_key: 1\n")
    r = runner.invoke(app, ["agents", "validate", "a1", "--json"])
    assert r.exit_code == 1
    assert "unknown_key" in json.loads(r.stdout)["error"]


def test_missing_prompt_file(project) -> None:
    runner.invoke(app, ["agents", "new", "a1"])
    (project / "agents/a1/prompt.md").unlink()
    with pytest.raises(SpecError, match="prompt file not found"):
        load_agent("a1")


def test_system_instruction_carries_greeting(project) -> None:
    runner.invoke(app, ["agents", "new", "a1"])
    agent = load_agent("a1")
    assert agent.spec.greeting in agent.system_instruction()


def test_talk_requires_key(project, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    runner.invoke(app, ["agents", "new", "a1"])
    r = runner.invoke(app, ["agents", "talk", "a1", "--no-open"])
    assert r.exit_code == 1
    assert "GEMINI_API_KEY" in r.output


def test_calls_transcript_and_latency(project) -> None:
    store = Store()
    run_id = store.start_run("a1", "browser")
    store.add_turn(run_id, "agent", "Hello, how can I help?")
    store.add_turn(run_id, "caller", "My sink is leaking.")
    store.add_turn(run_id, "agent", "Sorry to hear that.", interrupted=True)
    store.add_latency(run_id, "first_speech", 0.9)
    store.add_latency(run_id, "turn", 1.0)
    store.add_latency(run_id, "turn", 2.0)
    store.end_run(run_id)
    store.close()

    listed = json.loads(runner.invoke(app, ["calls", "list", "--json"]).stdout)
    assert listed[0]["id"] == run_id and listed[0]["status"] == "completed"

    t = json.loads(runner.invoke(app, ["calls", "transcript", run_id[:6], "--json"]).stdout)
    assert [x["role"] for x in t["turns"]] == ["agent", "caller", "agent"]
    assert t["turns"][2]["interrupted"] is True

    lat = json.loads(runner.invoke(app, ["calls", "latency", "last", "--json"]).stdout)
    assert lat["summary"] == {"turns": 2, "avg": 1.5, "p50": 2.0, "max": 2.0, "first_speech": 0.9}


def test_calls_unknown_run(project) -> None:
    Store().close()
    r = runner.invoke(app, ["calls", "transcript", "zzz"])
    assert r.exit_code == 1
