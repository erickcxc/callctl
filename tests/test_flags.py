import json
import sqlite3

import pytest
from typer.testing import CliRunner

from callctl.cli import app
from callctl.spec import SpecError, load_agent, render_prompt
from callctl.store import MIGRATIONS, Store

runner = CliRunner()

# The runs table as the first release created it, before any migration.
PRE_FLAGS_SCHEMA = """
create table runs (
  id text primary key,
  agent text not null,
  channel text not null,
  started_at text not null,
  ended_at text,
  status text not null default 'active'
);
insert into runs (id, agent, channel, started_at) values ('old1', 'a1', 'sim', '2026-12-10');
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner.invoke(app, ["agents", "new", "a1"])
    spec = tmp_path / "agents/a1/agent.yaml"
    spec.write_text(spec.read_text() + "flags:\n  confirm_date: false\n  new_voice: true\n")
    return tmp_path


def test_flags_load_and_read(project):
    agent = load_agent("a1")
    assert agent.flag("confirm_date") is False
    assert agent.flag("new_voice") is True
    with pytest.raises(KeyError, match="not declared"):
        agent.flag("confirm_dat")  # a typo fails loudly, never reads as off


def test_overrides(project):
    agent = load_agent("a1").with_flags(["confirm_date=on", "new_voice=off"])
    assert agent.spec.flags == {"confirm_date": True, "new_voice": False}
    assert load_agent("a1").spec.flags["confirm_date"] is False  # the original is untouched
    with pytest.raises(SpecError, match="unknown flag"):
        load_agent("a1").with_flags(["nope=on"])
    with pytest.raises(SpecError, match="name=on or name=off"):
        load_agent("a1").with_flags(["confirm_date=maybe"])
    with pytest.raises(SpecError, match="name=on or name=off"):
        load_agent("a1").with_flags(["confirm_date"])


def test_bad_flag_name(project):
    spec = project / "agents/a1/agent.yaml"
    spec.write_text(spec.read_text() + "  Bad-Name: true\n")
    with pytest.raises(SpecError, match="flag names"):
        load_agent("a1")


def test_flags_saved_on_the_run_and_shown(project):
    store = Store()
    agent = load_agent("a1").with_flags(["confirm_date=on"])
    run_id = store.start_run("a1", "sim", flags=agent.spec.flags)
    store.add_turn(run_id, "caller", "hi")
    store.end_run(run_id)
    assert store.run_flags(run_id) == {"confirm_date": True, "new_voice": True}
    store.close()
    r = runner.invoke(app, ["calls", "transcript", "last"])
    assert "flags: confirm_date=on new_voice=on" in r.output
    data = json.loads(runner.invoke(app, ["calls", "transcript", "last", "--json"]).stdout)
    assert data["flags"] == {"confirm_date": True, "new_voice": True}


def test_runs_without_flags(project):
    store = Store()
    run_id = store.start_run("a1", "sim")
    assert store.run_flags(run_id) == {}
    assert store.run_flags("missing") == {}


def test_opens_a_database_made_before_flags(tmp_path):
    db_dir = tmp_path / ".callctl"
    db_dir.mkdir()
    old = sqlite3.connect(db_dir / "callctl.db")
    old.executescript(PRE_FLAGS_SCHEMA)
    old.close()

    store = Store(tmp_path)
    cols = {r[1] for r in store.db.execute("pragma table_info(runs)")}
    assert "flags" in cols
    assert store.db.execute("pragma user_version").fetchone()[0] == len(MIGRATIONS)
    assert store.run_flags("old1") == {}  # old calls read as no flags
    run_id = store.start_run("a1", "sim", flags={"x": True})
    assert store.run_flags(run_id) == {"x": True}
    store.close()
    # Opening again is a no-op: migrations run once.
    Store(tmp_path).close()


def test_fresh_database_is_current(tmp_path):
    store = Store(tmp_path)
    assert store.db.execute("pragma user_version").fetchone()[0] == len(MIGRATIONS)
    store.close()


def test_cli_rejects_unknown_flag(project):
    r = runner.invoke(app, ["agents", "talk", "a1", "--no-open", "--flag", "nope=on"])
    assert r.exit_code == 1
    assert "unknown flag" in r.output


# Flagged prompt sections: most agent fixes are prompt changes.

PROMPT = """Answer the phone.

<!-- if short_greeting -->
Keep the greeting under five words.
<!-- end -->
<!-- if not short_greeting -->
Greet the caller warmly.
<!-- end -->

Book estimates."""


def test_flag_on_keeps_its_section_and_drops_the_other():
    text = render_prompt(PROMPT, {"short_greeting": True})
    assert "under five words" in text
    assert "warmly" not in text
    assert "<!--" not in text


def test_flag_off_keeps_the_not_section():
    text = render_prompt(PROMPT, {"short_greeting": False})
    assert "warmly" in text and "under five words" not in text
    assert text.startswith("Answer the phone.") and text.endswith("Book estimates.")


def test_prompt_without_flags_is_unchanged():
    assert render_prompt("Just answer.\n", {}) == "Just answer."
    spaced = "Example:\n\n\n\n  caller: hi\n\n\n  agent: hello"
    assert render_prompt(spaced, {}) == spaced


def test_author_spacing_outside_flagged_sections_is_kept():
    prompt = "Intro.\n\n\n\nKeep this gap.\n<!-- if f -->\nOn.\n<!-- end -->\nTail."
    assert render_prompt(prompt, {"f": False}) == "Intro.\n\n\n\nKeep this gap.\nTail."
    assert render_prompt(prompt, {"f": True}) == "Intro.\n\n\n\nKeep this gap.\nOn.\nTail."


LIST = """Rules:
- Never quote prices.
<!-- if not new_close -->
- Then say goodbye.
<!-- end -->
<!-- if new_close -->
- Say goodbye, then call end_call.
<!-- end -->
- Be kind."""


def test_flagged_list_items_stay_in_the_list():
    off = render_prompt(LIST, {"new_close": False})
    on = render_prompt(LIST, {"new_close": True})
    assert off == "Rules:\n- Never quote prices.\n- Then say goodbye.\n- Be kind."
    assert on == "Rules:\n- Never quote prices.\n- Say goodbye, then call end_call.\n- Be kind."


def test_flag_off_matches_the_prompt_before_the_flag_was_added():
    before = "Rules:\n- Never quote prices.\n- Then say goodbye.\n- Be kind."
    assert render_prompt(LIST, {"new_close": False}) == before


def test_inline_markers_are_removed_without_touching_the_line():
    prompt = "Say hi<!-- if f --> warmly<!-- end -->."
    assert render_prompt(prompt, {"f": True}) == "Say hi warmly."
    assert render_prompt(prompt, {"f": False}) == "Say hi."


@pytest.mark.parametrize(
    "prompt, off, on",
    [
        (
            "Greet the caller.<!-- if f --> Mention the promo.\n<!-- end -->\nBook estimates.",
            "Greet the caller.\nBook estimates.",
            "Greet the caller. Mention the promo.\n\nBook estimates.",
        ),
        (
            "Greet the caller.\n<!-- if f -->\nMention the promo. <!-- end -->Book estimates.",
            "Greet the caller.\nBook estimates.",
            "Greet the caller.\n\nMention the promo. Book estimates.",
        ),
    ],
)
def test_mixed_inline_and_line_markers_never_fuse_lines(prompt, off, on):
    assert render_prompt(prompt, {"f": False}) == off
    assert render_prompt(prompt, {"f": True}) == on


def test_system_instruction_follows_the_run_flags(tmp_path):
    from callctl.spec import Agent, AgentSpec

    a = Agent(
        spec=AgentSpec(name="a1", greeting="hi", flags={"short_greeting": False}),
        path=tmp_path,
        prompt_text=PROMPT,
    )
    assert "warmly" in a.system_instruction()
    assert "under five words" in a.with_flags(["short_greeting=on"]).system_instruction()


def _agent_dir(root, prompt, flags="flags:\n  short_greeting: false\n"):
    d = root / "agents" / "a1"
    d.mkdir(parents=True)
    (d / "agent.yaml").write_text(f"name: a1\ngreeting: hi\n{flags}")
    (d / "prompt.md").write_text(prompt)


@pytest.mark.parametrize(
    "prompt, error",
    [
        ("<!-- if short_greeting -->\nx\n", "never closed"),
        ("x\n<!-- end -->\n", "without an"),
        ("<!-- if short_greeting -->\n<!-- if short_greeting -->\n<!-- end -->", "nested"),
        ("<!-- if -->\nx\n<!-- end -->", "needs a flag name"),
        ("<!-- if typo_flag -->\nx\n<!-- end -->", "not declared in agent.yaml: typo_flag"),
    ],
)
def test_bad_flagged_sections_fail_at_load(tmp_path, prompt, error):
    _agent_dir(tmp_path, prompt)
    with pytest.raises(SpecError, match=error):
        load_agent("a1", tmp_path)
