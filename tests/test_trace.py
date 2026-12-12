import json

import pytest
from typer.testing import CliRunner

from callctl import trace
from callctl.cli import app
from callctl.store import Store

T0 = "2026-12-11T15:00:00.000+00:00"


def at(seconds: float) -> str:
    whole, frac = divmod(seconds, 1)
    return f"2026-12-11T15:00:{int(whole):02d}.{int(round(frac * 1000)):03d}+00:00"


def tool(store: Store, run_id: str, name, args, result, ok, ms, done_at):
    """Insert a tool call with a fixed time (add_tool_call stamps the clock)."""
    with store.db:
        store.db.execute(
            "insert into tool_calls (run_id, name, arguments, result, ok, ms, at)"
            " values (?, ?, ?, ?, ?, ?, ?)",
            (run_id, name, json.dumps(args), json.dumps(result), int(ok), ms, done_at),
        )


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def bad_call(project) -> tuple[Store, str]:
    """A booking call where the window filled before the agent booked it."""
    store = Store()
    run_id = store.start_run("hvac-desk", "sim")
    with store.db:
        store.db.execute("update runs set started_at = ? where id = ?", (T0, run_id))
    store.add_turn(run_id, "agent", "Thanks for calling, how can I help?", at=at(1))
    store.add_turn(run_id, "caller", "Can someone come tomorrow at nine?", at=at(4))
    with store.db:
        store.db.execute(
            "insert into latency (run_id, idx, kind, seconds, at) values (?, 0, 'turn', 1.4, ?)",
            (run_id, at(7)),
        )
    store.add_turn(run_id, "agent", "Let me check.", at=at(8))
    tool(store, run_id, "check_availability", {"date": "2026-12-12"}, {"windows": []}, 1, 40, at(9))
    tool(
        store,
        run_id,
        "book_appointment",
        {"date": "2026-12-12", "window_start": "09:00"},
        {"error": "HTTP 409", "body": {"error": "window_full", "open_windows": []}},
        0,
        500,
        at(20.5),
    )
    store.add_turn(run_id, "agent", "You're all set for nine.", at=at(22))
    with store.db:
        store.db.execute(
            "update runs set ended_at = ?, status = 'completed' where id = ?", (at(30), run_id)
        )
    return store, run_id


def test_events_in_order_with_tool_start_times(bad_call):
    store, run_id = bad_call
    t = trace.build(store, run_id)
    kinds = [(e["type"], e.get("name") or e["role"]) for e in t["events"]]
    assert kinds == [
        ("turn", "agent"),
        ("turn", "caller"),
        ("turn", "agent"),
        ("tool", "check_availability"),
        ("tool", "book_appointment"),
        ("turn", "agent"),
    ]
    booking = t["events"][4]
    assert booking["t"] == 20.0  # returned at 20.5s after 500ms: started at 20.0s


def test_failure_reason_and_summary(bad_call):
    store, run_id = bad_call
    s = trace.build(store, run_id)["summary"]
    assert s["failed_tool_calls"] == 1
    assert s["first_failure"] == {
        "t": 20.0,
        "tool": "book_appointment",
        "error": "HTTP 409 window_full",
    }
    assert s["duration_s"] == 30
    assert s["ended_by_agent"] is False


def test_reply_latency_attached_to_following_agent_turn(bad_call):
    store, run_id = bad_call
    events = trace.build(store, run_id)["events"]
    agent_turns = [e for e in events if e["type"] == "turn" and e["role"] == "agent"]
    assert "reply_latency_s" not in agent_turns[0]
    assert agent_turns[1]["reply_latency_s"] == 1.4
    assert "reply_latency_s" not in agent_turns[2]


def test_render_marks_the_failure(bad_call):
    store, run_id = bad_call
    text = trace.render(trace.build(store, run_id))
    assert "FAILED HTTP 409 window_full" in text
    assert "first failure at 20.0s: book_appointment HTTP 409 window_full" in text
    assert "You're all set for nine." in text


def test_failure_reasons():
    assert trace._failure({"error": "timed out after 10s"}) == "timed out after 10s"
    assert trace._failure({"ok": False, "held": "no booking yet"}) == "held: no booking yet"
    assert trace._failure("nope") == "failed"


def test_cli_trace_text_and_json(bad_call):
    _, run_id = bad_call
    runner = CliRunner()
    r = runner.invoke(app, ["calls", "trace", run_id[:6]])
    assert r.exit_code == 0, r.output
    assert "book_appointment" in r.output
    r = runner.invoke(app, ["calls", "trace", "last", "--json"])
    data = json.loads(r.stdout)
    assert data["summary"]["tool_calls"] == 2


def test_unfinished_call_still_traces(project):
    store = Store()
    run_id = store.start_run("hvac-desk", "browser")
    store.add_turn(run_id, "caller", "hello?")
    t = trace.build(store, run_id)
    assert t["summary"]["duration_s"] is None
    assert t["events"][0]["text"] == "hello?"


def test_summary_counts_replies_with_no_recorded_turn(bad_call):
    store, run_id = bad_call
    # A 6.2s pause whose reply produced no transcript, then the next agent turn.
    with store.db:
        store.db.execute(
            "insert into latency (run_id, idx, kind, seconds, at) values (?, 1, 'turn', 6.2, ?)",
            (run_id, at(7.5)),
        )
    s = trace.build(store, run_id)["summary"]
    assert s["max_reply_latency_s"] == 6.2
    assert s["avg_reply_latency_s"] == 3.8
