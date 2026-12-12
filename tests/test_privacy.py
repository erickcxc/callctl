from datetime import UTC, datetime, timedelta

import pytest

from callctl.privacy import luhn, redact, redact_obj
from callctl.store import Store

VISA_TEST = "4242 4242 4242 4242"  # a published test card number


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    yield s
    s.close()


def test_cards_need_a_valid_checksum() -> None:
    assert luhn("4242424242424242")
    assert redact(f"card is {VISA_TEST} thanks") == "card is [card] thanks"
    assert redact("card 4242-4242-4242-4242") == "card [card]"
    # Order numbers that fail the checksum stay readable.
    assert redact("order 1234567890123") == "order 1234567890123"


def test_ssn_always_phone_and_email_on_request() -> None:
    text = "ssn 123-45-6789, call 313-555-0142 or ana@example.com"
    assert redact(text) == "ssn [ssn], call 313-555-0142 or ana@example.com"
    assert redact(text, ["phone", "email"]) == "ssn [ssn], call [phone] or [email]"
    assert redact("+1 (313) 555-0142", ["phone"]) == "[phone]"


def test_ssn_as_speech_to_text_writes_it() -> None:
    assert redact("it's 123 45 6789") == "it's [ssn]"
    assert redact("my social is 123456789") == "my social is [ssn]"
    assert redact("SSN: 123456789.") == "SSN: [ssn]."
    # Nine digits with no word saying what they are, and phone or ZIP shapes, stay readable.
    assert redact("order 123456789") == "order 123456789"
    assert redact("call 313 555 0142, zip 48201 1234") == "call 313 555 0142, zip 48201 1234"
    assert redact("123.45.6789") == "[ssn]" and redact("123 - 45 - 6789") == "[ssn]"
    assert redact("123456789 is my social") == "[ssn] is my social"
    assert redact("ssn123456789") == "ssn[ssn]"
    assert redact("123-45-6789 2 kids") == "[ssn] 2 kids"
    assert redact("ssn-123-45-6789") == "ssn-[ssn]"
    assert redact("social media has 123456789 views") == "social media has 123456789 views"
    # The SSN shape inside a longer number is not an SSN.
    assert redact("account 4000 123 45 6789") == "account 4000 123 45 6789"
    assert redact("4000-123-45-6789") == "4000-123-45-6789"


def test_bare_digits_after_the_agent_asks_for_a_social(store) -> None:
    rid = store.start_run("a1", "phone:inbound")
    store.add_turn(rid, "agent", "Can I get your social security number?")
    store.add_turn(rid, "agent", "Thanks, one moment.")  # a turn between question and answer
    store.add_turn(rid, "caller", "1, 2, 3, 4, 5, 6, 7, 8, 9")
    store.add_turn(rid, "agent", "I have 123456789, is that right?")  # the readback
    texts = [t["text"] for t in store.turns(rid)]
    assert texts[2] == "[ssn]" and texts[3] == "I have [ssn], is that right?"
    for _ in range(3):
        store.add_turn(rid, "agent", "Moving on.")
    store.add_turn(rid, "caller", "my order is 123456789")
    assert store.turns(rid)[-1]["text"] == "my order is 123456789"  # the topic has moved on


def test_tool_fields_are_redacted_by_name(store) -> None:
    rid = store.start_run("a1", "browser")
    args = {
        "ssn": "123456789",
        "card": 4242424242424242,
        "order": 123456789,
        "n": 3,
        "tax": {"tin": "123-456-789"},
        "bulletin": "123456789",
    }
    store.add_tool_call(rid, "verify", args, {"ok": True}, ok=True, ms=1)
    assert store.tool_calls(rid)[0]["arguments"] == {
        "ssn": "[ssn]",
        "card": "[card]",
        "order": 123456789,
        "n": 3,
        "tax": {"tin": "[ssn]"},
        "bulletin": "123456789",
    }


def test_redact_obj_walks_nested_args() -> None:
    args = {"note": f"pay with {VISA_TEST}", "items": ["123-45-6789"], "n": 3}
    assert redact_obj(args) == {"note": "pay with [card]", "items": ["[ssn]"], "n": 3}


def test_store_never_writes_card_numbers(store) -> None:
    rid = store.start_run("a1", "browser", redact=("phone",))
    store.add_turn(rid, "caller", f"it's {VISA_TEST}, call me at 313 555 0142")
    store.add_tool_call(rid, "book", {"phone": "313-555-0142"}, {"ok": True}, ok=True, ms=1)
    assert store.turns(rid)[0]["text"] == "it's [card], call me at [phone]"
    assert store.tool_calls(rid)[0]["arguments"] == {"phone": "[phone]"}
    raw = store.path.read_bytes()
    assert b"4242" not in raw and b"0142" not in raw


def test_purge_deletes_old_finished_runs_only(store) -> None:
    old = store.start_run("a1", "browser")
    store.add_turn(old, "caller", "hi")
    store.end_run(old)
    store.db.execute(
        "update runs set started_at = ? where id = ?",
        ((datetime.now(UTC) - timedelta(days=40)).isoformat(), old),
    )
    crashed = store.start_run("a1", "browser")  # its process died mid-call, 40 days ago
    store.add_turn(crashed, "caller", "hello")
    store.db.execute(
        "update runs set started_at = ? where id = ?",
        ((datetime.now(UTC) - timedelta(days=40)).isoformat(), crashed),
    )
    live = store.start_run("a1", "browser")  # on the line right now: never purged
    recent = store.start_run("a1", "browser")
    store.end_run(recent)
    cutoff = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    assert store.purge(cutoff) == 2
    assert store.turns(old) == [] and store.turns(crashed) == []
    assert {r.id for r in store.runs()} == {live, recent}


@pytest.mark.parametrize(("minutes", "purged"), [(90, 0), (180, 1)])
def test_unfinished_run_waits_out_the_longest_call(store, minutes, purged) -> None:
    rid = store.start_run("a1", "phone:inbound")
    store.db.execute(
        "update runs set started_at = ? where id = ?",
        ((datetime.now(UTC) - timedelta(minutes=minutes)).isoformat(), rid),
    )
    assert store.purge(datetime.now(UTC).isoformat()) == purged


def test_purge_by_agent(store) -> None:
    old = (datetime.now(UTC) - timedelta(days=40)).isoformat()
    for agent in ("a1", "a2"):
        rid = store.start_run(agent, "browser")
        store.end_run(rid)
        store.db.execute("update runs set started_at = ? where id = ?", (old, rid))
    cutoff = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    assert store.purge(cutoff, "a1") == 1
    assert [r.agent for r in store.runs()] == ["a2"]


def test_a_live_call_survives_any_cutoff(store) -> None:
    live = store.start_run("a1", "phone:inbound")
    store.add_turn(live, "caller", "still talking")
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    assert store.purge(future) == 0
    assert store.turns(live)[0]["text"] == "still talking"


@pytest.mark.parametrize("finished", [True, False])
def test_purged_text_is_gone_from_the_file(store, finished) -> None:
    rid = store.start_run("a1", "browser")
    store.add_turn(rid, "caller", "my gate code is zebra-tangerine")
    if finished:
        store.end_run(rid)
    store.db.execute(
        "update runs set started_at = ? where id = ?",
        ((datetime.now(UTC) - timedelta(days=40)).isoformat(), rid),
    )
    store.purge((datetime.now(UTC) - timedelta(days=30)).isoformat())
    assert b"zebra-tangerine" not in store.path.read_bytes()
