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
    live = store.start_run("a1", "browser")  # still on the line: never purged
    store.db.execute(
        "update runs set started_at = ? where id = ?",
        ((datetime.now(UTC) - timedelta(days=40)).isoformat(), live),
    )
    recent = store.start_run("a1", "browser")
    store.end_run(recent)
    cutoff = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    assert store.purge(cutoff) == 1
    assert store.turns(old) == []
    assert {r.id for r in store.runs()} == {live, recent}


def test_purged_text_is_gone_from_the_file(store) -> None:
    rid = store.start_run("a1", "browser")
    store.add_turn(rid, "caller", "my gate code is zebra-tangerine")
    store.end_run(rid)
    store.db.execute(
        "update runs set started_at = ? where id = ?",
        ((datetime.now(UTC) - timedelta(days=40)).isoformat(), rid),
    )
    store.purge((datetime.now(UTC) - timedelta(days=30)).isoformat())
    assert b"zebra-tangerine" not in store.path.read_bytes()
