import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from callctl.campaign import (
    Book,
    CallResult,
    Campaign,
    CampaignSpec,
    Contact,
    Window,
    in_window,
    load_campaign,
    load_contacts,
    mask,
    next_open,
    normalize_phone,
    plan,
    run,
)
from callctl.server import create_app
from callctl.spec import Agent, AgentSpec, SpecError
from callctl.store import Store
from callctl.telephony import twilio_signature

NY = "America/New_York"
# Wednesday 2026-12-09, 15:00 UTC = 10:00 in New York: inside the default window.
WED_10AM = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
A, B, C = "+13135550101", "+13135550102", "+13135550103"


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    yield s
    s.close()


def _campaign(*phones: str, **kw) -> Campaign:
    spec = CampaignSpec(name="spring", agent="front-desk", **kw)
    return Campaign(spec, None, [Contact(p, NY) for p in phones], [])


class Clock:
    def __init__(self, at: datetime) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at


def _dialer(script: dict[str, list[str]], log: list[str] | None = None):
    """Each number answers with the next status in its script."""

    async def dial(phone: str) -> CallResult:
        if log is not None:
            log.append(phone)
        await asyncio.sleep(0)
        status = script[phone].pop(0)
        return CallResult(status, f"run-{phone[-4:]}" if status == "answered" else None)

    return dial


def test_normalize_and_mask() -> None:
    assert normalize_phone("(313) 555-0101") == A
    assert normalize_phone("313.555.0101") == A
    assert normalize_phone("+44 20 7946 0958") == "+442079460958"
    assert normalize_phone("555-0101") is None
    assert mask(A) == "+1313***0101"


def test_window_must_stay_inside_tcpa_hours() -> None:
    with pytest.raises(ValidationError, match="08:00-21:00"):
        Window(start="07:30", end="12:00")
    with pytest.raises(ValidationError, match="08:00-21:00"):
        Window(start="09:00", end="21:30")
    with pytest.raises(ValidationError, match="before end"):
        Window(start="12:00", end="12:00")


def test_window_uses_the_contacts_own_time_zone() -> None:
    w = Window()
    assert in_window(WED_10AM, NY, w)
    # Same instant is 07:00 in Los Angeles: too early to call there.
    assert not in_window(WED_10AM, "America/Los_Angeles", w)
    opens = next_open(WED_10AM, "America/Los_Angeles", w)
    assert opens == datetime(2026, 12, 9, 17, 0, tzinfo=UTC)  # 09:00 Pacific


def test_next_open_skips_days_off() -> None:
    sat_late = datetime(2026, 12, 13, 2, 0, tzinfo=UTC)  # Sat 21:00 in New York
    # Default window is Monday to Saturday, so the next opening is Monday 09:00.
    assert next_open(sat_late, NY, Window()) == datetime(2026, 12, 14, 14, 0, tzinfo=UTC)


def test_load_contacts_rejects_bad_rows(tmp_path) -> None:
    f = tmp_path / "contacts.csv"
    f.write_text(
        "phone_number,timezone,first_name\n"
        "(313) 555-0101,,Ana\n"
        "not a number,,Bo\n"
        "313-555-0101,,Dup\n"
        "3135550102,Mars/Olympus,Cy\n"
        "3135550103,America/Chicago,Di\n"
    )
    contacts, rejected = load_contacts(f, NY)
    assert [(c.phone, c.tz) for c in contacts] == [(A, NY), (C, "America/Chicago")]
    assert contacts[0].data == {"first_name": "Ana"}
    assert len(rejected) == 3
    assert "duplicate" in rejected[1] and "time zone" in rejected[2]


def test_load_campaign_needs_phone_column(tmp_path) -> None:
    d = tmp_path / "campaigns" / "spring"
    d.mkdir(parents=True)
    (d / "campaign.yaml").write_text("name: spring\nagent: front-desk\n")
    (d / "contacts.csv").write_text("number\n3135550101\n")
    with pytest.raises(SpecError, match="phone_number"):
        load_campaign("spring", root=tmp_path)


async def test_retries_unanswered_then_gives_up(store) -> None:
    c = _campaign(A, B, max_attempts=2, retry_after_minutes=60)
    clock = Clock(WED_10AM)
    dial = _dialer({A: ["answered"], B: ["no-answer", "busy"]})
    out = await run(c, store, dial, price=lambda _r: 0.05, clock=clock)
    assert out.stopped == "waiting" and out.calls == 2
    assert out.next_at == WED_10AM + timedelta(minutes=60)

    clock.at += timedelta(minutes=61)
    out = await run(c, store, dial, price=lambda _r: 0.05, clock=clock)
    assert out.stopped == "done" and out.calls == 1
    s = Book(store).summary("spring")
    assert s["status"] == {"done": 1, "failed": 1}
    assert s["results"] == {"answered": 1, "busy": 1}
    assert s["usd"] == 0.05


async def test_do_not_call_is_never_dialed(store) -> None:
    Book(store).add_dnc(B)
    called: list[str] = []
    c = _campaign(A, B)
    await run(
        c, store, _dialer({A: ["answered"]}, called), price=lambda _r: 0, clock=Clock(WED_10AM)
    )
    assert called == [A]
    assert Book(store).summary("spring")["results"]["do-not-call"] == 1


async def test_outside_hours_nobody_is_called(store) -> None:
    called: list[str] = []
    night = WED_10AM + timedelta(hours=12)  # 22:00 in New York
    out = await run(
        _campaign(A), store, _dialer({}, called), price=lambda _r: 0, clock=Clock(night)
    )
    assert called == [] and out.stopped == "waiting"
    assert out.next_at == datetime(2026, 12, 10, 14, 0, tzinfo=UTC)


async def test_concurrency_cap(store) -> None:
    live = peak = 0

    async def dial(_phone: str) -> CallResult:
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.01)
        live -= 1
        return CallResult("no-answer")

    phones = [f"+1313555{n:04d}" for n in range(200, 207)]
    c = _campaign(*phones, concurrency=3, max_attempts=1)
    out = await run(c, store, dial, price=lambda _r: 0, clock=Clock(WED_10AM))
    assert out.calls == 7 and peak == 3


async def test_budget_stops_new_calls(store) -> None:
    c = _campaign(A, B, C, max_usd=0.5, call_reserve_usd=0.3)
    script = {p: ["answered"] for p in (A, B, C)}
    out = await run(c, store, _dialer(script), price=lambda _r: 0.3, clock=Clock(WED_10AM))
    # A second call could take spend to 0.6, past the limit, so it never starts.
    assert out.stopped == "budget" and out.calls == 1
    assert Book(store).spent("spring") <= 0.5


async def test_reserve_holds_budget_for_calls_on_the_line(store) -> None:
    live = peak = 0

    async def dial(phone: str) -> CallResult:
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.01)
        live -= 1
        return CallResult("answered", f"run-{phone[-4:]}")

    phones = [f"+1313555{n:04d}" for n in range(300, 306)]
    c = _campaign(*phones, concurrency=3, max_usd=1.0, call_reserve_usd=0.4)
    out = await run(c, store, dial, price=lambda _r: 0.4, clock=Clock(WED_10AM))
    # Three calls at once could cost 1.2: only two are ever on the line, and none after.
    assert peak == 2 and out.calls == 2 and out.stopped == "budget"
    assert Book(store).spent("spring") <= 1.0


async def test_pause_and_resume_after_crash(store) -> None:
    c = _campaign(A, B)
    book = Book(store)
    book.sync(c, WED_10AM)
    # The process died mid-call; its lease ran out at 10:30.
    assert book.begin("spring", A, WED_10AM + timedelta(minutes=30))
    book.set_paused("spring", True)
    later = Clock(WED_10AM + timedelta(hours=1))
    out = await run(c, store, _dialer({}), price=lambda _r: 0, clock=later)
    assert out.stopped == "paused" and out.calls == 0

    book.set_paused("spring", False)
    called: list[str] = []
    script = {A: ["answered"], B: ["answered"]}
    await run(c, store, _dialer(script, called), price=lambda _r: 0, clock=later)
    assert sorted(called) == [A, B]
    assert book.attempts("spring", A) == 2  # the lost attempt still counts


async def test_live_claim_is_never_called_twice(store) -> None:
    c = _campaign(A, B)
    book = Book(store)
    book.sync(c, WED_10AM)
    # Another scheduler is on the phone with A until 11:00.
    assert book.begin("spring", A, WED_10AM + timedelta(hours=1))
    assert not book.begin("spring", A, WED_10AM + timedelta(hours=1))  # claims don't stack
    called: list[str] = []
    await run(
        c, store, _dialer({B: ["answered"]}, called), price=lambda _r: 0, clock=Clock(WED_10AM)
    )
    assert called == [B]
    assert book.attempts("spring", A) == 1


async def test_reclaim_respects_max_attempts(store) -> None:
    c = _campaign(A, max_attempts=1)
    book = Book(store)
    book.sync(c, WED_10AM)
    assert book.begin("spring", A, WED_10AM + timedelta(minutes=30))  # died on its only try
    called: list[str] = []
    out = await run(
        c,
        store,
        _dialer({}, called),
        price=lambda _r: 0,
        clock=Clock(WED_10AM + timedelta(hours=1)),
    )
    assert called == [] and out.stopped == "done"
    assert book.summary("spring")["results"] == {"interrupted": 1}
    assert book.attempts("spring", A) == 1


async def test_a_result_that_cannot_be_recorded_is_shown_and_not_redialed(store) -> None:
    lines: list[str] = []

    def price(_rid: str) -> float:
        raise RuntimeError("pricing table missing")

    c = _campaign(A, B)
    script = {A: ["answered"], B: ["answered"]}
    out = await run(c, store, _dialer(script), price=price, clock=Clock(WED_10AM), log=lines.append)
    assert out.errors == 2 and out.stopped == "done"
    assert any("could not record the result" in m and "pricing table missing" in m for m in lines)
    assert Book(store).summary("spring")["status"] == {"failed": 2}
    assert Book(store).spent("spring") == 2.0  # each unpriced answered call is charged its reserve
    called: list[str] = []
    await run(c, store, _dialer({}, called), price=price, clock=Clock(WED_10AM))
    assert called == []  # the call may have happened, so nobody is called again


async def test_a_bug_in_the_scheduler_is_raised_after_live_calls_finish(store, monkeypatch) -> None:

    finished: list[str] = []

    async def dial(phone: str) -> CallResult:
        await asyncio.sleep(0.01 if phone == A else 0.03)
        finished.append(phone)
        return CallResult("answered", "r")

    c = _campaign(A, B, concurrency=2)

    def price(_rid: str) -> float:
        return 0.0

    book_finish = Book.finish

    def finish(self, name, phone, **kw):
        if phone == A:
            raise sqlite3.OperationalError("disk I/O error")
        return book_finish(self, name, phone, **kw)

    monkeypatch.setattr(Book, "finish", finish)
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        await run(c, store, dial, price=price, clock=Clock(WED_10AM))
    assert sorted(finished) == [A, B]  # B was on the line and was allowed to finish


async def test_outcome_tool_marks_converted(store) -> None:
    rid = store.start_run("front-desk", "phone:outbound")
    store.add_tool_call(rid, "book_estimate", {}, {"ok": True}, ok=True, ms=5)

    async def dial(_phone: str) -> CallResult:
        return CallResult("answered", rid)

    await run(
        _campaign(A),
        store,
        dial,
        price=lambda _r: 0,
        outcome_tool="book_estimate",
        clock=Clock(WED_10AM),
    )
    assert Book(store).summary("spring")["results"] == {"converted": 1}


async def test_unpriced_calls_still_count_against_the_budget(store) -> None:
    def price(_rid: str) -> float:
        raise RuntimeError("pricing table missing")

    phones = [f"+1313555{n:04d}" for n in range(400, 405)]
    c = _campaign(*phones, max_usd=1.0, call_reserve_usd=0.5)
    script = {p: ["answered"] for p in phones}
    out = await run(c, store, _dialer(script), price=price, clock=Clock(WED_10AM))
    assert out.calls == 2 and out.stopped == "budget"


async def test_another_schedulers_live_call_holds_budget_and_is_waited_for(store, tmp_path) -> None:
    c = _campaign(A, B, max_usd=1.0, call_reserve_usd=0.6)
    other = Store(tmp_path)  # a second process on the same database
    Book(other).sync(c, WED_10AM)
    ends = WED_10AM + timedelta(minutes=20)
    assert Book(other).begin("spring", A, ends)
    called: list[str] = []
    out = await run(
        c, store, _dialer({B: ["answered"]}, called), price=lambda _r: 0.6, clock=Clock(WED_10AM)
    )
    # A's call holds 0.6 of the 1.0 limit, so B can't start; the run waits for A's lease.
    assert called == [] and out.stopped == "waiting" and out.next_at == ends
    other.close()


async def test_held_contact_means_waiting_not_done(store, tmp_path) -> None:
    c = _campaign(A)
    other = Store(tmp_path)
    Book(other).sync(c, WED_10AM)
    ends = WED_10AM + timedelta(minutes=20)
    assert Book(other).begin("spring", A, ends)
    out = await run(c, store, _dialer({}), price=lambda _r: 0, clock=Clock(WED_10AM))
    assert out.stopped == "waiting" and out.next_at == ends
    other.close()


def test_a_lost_claim_cannot_record_over_a_new_one(store) -> None:
    c = _campaign(A, max_attempts=3)
    book = Book(store)
    book.sync(c, WED_10AM)
    stale = book.begin("spring", A, WED_10AM + timedelta(minutes=10))
    book.sync(c, WED_10AM + timedelta(minutes=30))  # its lease ran out: reclaimed
    fresh = book.begin("spring", A, WED_10AM + timedelta(hours=1))
    assert stale and fresh and stale != fresh
    late = dict(status="done", result="answered", run_id="r", usd=0.0)
    assert not book.finish("spring", A, claim=stale, **late)
    assert book.finish("spring", A, claim=fresh, **late)


async def test_a_billed_call_counts_even_when_its_claim_was_lost(store) -> None:
    c = _campaign(A, max_attempts=3)

    async def dial(phone: str) -> CallResult:
        # While this call is live, its lease runs out and another run takes the contact.
        other = Book(store)
        other.sync(c, WED_10AM + timedelta(hours=3))
        assert other.begin("spring", A, WED_10AM + timedelta(hours=4))
        return CallResult("answered", "r")

    lines: list[str] = []
    await run(
        c,
        store,
        dial,
        price=lambda _r: 0.25,
        clock=Clock(WED_10AM),
        lease=timedelta(minutes=5),
        log=lines.append,
    )
    assert Book(store).spent("spring") == 0.25
    assert any("lease had run out" in m for m in lines)


async def test_an_error_while_draining_live_calls_is_raised(store, monkeypatch) -> None:
    book_finish = Book.finish

    async def dial(phone: str) -> CallResult:
        if phone == A:
            return CallResult("no-answer")
        await asyncio.sleep(0.02)  # B is still on the line when the campaign is paused
        return CallResult("answered", "r")

    def finish(self, name, phone, **kw):
        if phone == A:
            self.db.execute("update campaigns set paused = 1")
            self.db.commit()
            return book_finish(self, name, phone, **kw)
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(Book, "finish", finish)
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        await run(
            _campaign(A, B, concurrency=2), store, dial, price=lambda _r: 0, clock=Clock(WED_10AM)
        )


def test_reserve_cannot_exceed_the_limit() -> None:
    with pytest.raises(ValidationError, match="call_reserve_usd"):
        CampaignSpec(name="spring", agent="front-desk", max_usd=0.5)


def test_zone_directory_is_rejected(tmp_path) -> None:
    with pytest.raises(ValidationError, match="time zone"):
        CampaignSpec(name="spring", agent="front-desk", timezone="America")
    f = tmp_path / "contacts.csv"
    f.write_text("phone_number,timezone\n3135550101,America\n")
    contacts, rejected = load_contacts(f, NY)
    assert contacts == [] and "time zone" in rejected[0]


def test_opens_a_campaign_database_made_before_leases(tmp_path) -> None:
    store = Store(tmp_path)
    store.db.execute("alter table campaign_contacts drop column lease_until")
    store.db.execute("pragma user_version = 1")
    store.db.commit()
    store.close()
    store = Store(tmp_path)
    cols = {r[1] for r in store.db.execute("pragma table_info(campaign_contacts)")}
    assert "lease_until" in cols
    store.close()


def test_plan_lists_due_and_later(store) -> None:
    c = Campaign(
        CampaignSpec(name="spring", agent="front-desk"),
        None,
        [Contact(A, NY), Contact(B, "America/Los_Angeles")],
        [],
    )
    book = Book(store)
    book.sync(c, WED_10AM)
    p = plan(c, book, WED_10AM)
    assert p.due == [A] and [x[0] for x in p.later] == [B]


def test_status_callback_is_signed(store, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test-token")
    seen: list[tuple[str, str]] = []
    public = "https://abc123.ngrok.app"
    agent = Agent(spec=AgentSpec(name="a1", greeting="hi"), path=tmp_path, prompt_text="p")
    app = create_app(
        agent, store, public_url=public, on_call_status=lambda s, st: seen.append((s, st))
    )
    client = TestClient(app)
    form = {"CallSid": "CA9", "CallStatus": "no-answer"}
    assert client.post("/twilio/status", data=form).status_code == 403
    sig = twilio_signature("test-token", public + "/twilio/status", form)
    r = client.post("/twilio/status", data=form, headers={"X-Twilio-Signature": sig})
    assert r.status_code == 204 and seen == [("CA9", "no-answer")]
