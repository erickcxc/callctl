from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from callctl.fieldservice import (
    BusinessSpec,
    Schedule,
    create_app,
    load_business,
    open_day,
    resolve_date,
)
from callctl.sim import load_scenarios
from callctl.spec import load_agent

ROOT = Path(__file__).parent.parent
TZ = ZoneInfo("America/Detroit")
FRIDAY_9AM = datetime(2026, 12, 11, 9, 0, tzinfo=TZ)


def business(**kw) -> BusinessSpec:
    base = {
        "name": "Test Heating",
        "timezone": "America/Detroit",
        "hours": {d: (8, 18) for d in ("mon", "tue", "wed", "thu", "fri")} | {"sat": (9, 13)},
        "window_hours": 2,
        "technicians": 2,
        "job_types": ["repair", "maintenance", "emergency"],
        "seed": [{"day": 1, "window": 0, "count": 2}],
    }
    return BusinessSpec.model_validate(base | kw)


@pytest.fixture
def sched(tmp_path) -> Schedule:
    s = Schedule(business(), tmp_path / "state.json", clock=lambda: FRIDAY_9AM)
    s.reset()
    return s


@pytest.fixture
def client(sched) -> TestClient:
    return TestClient(create_app(sched))


def book_args(**kw) -> dict:
    return {
        "date": "2026-12-14",
        "window_start": "10:00",
        "job_type": "repair",
        "first_name": "Marcus",
        "last_name": "Bell",
        "address": "2290 Linwood Avenue",
        "problem": "furnace bangs",
        "urgent": False,
    } | kw


def test_open_day_skips_closed_days():
    b = business()
    assert open_day(b, date(2026, 12, 11), 1) == date(2026, 12, 12)  # Fri -> Sat
    assert open_day(b, date(2026, 12, 12), 1) == date(2026, 12, 14)  # Sat -> Mon (Sun closed)
    assert open_day(b, date(2026, 12, 11), 0) == date(2026, 12, 11)


def test_resolve_date_tokens():
    b, fri = business(), date(2026, 12, 11)
    assert resolve_date("+1", b, fri) == "2026-12-12"
    assert resolve_date("next-open", b, date(2026, 12, 12)) == "2026-12-14"
    assert resolve_date("tue", b, fri) == "2026-12-15"
    assert resolve_date("fri", b, fri) == "2026-12-18"  # the next Friday, never today
    with pytest.raises(ValueError):
        resolve_date("someday", b, fri)


def test_seed_fills_first_window_of_next_open_day(sched):
    # Saturday has windows 9 and 11; the seed takes both technicians at 9.
    windows = sched.availability({"date": "2026-12-12"})["windows"]
    assert [w["window_start"] for w in windows] == ["11:00"]


def test_availability_hides_past_windows_today(client):
    r = client.post("/availability", json={"arguments": {"date": "2026-12-11"}})
    assert r.status_code == 200
    starts = [w["window_start"] for w in r.json()["windows"]]
    assert "08:00" not in starts  # 8 AM began before the 9 AM clock
    assert starts[0] == "10:00"


def test_availability_closed_day(client):
    body = client.post("/availability", json={"date": "2026-12-13"}).json()  # Sunday
    assert body == {"date": "2026-12-13", "weekday": "Sunday", "closed": True, "windows": []}


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ({"date": "12/14"}, "invalid_date"),
        ({"date": "2026-12-10"}, "date_in_past"),
        ({"date": "2027-03-01"}, "too_far_ahead"),
        ({"date": "2026-12-14", "job_type": "roofing"}, "unknown_job_type"),
    ],
)
def test_availability_rejects_bad_requests(client, args, error):
    r = client.post("/availability", json={"arguments": args})
    assert r.status_code == 422
    assert r.json()["error"] == error


def test_book_and_list(client, sched):
    r = client.post("/appointments", json={"tool": "book_appointment", "arguments": book_args()})
    assert r.status_code == 201
    assert r.json()["window"] == "10 AM to 12 PM"
    assert r.json()["weekday"] == "Monday"
    listed = client.get("/appointments").json()["bookings"]
    assert [b["last_name"] for b in listed] == ["Bell"]  # seeded bookings are not listed
    # Persisted: a fresh schedule on the same file sees the booking.
    again = Schedule(business(), sched.state_file, clock=lambda: FRIDAY_9AM)
    assert any(b.get("last_name") == "Bell" for b in again.bookings)


def test_window_start_accepts_spoken_forms(client):
    r = client.post("/appointments", json={"arguments": book_args(window_start="2 PM")})
    assert r.status_code == 201
    assert r.json()["window"] == "2 PM to 4 PM"


def test_full_window_is_409_with_open_alternatives(client):
    r = client.post(
        "/appointments", json={"arguments": book_args(date="2026-12-12", window_start="09:00")}
    )
    assert r.status_code == 409
    body = r.json()
    assert body["error"] == "window_full"
    assert [w["window_start"] for w in body["open_windows"]] == ["11:00"]


def test_window_fills_after_technicians(client):
    for _ in range(2):
        assert client.post("/appointments", json={"arguments": book_args()}).status_code == 201
    assert client.post("/appointments", json={"arguments": book_args()}).status_code == 409


def test_booking_validation(client):
    r = client.post("/appointments", json={"arguments": book_args(address="", first_name=None)})
    assert r.status_code == 422
    assert set(r.json()["fields"]) == {"address", "first_name"}
    r = client.post("/appointments", json={"arguments": book_args(window_start="09:00")})
    assert r.status_code == 422  # Monday windows start on even hours
    assert r.json()["error"] == "not_a_window"
    r = client.post("/appointments", json={"arguments": book_args(window_start="10:30")})
    assert r.json()["error"] == "not_a_window"


def test_bad_json(client):
    r = client.post("/availability", content=b"{nope")
    assert r.status_code == 400


def test_business_validation():
    with pytest.raises(ValueError):
        business(timezone="Mars/Olympus")
    with pytest.raises(ValueError):
        business(hours={"funday": (8, 18)})
    with pytest.raises(ValueError):
        business(hours={"mon": (18, 8)})
    with pytest.raises(ValueError):
        business(seed=[{"day": 1, "count": 5}])


def test_example_agent_and_scenarios_load():
    agent = load_agent("hvac-desk", ROOT)
    assert {t.name for t in agent.spec.tools} == {"check_availability", "book_appointment"}
    load_business(agent.path)
    scenarios = load_scenarios(agent)
    assert len(scenarios) == 8
    tomorrow = next(s for s in scenarios if s.name == "tomorrow")
    booked = next(e for e in tomorrow.expect_tools if e.name == "book_appointment")
    assert "{date:" not in booked.args["date"]
    date.fromisoformat(booked.args["date"])


def test_business_needs_an_open_window():
    with pytest.raises(ValueError, match="open long enough"):
        business(hours={"sat": (9, 10)}, seed=[])
    with pytest.raises(ValueError, match="open long enough"):
        business(hours={}, seed=[])


def test_seeds_go_stale_the_next_day(tmp_path):
    clock = {"now": FRIDAY_9AM}
    s = Schedule(business(), tmp_path / "s.json", clock=lambda: clock["now"])
    s.reset()
    assert not s.stale()
    clock["now"] = datetime(2026, 12, 12, 9, 0, tzinfo=TZ)
    reloaded = Schedule(business(), tmp_path / "s.json", clock=lambda: clock["now"])
    assert reloaded.stale()  # yesterday's seeds no longer describe today's calendar


def test_server_reseeds_after_midnight_and_on_reset(tmp_path):
    clock = {"now": FRIDAY_9AM}
    s = Schedule(business(), tmp_path / "s.json", clock=lambda: clock["now"])
    s.reset()
    c = TestClient(create_app(s))
    assert c.post("/appointments", json={"arguments": book_args()}).status_code == 201
    assert c.post("/reset").json()["seeded_on"] == "2026-12-11"
    assert c.get("/appointments").json()["bookings"] == []
    c.post("/appointments", json={"arguments": book_args()})
    clock["now"] = datetime(2026, 12, 12, 9, 0, tzinfo=TZ)
    c.post("/availability", json={"date": "2026-12-14"})  # first request of the new day
    assert s.seeded_on == "2026-12-12"
    assert c.get("/appointments").json()["bookings"] == []


def test_local_port():
    from callctl.fieldservice import local_port

    agent = load_agent("hvac-desk", ROOT)
    assert local_port(agent.spec.tools) == 8788


async def test_running_gives_each_scenario_a_fresh_calendar(tmp_path):
    import socket

    import aiohttp

    from callctl.fieldservice import running

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    agent = load_agent("hvac-desk", ROOT)
    url = f"http://127.0.0.1:{port}"
    async with aiohttp.ClientSession() as http:
        async with running(agent.path, port, tmp_path):
            day = resolve_date("next-open", load_business(agent.path), datetime.now(TZ).date())
            r = await http.post(f"{url}/availability", json={"date": day})
            first = await r.json()
            open_start = first["windows"][0]["window_start"]
            r = await http.post(
                f"{url}/appointments",
                json={"arguments": book_args(date=day, window_start=open_start)},
            )
            assert r.status == 201
        async with running(agent.path, port, tmp_path):
            r = await http.post(f"{url}/availability", json={"date": day})
            assert await r.json() == first  # the booking from the last scenario is gone


def test_bookings_command_accepts_a_path(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from callctl.cli import app
    from callctl.fieldservice import state_path

    monkeypatch.chdir(tmp_path)
    s = Schedule(business(), state_path("hvac-desk"), clock=lambda: FRIDAY_9AM)
    s.reset()
    s.book(book_args())
    r = CliRunner().invoke(app, ["fieldservice", "bookings", str(ROOT / "agents/hvac-desk")])
    assert r.exit_code == 0, r.output
    assert "Bell" in r.output
