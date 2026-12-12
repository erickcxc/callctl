"""A local field-service scheduling system, for testing agents that book real appointments.

It behaves like the scheduling API of a field-service platform: open hours in the
business's time zone, arrival windows, a fixed number of technicians per window, and
errors when a window is full or a request is invalid. Agents reach it through ordinary
webhook tools, so the integration is exercised exactly as it would be in production.

The business is described in `business.yaml` next to the agent's spec. State lives in a
JSON file and is seeded with existing bookings, so some windows are already taken.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
BUSINESS_FILE = "business.yaml"
BOOKING_FIELDS = ("date", "window_start", "job_type", "first_name", "last_name", "address")


class SeedSpec(BaseModel):
    """Bookings that exist before any call. `day` counts open days (0 = today, 1 = the
    next day the business is open); `window` is the arrival window's index that day."""

    model_config = ConfigDict(extra="forbid")

    day: int = Field(ge=0, le=30)
    window: int = Field(0, ge=0)
    count: int = Field(1, ge=1)


class BusinessSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    timezone: str
    # Local open hours per weekday as [open, close] in 24h hours; omit a day to close it.
    hours: dict[str, tuple[int, int]]
    window_hours: int = Field(2, ge=1, le=8)
    technicians: int = Field(2, ge=1, le=50)
    job_types: list[str] = Field(min_length=1)
    days_ahead: int = Field(14, ge=1, le=90)
    seed: list[SeedSpec] = Field(default_factory=list)

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise ValueError(f"unknown time zone {v!r}") from e
        return v

    @field_validator("hours")
    @classmethod
    def _hours(cls, v: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
        for day, (start, end) in v.items():
            if day not in DAYS:
                raise ValueError(f"unknown day {day!r}; use {', '.join(DAYS)}")
            if not 0 <= start < end <= 24:
                raise ValueError(f"{day}: open hour must be before close hour, within 0-24")
        return v

    @model_validator(mode="after")
    def _seed_fits(self) -> BusinessSpec:
        if not any(e - s >= self.window_hours for s, e in self.hours.values()):
            raise ValueError(f"no day is open long enough for a {self.window_hours} hour window")
        for s in self.seed:
            if s.count > self.technicians:
                raise ValueError(f"seed on open day {s.day} exceeds technicians")
        return self


def load_business(agent_path: Path) -> BusinessSpec:
    f = agent_path / BUSINESS_FILE
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: the field-service system needs a business file")
    return BusinessSpec.model_validate(yaml.safe_load(f.read_text()))


def window_starts(business: BusinessSpec, d: date) -> list[int]:
    """Start hours of the day's arrival windows; empty when closed."""
    hours = business.hours.get(DAYS[d.weekday()])
    if not hours:
        return []
    start, end = hours
    return list(range(start, end - business.window_hours + 1, business.window_hours))


def open_day(business: BusinessSpec, today: date, n: int) -> date:
    """Today for n = 0, else the nth day after today that the business is open."""
    d, seen = today, 0
    for _ in range(7 * n):  # every week has an open day (BusinessSpec checks it)
        if seen == n:
            break
        d += timedelta(days=1)
        if window_starts(business, d):
            seen += 1
    return d


def resolve_date(token: str, business: BusinessSpec, today: date) -> str:
    """Relative dates for test expectations: '+1' (tomorrow), 'next-open' (the next day
    the business is open), or a weekday 'tue' (the first Tuesday after today)."""
    t = token.strip().lower()
    if t == "next-open":
        return open_day(business, today, 1).isoformat()
    if t.lstrip("+").isdigit():
        return (today + timedelta(days=int(t.lstrip("+")))).isoformat()
    if t[:3] in DAYS:
        ahead = (DAYS.index(t[:3]) - today.weekday() - 1) % 7 + 1
        return (today + timedelta(days=ahead)).isoformat()
    raise ValueError(f"unknown date token {token!r}: use +N, next-open or a weekday")


def _label(hour: int) -> str:
    h = hour % 12 or 12
    return f"{h} {'AM' if hour < 12 else 'PM'}"


def _hhmm(value: Any) -> int | None:
    """'14:00', '14', '2 PM', '2pm' -> 14. None when it is not a whole hour."""
    text = str(value).strip().lower().replace(".", "")
    pm, am = text.endswith("pm"), text.endswith("am")
    text = text.removesuffix("pm").removesuffix("am").strip()
    hh, _, mm = text.partition(":")
    if not hh.isdigit() or (mm and mm != "00"):
        return None
    hour = int(hh)
    if pm and hour < 12:
        hour += 12
    if am and hour == 12:
        hour = 0
    return hour if 0 <= hour <= 23 else None


class ApiError(Exception):
    def __init__(self, status: int, body: dict) -> None:
        super().__init__(body.get("error", ""))
        self.status = status
        self.body = body


class Schedule:
    """Arrival windows and bookings. All times are local to the business."""

    def __init__(
        self,
        business: BusinessSpec,
        state_file: Path,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.business = business
        self.tz = ZoneInfo(business.timezone)
        self.state_file = state_file
        self._clock = clock or (lambda: datetime.now(self.tz))
        self.bookings: list[dict] = []
        self.seeded_on: str | None = None
        if state_file.exists():
            state = json.loads(state_file.read_text())
            self.bookings = state["bookings"]
            self.seeded_on = state.get("seeded_on")

    def stale(self) -> bool:
        """Seeds are relative to the day they were made; yesterday's are meaningless."""
        return self.seeded_on != self.now().date().isoformat()

    def now(self) -> datetime:
        return self._clock().astimezone(self.tz)

    def reset(self) -> None:
        """Drop all bookings and add the seeded ones, relative to today."""
        today = self.now().date()
        self.bookings = []
        self.seeded_on = today.isoformat()
        for s in self.business.seed:
            day = open_day(self.business, today, s.day)
            starts = window_starts(self.business, day)
            if s.window >= len(starts):
                continue  # a short day (e.g. Saturday) has fewer windows
            for _ in range(s.count):
                self.bookings.append(
                    {
                        "id": "seed-" + uuid.uuid4().hex[:8],
                        "date": day.isoformat(),
                        "window_start": f"{starts[s.window]:02d}:00",
                        "job_type": self.business.job_types[0],
                        "seeded": True,
                    }
                )
        self.save()

    def save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        state = {"seeded_on": self.seeded_on, "bookings": self.bookings}
        self.state_file.write_text(json.dumps(state, indent=2))

    # ---- queries ----

    def _parse_date(self, value: Any) -> date:
        try:
            d = date.fromisoformat(str(value).strip())
        except ValueError as e:
            raise ApiError(422, {"error": "invalid_date", "detail": "use YYYY-MM-DD"}) from e
        today = self.now().date()
        if d < today:
            raise ApiError(422, {"error": "date_in_past", "date": d.isoformat()})
        if d > today + timedelta(days=self.business.days_ahead):
            raise ApiError(
                422,
                {"error": "too_far_ahead", "max_days_ahead": self.business.days_ahead},
            )
        return d

    def _job_type(self, value: Any) -> str:
        jt = str(value or "").strip().lower()
        if jt not in self.business.job_types:
            raise ApiError(422, {"error": "unknown_job_type", "job_types": self.business.job_types})
        return jt

    def windows(self, d: date) -> list[dict]:
        now = self.now()
        out = []
        step = self.business.window_hours
        for h in window_starts(self.business, d):
            taken = sum(
                1
                for b in self.bookings
                if b["date"] == d.isoformat() and b["window_start"] == f"{h:02d}:00"
            )
            begins = datetime(d.year, d.month, d.day, h, tzinfo=self.tz)
            out.append(
                {
                    "window_start": f"{h:02d}:00",
                    "label": f"{_label(h)} to {_label(h + step)}",
                    "open": taken < self.business.technicians and begins > now,
                }
            )
        return out

    def availability(self, args: dict) -> dict:
        d = self._parse_date(args.get("date"))
        if "job_type" in args:
            self._job_type(args.get("job_type"))
        windows = self.windows(d)
        return {
            "date": d.isoformat(),
            "weekday": d.strftime("%A"),
            "closed": not windows,
            "windows": [w for w in windows if w["open"]],
        }

    def book(self, args: dict) -> dict:
        missing = [f for f in BOOKING_FIELDS if not str(args.get(f) or "").strip()]
        if missing:
            raise ApiError(422, {"error": "missing_fields", "fields": missing})
        d = self._parse_date(args["date"])
        job_type = self._job_type(args["job_type"])
        hour = _hhmm(args["window_start"])
        windows = {w["window_start"]: w for w in self.windows(d)}
        key = f"{hour:02d}:00" if hour is not None else None
        if key not in windows:
            raise ApiError(
                422,
                {
                    "error": "not_a_window",
                    "window_start": str(args["window_start"]),
                    "windows": list(windows),
                },
            )
        if not windows[key]["open"]:
            raise ApiError(
                409,
                {
                    "error": "window_full",
                    "date": d.isoformat(),
                    "open_windows": [w for w in windows.values() if w["open"]],
                },
            )
        booking = {
            "id": "apt-" + uuid.uuid4().hex[:8],
            "date": d.isoformat(),
            "window_start": key,
            "job_type": job_type,
            **{
                k: args[k]
                for k in ("first_name", "last_name", "address", "problem", "phone", "urgent")
                if k in args
            },
            "booked_at": self.now().isoformat(timespec="seconds"),
        }
        self.bookings.append(booking)
        self.save()
        return {
            "appointment_id": booking["id"],
            "date": booking["date"],
            "weekday": d.strftime("%A"),
            "window": windows[key]["label"],
            "status": "scheduled",
        }


def _arguments(payload: Any) -> dict:
    """callctl webhook bodies wrap the arguments; plain JSON bodies are accepted too."""
    if isinstance(payload, dict) and isinstance(payload.get("arguments"), dict):
        return payload["arguments"]
    return payload if isinstance(payload, dict) else {}


def create_app(schedule: Schedule) -> FastAPI:
    app = FastAPI(title=f"field service: {schedule.business.name}")

    async def handle(request: Request, fn: Callable[[dict], dict], ok: int = 200):
        if schedule.stale():  # a server left running past midnight re-seeds for the new day
            schedule.reset()
        try:
            payload = json.loads(await request.body() or b"{}")
        except json.JSONDecodeError:
            return JSONResponse({"error": "body is not JSON"}, status_code=400)
        try:
            return JSONResponse(fn(_arguments(payload)), status_code=ok)
        except ApiError as e:
            return JSONResponse(e.body, status_code=e.status)

    @app.post("/availability")
    async def availability(request: Request):
        return await handle(request, schedule.availability)

    @app.post("/appointments")
    async def book(request: Request):
        return await handle(request, schedule.book, ok=201)

    @app.post("/reset")
    async def reset():
        schedule.reset()
        return {"ok": True, "seeded_on": schedule.seeded_on}

    @app.get("/appointments")
    async def list_bookings():
        return {"bookings": [b for b in schedule.bookings if not b.get("seeded")]}

    return app


def state_path(agent_name: str) -> Path:
    return Path(".callctl/fieldservice") / f"{agent_name}.json"


def serve(agent_path: Path, agent_name: str, port: int, reset: bool) -> None:
    import uvicorn

    business = load_business(agent_path)
    schedule = Schedule(business, state_path(agent_name))
    if reset or schedule.stale():
        schedule.reset()
    print(
        f"field service for {business.name} on http://127.0.0.1:{port}"
        f"  ({business.timezone}, state {schedule.state_file})"
    )
    uvicorn.run(create_app(schedule), host="127.0.0.1", port=port, log_level="warning")


def local_port(tools: list) -> int | None:
    """The port of the local scheduling system an agent's tools point at, if any."""
    from urllib.parse import urlparse

    ports = {
        urlparse(t.url).port
        for t in tools
        if urlparse(t.url).hostname in ("127.0.0.1", "localhost")
    }
    ports.discard(None)
    if len(ports) > 1:
        raise ValueError(f"tools point at more than one local port: {sorted(ports)}")
    return ports.pop() if ports else None


class running:
    """A fresh, seeded scheduling system for one simulated call (async context manager).

    Each scenario starts from the same calendar, so results never depend on what an
    earlier scenario or run booked.
    """

    def __init__(self, agent_path: Path, port: int, state_dir: Path) -> None:
        self.business = load_business(agent_path)
        self.port = port
        self.schedule = Schedule(self.business, state_dir / f"{uuid.uuid4().hex[:8]}.json")

    async def __aenter__(self) -> Schedule:
        import asyncio
        import socket

        import uvicorn

        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError(
                    f"port {self.port} is in use: stop `callctl fieldservice serve` first;"
                    " tests start their own fresh copy"
                )
        self.schedule.reset()
        config = uvicorn.Config(
            create_app(self.schedule), host="127.0.0.1", port=self.port, log_level="warning"
        )
        self.server = uvicorn.Server(config)
        self.task = asyncio.create_task(self.server.serve())
        while not self.server.started:
            if self.task.done():
                self.task.result()  # surface the startup error
            await asyncio.sleep(0.02)
        return self.schedule

    async def __aexit__(self, *exc) -> None:
        self.server.should_exit = True
        await self.task
