"""Outbound campaigns: a contact list, a calling window and a dialer, run to completion.

A campaign is a folder: campaigns/<name>/campaign.yaml plus a contacts CSV. Progress lives
in the run store, so a stopped campaign resumes where it left off and never calls anyone
twice for the same attempt.

Rules the scheduler enforces on every dial, not just at start:
- Calling hours in the contact's own time zone, inside 08:00-21:00 (the TCPA limit).
- A shared do-not-call list across every campaign.
- A concurrency cap, a retry delay and a maximum number of attempts per contact.
- A spending cap: no new call starts once the campaign has spent max_usd.

The dialer is injected, so the scheduler is tested without a network or a carrier.
"""

from __future__ import annotations

import asyncio
import csv
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from callctl.spec import E164_RE, NAME_RE, SpecError
from callctl.store import Store, now

CAMPAIGNS_DIR = "campaigns"
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
Day = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
# Federal calling hours (TCPA, 47 CFR 64.1200(c)(1)): no calls before 8am or after 9pm local.
EARLIEST = time(8, 0)
LATEST = time(21, 0)
# Final Twilio call statuses that mean nobody talked to the agent.
UNANSWERED = ("busy", "no-answer", "failed", "canceled")


class Window(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: time = time(9, 0)
    end: time = time(20, 0)
    days: list[Day] = Field(default_factory=lambda: list(DAYS[:6]))

    @model_validator(mode="after")
    def _legal_hours(self) -> Window:
        if self.start >= self.end:
            raise ValueError("start must be before end")
        if self.start < EARLIEST or self.end > LATEST:
            raise ValueError("calling hours must stay within 08:00-21:00 local time (TCPA)")
        if not self.days:
            raise ValueError("at least one calling day is required")
        return self


class CampaignSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    name: str
    agent: str
    from_number: str | None = Field(None, alias="from")
    contacts: str = "contacts.csv"
    timezone: str = "America/New_York"
    window: Window = Field(default_factory=Window)
    concurrency: int = Field(1, ge=1, le=10)
    max_attempts: int = Field(2, ge=1, le=5)
    retry_after_minutes: int = Field(120, ge=10)
    max_usd: float = Field(5.0, gt=0)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not NAME_RE.match(v):
            raise ValueError("lowercase letters, digits and dashes")
        return v

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        return _zone(v)

    @field_validator("from_number")
    @classmethod
    def _from(cls, v: str | None) -> str | None:
        if v is not None and not E164_RE.match(v):
            raise ValueError("must be E.164, e.g. +13135550100")
        return v


@dataclass
class Contact:
    phone: str
    tz: str
    data: dict = field(default_factory=dict)


@dataclass
class Campaign:
    spec: CampaignSpec
    path: Path
    contacts: list[Contact]
    rejected: list[str]


def _zone(name: str) -> str:
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise ValueError(f"unknown time zone {name!r}") from e
    return name


def mask(phone: str) -> str:
    """Logs show enough to tell numbers apart, not enough to dial them."""
    return phone[:-7] + "***" + phone[-4:] if len(phone) > 8 else "***"


def normalize_phone(raw: str) -> str | None:
    """US-friendly E.164: '(313) 555-0100' and '313.555.0100' become +13135550100."""
    s = raw.strip()
    plus = s.startswith("+")
    digits = re.sub(r"\D", "", s)
    if not plus:
        # Without a country code only US numbers are accepted, so a 7-digit local
        # number never becomes a valid-looking number somewhere else.
        if len(digits) == 10:
            digits = "1" + digits
        elif not (len(digits) == 11 and digits.startswith("1")):
            return None
    out = "+" + digits
    return out if E164_RE.match(out) else None


def load_contacts(path: Path, default_tz: str) -> tuple[list[Contact], list[str]]:
    """Valid, de-duplicated contacts plus one reason per rejected row."""
    if not path.exists():
        raise SpecError(f"contacts file not found: {path}")
    contacts: dict[str, Contact] = {}
    rejected: list[str] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "phone_number" not in reader.fieldnames:
            raise SpecError(f"{path}: needs a phone_number column")
        for line, row in enumerate(reader, start=2):
            phone = normalize_phone(row.get("phone_number") or "")
            if not phone:
                rejected.append(f"line {line}: not a phone number")
                continue
            tz = (row.get("timezone") or "").strip() or default_tz
            try:
                _zone(tz)
            except ValueError as e:
                rejected.append(f"line {line}: {e}")
                continue
            if phone in contacts:
                rejected.append(f"line {line}: duplicate of {phone}")
                continue
            data = {k: v for k, v in row.items() if k not in ("phone_number", "timezone") and v}
            contacts[phone] = Contact(phone, tz, data)
    return list(contacts.values()), rejected


def campaigns_root(root: Path | None = None) -> Path:
    return (root or Path.cwd()) / CAMPAIGNS_DIR


def load_campaign(name_or_path: str, root: Path | None = None) -> Campaign:
    path = Path(name_or_path)
    if not (path / "campaign.yaml").exists():
        path = campaigns_root(root) / name_or_path
    spec_file = path / "campaign.yaml"
    if not spec_file.exists():
        raise SpecError(f"no campaign.yaml at {path}")
    try:
        raw = yaml.safe_load(spec_file.read_text()) or {}
        spec = CampaignSpec.model_validate(raw)
    except yaml.YAMLError as e:
        raise SpecError(f"{spec_file}: invalid YAML: {e}") from e
    except ValidationError as e:
        lines = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()]
        raise SpecError(f"{spec_file}:\n  " + "\n  ".join(lines)) from e
    contacts, rejected = load_contacts(path / spec.contacts, spec.timezone)
    return Campaign(spec, path, contacts, rejected)


def list_campaigns(root: Path | None = None) -> list[Path]:
    base = campaigns_root(root)
    if not base.exists():
        return []
    return sorted(p for p in base.iterdir() if (p / "campaign.yaml").exists())


# ---------- calling window ----------


def in_window(at: datetime, tz: str, w: Window) -> bool:
    local = at.astimezone(ZoneInfo(tz))
    return DAYS[local.weekday()] in w.days and w.start <= local.time() < w.end


def next_open(at: datetime, tz: str, w: Window) -> datetime:
    """The first moment at or after `at` that is inside the window, in UTC."""
    if in_window(at, tz, w):
        return at
    zone = ZoneInfo(tz)
    local = at.astimezone(zone)
    for offset in range(8):
        day = (local + timedelta(days=offset)).date()
        if DAYS[day.weekday()] not in w.days:
            continue
        opens = datetime.combine(day, w.start, tzinfo=zone)
        if opens >= local:
            return opens.astimezone(UTC)
    raise ValueError("window never opens")  # unreachable with at least one day


# ---------- state ----------


def _ts(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="milliseconds")


class Book:
    """Campaign progress and the do-not-call list, in the run store's database."""

    def __init__(self, store: Store) -> None:
        self.db = store.db

    def sync(self, c: Campaign, at: datetime | None = None) -> None:
        """Add new contacts; never reset ones already in progress or done."""
        first = _ts(at or datetime.now(UTC))
        with self.db:
            self.db.execute(
                "insert or ignore into campaigns (name, paused) values (?, 0)", (c.spec.name,)
            )
            for ct in c.contacts:
                self.db.execute(
                    "insert or ignore into campaign_contacts"
                    " (campaign, phone, tz, data, status, attempts, next_at, usd, updated_at)"
                    " values (?, ?, ?, ?, 'pending', 0, ?, 0, ?)",
                    (c.spec.name, ct.phone, ct.tz, json.dumps(ct.data), first, now()),
                )
            # Contacts on the do-not-call list are skipped wherever they appear.
            self.db.execute(
                "update campaign_contacts set status = 'skipped', last_result = 'do-not-call',"
                " updated_at = ? where campaign = ? and status = 'pending'"
                " and phone in (select phone from dnc)",
                (now(), c.spec.name),
            )
            # A crash mid-call leaves rows in_progress; the attempt already counts.
            self.db.execute(
                "update campaign_contacts set status = 'pending', updated_at = ?"
                " where campaign = ? and status = 'in_progress'",
                (now(), c.spec.name),
            )

    def set_paused(self, name: str, paused: bool) -> None:
        with self.db:
            self.db.execute(
                "insert into campaigns (name, paused) values (?, ?)"
                " on conflict(name) do update set paused = excluded.paused",
                (name, int(paused)),
            )

    def paused(self, name: str) -> bool:
        row = self.db.execute("select paused from campaigns where name = ?", (name,)).fetchone()
        return bool(row and row[0])

    def pending(self, name: str) -> list[dict]:
        rows = self.db.execute(
            "select phone, tz, next_at, attempts from campaign_contacts"
            " where campaign = ? and status = 'pending' order by next_at, phone",
            (name,),
        ).fetchall()
        return [{"phone": p, "tz": t, "next_at": n, "attempts": a} for p, t, n, a in rows]

    def begin(self, name: str, phone: str) -> None:
        with self.db:
            self.db.execute(
                "update campaign_contacts set status = 'in_progress', attempts = attempts + 1,"
                " updated_at = ? where campaign = ? and phone = ?",
                (now(), name, phone),
            )

    def finish(
        self,
        name: str,
        phone: str,
        *,
        status: str,
        result: str,
        run_id: str | None,
        usd: float,
        next_at: str | None = None,
    ) -> None:
        with self.db:
            self.db.execute(
                "update campaign_contacts set status = ?, last_result = ?,"
                " last_run_id = coalesce(?, last_run_id), usd = usd + ?,"
                " next_at = coalesce(?, next_at), updated_at = ? where campaign = ? and phone = ?",
                (status, result, run_id, usd, next_at, now(), name, phone),
            )

    def attempts(self, name: str, phone: str) -> int:
        (n,) = self.db.execute(
            "select attempts from campaign_contacts where campaign = ? and phone = ?",
            (name, phone),
        ).fetchone()
        return n

    def spent(self, name: str) -> float:
        (usd,) = self.db.execute(
            "select coalesce(sum(usd), 0) from campaign_contacts where campaign = ?", (name,)
        ).fetchone()
        return float(usd)

    def summary(self, name: str) -> dict:
        counts = dict(
            self.db.execute(
                "select status, count(*) from campaign_contacts where campaign = ? group by status",
                (name,),
            ).fetchall()
        )
        results = dict(
            self.db.execute(
                "select last_result, count(*) from campaign_contacts"
                " where campaign = ? and last_result is not null group by last_result",
                (name,),
            ).fetchall()
        )
        return {
            "campaign": name,
            "paused": self.paused(name),
            "status": counts,
            "results": results,
            "usd": round(self.spent(name), 4),
        }

    def add_dnc(self, phone: str, reason: str = "requested") -> None:
        with self.db:
            self.db.execute(
                "insert or ignore into dnc (phone, reason, at) values (?, ?, ?)",
                (phone, reason, now()),
            )
            self.db.execute(
                "update campaign_contacts set status = 'skipped', last_result = 'do-not-call',"
                " updated_at = ? where phone = ? and status = 'pending'",
                (now(), phone),
            )

    def on_dnc(self, phone: str) -> bool:
        return self.db.execute("select 1 from dnc where phone = ?", (phone,)).fetchone() is not None


# ---------- scheduler ----------


@dataclass
class CallResult:
    status: str  # answered, or one of UNANSWERED
    run_id: str | None = None


Dialer = Callable[[str], Awaitable[CallResult]]


@dataclass
class Plan:
    due: list[str]
    later: list[tuple[str, datetime]]  # phone, earliest time it may be called


def plan(c: Campaign, book: Book, at: datetime) -> Plan:
    """Who may be called at `at`, and when the rest become callable."""
    due, later = [], []
    for row in book.pending(c.spec.name):
        ready = max(datetime.fromisoformat(row["next_at"]), at)
        opens = next_open(ready, row["tz"], c.spec.window)
        if opens <= at:
            due.append(row["phone"])
        else:
            later.append((row["phone"], opens))
    return Plan(due, sorted(later, key=lambda x: x[1]))


@dataclass
class Outcome:
    stopped: str  # done, waiting, paused, budget
    calls: int
    next_at: datetime | None = None


async def run(
    c: Campaign,
    store: Store,
    dial: Dialer,
    *,
    price: Callable[[str], float],
    outcome_tool: str | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    log: Callable[[str], None] = lambda _m: None,
) -> Outcome:
    """Call every due contact under the campaign's rules; return why it stopped."""
    book = Book(store)
    book.sync(c, clock())
    name, spec = c.spec.name, c.spec
    in_flight: set[asyncio.Task] = set()
    calls = 0

    async def call(phone: str) -> None:
        try:
            res = await dial(phone)
        except Exception as e:  # a carrier error is a failed attempt, not a crash
            log(f"{mask(phone)}: dial error: {e}")
            res = CallResult("failed")
        if res.status == "answered":
            usd = price(res.run_id) if res.run_id else 0.0
            result = "answered"
            if (
                outcome_tool
                and res.run_id
                and any(t["name"] == outcome_tool and t["ok"] for t in store.tool_calls(res.run_id))
            ):
                result = "converted"
            book.finish(name, phone, status="done", result=result, run_id=res.run_id, usd=usd)
            log(f"{mask(phone)}: {result} (${usd:.4f})")
            return
        if book.attempts(name, phone) >= spec.max_attempts:
            book.finish(name, phone, status="failed", result=res.status, run_id=None, usd=0)
            log(f"{mask(phone)}: {res.status}, no attempts left")
            return
        retry = clock() + timedelta(minutes=spec.retry_after_minutes)
        book.finish(
            name,
            phone,
            status="pending",
            result=res.status,
            run_id=None,
            usd=0,
            next_at=_ts(retry),
        )
        log(f"{mask(phone)}: {res.status}, retry after {_ts(retry)}")

    stopped = "done"
    while True:
        if book.paused(name):
            stopped = "paused"
            break
        if book.spent(name) >= spec.max_usd:
            stopped = "budget"
            break
        p = plan(c, book, clock())
        free = spec.concurrency - len(in_flight)
        for phone in p.due[:free]:
            if book.on_dnc(phone):  # added while the campaign was running
                book.finish(name, phone, status="skipped", result="do-not-call", run_id=None, usd=0)
                continue
            calls += 1
            book.begin(name, phone)  # before the task runs, so the next plan skips it
            in_flight.add(asyncio.create_task(call(phone)))
        if not in_flight:
            stopped = "waiting" if p.later else "done"
            break
        _done, in_flight = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
    if in_flight:  # paused or over budget: let calls already on the line finish
        await asyncio.wait(in_flight)
    later = plan(c, book, clock()).later
    return Outcome(stopped, calls, later[0][1] if later else None)
