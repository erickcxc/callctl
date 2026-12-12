"""Outbound campaigns: a contact list, a calling window and a dialer, run to completion.

A campaign is a folder: campaigns/<name>/campaign.yaml plus a contacts CSV. Progress lives
in the run store, so a stopped campaign resumes where it left off and never calls anyone
twice for the same attempt.

Rules the scheduler enforces on every dial, not just at start:
- Calling hours in the contact's own time zone, inside 08:00-21:00 (the TCPA limit).
- A shared do-not-call list across every campaign.
- A concurrency cap, a retry delay and a maximum number of attempts per contact.
- A spending limit: a call starts only if the spend so far, plus a reserve of
  call_reserve_usd for every call on the line (this one included), stays within max_usd.
- A lease on every call: a contact is claimed with a conditional update and held until its
  lease runs out, and only the claim's holder can record the result. As long as the lease
  outlasts the call, a second scheduler, or a restart while a call may still be live,
  doesn't dial the same contact twice.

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
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from callctl.spec import E164_RE, NAME_RE, SpecError, check_zone
from callctl.store import Store, now

CAMPAIGNS_DIR = "campaigns"
Day = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DAYS: tuple[Day, ...] = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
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
    # Held back for each call on the line, so concurrent calls can't jointly pass max_usd.
    # Set it to what your longest call costs.
    call_reserve_usd: float = Field(1.0, gt=0)

    @model_validator(mode="after")
    def _reserve_fits(self) -> CampaignSpec:
        if self.call_reserve_usd > self.max_usd:
            raise ValueError("call_reserve_usd can't be more than max_usd, or no call starts")
        return self

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not NAME_RE.match(v):
            raise ValueError("lowercase letters, digits and dashes")
        return v

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        return check_zone(v)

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
                check_zone(tz)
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
            # A crash mid-call leaves rows in_progress; the attempt already counts. Only a
            # claim whose lease ran out is reclaimed: a live one may be on the phone right now.
            # A contact with no attempts left fails instead of getting one more call.
            dead = (
                " where campaign = ? and status = 'in_progress'"
                " and (lease_until is null or lease_until <= ?)"
            )
            self.db.execute(
                "update campaign_contacts set status = 'failed', last_result = 'interrupted',"
                " lease_until = null, updated_at = ?" + dead + " and attempts >= ?",
                (now(), c.spec.name, first, c.spec.max_attempts),
            )
            self.db.execute(
                "update campaign_contacts set status = 'pending', lease_until = null,"
                " updated_at = ?" + dead,
                (now(), c.spec.name, first),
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

    def begin(self, name: str, phone: str, until: datetime) -> str | None:
        """Claim a pending contact until `until` and return the claim, or None if another
        scheduler got it first. Only the holder of the claim can record the call's result."""
        claim = _ts(until)
        with self.db:
            cur = self.db.execute(
                "update campaign_contacts set status = 'in_progress', attempts = attempts + 1,"
                " lease_until = ?, updated_at = ?"
                " where campaign = ? and phone = ? and status = 'pending'",
                (claim, now(), name, phone),
            )
        return claim if cur.rowcount == 1 else None

    def charge(self, name: str, phone: str, usd: float) -> None:
        """Add a cost whoever holds the contact: a billed call always counts against max_usd."""
        with self.db:
            self.db.execute(
                "update campaign_contacts set usd = usd + ? where campaign = ? and phone = ?",
                (usd, name, phone),
            )

    def live(self, name: str, at: datetime) -> list[str]:
        """Lease ends of calls that may be on the line now, from any scheduler, soonest first."""
        rows = self.db.execute(
            "select lease_until from campaign_contacts where status = 'in_progress'"
            " and lease_until > ? and campaign = ? order by lease_until",
            (_ts(at), name),
        ).fetchall()
        return [r[0] for r in rows]

    def finish(
        self,
        name: str,
        phone: str,
        *,
        status: str,
        result: str,
        run_id: str | None,
        usd: float,
        claim: str | None,
        next_at: str | None = None,
    ) -> bool:
        """Record a result. With a claim, only while that claim still holds the contact;
        without one, only if the contact is pending. False if someone else holds it now."""
        guard = "status = 'in_progress' and lease_until = ?" if claim else "status = 'pending'"
        with self.db:
            cur = self.db.execute(
                "update campaign_contacts set status = ?, last_result = ?,"
                " last_run_id = coalesce(?, last_run_id), usd = usd + ?, lease_until = null,"
                " next_at = coalesce(?, next_at), updated_at = ?"
                " where campaign = ? and phone = ? and " + guard,
                (status, result, run_id, usd, next_at, now(), name, phone)
                + ((claim,) if claim else ()),
            )
        return cur.rowcount == 1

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
    errors: int = 0  # calls whose result could not be recorded


async def run(
    c: Campaign,
    store: Store,
    dial: Dialer,
    *,
    price: Callable[[str], float],
    outcome_tool: str | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    log: Callable[[str], None] = lambda _m: None,
    lease: timedelta = timedelta(minutes=70),
) -> Outcome:
    """Call every due contact under the campaign's rules; return why it stopped.

    `lease` must outlast the longest call, setup and status callbacks included: a contact
    whose run died is called again only after its lease runs out. An error the scheduler
    can't record is raised once the calls already on the line have finished.
    """
    book = Book(store)
    book.sync(c, clock())
    name, spec = c.spec.name, c.spec
    in_flight: set[asyncio.Task] = set()
    calls = errors = 0

    async def call(phone: str, claim: str) -> None:
        nonlocal errors
        try:
            res = await dial(phone)
        except Exception as e:  # a carrier error is a failed attempt, not a crash
            log(f"{mask(phone)}: dial error: {e}")
            res = CallResult("failed")
        try:
            message = settle(phone, claim, res)
        except Exception as e:
            # The call may have happened: mark it failed rather than retry it, and charge the
            # reserve for an answered call so an unpriced call still counts against max_usd.
            errors += 1
            usd = spec.call_reserve_usd if res.status == "answered" else 0.0
            if not book.finish(
                name,
                phone,
                status="failed",
                result="error",
                run_id=res.run_id,
                usd=usd,
                claim=claim,
            ):
                book.charge(name, phone, usd)
            message = f"{mask(phone)}: could not record the result: {e!r}"
        log(message)

    def settle(phone: str, claim: str, res: CallResult) -> str:
        """Record one call's result; return the line to log."""
        if res.status == "answered":
            usd = price(res.run_id) if res.run_id else 0.0
            result = "answered"
            if (
                outcome_tool
                and res.run_id
                and any(t["name"] == outcome_tool and t["ok"] for t in store.tool_calls(res.run_id))
            ):
                result = "converted"
            status, line, next_at = "done", f"{result} (${usd:.4f})", None
        elif book.attempts(name, phone) >= spec.max_attempts:
            usd, result, status, next_at = 0.0, res.status, "failed", None
            line = f"{res.status}, no attempts left"
        else:
            retry = _ts(clock() + timedelta(minutes=spec.retry_after_minutes))
            usd, result, status, next_at = 0.0, res.status, "pending", retry
            line = f"{res.status}, retry after {retry}"
        kept = book.finish(
            name,
            phone,
            status=status,
            result=result,
            run_id=res.run_id if status == "done" else None,
            usd=usd,
            claim=claim,
            next_at=next_at,
        )
        if not kept:  # the lease ran out mid-call and another scheduler holds the contact now
            book.charge(name, phone, usd)  # the call was still billed
            return f"{mask(phone)}: {line}, not recorded: the contact's lease had run out"
        return f"{mask(phone)}: {line}"

    def affordable() -> bool:
        # Every call on the line holds a reserve, this scheduler's and any other's.
        reserved = spec.call_reserve_usd * (len(book.live(name, clock())) + 1)
        return book.spent(name) + reserved <= spec.max_usd + 1e-9

    stopped = "done"
    failure: BaseException | None = None
    while True:
        if book.paused(name):
            stopped = "paused"
            break
        p = plan(c, book, clock())
        free = spec.concurrency - len(in_flight)
        over_budget = False
        for phone in p.due[:free]:
            if book.on_dnc(phone):  # added while the campaign was running
                book.finish(
                    name,
                    phone,
                    status="skipped",
                    result="do-not-call",
                    run_id=None,
                    usd=0,
                    claim=None,
                )
                continue
            if not affordable():
                over_budget = True
                break
            # Claimed before the task runs, so the next plan, or another scheduler, skips it.
            claim = book.begin(name, phone, clock() + lease)
            if claim is None:
                continue
            calls += 1
            in_flight.add(asyncio.create_task(call(phone, claim)))
        if not in_flight:
            # Contacts held by another scheduler's live lease aren't done: wait for them.
            # With nothing of ours on the line, any live lease is another run's; when it ends
            # its reserve frees up, so that is waiting too, not a spent budget.
            held = bool(book.live(name, clock()))
            if held:
                stopped = "waiting"
            elif over_budget:
                stopped = "budget"
            else:
                stopped = "waiting" if p.later else "done"
            break
        done, in_flight = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
        failure = _first_error(done)
        if failure:
            break
    if in_flight:  # paused, over budget or failing: let calls already on the line finish
        done, _ = await asyncio.wait(in_flight)
        failure = failure or _first_error(done)
    if failure:
        raise failure
    times = [t for _, t in plan(c, book, clock()).later]
    times += [datetime.fromisoformat(t) for t in book.live(name, clock())]
    return Outcome(stopped, calls, min(times) if times else None, errors)


def _first_error(tasks: set[asyncio.Task]) -> BaseException | None:
    return next((e for t in tasks if (e := t.exception()) is not None), None)
