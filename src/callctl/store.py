"""Run store: every session, its turns and its latency, in local SQLite."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from callctl.privacy import ALWAYS, redact, redact_obj

DB_DIR = ".callctl"
DB_NAME = "callctl.db"

SCHEMA = """
create table if not exists runs (
  id text primary key,
  agent text not null,
  channel text not null,
  started_at text not null,
  ended_at text,
  status text not null default 'active'
);
create table if not exists turns (
  run_id text not null references runs(id),
  idx integer not null,
  role text not null,
  text text not null,
  at text not null,
  interrupted integer not null default 0,
  primary key (run_id, idx)
);
create table if not exists tool_calls (
  run_id text not null references runs(id),
  name text not null,
  arguments text not null,
  result text not null,
  ok integer not null,
  ms real not null,
  at text not null
);
create table if not exists usage (
  run_id text not null references runs(id),
  model text not null,
  kind text not null,
  prompt_tokens integer not null default 0,
  completion_tokens integer not null default 0,
  input_audio_tokens integer not null default 0,
  output_audio_tokens integer not null default 0,
  audio_seconds real not null default 0,
  characters integer not null default 0,
  at text not null
);
create table if not exists latency (
  run_id text not null references runs(id),
  idx integer not null,
  kind text not null,
  seconds real not null,
  at text not null,
  primary key (run_id, idx)
);
create table if not exists campaigns (
  name text primary key,
  paused integer not null default 0
);
create table if not exists campaign_contacts (
  campaign text not null,
  phone text not null,
  tz text not null,
  data text not null default '{}',
  status text not null,
  attempts integer not null default 0,
  next_at text not null,
  last_result text,
  last_run_id text,
  usd real not null default 0,
  updated_at text not null,
  lease_until text,
  primary key (campaign, phone)
);
create table if not exists dnc (
  phone text primary key,
  reason text not null,
  at text not null
);
"""


# Schema changes after the first release, in order. `pragma user_version` records how
# many have been applied, so a database made by an older callctl is brought up to date
# when it is opened. Append only; never edit a step that has shipped.
MIGRATIONS: list[str] = [
    "alter table runs add column flags text",  # 1: feature flags in force on the call
    # 2: until when a contact's call may still be live, so only a dead claim is reclaimed
    "alter table campaign_contacts add column lease_until text",
    # 3: fingerprint of the model session config, so results compare by prompt version
    "alter table runs add column config text",
]


def migrate(db: sqlite3.Connection) -> None:
    (version,) = db.execute("pragma user_version").fetchone()
    for i, step in enumerate(MIGRATIONS[version:], start=version + 1):
        with db:
            try:
                db.execute(step)
            except sqlite3.OperationalError as e:
                # A database created after the column was added to SCHEMA already has it.
                if "duplicate column" not in str(e):
                    raise
            db.execute(f"pragma user_version = {i}")


# Longer than the longest call allowed (end_call.max_duration_secs caps at an hour): a run
# this old that never ended belongs to a process that died.
STALE_RUN = timedelta(hours=2)


def _redacted_json(obj: object, kinds: tuple[str, ...]) -> str:
    # Serialize first, so values only `default=str` can turn into text are redacted too.
    return json.dumps(redact_obj(json.loads(json.dumps(obj, default=str)), kinds))


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


# Prefixes of the "system" turns the platform writes, so graders can tell them apart.
PLATFORM_HANGUP = "The platform hung up:"
CHECK_IN = "The platform checked in:"


@dataclass
class Run:
    id: str
    agent: str
    channel: str
    started_at: str
    ended_at: str | None
    status: str


class Store:
    def __init__(self, root: Path | None = None) -> None:
        base = (root or Path.cwd()) / DB_DIR
        base.mkdir(parents=True, exist_ok=True)
        self.path = base / DB_NAME
        self._db = sqlite3.connect(self.path)
        # Deleted rows are overwritten with zeros inside the database file. The rollback
        # journal of the delete is a separate file, removed but not overwritten.
        self._db.execute("pragma secure_delete = on")
        self._db.executescript(SCHEMA)
        migrate(self._db)
        # Per-run redaction: card numbers and SSNs always, more if the agent asks.
        self._redact: dict[str, tuple[str, ...]] = {}

    @property
    def db(self) -> sqlite3.Connection:
        return self._db

    def close(self) -> None:
        self._db.close()

    def start_run(
        self,
        agent: str,
        channel: str,
        redact: tuple[str, ...] = (),
        flags: dict[str, bool] | None = None,
    ) -> str:
        run_id = uuid.uuid4().hex[:12]
        self._redact[run_id] = (*ALWAYS, *redact)
        with self._db:
            self._db.execute(
                "insert into runs (id, agent, channel, started_at, flags) values (?, ?, ?, ?, ?)",
                (run_id, agent, channel, now(), json.dumps(flags) if flags else None),
            )
        return run_id

    def run_flags(self, run_id: str) -> dict[str, bool]:
        """The feature flags that were in force on a call ({} if none were declared)."""
        row = self._db.execute("select flags from runs where id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row and row[0] else {}

    def set_run_config(self, run_id: str, fingerprint: str) -> None:
        with self._db:
            self._db.execute("update runs set config = ? where id = ?", (fingerprint, run_id))

    def run_config(self, run_id: str) -> str | None:
        """Fingerprint of the session config the call ran with (None if not recorded)."""
        row = self._db.execute("select config from runs where id = ?", (run_id,)).fetchone()
        return row[0] if row else None

    def run_status(self, run_id: str) -> str | None:
        """How a call ended ("completed", "error", ...), or None while it is still open."""
        row = self._db.execute("select status from runs where id = ?", (run_id,)).fetchone()
        return row[0] if row else None

    def end_run(self, run_id: str, status: str = "completed") -> None:
        with self._db:
            self._db.execute(
                "update runs set ended_at = ?, status = ? where id = ? and ended_at is null",
                (now(), status, run_id),
            )

    def add_turn(
        self, run_id: str, role: str, text: str, interrupted: bool = False, at: str | None = None
    ) -> None:
        with self._db:
            (n,) = self._db.execute(
                "select count(*) from turns where run_id = ?", (run_id,)
            ).fetchone()
            # The last few turns are context: once "what's your social?" has been asked,
            # bare digits in the answer, or in the agent's readback, are an SSN.
            recent = self._db.execute(
                "select text from turns where run_id = ? order by idx desc limit 3", (run_id,)
            ).fetchall()
            clean = redact(text, self._kinds(run_id), context=" ".join(r[0] for r in recent))
            self._db.execute(
                "insert into turns (run_id, idx, role, text, at, interrupted)"
                " values (?, ?, ?, ?, ?, ?)",
                (run_id, n, role, clean, at or now(), int(interrupted)),
            )

    def _kinds(self, run_id: str) -> tuple[str, ...]:
        return self._redact.get(run_id, ALWAYS)

    def purge(self, before: str, agent: str | None = None) -> int:
        """Delete runs that started before `before` (ISO time), with all their data.

        A run that never ended (the process died mid-call) is purged too once it is older
        than any call could last, so a crash never keeps a transcript past its retention.
        A call still on the line is left alone.
        """
        dead = (datetime.now(UTC) - STALE_RUN).isoformat(timespec="milliseconds")
        q = "select id from runs where started_at < ? and (ended_at is not null or started_at < ?)"
        args: tuple = (before, dead)
        if agent:
            q += " and agent = ?"
            args += (agent,)
        ids = [r[0] for r in self._db.execute(q, args).fetchall()]
        with self._db:
            for table in ("turns", "tool_calls", "usage", "latency"):
                self._db.executemany(f"delete from {table} where run_id = ?", [(i,) for i in ids])
            self._db.executemany("delete from runs where id = ?", [(i,) for i in ids])
        return len(ids)

    def add_latency(self, run_id: str, kind: str, seconds: float) -> None:
        with self._db:
            (n,) = self._db.execute(
                "select count(*) from latency where run_id = ?", (run_id,)
            ).fetchone()
            self._db.execute(
                "insert into latency (run_id, idx, kind, seconds, at) values (?, ?, ?, ?, ?)",
                (run_id, n, kind, seconds, now()),
            )

    def add_tool_call(
        self, run_id: str, name: str, arguments: dict, result: object, ok: bool, ms: float
    ) -> None:
        with self._db:
            self._db.execute(
                "insert into tool_calls (run_id, name, arguments, result, ok, ms, at)"
                " values (?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    name,
                    _redacted_json(arguments, self._kinds(run_id)),
                    _redacted_json(result, self._kinds(run_id)),
                    int(ok),
                    round(ms, 1),
                    now(),
                ),
            )

    def tool_calls(self, run_id: str) -> list[dict]:
        cur = self._db.execute(
            "select name, arguments, result, ok, ms, at from tool_calls where run_id = ?"
            " order by at",
            (run_id,),
        )
        return [
            {
                "name": n,
                "arguments": json.loads(a),
                "result": json.loads(r),
                "ok": bool(ok),
                "ms": ms,
                "at": at,
            }
            for n, a, r, ok, ms, at in cur.fetchall()
        ]

    def add_usage(self, run_id: str, *, model: str, kind: str, **values: float) -> None:
        cols = [
            "prompt_tokens",
            "completion_tokens",
            "input_audio_tokens",
            "output_audio_tokens",
            "audio_seconds",
            "characters",
        ]
        unknown = set(values) - set(cols)
        if unknown:
            raise ValueError(f"unknown usage fields: {unknown}")
        row = [values.get(c, 0) for c in cols]
        with self._db:
            self._db.execute(
                f"insert into usage (run_id, model, kind, {', '.join(cols)}, at)"
                f" values (?, ?, ?, {', '.join('?' * len(cols))}, ?)",
                (run_id, model, kind, *row, now()),
            )

    def usage(self, run_id: str) -> list[dict]:
        cur = self._db.execute(
            "select model, kind, prompt_tokens, completion_tokens, input_audio_tokens,"
            " output_audio_tokens, audio_seconds, characters from usage where run_id = ?",
            (run_id,),
        )
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    def runs(self, limit: int = 20, agent: str | None = None) -> list[Run]:
        q = "select id, agent, channel, started_at, ended_at, status from runs"
        args: tuple = ()
        if agent:
            q += " where agent = ?"
            args = (agent,)
        q += " order by started_at desc limit ?"
        return [Run(*r) for r in self._db.execute(q, (*args, limit)).fetchall()]

    def resolve(self, run_ref: str) -> Run:
        """Find a run by id prefix, or 'last' for the newest."""
        if run_ref == "last":
            rows = self.runs(limit=1)
            if not rows:
                raise KeyError("no runs yet")
            return rows[0]
        found = self._db.execute(
            "select id, agent, channel, started_at, ended_at, status from runs where id like ?",
            (run_ref + "%",),
        ).fetchall()
        if not found:
            raise KeyError(f"no run matches {run_ref!r}")
        if len(found) > 1:
            raise KeyError(f"{run_ref!r} matches {len(found)} runs, use more characters")
        return Run(*found[0])

    def turns(self, run_id: str) -> list[dict]:
        rows = self._db.execute(
            "select idx, role, text, at, interrupted from turns where run_id = ? order by idx",
            (run_id,),
        ).fetchall()
        return [
            {"idx": i, "role": r, "text": t, "at": a, "interrupted": bool(x)}
            for i, r, t, a, x in rows
        ]

    def latencies(self, run_id: str) -> list[dict]:
        rows = self._db.execute(
            "select idx, kind, seconds, at from latency where run_id = ? order by idx",
            (run_id,),
        ).fetchall()
        return [{"idx": i, "kind": k, "seconds": s, "at": a} for i, k, s, a in rows]
