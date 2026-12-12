"""One timeline per call: every turn and every tool call, in order, with timing and errors.

Built from the call record alone, so it works for browser, phone and simulated calls,
and for calls that ended in an error. The point is to read a bad call top to bottom:
what the caller said, what the agent did about it, what the system answered, and the
first place it went wrong.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from callctl.store import Store

RESULT_CHARS = 160


def _t(at: str) -> datetime:
    return datetime.fromisoformat(at)


def _failure(result: Any) -> str:
    """A short reason from a failed tool result: 'HTTP 409 window_full', 'timed out'."""
    if not isinstance(result, dict):
        return "failed"
    parts = [str(result["error"])] if result.get("error") else []
    body = result.get("body")
    if isinstance(body, dict) and body.get("error"):
        parts.append(str(body["error"]))
    if result.get("held"):
        parts.append(f"held: {result['held']}")
    return " ".join(parts) or "failed"


def build(store: Store, run_ref: str) -> dict:
    """The trace of one call as plain data (what `calls trace --json` prints)."""
    run = store.resolve(run_ref)
    start = _t(run.started_at)
    events: list[dict] = []

    def offset(at: str) -> float:
        return round((_t(at) - start).total_seconds(), 2)

    for t in store.turns(run.id):
        events.append(
            {
                "t": offset(t["at"]),
                "type": "turn",
                "role": t["role"],
                "text": t["text"],
                "interrupted": t["interrupted"],
            }
        )
    for c in store.tool_calls(run.id):
        # Tool calls are recorded when they return; place them where they started.
        events.append(
            {
                "t": round(offset(c["at"]) - c["ms"] / 1000, 2),
                "type": "tool",
                "name": c["name"],
                "arguments": c["arguments"],
                "ok": c["ok"],
                "ms": c["ms"],
                "result": c["result"],
                **({} if c["ok"] else {"error": _failure(c["result"])}),
            }
        )
    events.sort(key=lambda e: e["t"])

    # Reply latency belongs to the agent turn that followed it.
    measured = [x["seconds"] for x in store.latencies(run.id) if x["kind"] == "turn"]
    pending = [(_t(x["at"]), x["seconds"]) for x in store.latencies(run.id) if x["kind"] == "turn"]
    for e in events:
        if e["type"] == "turn" and e["role"] == "agent":
            at = start.timestamp() + e["t"]
            ready = [p for p in pending if p[0].timestamp() <= at]
            if ready:
                e["reply_latency_s"] = round(ready[-1][1], 2)
                pending = [p for p in pending if p[0].timestamp() > at]

    tools = [e for e in events if e["type"] == "tool"]
    failed = [e for e in tools if not e["ok"]]
    # The summary counts every measured reply, including ones with no recorded agent turn
    # (an empty reply, or a call cut off mid-reply): those can be the slowest pauses.
    latencies = [round(x, 2) for x in measured]
    ended = run.ended_at and round((_t(run.ended_at) - start).total_seconds(), 2)
    summary: dict[str, Any] = {
        "duration_s": ended or None,
        "turns": sum(e["type"] == "turn" for e in events),
        "tool_calls": len(tools),
        "failed_tool_calls": len(failed),
        "first_failure": (
            {"t": failed[0]["t"], "tool": failed[0]["name"], "error": failed[0]["error"]}
            if failed
            else None
        ),
        "avg_reply_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "max_reply_latency_s": max(latencies) if latencies else None,
        "ended_by_agent": any(e["name"] == "end_call" and e["ok"] for e in tools),
    }
    try:
        from callctl.cost import price_run

        summary["usd"] = price_run(store, run.id)["usd"]
    except Exception:  # pricing is a nice-to-have here, never a reason to hide the trace
        summary["usd"] = None
    return {"run": run.__dict__, "summary": summary, "events": events}


def _clip(value: Any, n: int = RESULT_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= n else text[: n - 3] + "..."


def render(trace: dict) -> str:
    """The trace as text for a terminal: one line per event, failures marked."""
    run, s = trace["run"], trace["summary"]
    head = f"run {run['id']}  {run['agent']}  {run['channel']}  {run['status']}"
    if s["duration_s"] is not None:
        head += f"  {s['duration_s']:.0f}s"
    if s.get("usd"):
        head += f"  ${s['usd']:.4f}"
    lines = [head]
    for e in trace["events"]:
        at = f"{e['t']:>7.1f}s"
        if e["type"] == "turn":
            lat = f" ({e['reply_latency_s']:.2f}s)" if "reply_latency_s" in e else ""
            cut = "  [interrupted]" if e["interrupted"] else ""
            lines.append(f"{at}  {e['role']:<6}{lat} {e['text']}{cut}")
            continue
        status = f"ok {e['ms']:.0f}ms" if e["ok"] else f"FAILED {e['error']} {e['ms']:.0f}ms"
        lines.append(f"{at}  tool   {e['name']}({_clip(e['arguments'], 200)})  {status}")
        lines.append(f"{'':>10}  -> {_clip(e['result'])}")
    f = s["first_failure"]
    lines.append(
        f"\n{s['turns']} turns, {s['tool_calls']} tool calls, {s['failed_tool_calls']} failed"
        + (f"; first failure at {f['t']:.1f}s: {f['tool']} {f['error']}" if f else "")
    )
    if s["avg_reply_latency_s"] is not None:
        avg, top = s["avg_reply_latency_s"], s["max_reply_latency_s"]
        lines.append(f"reply latency avg {avg:.2f}s, max {top:.2f}s")
    return "\n".join(lines)
