"""Tools an agent can call during a call: webhooks, MCP servers, and built-ins.

Every call is recorded in the run store with its arguments, result, success and time.
Secrets are referenced as ${ENV_VAR} in agent.yaml and resolved only at call time.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import time
import unicodedata
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import EndWorkerFrame, FunctionCallResultProperties
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams

from callctl.privacy import redact
from callctl.spec import Agent, McpServerSpec, WebhookToolSpec
from callctl.store import Store

ENV_RE = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}")
MAX_RESULT_CHARS = 4000


class ToolConfigError(Exception):
    """A tool cannot be set up, e.g. an ${ENV_VAR} it needs is not set."""


def expand_env(value: str) -> str:
    """Replace ${VAR} with its value from the environment. Raises if any is unset."""

    def sub(m: re.Match) -> str:
        v = os.environ.get(m.group(1))
        if v is None:
            raise ToolConfigError(f"environment variable {m.group(1)} is not set")
        return v

    return ENV_RE.sub(sub, value)


def env_refs(agent: Agent) -> set[str]:
    """Every ${VAR} the agent's tools reference, for doctor and validate."""
    found: set[str] = set()
    texts: list[str] = []
    for t in agent.spec.tools:
        texts += [t.url, *t.headers.values()]
        if t.secret_env:
            found.add(t.secret_env)
    for m in agent.spec.mcp:
        texts += [m.url or "", *m.headers.values(), *m.env.values()]
    for text in texts:
        found.update(ENV_RE.findall(text))
    return found


def sign(secret: str, body: bytes, timestamp: str) -> str:
    """HMAC-SHA256 over "<timestamp>.<body>", hex. Receivers recompute and compare."""
    mac = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


def _truncate(result: Any) -> Any:
    text = json.dumps(result, default=str)
    if len(text) <= MAX_RESULT_CHARS:
        return result
    return {"truncated": True, "text": text[:MAX_RESULT_CHARS]}


Recorder = Callable[[str, dict, Any, bool, float], None]


def recorder(store: Store, run_id: str) -> Recorder:
    def record(name: str, args: dict, result: Any, ok: bool, ms: float) -> None:
        store.add_tool_call(run_id, name, args, result, ok, ms)

    return record


async def call_webhook(tool: WebhookToolSpec, arguments: dict, context: dict) -> tuple[bool, Any]:
    """POST the call to the tool's URL. Returns (ok, result the model will see)."""
    url = expand_env(tool.url)
    headers = {k: expand_env(v) for k, v in tool.headers.items()}
    body = json.dumps(
        {"tool": tool.name, "arguments": arguments, **context}, separators=(",", ":")
    ).encode()
    headers["Content-Type"] = "application/json"
    if tool.secret_env:
        secret = os.environ.get(tool.secret_env)
        if not secret:
            raise ToolConfigError(f"environment variable {tool.secret_env} is not set")
        ts = str(int(time.time()))
        headers["X-Callctl-Timestamp"] = ts
        headers["X-Callctl-Signature"] = sign(secret, body, ts)
    timeout = aiohttp.ClientTimeout(total=tool.timeout_secs)
    try:
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.post(url, data=body, headers=headers) as resp,
        ):
            text = await resp.text()
            try:
                payload: Any = json.loads(text) if text else {}
            except json.JSONDecodeError:
                payload = {"text": text}
            if resp.status >= 400:
                return False, {"error": f"HTTP {resp.status}", "body": _truncate(payload)}
            return True, _truncate(payload)
    except TimeoutError:
        return False, {"error": f"timed out after {tool.timeout_secs:g}s"}
    except aiohttp.ClientError as e:
        return False, {"error": type(e).__name__}


SPELL_NOTE = (
    " Fill this letter by letter, separated by dashes, exactly as the caller spelled it"
    " (for example M-E-N-D-E-S), never a more common spelling."
)


def _name_case(word: str) -> str:
    """Case a name word. A word the caller or model already cased ('McDonald') is kept as
    given; one case only ('MENDES', 'mendes') becomes 'Mendes'. A one-letter prefix before
    an apostrophe takes its own capital: "O'BRIEN" -> "O'Brien", "d'angelo" -> "D'Angelo"."""
    if not (word.isupper() or word.islower()):
        return word
    head, sep, rest = word.partition("'")
    if sep and len(head) == 1 and rest:
        return f"{head.upper()}'{_name_case(rest)}"
    return "-".join(p[:1].upper() + p[1:].lower() for p in word.split("-"))


def _name_chars(text: str, keep: str) -> str:
    return "".join(c for c in text if c.isalpha() or c in keep)


def join_spelled(value) -> str:
    """'M-E-N-D-E-S' or 'M E N D E S' -> 'Mendes'. 'Van D-Y-K-E' -> 'Van Dyke'.
    "O-'-B-R-I-E-N" or "O'-B-R-I-E-N" -> "O'Brien". A word that arrives already joined
    passes through with its hyphens and inner capitals ('Smith-Jones', 'McDonald')."""
    text = unicodedata.normalize("NFC", str(value)).replace("\u2019", "'")
    words: list[str] = []
    run = ""  # consecutive single letters spoken with spaces belong to one word
    for token in text.split():
        if any(c.isdigit() for c in token):  # a house or unit number: keep it as given
            if run:
                words.append(run.lower())
                run = ""
            words.append(token)
            continue
        parts = token.split("-")
        single = sum(len(_name_chars(p, "")) <= 1 for p in parts)
        if single >= 2 and single >= len(parts) - 1:
            # Spelled with dashes ('D-Y-K-E', "O'-B-R-I-E-N"): one letter per part, so the
            # caller's own casing is not in it. Lowercase, then case it as a name.
            word = _name_chars(token, "'").lower()
        elif len(_name_chars(token, "")) == 1 or _name_chars(token, "'") == "'":
            run += _name_chars(token, "'")  # spelled with spaces: one letter per token
            continue
        else:
            word = _name_chars(token, "'-").strip("-'")  # a whole word: keep its hyphens
        if run:
            words.append(run.lower())
            run = ""
        words.append(word)
    if run:
        words.append(run.lower())
    return " ".join(w if any(c.isdigit() for c in w) else _name_case(w) for w in words if w)


MAX_ARG_CHARS = 4000  # longest text value passed to a webhook; longer is cut and logged
# Values a model writes when it has nothing: treated as absent, never sent as text.
EMPTY_VALUES = {"", "null", "undefined"}
# Words that can also be a real answer ("none" for allergies, "Na" as a surname): absent only
# in optional fields, so a required field never refuses a value the caller really gave. A
# value that is one of a parameter's enum choices is always real.
SOFT_EMPTY = {"none", "n/a", "na", "unknown", "not provided"}
# Commas only as thousands separators: "1,200" is 1200, "1,5" is refused, not read as 15.
THOUSANDS = re.compile(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?")
_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


def _as_text(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def _as_number(v: object, whole: bool) -> int | float | None:
    if isinstance(v, bool):
        return None
    text = str(v).strip()
    if "_" in text:  # Python reads "1_000"; a caller's number never looks like that
        return None
    if "," in text:
        if not THOUSANDS.fullmatch(text):
            return None
        text = text.replace(",", "")
    if whole:
        try:
            return int(text)  # exact, however large
        except ValueError:
            pass
    try:
        num = float(text)
    except ValueError:
        return None
    if not math.isfinite(num) or (whole and not num.is_integer()):
        return None
    return int(num) if whole else num


def clean_args(tool: WebhookToolSpec, args: dict) -> tuple[dict, str | None]:
    """Check a model's arguments against the tool's parameters before the webhook sees them.

    Unknown names are dropped, empty placeholders ("null", "n/a") are treated as absent,
    numbers, booleans and enum values are converted where unambiguous, and spelled values
    are joined. Returns the clean arguments, or an error for the model (bad value, or a
    required value missing), in which case the webhook is not called. A tool that declares
    no parameters gets its arguments as sent.
    """
    if not tool.parameters:
        return dict(args), None
    out: dict = {}
    problems: list[str] = []
    for k, p in tool.parameters.items():
        if k not in args or args[k] is None:
            continue
        v = args[k]
        if isinstance(v, str):
            v = v.strip()
            word = v.lower()
            choice = p.enum and any(e.lower() == word for e in p.enum)
            soft = word in SOFT_EMPTY and k not in tool.required
            if (word in EMPTY_VALUES or soft) and not choice:
                continue
        if p.type == "string":
            v = _as_text(v)
            if len(v) > MAX_ARG_CHARS:
                logger.warning(f"tool {tool.name}: {k} cut to {MAX_ARG_CHARS} characters")
                v = v[:MAX_ARG_CHARS]
            if p.enum:
                match = next((e for e in p.enum if e.lower() == v.lower()), None)
                if match is None:
                    problems.append(f"{k} must be one of: {', '.join(p.enum)}")
                    continue
                v = match
            elif p.spelled:
                v = join_spelled(v)
        elif p.type in ("number", "integer"):
            num = _as_number(v, whole=p.type == "integer")
            if num is None:
                problems.append(
                    f"{k} must be {'a whole number' if p.type == 'integer' else 'a number'}"
                )
                continue
            v = num
        elif p.type == "boolean" and not isinstance(v, bool):
            word = str(v).lower()
            if word not in _TRUE | _FALSE:
                problems.append(f"{k} must be true or false")
                continue
            v = word in _TRUE
        out[k] = v
    missing = [k for k in tool.required if k not in out]
    if missing:
        problems.append(f"missing: {', '.join(missing)}")
    if problems:
        return out, "Not saved. " + "; ".join(problems) + ". Ask the caller, then try again."
    return out, None


HOLD_LIMIT = 3  # holds of one word at most, whatever the backend reports


def webhook_schema(
    tool: WebhookToolSpec,
    context: dict,
    record: Recorder,
    agent_said: Callable[[], str] | None = None,
    note: Callable[[str], None] | None = None,
    holds: dict[tuple[str, str], list[int]] | None = None,
    backend_turn: Callable[[], int] | None = None,
) -> FunctionSchema:
    """With `agent_said` (what the agent has said so far), a spelled field that is a near
    miss of the agent's read-back holds the save once and asks the backend to use the
    spelling the caller confirmed; what it sends next is saved. Each hold, and each value
    kept after one, is passed to `note` for the call record. `holds` is shared by every tool
    of one call, so a word held once is not held again by the next tool. `backend_turn`
    numbers the backend's responses: a word passes only when sent in a later response than
    the one it was held in, so two calls in one response are both held."""
    # (field, saved word) -> [response it was first held in, times held]
    asked = holds if holds is not None else {}
    sends = iter(range(1, 1 << 62))  # without backend_turn, every send is its own turn

    def turn() -> int:
        return backend_turn() if backend_turn is not None else next(sends)

    async def handler(params: FunctionCallParams) -> None:
        raw = dict(params.arguments)
        args, problem = clean_args(tool, raw)
        refused = problem is not None  # recorded with what the model sent, to show why
        if not problem and agent_said is not None:
            from callctl.readback import ask, mismatches

            found = mismatches(tool, args, agent_said())
            now = turn()
            # A word is held until a later response sends it again, and never more than
            # HOLD_LIMIT times, so a backend that reports no responses cannot loop.
            open_ = [
                m
                for m in found
                if asked.get((m.field, m.saved), [now, 0])[0] >= now
                and asked.get((m.field, m.saved), [now, 0])[1] < HOLD_LIMIT
            ]
            if open_:
                problem = ask(tool, open_)
                for m in open_:
                    key = (m.field, m.saved)
                    if key not in asked:
                        asked[key] = [now, 0]
                        _note(
                            f"Held {tool.name}: {m.field} {m.saved!r}, read back as {m.letters()}."
                        )
                    asked[key][1] += 1
            else:
                for m in found:
                    _note(f"Saved {m.field} {m.saved!r} after the read-back check.")
        start = time.perf_counter()
        if problem:  # never send a webhook a record it would have to reject or fix
            ok, result = False, {"error": problem}
        else:
            try:
                ok, result = await call_webhook(tool, args, context)
            except ToolConfigError as e:
                ok, result = False, {"error": str(e)}
        ms = (time.perf_counter() - start) * 1000
        record(tool.name, raw if refused else args, result, ok, ms)
        logger.info(f"tool {tool.name} ok={ok} {ms:.0f}ms")
        await params.result_callback(result)

    def _note(text: str) -> None:
        logger.info(text)
        if note:
            note(text)

    return FunctionSchema(
        name=tool.name,
        description=tool.description,
        properties={
            k: {
                "type": p.type,
                **(
                    {"description": p.description + (SPELL_NOTE if p.spelled else "")}
                    if p.description or p.spelled
                    else {}
                ),
                **({"enum": p.enum} if p.enum else {}),
            }
            for k, p in tool.parameters.items()
        },
        required=tool.required,
        handler=handler,
    )


def end_call_schema(
    record: Recorder, guard: Callable[[], str | None] | None = None
) -> FunctionSchema:
    held: list[bool] = []

    async def handler(params: FunctionCallParams) -> None:
        args = dict(params.arguments)
        warning = guard() if guard and not held else None
        if warning:
            # Hold the hang-up once: the agent may be about to drop a caller who said yes.
            held.append(True)
            result = {"ok": False, "held": warning}
            record("end_call", args, result, False, 0.0)
            logger.warning(f"end_call held: {warning}")
            await params.result_callback(result)
            return
        record("end_call", args, {"ok": True}, True, 0.0)
        logger.info(f"agent ended the call: {redact(str(args.get('reason', '')))}")
        # No reply after this: the goodbye was already said. End the worker
        # gracefully, so audio already queued finishes playing.
        await params.result_callback(
            {"ok": True}, properties=FunctionCallResultProperties(run_llm=False)
        )
        await params.llm.push_frame(
            EndWorkerFrame(reason="agent ended the call"), FrameDirection.UPSTREAM
        )

    return FunctionSchema(
        name="end_call",
        description="Hang up. Call only after you have said goodbye.",
        properties={"reason": {"type": "string", "description": "Why the call is ending."}},
        required=[],
        handler=handler,
    )


TransferHandler = Callable[[str], Awaitable[bool]]


def transfer_schema(
    number: str, record: Recorder, do_transfer: TransferHandler | None
) -> FunctionSchema:
    async def handler(params: FunctionCallParams) -> None:
        args = dict(params.arguments)
        if do_transfer is None:
            # Browser sessions have no phone line to transfer.
            result = {"ok": False, "error": "transfer is only available on phone calls"}
            ok = False
        else:
            ok = await do_transfer(number)
            result = {"ok": ok}
        record("transfer_call", {**args, "to": number}, result, ok, 0.0)
        await params.result_callback(result)

    return FunctionSchema(
        name="transfer_call",
        description="Transfer the caller to a person. Tell the caller first.",
        properties={"reason": {"type": "string", "description": "Why you are transferring."}},
        required=[],
        handler=handler,
    )


def mcp_client(server: McpServerSpec):
    """An MCPClient for one server entry. Connects lazily when tools are listed."""
    from mcp import StdioServerParameters
    from mcp.client.session_group import StreamableHttpParameters
    from pipecat.services.mcp_service import MCPClient

    if server.url:
        params: Any = StreamableHttpParameters(
            url=expand_env(server.url),
            headers={k: expand_env(v) for k, v in server.headers.items()} or None,
        )
    else:
        params = StdioServerParameters(
            command=server.command or "",  # set: the spec requires a url or a command
            args=server.args,
            env={k: expand_env(v) for k, v in server.env.items()} or None,
        )
    return MCPClient(server_params=params, tools_filter=server.tools)


async def build_tools(
    agent: Agent,
    store: Store,
    run_id: str,
    channel: str,
    do_transfer: TransferHandler | None = None,
    caller: str | None = None,
    agent_said: Callable[[], str] | None = None,
    backend_turn: Callable[[], int] | None = None,
) -> tuple[list[FunctionSchema], list]:
    """All tool schemas for one call, plus the MCP clients to close afterwards. With
    `agent_said`, spelled fields are checked against the agent's read-backs, and each
    hold is written to the call record."""
    record = recorder(store, run_id)
    context = {"run_id": run_id, "agent": agent.spec.name, "channel": channel}
    if caller:
        context["caller"] = caller  # caller ID, so your app never has to ask

    def note(text: str) -> None:
        store.add_turn(run_id, "system", text)

    holds: dict[tuple[str, str], list[int]] = {}
    if agent_said is not None and backend_turn is None:  # one count for every tool
        sends = iter(range(1, 1 << 62))
        backend_turn = lambda: next(sends)  # noqa: E731
    schemas = [
        webhook_schema(t, context, record, agent_said, note, holds, backend_turn)
        for t in agent.spec.tools
    ]
    if agent.spec.end_call.tool:
        guard = None
        oc = agent.spec.outcome
        if oc and oc.guard_end_call:

            def guard() -> str | None:
                done = any(c["name"] == oc.tool and c["ok"] for c in store.tool_calls(run_id))
                if done:
                    return None
                return (
                    f"Not hung up: {oc.tool} was never called. If the caller confirmed their"
                    f" details, call {oc.tool} now, then say goodbye and call end_call. If this"
                    " call should end without it, call end_call again."
                )

        schemas.append(end_call_schema(record, guard))
    if agent.spec.transfer:
        schemas.append(transfer_schema(agent.spec.transfer.number, record, do_transfer))

    clients = []
    for server in agent.spec.mcp:
        client = mcp_client(server)
        tools = await client.tools()
        for s in tools.standard_tools:
            schemas.append(_recorded(s, record))
        clients.append(client)
    return schemas, clients


def _recorded(schema: FunctionSchema, record: Recorder) -> FunctionSchema:
    """Wrap an MCP tool's handler so its calls land in the run store too."""
    inner = schema.handler

    async def handler(params: FunctionCallParams) -> None:
        args = dict(params.arguments)
        start = time.perf_counter()
        captured: dict[str, Any] = {}
        original = params.result_callback

        async def capture(result: Any, **kw: Any) -> None:
            captured["result"] = result
            await original(result, **kw)

        params.result_callback = capture
        try:
            if inner is None:  # recorded as a failed call, never dropped silently
                raise RuntimeError(f"MCP tool {schema.name} has no handler")
            await inner(params)
            ok = True
        except Exception as e:
            logger.exception(f"MCP tool {schema.name} failed")
            ok = False
            captured["result"] = {"error": type(e).__name__}
            await original(captured["result"])
        record(
            schema.name,
            args,
            _truncate(captured.get("result")),
            ok,
            (time.perf_counter() - start) * 1000,
        )

    return FunctionSchema(
        name=schema.name,
        description=schema.description,
        properties=schema.properties,
        required=schema.required,
        handler=handler,
    )
