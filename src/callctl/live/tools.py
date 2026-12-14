"""Tools on the direct GPT-Live path.

GPT-Live does not run tools itself: it delegates to a backend model (Responses), which
calls functions. Those calls reach us inside `response.event` envelopes; the finished
call is the nested `response.output_item.done` whose item is a `function_call` (an
arguments-done event alone does not identify the call). We run it with callctl's own
handlers, the same ones the Pipecat path uses, so webhooks, MCP tools, spelled fields
and the run record behave identically. Then we return the output with
`response.item.create` and continue with `response.create`, but only once no other call
is still waiting for its output: continuing early is rejected by the API
(`function_call_outputs_required`).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from loguru import logger

from callctl.live import protocol
from callctl.live.session import LiveSession
from callctl.store import Store

DEFAULT_BACKEND = "gpt-6-luna"
BACKEND_RETRIES = 1
# Error codes caused by our own ordering, not by the backend failing: retrying with
# another response.create would only repeat them.
ORDERING_ERRORS = {"function_call_outputs_required", "tool_outputs_required"}
# Errors that mean delegated work failed and may succeed if asked again. An explicit list:
# matching words loosely caught nonfatal errors (responses_validation_failed is async and
# leaves the session running) and our own retry colliding with a running response.
BACKEND_FAILURES = {
    "server_error",
    "internal_error",
    "response_failed",
    "backend_error",
    "delegation_failed",
    "timeout",
    "response_timeout",
}
# Two reports of one failure (a nested response.failed and a top-level error) count once.
SAME_FAILURE_SECS = 2.0
# Longest a tool may run. Webhooks have their own timeout (30 s at most); MCP tools have
# none, and a caller cannot be kept waiting forever.
TOOL_TIMEOUT_SECS = 45.0
# How long the end of a call waits for tools still running before cancelling them.
TOOL_DRAIN_SECS = 10.0
# Terminal events of a backend response; any of them means it is no longer under way.
RESPONSE_DONE = {
    "response.completed",
    "response.failed",
    "response.incomplete",
    "response.cancelled",
}
RESPONDING_MAX = 30.0  # a response with no terminal event counts as over after this


def responses_tool(schema: Any) -> dict[str, Any]:
    """A callctl/Pipecat FunctionSchema as a Responses function tool."""
    return {
        "type": "function",
        "name": schema.name,
        "description": schema.description,
        "parameters": {
            "type": "object",
            "properties": schema.properties,
            "required": list(schema.required or []),
        },
        "strict": False,
    }


def is_backend_error(error: dict[str, Any]) -> bool:
    """Delegated work failed in a way a retry may fix. Anything else (a bad append, a
    validation notice, our own ordering) is logged, not retried."""
    code = str(error.get("code") or "").lower()
    if code in BACKEND_FAILURES or (not code and error.get("type") == "server_error"):
        return True
    # A transport timeout to the backend has been seen with only a message.
    msg = str(error.get("message") or "").lower()
    return not code and "timeout" in msg and "responses" in msg


def _failure_key(error: dict[str, Any]) -> tuple[str, str]:
    """(response id, error code) of a failure report, either part possibly empty."""
    detail = error.get("detail") if isinstance(error.get("detail"), dict) else None
    code = (
        (detail or {}).get("code") if error.get("code") == "response_failed" else error.get("code")
    )
    rid = error.get("response_id") or (detail or {}).get("response_id") or ""
    return str(rid or ""), str(code or "")


def _same_failure(a: tuple[str, tuple[str, str]], b: tuple[str, tuple[str, str]]) -> bool:
    (ch_a, (rid_a, code_a)), (ch_b, (rid_b, code_b)) = a, b
    if rid_a and rid_a == rid_b:
        return True
    return ch_a != ch_b and bool(code_a) and code_a == code_b


class _LlmStub:
    """What a handler sees as `params.llm`. Only end_call uses it, to stop the call."""

    def __init__(self, on_end: Callable[[], None]) -> None:
        self._on_end = on_end

    async def push_frame(self, frame: Any, direction: Any = None) -> None:
        if type(frame).__name__ == "EndWorkerFrame":
            self._on_end()


class LiveTools:
    def __init__(
        self,
        session: LiveSession,
        schemas: list[Any],
        store: Store,
        run_id: str,
        backend_model: str,
        on_end_call: Callable[[], None],
        on_backend_failed: Callable[[], None],
        on_tool_done: Callable[[], None] | None = None,
    ) -> None:
        self.session = session
        self.schemas = {s.name: s for s in schemas}
        self.store = store
        self.run_id = run_id
        self.backend_model = backend_model
        self._llm = _LlmStub(on_end_call)
        self._on_backend_failed = on_backend_failed
        self._on_tool_done = on_tool_done
        self.pending: dict[str, str] = {}  # call_id -> tool name, awaiting output
        self._done_calls: set[str] = set()
        self._priced: set[str] = set()
        self._retries = BACKEND_RETRIES
        self._last_failure: tuple[float, str, tuple[str, str]] = (-1e9, "", ("", ""))
        self.transfer_started = False
        self._responding_since: float | None = None
        self.responses = 0  # backend responses started this call
        self.tasks: set[asyncio.Task] = set()
        self.ending = False  # set when the call is ending: start no new backend work

    def delegation(self, instructions: str, reasoning: str = "low") -> dict[str, Any]:
        return {
            "type": "responses",
            "responses": {
                "model": self.backend_model,
                "instructions": instructions,
                "tools": [responses_tool(s) for s in self.schemas.values()],
                "tool_choice": "auto",
                # One call at a time: the agent confirms and books in order, and each
                # result is spoken before the next action.
                "parallel_tool_calls": False,
                "reasoning": {"effort": reasoning},
            },
        }

    # --- events --------------------------------------------------------------------------

    async def on_response_event(self, envelope: dict[str, Any]) -> None:
        inner = envelope.get("event") or {}
        kind = inner.get("type", "")
        if kind == "response.output_item.done":
            item = inner.get("item") or {}
            if item.get("type") == "function_call":
                # Never run a tool on the session's reader: a slow webhook would freeze
                # the agent's audio, transcripts and barge-in until it returned.
                task = asyncio.create_task(self._run_and_report(item))
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)
        elif kind == "response.created":
            self._responding_since = time.monotonic()
            self.responses += 1  # calls in one response share a number; a resend is later
        elif kind in RESPONSE_DONE:
            self._responding_since = None
            self._record_usage(inner.get("response") or {})
            if kind == "response.completed":
                self._retries = BACKEND_RETRIES  # a retry is per failure, not per call
                self._last_failure = (-1e9, "", ("", ""))
            elif kind == "response.failed":  # incomplete or cancelled is not a failure
                response = inner.get("response") or {}
                await self.on_error(
                    {
                        "code": "response_failed",
                        "detail": response.get("error"),
                        "response_id": response.get("id"),
                    },
                    channel="response",
                )

    async def on_error(self, error: dict[str, Any], channel: str = "error") -> None:
        if self.ending or not is_backend_error(error):
            if error:
                logger.info(f"run {self.run_id}: live error, not retried: {error}")
            return
        # One failure may be reported twice: a nested response.failed and a top-level
        # error. Time and channel alone cannot tell that from the retry failing too, so
        # two reports are one failure only when their details match (same response id,
        # or the same error code on the other channel). Anything else is a new failure.
        now = time.monotonic()
        key = _failure_key(error)
        last_at, last_channel, last_key = self._last_failure
        self._last_failure = (now, channel, key)
        if now - last_at < SAME_FAILURE_SECS and _same_failure(
            (channel, key), (last_channel, last_key)
        ):
            self._last_failure = (-1e9, "", ("", ""))  # matched; the next one is new
            logger.info(f"run {self.run_id}: same failure reported on {channel}: {error}")
            return
        if self._retries > 0:
            self._retries -= 1
            logger.warning(f"run {self.run_id}: backend error, retrying once: {error}")
            # With a call still running, its output's continue serves as the retry.
            await self._continue()
            return
        logger.error(f"run {self.run_id}: backend failed again, ending: {error}")
        self._on_backend_failed()

    async def drain(self, timeout: float | None = None) -> None:
        """At the end of a call: let running tools finish (a booking half done is worse
        than a short wait), then cancel what is left. A cancelled call is recorded."""
        self.ending = True
        deadline = time.monotonic() + (TOOL_DRAIN_SECS if timeout is None else timeout)
        while self.tasks:  # a call can still arrive while we wait; it is refused fast
            left = deadline - time.monotonic()
            _done, pending = await asyncio.wait(set(self.tasks), timeout=max(0.0, left))
            if pending and time.monotonic() >= deadline:
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

    @property
    def responding(self) -> bool:
        """A backend response is under way. Expires on its own, so a lost terminal event
        never disables the nudge for the rest of the call."""
        since = self._responding_since
        return since is not None and time.monotonic() - since < RESPONDING_MAX

    @property
    def busy(self) -> bool:
        """A tool is running or a backend response is under way."""
        return bool(self.tasks) or bool(self.pending) or self.responding

    async def nudge(self) -> bool:
        """Ask the backend to look at the conversation again (the wrap-up nudge). Not
        while a call waits for its output (the API rejects that) or while a backend
        response is already under way. True if the nudge was sent."""
        if self.pending or self.ending or self.responding:
            return False
        await self.session.send({"type": "response.create", "event_id": protocol.event_id("rc")})
        return True

    # --- running a call ------------------------------------------------------------------

    async def _run_and_report(self, item: dict[str, Any]) -> None:
        await self._run(item)
        if self._on_tool_done:
            self._on_tool_done()

    async def _run(self, item: dict[str, Any]) -> None:
        call_id = item.get("call_id") or item.get("id") or ""
        if not call_id or call_id in self._done_calls:
            return  # duplicate delivery of the same finished call
        self._done_calls.add(call_id)
        name = item.get("name", "")
        self.pending[call_id] = name
        start = time.perf_counter()
        if self.ending:  # the caller is gone: never act for them
            result_end: Any = {"error": "the call is ending"}
            try:
                asked = json.loads(item.get("arguments") or "{}")
            except ValueError:
                asked = {}
            asked = asked if isinstance(asked, dict) else {}
            self.store.add_tool_call(self.run_id, name, asked, result_end, False, 0.0)
            await self._finish(call_id, result_end, run_llm=False)
            return
        if name == "transfer_call":
            # Set before the transfer starts: Twilio may end the stream before the
            # request returns, and the end of the call must know a transfer is in flight.
            self.transfer_started = True
        try:
            args = json.loads(item.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments are not an object")
        except ValueError as e:
            result: Any = {"error": f"arguments were not valid JSON: {e}"}
            self.store.add_tool_call(self.run_id, name, {}, result, False, 0.0)
            await self._finish(call_id, result, run_llm=True)
            return

        schema = self.schemas.get(name)
        if schema is None or schema.handler is None:
            result = {"error": f"no tool named {name}"}
            self.store.add_tool_call(self.run_id, name, args, result, False, 0.0)
            await self._finish(call_id, result, run_llm=True)
            return

        captured: dict[str, Any] = {}

        async def result_callback(res: Any, properties: Any = None, **_kw: Any) -> None:
            captured["result"] = res
            captured["run_llm"] = getattr(properties, "run_llm", None) is not False

        params = SimpleNamespace(
            function_name=name,
            tool_call_id=call_id,
            arguments=args,
            llm=self._llm,
            context=None,
            result_callback=result_callback,
        )
        try:
            await asyncio.wait_for(schema.handler(params), TOOL_TIMEOUT_SECS)
        except asyncio.CancelledError:
            if "result" not in captured:
                ms = (time.perf_counter() - start) * 1000
                result = {"error": "the call ended before the tool finished"}
                self.store.add_tool_call(self.run_id, name, args, result, False, ms)
            self.pending.pop(call_id, None)
            raise
        except Exception as e:
            logger.exception(f"tool {name} failed")
            if "result" not in captured:
                captured["result"] = {"error": type(e).__name__}
                captured["run_llm"] = True
                ms = (time.perf_counter() - start) * 1000
                self.store.add_tool_call(self.run_id, name, args, captured["result"], False, ms)
        if "result" not in captured:  # a handler that never answered: never leave it hanging
            captured["result"] = {"error": "the tool returned nothing"}
            captured["run_llm"] = True
        await self._finish(call_id, captured["result"], run_llm=captured.get("run_llm", True))

    async def _finish(self, call_id: str, result: Any, run_llm: bool) -> None:
        output = result if isinstance(result, str) else json.dumps(result, default=str)
        try:
            await self.session.send(
                {
                    "type": "response.item.create",
                    "event_id": protocol.event_id("out"),
                    "item": {"type": "function_call_output", "call_id": call_id, "output": output},
                }
            )
        finally:
            self.pending.pop(call_id, None)
        if run_llm:
            await self._continue()

    async def _continue(self) -> None:
        """Let the backend go on, unless a call is still waiting for its output (the API
        rejects that) or the call is ending."""
        if self.pending or self.ending:
            return
        await self.session.send({"type": "response.create", "event_id": protocol.event_id("rc")})

    def _record_usage(self, response: dict[str, Any]) -> None:
        # Each delegation turn can report completion twice (inner and outer); price once.
        rid = response.get("id")
        usage = response.get("usage") or {}
        if not usage or (rid and rid in self._priced):
            return
        if rid:
            self._priced.add(rid)
        self.store.add_usage(
            self.run_id,
            model=self.backend_model,
            kind="llm",
            prompt_tokens=usage.get("input_tokens", 0) or 0,
            completion_tokens=usage.get("output_tokens", 0) or 0,
        )
