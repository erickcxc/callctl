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
    """Errors from delegated work (the backend failing or timing out), as opposed to
    errors about a context append or audio."""
    code = str(error.get("code") or error.get("type") or "").lower()
    msg = str(error.get("message") or "").lower()
    if code in ORDERING_ERRORS:
        return False
    return any(w in code or w in msg for w in ("response", "delegat", "backend", "tool"))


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
    ) -> None:
        self.session = session
        self.schemas = {s.name: s for s in schemas}
        self.store = store
        self.run_id = run_id
        self.backend_model = backend_model
        self._llm = _LlmStub(on_end_call)
        self._on_backend_failed = on_backend_failed
        self.pending: dict[str, str] = {}  # call_id -> tool name, awaiting output
        self._done_calls: set[str] = set()
        self._priced: set[str] = set()
        self._retries = BACKEND_RETRIES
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
                await self._run(item)
        elif kind in ("response.completed", "response.done", "response.failed"):
            self._record_usage(inner.get("response") or {})
            if kind == "response.failed":
                await self.on_error({"code": "response_failed", **(inner.get("response") or {})})

    async def on_error(self, error: dict[str, Any]) -> None:
        if self.ending or not is_backend_error(error):
            return
        if self._retries > 0:
            self._retries -= 1
            logger.warning(f"run {self.run_id}: backend error, retrying once: {error}")
            await self._continue()
            return
        logger.error(f"run {self.run_id}: backend failed again, ending: {error}")
        self._on_backend_failed()

    # --- running a call ------------------------------------------------------------------

    async def _run(self, item: dict[str, Any]) -> None:
        call_id = item.get("call_id") or item.get("id") or ""
        if not call_id or call_id in self._done_calls:
            return  # duplicate delivery of the same finished call
        self._done_calls.add(call_id)
        name = item.get("name", "")
        self.pending[call_id] = name
        start = time.perf_counter()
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
            await schema.handler(params)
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
        await self.session.send(
            {
                "type": "response.item.create",
                "event_id": protocol.event_id("out"),
                "item": {"type": "function_call_output", "call_id": call_id, "output": output},
            }
        )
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
