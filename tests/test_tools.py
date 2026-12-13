import asyncio
import json
import socket
from types import SimpleNamespace

import pytest
import uvicorn
from pipecat.frames.frames import EndWorkerFrame
from pipecat.processors.frame_processor import FrameDirection
from pydantic import ValidationError

from callctl.spec import AgentSpec, McpServerSpec, TransferSpec, WebhookToolSpec
from callctl.store import Store
from callctl.stub import create_stub_app, verify
from callctl.tools import (
    ToolConfigError,
    call_webhook,
    end_call_schema,
    expand_env,
    recorder,
    sign,
    transfer_schema,
    webhook_schema,
)

CTX = {"run_id": "r1", "agent": "a1", "channel": "browser"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
async def stub(tmp_path, monkeypatch):
    """A running stub server. Yields (base_url, records_path)."""
    monkeypatch.setenv("STUB_SECRET", "test-secret")
    out = tmp_path / "stub.jsonl"
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_stub_app(out, "test-secret"), port=port, log_level="error")
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    yield f"http://127.0.0.1:{port}", out
    server.should_exit = True
    await task


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    yield s
    s.close()


def _tool(url: str, **kw) -> WebhookToolSpec:
    return WebhookToolSpec(
        name="log_callback",
        description="Save a callback request.",
        url=url,
        parameters={"name": {"type": "string"}, "phone": {"type": "string"}},
        required=["name", "phone"],
        **kw,
    )


# Spec validation


def test_tool_spec_rejects_bad_names_and_required() -> None:
    with pytest.raises(ValidationError):
        WebhookToolSpec(name="Bad-Name", description="d", url="http://x")
    with pytest.raises(ValidationError):
        WebhookToolSpec(name="end_call", description="d", url="http://x")
    with pytest.raises(ValidationError):
        WebhookToolSpec(name="t", description="d", url="http://x", required=["missing"])


def test_mcp_needs_exactly_one_target() -> None:
    McpServerSpec(url="https://mcp.example.com/mcp")
    McpServerSpec(command="npx", args=["some-server"])
    with pytest.raises(ValidationError):
        McpServerSpec(url="https://x", command="npx")
    with pytest.raises(ValidationError):
        McpServerSpec()


def test_transfer_needs_e164_and_tools_unique() -> None:
    TransferSpec(number="+13135550100")
    with pytest.raises(ValidationError):
        TransferSpec(number="313-555-0100")
    t = {"name": "t", "description": "d", "url": "http://x"}
    with pytest.raises(ValidationError):
        AgentSpec(name="a", greeting="hi", tools=[t, t])


def test_expand_env(monkeypatch) -> None:
    monkeypatch.setenv("HOOK_HOST", "hooks.example.com")
    assert expand_env("https://${HOOK_HOST}/x") == "https://hooks.example.com/x"
    monkeypatch.delenv("NOPE_NOT_SET", raising=False)
    with pytest.raises(ToolConfigError, match="NOPE_NOT_SET"):
        expand_env("${NOPE_NOT_SET}")


# Webhooks over real HTTP


async def test_webhook_delivers_signed_record(stub) -> None:
    base, out = stub
    ok, result = await call_webhook(
        _tool(f"{base}/callbacks", secret_env="STUB_SECRET"),
        {"name": "Sam Rivera", "phone": "5552014488"},
        CTX,
    )
    assert ok is True
    assert result["ok"] is True
    rec = json.loads(out.read_text().strip())
    assert rec["tool"] == "log_callback"
    assert rec["arguments"] == {"name": "Sam Rivera", "phone": "5552014488"}
    assert rec["run_id"] == "r1" and rec["path"] == "/callbacks"


async def test_webhook_bad_signature_is_a_failed_call(stub, monkeypatch) -> None:
    base, out = stub
    monkeypatch.setenv("WRONG_SECRET", "not-the-secret")
    ok, result = await call_webhook(_tool(base, secret_env="WRONG_SECRET"), {}, CTX)
    assert ok is False
    assert result["error"] == "HTTP 401"
    assert not out.exists() or out.read_text() == ""


async def test_webhook_unreachable_and_timeout() -> None:
    ok, result = await call_webhook(_tool(f"http://127.0.0.1:{_free_port()}"), {}, CTX)
    assert ok is False and "error" in result

    async def slow(reader, writer):
        await asyncio.sleep(5)

    server = await asyncio.start_server(slow, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    tool = _tool(f"http://127.0.0.1:{port}", timeout_secs=1)
    ok, result = await call_webhook(tool, {}, CTX)
    server.close()
    assert ok is False and result["error"] == "timed out after 1s"


def test_signature_round_trip_and_replay() -> None:
    import time

    body = b'{"a":1}'
    ts = str(int(time.time()))
    assert verify("s", body, ts, sign("s", body, ts))
    assert not verify("s", body + b" ", ts, sign("s", body, ts))
    old = str(int(time.time()) - 3600)
    assert not verify("s", body, old, sign("s", body, old))


# Handlers as the LLM service calls them


class FakeLLM:
    def __init__(self) -> None:
        self.pushed: list = []

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM) -> None:
        self.pushed.append((frame, direction))


def _params(args: dict, llm=None, name: str = "tool"):
    results: list = []

    async def cb(result, *, properties=None):
        results.append((result, properties))

    params = SimpleNamespace(
        function_name=name,
        tool_call_id="t1",
        arguments=args,
        result_callback=cb,
        llm=llm or FakeLLM(),
    )
    return params, results


async def test_webhook_handler_records_the_call(stub, store) -> None:
    base, _ = stub
    run_id = store.start_run("a1", "browser")
    schema = webhook_schema(_tool(base, secret_env="STUB_SECRET"), CTX, recorder(store, run_id))
    params, results = _params({"name": "Sam", "phone": "555"})
    await schema.handler(params)
    assert results[0][0]["ok"] is True
    [call] = store.tool_calls(run_id)
    assert call["name"] == "log_callback" and call["ok"] is True
    assert call["arguments"] == {"name": "Sam", "phone": "555"}


async def test_end_call_ends_worker_without_another_reply(store) -> None:
    run_id = store.start_run("a1", "browser")
    llm = FakeLLM()
    params, results = _params({"reason": "done"}, llm)
    await end_call_schema(recorder(store, run_id)).handler(params)
    assert results[0][1].run_llm is False
    frame, direction = llm.pushed[0]
    assert isinstance(frame, EndWorkerFrame) and direction == FrameDirection.UPSTREAM
    assert store.tool_calls(run_id)[0]["name"] == "end_call"


async def test_transfer_in_browser_fails_cleanly(store) -> None:
    run_id = store.start_run("a1", "browser")
    params, results = _params({"reason": "wants a person"})
    await transfer_schema("+13135550100", recorder(store, run_id), None).handler(params)
    assert results[0][0]["ok"] is False
    [call] = store.tool_calls(run_id)
    assert call["arguments"]["to"] == "+13135550100" and call["ok"] is False


# MCP over stdio, the same path a live call uses


async def test_mcp_tools_are_listed_called_and_recorded(store, tmp_path) -> None:
    import sys
    from pathlib import Path

    from callctl.spec import Agent
    from callctl.tools import build_tools

    server = Path(__file__).parent / "fixtures" / "mcp_server.py"
    spec = AgentSpec(
        name="a1",
        greeting="hi",
        mcp=[{"command": sys.executable, "args": [str(server)]}],
    )
    agent = Agent(spec=spec, path=tmp_path, prompt_text="p")
    run_id = store.start_run("a1", "browser")
    schemas, clients = await build_tools(agent, store, run_id, "browser")
    try:
        names = [s.name for s in schemas]
        assert names == ["end_call", "job_status"]
        job = schemas[1]
        params, results = _params({"job_id": "J-42"}, name="job_status")
        await job.handler(params)
        assert "Friday at 9am" in json.dumps(results[0][0])
        [call] = store.tool_calls(run_id)
        assert call["name"] == "job_status" and call["ok"] is True
    finally:
        for c in clients:
            await c.close()


def test_join_spelled() -> None:
    from callctl.tools import join_spelled

    assert join_spelled("M-E-N-D-E-S") == "Mendes"
    assert join_spelled("m e n d e s") == "Mendes"
    assert join_spelled("Van D-Y-K-E") == "Van Dyke"


@pytest.mark.parametrize(
    ("spoken", "saved"),
    [
        ("O-'-B-R-I-E-N", "O'Brien"),  # was saved as "O'brien"
        ("o ' b r i e n", "O'Brien"),
        ("O'-B-R-I-E-N", "O'Brien"),  # apostrophe attached to its letter
        ("O'B-R-I-E-N", "O'Brien"),
        ("O\u2019Brien", "O'Brien"),  # typographic apostrophe
        ('"M-E-N-D-E-S"', "Mendes"),  # wrapped in punctuation
        ("M-E-N-D-E-S;", "Mendes"),
        ("Mc-D-O-N-A-L-D", "Mcdonald"),  # spelled: no casing to keep, as before
        ("J-O-S-E\u0301", "Jos\u00e9"),  # decomposed accent keeps the letter
        ("D-'-A-N-G-E-L-O", "D'Angelo"),
        ("McDonald", "McDonald"),  # already cased by the model: was "Mcdonald"
        ("Smith-Jones", "Smith-Jones"),  # double-barreled: was "Smithjones"
        ("S-M-I-T-H J-O-N-E-S", "Smith Jones"),
        ("MENDES", "Mendes"),
        ("de la cruz", "De La Cruz"),
        ("A", "A"),
        ("", ""),
    ],
)
def test_join_spelled_keeps_name_shape(spoken: str, saved: str) -> None:
    from callctl.tools import join_spelled

    assert join_spelled(spoken) == saved


async def test_end_call_held_once_when_outcome_missing(store) -> None:
    run_id = store.start_run("a1", "browser")
    llm = FakeLLM()
    schema = end_call_schema(recorder(store, run_id), guard=lambda: "book first")
    params, results = _params({"reason": "done"}, llm)
    await schema.handler(params)
    assert results[0][0] == {"ok": False, "held": "book first"} and not llm.pushed
    params, results = _params({"reason": "out of scope"}, llm)
    await schema.handler(params)  # second try goes through: some calls end without it
    assert isinstance(llm.pushed[0][0], EndWorkerFrame)
    assert [c["ok"] for c in store.tool_calls(run_id)] == [False, True]


def test_outcome_tool_must_exist(tmp_path) -> None:
    import pytest
    from pydantic import ValidationError

    from callctl.spec import AgentSpec

    base = {
        "name": "a",
        "greeting": "hi",
        "tools": [{"name": "book", "description": "d", "url": "http://x"}],
    }
    AgentSpec.model_validate({**base, "outcome": {"tool": "book"}})
    with pytest.raises(ValidationError):
        AgentSpec.model_validate({**base, "outcome": {"tool": "nope"}})
