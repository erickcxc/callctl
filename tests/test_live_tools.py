"""Tools on the direct GPT-Live path, against the fake Live API and the webhook stub.

GPT-Live hands tool use to a backend model; its finished function calls arrive inside
`response.event` envelopes. Each must run once through callctl's own handlers, be
recorded, return its output, and let the backend continue only when nothing else is
waiting.
"""

import asyncio
import json
import socket

import pytest
import uvicorn
from fake_live import FakeLive, FakeTwilio

from callctl.cost import price_run
from callctl.live.bridge import LiveCall, TwilioLine
from callctl.live.session import LiveSession
from callctl.live.tools import is_backend_error
from callctl.spec import Agent, AgentSpec
from callctl.store import PLATFORM_HANGUP, Store
from callctl.stub import create_stub_app


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    yield s
    s.close()


@pytest.fixture
async def stub(tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_SECRET", "test-secret")
    out = tmp_path / "stub.jsonl"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_stub_app(out, "test-secret"), port=port, log_level="error")
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    yield f"http://127.0.0.1:{port}", out
    server.should_exit = True
    await task


def agent_with_tools(tmp_path, url: str) -> Agent:
    spec = AgentSpec(
        name="desk",
        greeting="Thanks for calling.",
        mode="realtime",
        realtime={"provider": "openai-live", "engine": "direct"},
        tools=[
            {
                "name": "log_callback",
                "description": "Save a callback request.",
                "url": url + "/hooks/log_callback",
                "secret_env": "STUB_SECRET",
                "parameters": {"name": {"type": "string"}, "phone": {"type": "string"}},
                "required": ["name", "phone"],
            }
        ],
    )
    return Agent(spec=spec, path=tmp_path, prompt_text="You answer the phone.")


async def start(tmp_path, store, fake, url):
    twilio = FakeTwilio()
    call = LiveCall(
        agent_with_tools(tmp_path, url),
        TwilioLine(twilio, "MZ"),
        store,
        channel="sim",
        session=LiveSession(url=fake.url),
    )
    task = asyncio.create_task(call.run())
    for _ in range(200):
        if fake.of("session.instructions.append"):
            break
        await asyncio.sleep(0.01)
    return call, twilio, task


def fn_call(call_id: str, name: str, args: dict | str) -> dict:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {
        "type": "response.event",
        "delegation_id": "del_1",
        "event": {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            },
        },
    }


async def until(cond, timeout: float = 3.0) -> None:
    for _ in range(int(timeout / 0.01)):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met in time")


async def test_tools_are_declared_on_the_backend(tmp_path, store, stub):
    url, _ = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    session = fake.of("session.start")[0]["session"]
    backend = session["delegation"]["responses"]
    assert session["delegation"]["type"] == "responses"
    assert backend["model"] == "gpt-6-luna"
    assert backend["parallel_tool_calls"] is False
    assert backend["reasoning"] == {"effort": "low"}
    names = [t["name"] for t in backend["tools"]]
    assert names == ["log_callback", "end_call"]
    log = backend["tools"][0]
    assert log["type"] == "function"
    assert log["parameters"]["required"] == ["name", "phone"]
    assert "tools" not in session  # the voice model holds none


async def test_a_backend_call_runs_once_records_and_continues(tmp_path, store, stub):
    url, out = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        args = {"name": "Dana Okafor", "phone": "+13135550100"}
        await fake.emit(fn_call("call_1", "log_callback", args))
        await fake.emit(fn_call("call_1", "log_callback", args))  # delivered twice
        await until(lambda: fake.of("response.create"))
        await asyncio.sleep(0.1)
        outputs = fake.of("response.item.create")
        assert len(outputs) == 1
        item = outputs[0]["item"]
        assert item["type"] == "function_call_output" and item["call_id"] == "call_1"
        assert isinstance(item["output"], str) and json.loads(item["output"])
        # The output goes back before the backend is told to continue.
        types = fake.types()
        assert types.index("response.item.create") < types.index("response.create")
        assert len(fake.of("response.create")) == 1
        twilio.push({"event": "stop"})
        run_id = await asyncio.wait_for(task, 5)
    (rec,) = store.tool_calls(run_id)
    assert rec["name"] == "log_callback" and rec["ok"]
    assert rec["arguments"]["name"] == "Dana Okafor"
    assert len(out.read_text().strip().splitlines()) == 1  # the webhook ran once


@pytest.mark.parametrize(
    ("name", "args", "error"),
    [
        ("log_callback", "{not json", "not valid JSON"),
        ("book_flight", {}, "no tool named book_flight"),
    ],
)
async def test_bad_calls_get_an_error_output_and_are_recorded(
    tmp_path, store, stub, name, args, error
):
    url, _ = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        await fake.emit(fn_call("call_x", name, args))
        await until(lambda: fake.of("response.create"))
        output = fake.of("response.item.create")[0]["item"]["output"]
        assert error in output
        twilio.push({"event": "stop"})
        run_id = await asyncio.wait_for(task, 5)
    (rec,) = store.tool_calls(run_id)
    assert rec["ok"] == 0


async def test_end_call_from_the_backend_hangs_up_as_the_agent(tmp_path, store, stub):
    url, _ = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        await fake.emit(fn_call("call_e", "end_call", {"reason": "booked"}))
        run_id = await asyncio.wait_for(task, 5)
        # Its output is returned, but the backend is not asked for another turn.
        assert fake.of("response.item.create")
        assert not fake.of("response.create")
    assert store.turns(run_id)[-1]["text"] == "Call ended: agent ended the call."
    assert any(c["name"] == "end_call" and c["ok"] for c in store.tool_calls(run_id))
    assert twilio.closed


async def test_backend_error_is_retried_once_then_ends_the_call(tmp_path, store, stub):
    url, _ = stub
    failure = {"type": "error", "error": {"code": "response_timeout", "message": "backend"}}
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        # A complaint about an append is not a backend failure.
        await fake.emit({"type": "error", "error": {"code": "invalid_append", "message": "x"}})
        await fake.emit(failure)
        await until(lambda: fake.of("response.create"))
        assert not task.done()
        await fake.emit(failure)
        run_id = await asyncio.wait_for(task, 5)
    last = store.turns(run_id)[-1]["text"]
    assert last.startswith(PLATFORM_HANGUP) and "backend error" in last


def test_ordering_errors_are_not_retried():
    assert not is_backend_error({"code": "function_call_outputs_required"})
    assert is_backend_error({"code": "response_failed"})
    assert not is_backend_error({"code": "invalid_append", "message": "too long"})


async def test_no_continue_while_another_call_waits(tmp_path, store, stub):
    url, _ = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        assert call.tools is not None
        call.tools.pending["other"] = "log_callback"
        await call.tools._continue()
        await asyncio.sleep(0.05)
        assert not fake.of("response.create")
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)


async def test_backend_tokens_are_priced_once_per_response(tmp_path, store, stub):
    url, _ = stub
    done = {
        "type": "response.event",
        "event": {
            "type": "response.completed",
            "response": {"id": "resp_1", "usage": {"input_tokens": 1200, "output_tokens": 80}},
        },
    }
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        await fake.emit(done)
        await fake.emit(done)  # inner and outer completion of one turn
        await asyncio.sleep(0.05)
        twilio.push({"event": "stop"})
        run_id = await asyncio.wait_for(task, 5)
    rows = [u for u in store.usage(run_id) if u["model"] == "gpt-6-luna"]
    assert len(rows) == 1 and rows[0]["prompt_tokens"] == 1200
    cost = price_run(store, run_id)
    assert cost["by_model"]["gpt-6-luna"] == pytest.approx((1200 * 0.10 + 80 * 0.50) / 1e6)
