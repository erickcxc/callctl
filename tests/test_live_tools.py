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
from fake_live import FakeLive, FakeTwilio, fn_call, until

from callctl.cost import price_run
from callctl.live.bridge import LiveCall, TwilioLine
from callctl.live.session import LiveSession
from callctl.live.tools import is_backend_error
from callctl.spec import Agent, AgentSpec, TransferSpec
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


async def start(tmp_path, store, fake, url, agent=None):
    twilio = FakeTwilio()
    call = LiveCall(
        agent or agent_with_tools(tmp_path, url),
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


async def test_backend_error_is_retried_once_then_ends_the_call(tmp_path, store, stub, monkeypatch):
    url, _ = stub
    failure = {"type": "error", "error": {"code": "server_error", "message": "internal error"}}
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        # Not backend failures: a bad append (even one naming delegation_id), the async
        # validation notice, and our own retry colliding with a running response.
        for code, msg in [
            ("invalid_value", "delegation_id must be null with responses delegation"),
            ("responses_validation_failed", "tool schema warning"),
            ("conversation_already_has_active_response", "a response is in progress"),
        ]:
            await fake.emit({"type": "error", "error": {"code": code, "message": msg}})
        await asyncio.sleep(0.05)
        assert not fake.of("response.create")
        await fake.emit(failure)
        await until(lambda: fake.of("response.create"))
        assert not task.done()
        await fake.emit(failure)
        run_id = await asyncio.wait_for(task, 5)
    last = store.turns(run_id)[-1]["text"]
    assert last.startswith(PLATFORM_HANGUP) and "backend error" in last


async def test_retry_budget_resets_after_a_success_and_double_reports_count_once(
    tmp_path, store, stub
):
    url, _ = stub
    failed = {
        "type": "response.event",
        "event": {"type": "response.failed", "response": {"error": {"code": "server_error"}}},
    }
    error = {"type": "error", "error": {"code": "server_error", "message": "x"}}
    ok = {"type": "response.event", "event": {"type": "response.completed", "response": {}}}
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        await fake.emit(failed)
        await fake.emit(error)  # the same failure on the other channel: not a second one
        await until(lambda: fake.of("response.create"))
        await asyncio.sleep(0.05)
        assert not task.done() and len(fake.of("response.create")) == 1
        await fake.emit(ok)  # the retry worked
        await fake.emit(failed)  # a later, separate failure gets its own retry
        await until(lambda: len(fake.of("response.create")) == 2)
        assert not task.done()
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)


async def test_a_retry_that_fails_fast_still_ends_the_call(tmp_path, store, stub):
    url, _ = stub
    failed = {"type": "response.event", "event": {"type": "response.failed", "response": {}}}
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        await fake.emit(failed)
        await until(lambda: fake.of("response.create"))
        await fake.emit(failed)  # the retry failed half a second later, not a duplicate
        run_id = await asyncio.wait_for(task, 5)
    assert "backend error" in store.turns(run_id)[-1]["text"]


async def test_a_retry_failing_on_the_other_channel_is_a_new_failure(tmp_path, store, stub):
    url, _ = stub
    error = {"type": "error", "error": {"code": "server_error", "message": "x"}}
    retry_failed = {
        "type": "response.event",
        "event": {"type": "response.failed", "response": {"id": "resp_2", "error": None}},
    }
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        await fake.emit(error)
        await until(lambda: fake.of("response.create"))
        await fake.emit(retry_failed)  # no matching detail: the retry failed too
        run_id = await asyncio.wait_for(task, 5)
    assert "backend error" in store.turns(run_id)[-1]["text"]


async def test_one_failure_reported_on_both_channels_counts_once(tmp_path, store, stub):
    url, _ = stub
    error = {"type": "error", "error": {"code": "server_error", "message": "x"}}
    failed = {
        "type": "response.event",
        "event": {
            "type": "response.failed",
            "response": {"id": "resp_1", "error": {"code": "server_error"}},
        },
    }
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        await fake.emit(failed)
        await fake.emit(error)  # same code, other channel: the same failure
        await until(lambda: fake.of("response.create"))
        await asyncio.sleep(0.1)
        assert not task.done() and len(fake.of("response.create")) == 1
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)


async def test_a_call_arriving_while_the_call_ends_is_refused(tmp_path, store, stub, monkeypatch):
    from types import SimpleNamespace

    url, _ = stub
    release = asyncio.Event()
    ran = []

    async def slow(params):
        await release.wait()
        await params.result_callback({"ok": True})

    async def booker(params):
        ran.append(True)
        await params.result_callback({"ok": True})

    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        call.tools.schemas["slow"] = SimpleNamespace(name="slow", handler=slow)
        call.tools.schemas["book"] = SimpleNamespace(name="book", handler=booker)
        await fake.emit(fn_call("a", "slow", {}))
        await asyncio.sleep(0.05)
        twilio.push({"event": "stop"})  # caller gone; drain waits on "slow"
        await asyncio.sleep(0.1)
        await fake.emit(fn_call("b", "book", {"day": "Friday"}))  # arrives during the drain
        await asyncio.sleep(0.1)
        release.set()
        run_id = await asyncio.wait_for(task, 5)
        assert not call.tools.tasks  # nothing left running after the call
    assert ran == []  # never acted for a caller who is gone
    rec = {c["name"]: c for c in store.tool_calls(run_id)}
    assert rec["book"]["ok"] == 0 and "ending" in json.dumps(rec["book"]["result"])
    assert rec["book"]["arguments"] == {"day": "Friday"}


async def test_transfer_survives_twilio_stopping_the_stream_first(tmp_path, store, stub):
    url, _ = stub
    agent = agent_with_tools(tmp_path, url)
    agent.spec.transfer = TransferSpec(number="+13135550199")
    twilio = FakeTwilio()
    hangups = []

    async def do_transfer(number):
        twilio.push({"event": "stop"})  # Twilio tears the stream down before we return
        await asyncio.sleep(0.2)
        return True

    async def end_call():
        hangups.append(True)

    async with FakeLive() as fake:
        call = LiveCall(
            agent,
            TwilioLine(twilio, "MZ", end_call=end_call),
            store,
            channel="phone",
            session=LiveSession(url=fake.url),
            do_transfer=do_transfer,
        )
        task = asyncio.create_task(call.run())
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(fn_call("t1", "transfer_call", {}))
        run_id = await asyncio.wait_for(task, 5)
    assert hangups == []
    assert store.turns(run_id)[-1]["text"] == "Call ended: transferred to a person."


async def test_a_refused_transfer_still_hangs_up_at_the_carrier(tmp_path, store, stub):
    url, _ = stub
    agent = agent_with_tools(tmp_path, url)
    agent.spec.transfer = TransferSpec(number="+13135550199")
    twilio = FakeTwilio()
    hangups = []

    async def do_transfer(number):
        return False

    async def end_call():
        hangups.append(True)

    async with FakeLive() as fake:
        call = LiveCall(
            agent,
            TwilioLine(twilio, "MZ", end_call=end_call),
            store,
            channel="phone",
            session=LiveSession(url=fake.url),
            do_transfer=do_transfer,
        )
        task = asyncio.create_task(call.run())
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(fn_call("t1", "transfer_call", {}))
        await until(lambda: fake.of("response.item.create"))
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert hangups == [True]


def test_error_classification_is_an_explicit_list():
    assert is_backend_error({"code": "server_error"})
    assert is_backend_error({"code": "response_failed"})
    assert is_backend_error({"message": "Connection timeout to host responses backend"})
    assert not is_backend_error({"code": "function_call_outputs_required"})
    assert not is_backend_error({"code": "responses_validation_failed"})
    assert not is_backend_error({"code": "conversation_already_has_active_response"})
    assert not is_backend_error({"code": "invalid_value", "message": "bad delegation_id"})
    assert is_backend_error({"type": "server_error", "code": None})


async def test_a_slow_tool_does_not_freeze_the_agent(tmp_path, store, stub):
    # Tools run beside the session reader: audio keeps reaching the caller meanwhile.
    from types import SimpleNamespace

    url, _ = stub
    release = asyncio.Event()

    async def slow(params):
        await release.wait()
        await params.result_callback({"ok": True})

    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        call.tools.schemas["log_callback"] = SimpleNamespace(name="log_callback", handler=slow)
        await fake.emit(fn_call("call_s", "log_callback", {"name": "A", "phone": "1"}))
        await fake.emit({"type": "session.output_audio.delta", "delta": "QUFB"})
        await until(lambda: twilio.of("media"), timeout=1)  # audio flowed during the tool
        assert not fake.of("response.item.create")
        release.set()
        await until(lambda: fake.of("response.create"))
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)


async def test_two_calls_continue_only_after_both_outputs(tmp_path, store, stub):
    from types import SimpleNamespace

    url, _ = stub
    release = asyncio.Event()

    async def slow(params):
        await release.wait()
        await params.result_callback({"ok": "slow"})

    async def fast(params):
        await params.result_callback({"ok": "fast"})

    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        call.tools.schemas["slow"] = SimpleNamespace(name="slow", handler=slow)
        call.tools.schemas["fast"] = SimpleNamespace(name="fast", handler=fast)
        await fake.emit(fn_call("c1", "slow", {}))
        await fake.emit(fn_call("c2", "fast", {}))
        await until(lambda: fake.of("response.item.create"))
        await asyncio.sleep(0.05)
        assert not fake.of("response.create")  # c1 still waits for its output
        release.set()
        await until(lambda: fake.of("response.create"))
        assert len(fake.of("response.item.create")) == 2
        assert len(fake.of("response.create")) == 1
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)


async def test_a_tool_cut_off_by_the_end_of_the_call_is_recorded(
    tmp_path, store, stub, monkeypatch
):
    from types import SimpleNamespace

    from callctl.live import tools as live_tools

    monkeypatch.setattr(live_tools, "TOOL_DRAIN_SECS", 0.1)
    url, _ = stub

    async def hangs(params):
        await asyncio.sleep(60)

    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        call.tools.schemas["book"] = SimpleNamespace(name="book", handler=hangs)
        await fake.emit(fn_call("c9", "book", {"day": "Friday"}))
        await asyncio.sleep(0.05)
        twilio.push({"event": "stop"})
        run_id = await asyncio.wait_for(task, 5)
    (rec,) = store.tool_calls(run_id)
    assert rec["name"] == "book" and rec["ok"] == 0
    assert "ended before the tool finished" in json.dumps(rec["result"])


async def test_end_call_lets_the_goodbye_play_first(tmp_path, store, stub):
    url, _ = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url)
        await fake.emit({"type": "session.output_audio.delta", "delta": "QUFB"})
        await until(lambda: twilio.of("mark"))
        await fake.emit(fn_call("call_e", "end_call", {"reason": "done"}))
        await asyncio.sleep(0.3)
        assert not task.done()  # goodbye still playing
        twilio.push({"event": "mark", "mark": {"name": "a1"}})
        await asyncio.wait_for(task, 5)


async def test_end_call_is_held_once_when_the_outcome_was_never_saved(tmp_path, store, stub):
    from callctl.spec import OutcomeSpec

    url, _ = stub
    agent = agent_with_tools(tmp_path, url)
    agent.spec.outcome = OutcomeSpec(tool="log_callback", name="callback")
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url, agent)
        await fake.emit(fn_call("e1", "end_call", {}))
        await until(lambda: fake.of("response.create"))
        held = fake.of("response.item.create")[0]["item"]["output"]
        assert '"held"' in held and not task.done()  # warned, and the backend goes on
        await fake.emit(fn_call("e2", "end_call", {}))  # a second end_call goes through
        run_id = await asyncio.wait_for(task, 5)
    assert store.turns(run_id)[-1]["text"] == "Call ended: agent ended the call."


async def test_transfer_ends_the_stream_without_hanging_up_the_call(tmp_path, store, stub):
    url, _ = stub
    agent = agent_with_tools(tmp_path, url)
    agent.spec.transfer = TransferSpec(number="+13135550199")
    transfers, hangups = [], []

    async def do_transfer(number):
        transfers.append(number)
        return True

    async def end_call():
        hangups.append(True)

    async with FakeLive() as fake:
        twilio = FakeTwilio()
        call = LiveCall(
            agent,
            TwilioLine(twilio, "MZ", end_call=end_call),
            store,
            channel="phone",
            session=LiveSession(url=fake.url),
            do_transfer=do_transfer,
        )
        task = asyncio.create_task(call.run())
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(fn_call("t1", "transfer_call", {"reason": "wants a person"}))
        await until(lambda: transfers)
        twilio.push({"event": "stop"})  # Twilio ends the stream when the Dial starts
        run_id = await asyncio.wait_for(task, 5)
    assert transfers == ["+13135550199"]
    assert hangups == []  # ending the CallSid now would drop the person it rings
    assert store.turns(run_id)[-1]["text"] == "Call ended: transferred to a person."


async def test_a_plain_hang_up_still_ends_the_call_at_the_carrier(tmp_path, store, stub):
    url, _ = stub
    hangups = []

    async def end_call():
        hangups.append(True)

    async with FakeLive() as fake:
        twilio = FakeTwilio()
        call = LiveCall(
            agent_with_tools(tmp_path, url),
            TwilioLine(twilio, "MZ", end_call=end_call),
            store,
            channel="phone",
            session=LiveSession(url=fake.url),
        )
        task = asyncio.create_task(call.run())
        await until(lambda: fake.of("session.instructions.append"))
        await fake.emit(fn_call("e", "end_call", {}))
        await asyncio.wait_for(task, 5)
    assert hangups == [True]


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


# --- the record (part 4) ----------------------------------------------------------------


def recording_agent(tmp_path, url: str, **realtime) -> Agent:
    spec = AgentSpec(
        name="desk",
        greeting="Thanks for calling.",
        mode="realtime",
        realtime={"provider": "openai-live", "engine": "direct", **realtime},
        tools=[
            {
                "name": "book_visit",
                "description": "Book the visit.",
                "url": url + "/hooks/book_visit",
                "secret_env": "STUB_SECRET",
                "parameters": {
                    "last_name": {"type": "string", "spelled": True},
                    "street": {"type": "string", "spelled": True, "description": "Street name"},
                },
                "required": ["last_name", "street"],
            }
        ],
        outcome={"tool": "book_visit", "name": "booked visit"},
    )
    return Agent(spec=spec, path=tmp_path, prompt_text="VOICE-ONLY RULES: be warm and brief.")


async def test_the_backend_gets_recorder_instructions_not_the_voice_prompt(tmp_path, store, stub):
    url, _ = stub
    agent = recording_agent(tmp_path, url, backend_notes="A booking needs a time window.")
    async with FakeLive() as fake:
        call, twilio, task = await start(tmp_path, store, fake, url, agent=agent)
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    session = fake.of("session.start")[0]["session"]
    backend = session["delegation"]["responses"]["instructions"]
    assert "VOICE-ONLY RULES" in session["instructions"]
    # The recording rules come first; the voice prompt follows only as background.
    assert backend.startswith("You record the results of a live phone call.")
    rules, background = backend.split("Background: the voice agent's own instructions")
    assert "VOICE-ONLY RULES" not in rules and background.endswith("be warm and brief.")
    assert "You never speak to the caller" in backend
    assert "Call book_visit as soon as the caller has confirmed" in backend
    # A held or refused save must be retried; only a success ends it.
    assert "If a call comes back held or refused, fix what it says and call it again." in backend
    assert "Once a call succeeds, never call it again." in backend
    assert "exactly once" not in backend
    assert "It needs: last_name; street (Street name)." in backend
    assert "reply with one short sentence naming what is missing" in backend
    assert "the spelled letters win" in backend
    assert "digits only" in backend
    assert "Right now it is" in backend  # dates resolve on the backend too
    assert "write it in the language the caller is speaking" in backend
    assert rules.rstrip().endswith("A booking needs a time window.")


async def read_back_call(tmp_path, store, fake, url, caller_says: str, sends: list[dict]):
    call, twilio, task = await start(
        tmp_path, store, fake, url, agent=recording_agent(tmp_path, url)
    )
    await fake.emit(
        {
            "type": "session.output_transcript.delta",
            "delta": "So that's T H A O, on V E R N O R. Is that right?",
        }
    )
    await fake.emit({"type": "session.input_transcript.delta", "delta": caller_says})
    for n, args in enumerate(sends, 1):  # each send in its own backend response
        await fake.emit({"type": "response.event", "event": {"type": "response.created"}})
        await fake.emit(fn_call(f"c{n}", "book_visit", args))
        await until(lambda n=n: len(fake.of("response.item.create")) == n)
    outputs = [json.loads(e["item"]["output"]) for e in fake.of("response.item.create")]
    twilio.push({"event": "stop"})
    run_id = await asyncio.wait_for(task, 5)
    return run_id, outputs


async def test_a_spelling_off_the_read_back_is_held_and_the_backend_fixes_it(tmp_path, store, stub):
    url, out = stub
    async with FakeLive() as fake:
        run_id, outputs = await read_back_call(
            tmp_path,
            store,
            fake,
            url,
            "Yes, Verner.",
            [
                {"last_name": "T-H-A-O", "street": "Verner"},  # from the caller transcript
                {"last_name": "T-H-A-O", "street": "Vernor"},  # after the hold
            ],
        )
    assert outputs[0]["error"].startswith(
        "Not saved yet: street 'Verner' may differ from the spelling the agent read back."
    )
    [sent] = [json.loads(line) for line in out.read_text().splitlines()]  # one webhook call
    assert sent["arguments"] == {"last_name": "Thao", "street": "Vernor"}
    held, saved = store.tool_calls(run_id)
    assert not held["ok"] and saved["ok"]
    notes = [t["text"] for t in store.turns(run_id) if t["role"] == "system"]
    assert "Held book_visit: street 'Verner', read back as V-E-R-N-O-R." in notes


async def test_a_caller_correction_wins_over_the_read_back(tmp_path, store, stub):
    url, out = stub
    async with FakeLive() as fake:
        run_id, outputs = await read_back_call(
            tmp_path,
            store,
            fake,
            url,
            "No, it's V E R N E R, with an E.",
            [{"last_name": "Thao", "street": "Verner"}, {"last_name": "Thao", "street": "Verner"}],
        )
    [sent] = [json.loads(line) for line in out.read_text().splitlines()]
    assert sent["arguments"]["street"] == "Verner"  # what the caller said, not the agent
    notes = [t["text"] for t in store.turns(run_id) if t["role"] == "system"]
    assert "Saved street 'Verner' after the read-back check." in notes


async def test_a_record_missing_a_required_field_never_reaches_the_webhook(tmp_path, store, stub):
    url, out = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(
            tmp_path, store, fake, url, agent=recording_agent(tmp_path, url)
        )
        await fake.emit(fn_call("c1", "book_visit", {"last_name": "Thao", "street": "null"}))
        await until(lambda: fake.of("response.create"))
        output = json.loads(fake.of("response.item.create")[0]["item"]["output"])
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert not out.exists() or not out.read_text().strip()
    assert output == {"error": "Not saved. missing: street. Ask the caller, then try again."}


def test_backend_notes_need_the_direct_engine():
    with pytest.raises(ValueError, match="backend_notes only applies with engine: direct"):
        AgentSpec(
            name="desk",
            greeting="Hi.",
            mode="realtime",
            realtime={"provider": "openai-live", "backend_notes": "x"},
        )


async def test_two_sends_in_one_backend_response_are_both_held(tmp_path, store, stub):
    url, out = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(
            tmp_path, store, fake, url, agent=recording_agent(tmp_path, url)
        )
        await fake.emit(
            {"type": "session.output_transcript.delta", "delta": "That's V E R N O R, right?"}
        )
        await fake.emit({"type": "response.event", "event": {"type": "response.created"}})
        for n in (1, 2):
            await fake.emit(
                fn_call(f"c{n}", "book_visit", {"last_name": "Thao", "street": "Verner"})
            )
        await until(lambda: len(fake.of("response.item.create")) == 2)
        outputs = [json.loads(e["item"]["output"]) for e in fake.of("response.item.create")]
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert all(o["error"].startswith("Not saved yet") for o in outputs)
    assert not out.exists() or not out.read_text().strip()


async def test_the_agents_turns_are_kept_apart_for_the_read_back(tmp_path, store, stub):
    url, out = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(
            tmp_path, store, fake, url, agent=recording_agent(tmp_path, url)
        )
        await fake.emit({"type": "session.output_transcript.delta", "delta": "So that's T H A O"})
        await fake.emit({"type": "session.input_transcript.delta", "delta": "Mm-hm."})
        await fake.emit({"type": "session.output_transcript.delta", "delta": "Is that right?"})
        await fake.emit({"type": "response.event", "event": {"type": "response.created"}})
        await fake.emit(fn_call("c1", "book_visit", {"last_name": "Thao", "street": "Vernor"}))
        await until(lambda: fake.of("response.item.create"))
        output = json.loads(fake.of("response.item.create")[0]["item"]["output"])
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert "Not saved yet" not in str(output)  # "T H A O" + "Is" never reads as "THA"
    assert out.read_text().strip()


async def test_a_caller_correction_the_agent_spells_back_is_saved_at_once(tmp_path, store, stub):
    url, out = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(
            tmp_path, store, fake, url, agent=recording_agent(tmp_path, url)
        )
        await fake.emit({"type": "session.output_transcript.delta", "delta": "On V E R N O R?"})
        await fake.emit({"type": "session.input_transcript.delta", "delta": "No, with an E."})
        await fake.emit(
            {"type": "session.output_transcript.delta", "delta": "V E R N E R. Got it."}
        )
        await fake.emit({"type": "response.event", "event": {"type": "response.created"}})
        await fake.emit(fn_call("c1", "book_visit", {"last_name": "Thao", "street": "Verner"}))
        await until(lambda: fake.of("response.item.create"))
        output = json.loads(fake.of("response.item.create")[0]["item"]["output"])
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert "Not saved yet" not in str(output)
    [sent] = [json.loads(line) for line in out.read_text().splitlines()]
    assert sent["arguments"]["street"] == "Verner"


async def test_a_response_ending_between_two_sends_does_not_let_the_second_through(
    tmp_path, store, stub
):
    url, out = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(
            tmp_path, store, fake, url, agent=recording_agent(tmp_path, url)
        )
        await fake.emit(
            {"type": "session.output_transcript.delta", "delta": "That's V E R N O R, right?"}
        )
        args = {"last_name": "Thao", "street": "Verner"}
        await fake.emit({"type": "response.event", "event": {"type": "response.created"}})
        await fake.emit(fn_call("c1", "book_visit", args))
        await asyncio.sleep(0.05)
        await fake.emit(fn_call("c2", "book_visit", args))
        await fake.emit(
            {"type": "response.event", "event": {"type": "response.completed", "response": {}}}
        )
        await until(lambda: len(fake.of("response.item.create")) == 2)
        outputs = [json.loads(e["item"]["output"]) for e in fake.of("response.item.create")]
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert all(o["error"].startswith("Not saved yet") for o in outputs)
    assert not out.exists() or not out.read_text().strip()


@pytest.mark.parametrize(
    "turns",
    [
        [("So that's T H A O", 0, 1000), ("Is that right?", 1100, 1800)],  # no space between
        [("So that's T H A O", 0, 1000), (" B is your unit, right?", 4000, 5000)],  # a pause
    ],
)
async def test_two_agent_turns_in_a_row_are_kept_apart(tmp_path, store, stub, turns):
    url, out = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(
            tmp_path, store, fake, url, agent=recording_agent(tmp_path, url)
        )
        for text, start_ms, end_ms in turns:
            await fake.emit(
                {
                    "type": "session.output_transcript.delta",
                    "delta": text,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                }
            )
        await fake.emit({"type": "response.event", "event": {"type": "response.created"}})
        await fake.emit(fn_call("c1", "book_visit", {"last_name": "Thao", "street": "Vernor"}))
        await until(lambda: fake.of("response.item.create"))
        output = json.loads(fake.of("response.item.create")[0]["item"]["output"])
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert "Not saved yet" not in str(output)


async def test_a_caller_backchannel_over_a_spelling_does_not_split_it(tmp_path, store, stub):
    url, out = stub
    async with FakeLive() as fake:
        call, twilio, task = await start(
            tmp_path, store, fake, url, agent=recording_agent(tmp_path, url)
        )

        async def agent(text, start_ms, end_ms):
            await fake.emit(
                {
                    "type": "session.output_transcript.delta",
                    "delta": text,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                }
            )

        await agent("Got it, V E R", 0, 1500)
        # "Mm-hm" spoken during the spelling, its transcript landing mid-way.
        await fake.emit(
            {
                "type": "session.input_transcript.delta",
                "delta": "Mm-hm.",
                "start_ms": 1200,
                "end_ms": 1400,
            }
        )
        await agent(" N O R.", 1500, 2500)
        await fake.emit({"type": "response.event", "event": {"type": "response.created"}})
        await fake.emit(fn_call("c1", "book_visit", {"last_name": "Thao", "street": "Verner"}))
        await until(lambda: fake.of("response.item.create"))
        output = json.loads(fake.of("response.item.create")[0]["item"]["output"])
        twilio.push({"event": "stop"})
        await asyncio.wait_for(task, 5)
    assert output["error"].startswith("Not saved yet")  # still one read-back: VERNOR
