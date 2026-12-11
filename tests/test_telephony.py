import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from callctl.cost import price_run
from callctl.server import create_app
from callctl.spec import Agent, AgentSpec
from callctl.store import Store
from callctl.telephony import StreamTokens, stream_twiml, twilio_signature

PUBLIC = "https://abc123.ngrok.app"
FORM = {
    "CallSid": "CA123",
    "Direction": "outbound-api",
    "From": "+13135550100",
    "To": "+13135550199",
}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    yield s
    s.close()


@pytest.fixture
def client(store, tmp_path, monkeypatch):
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test-token")
    agent = Agent(spec=AgentSpec(name="a1", greeting="hi"), path=tmp_path, prompt_text="p")
    return TestClient(create_app(agent, store, public_url=PUBLIC))


def _signed(form: dict) -> dict:
    return {"X-Twilio-Signature": twilio_signature("test-token", PUBLIC + "/twilio/voice", form)}


def test_voice_webhook_requires_twilio_signature(client) -> None:
    assert client.post("/twilio/voice", data=FORM).status_code == 403
    bad = {"X-Twilio-Signature": "nope"}
    assert client.post("/twilio/voice", data=FORM, headers=bad).status_code == 403
    r = client.post("/twilio/voice", data=FORM, headers=_signed(FORM))
    assert r.status_code == 200
    assert 'url="wss://abc123.ngrok.app/twilio/stream"' in r.text
    assert '<Parameter name="direction" value="outbound"/>' in r.text
    # Outbound: the person we called is the "To" number.
    assert '<Parameter name="caller" value="+13135550199"/>' in r.text


def test_phone_routes_off_without_public_url(store, tmp_path) -> None:
    agent = Agent(spec=AgentSpec(name="a1", greeting="hi"), path=tmp_path, prompt_text="p")
    c = TestClient(create_app(agent, store))
    assert c.post("/twilio/voice", data=FORM).status_code == 404


def test_stream_without_token_is_closed(client) -> None:
    with client.websocket_connect("/twilio/stream") as ws:
        ws.send_json({"event": "connected", "protocol": "Call", "version": "1.0.0"})
        ws.send_json(
            {
                "event": "start",
                "start": {"streamSid": "MZ1", "callSid": "CA123", "customParameters": {}},
            }
        )
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_text()
    assert e.value.code == 1008


def test_tokens_are_single_use_and_bound_to_the_call() -> None:
    t = StreamTokens()
    tok = t.mint("CA1")
    assert not t.redeem(tok, "CA2")  # wrong call burns it
    tok = t.mint("CA1")
    assert t.redeem(tok, "CA1")
    assert not t.redeem(tok, "CA1")
    assert not t.redeem(None, "CA1")


def test_twiml_escapes_values() -> None:
    xml = stream_twiml(PUBLIC, 'a"b<c', "inbound")
    assert 'value="a&quot;b&lt;c"' in xml


def test_carrier_minutes_round_up(store) -> None:
    run_id = store.start_run("a1", "phone:outbound")
    store._db.execute(
        "update runs set started_at = '2026-12-10T10:00:00.000+00:00',"
        " ended_at = '2026-12-10T10:01:30.000+00:00', status = 'completed' where id = ?",
        (run_id,),
    )
    store.add_usage(run_id, model="twilio-us-outbound", kind="carrier")
    store.add_usage(run_id, model="twilio-media-streams", kind="carrier")
    prices = {
        "twilio-us-outbound": {"unit": "carrier_minute", "rate": 0.014},
        "twilio-media-streams": {"unit": "carrier_minute", "rate": 0.0044},
    }
    c = price_run(store, run_id, prices)
    assert c["usd"] == pytest.approx(2 * 0.014 + 2 * 0.0044)


def test_caller_id_reaches_the_prompt(tmp_path) -> None:
    agent = Agent(spec=AgentSpec(name="a1", greeting="hi"), path=tmp_path, prompt_text="p")
    assert "+13135550100" in agent.system_instruction(caller="+13135550100")
    assert "Caller ID" not in agent.system_instruction()


def test_confirmation_rule_only_when_tools_exist(tmp_path) -> None:
    plain = Agent(spec=AgentSpec(name="a1", greeting="hi"), path=tmp_path, prompt_text="p")
    assert "wait for the caller to say yes" not in plain.system_instruction()
    tooled = Agent(
        spec=AgentSpec(
            name="a1", greeting="hi", tools=[{"name": "t", "description": "d", "url": "http://x"}]
        ),
        path=tmp_path,
        prompt_text="p",
    )
    assert "wait for the caller to say yes" in tooled.system_instruction()
