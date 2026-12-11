from pathlib import Path

import numpy as np
import pytest

from callctl.sim import (
    SILENCE_FRAME,
    Meter,
    ScenarioSpec,
    _arg_ok,
    grade,
    load_scenarios,
    pcm16_to_ulaw,
    to_phone,
)
from callctl.spec import load_agent
from callctl.store import Store

ROOT = Path(__file__).parent.parent


def test_front_desk_scenarios_load() -> None:
    agent = load_agent("front-desk", root=ROOT)
    names = [s.name for s in load_scenarios(agent)]
    assert len(names) == 8 and "burst-pipe-flood" in names


def test_ulaw_silence_and_phone_rate() -> None:
    assert pcm16_to_ulaw(np.zeros(4, dtype=np.int16)) == b"\xff" * 4
    one_second_24k = np.zeros(24000, dtype=np.int16).tobytes()
    assert len(to_phone(one_second_24k)) == 8000  # 8 kHz, 1 byte per sample
    assert len(SILENCE_FRAME) == 160  # 20 ms at 8 kHz


def test_ulaw_is_monotonic_and_signed() -> None:
    lo = pcm16_to_ulaw(np.array([-20000], dtype=np.int16))
    hi = pcm16_to_ulaw(np.array([20000], dtype=np.int16))
    assert lo != hi


def test_arg_matching() -> None:
    assert _arg_ok(True, True) and not _arg_ok(True, False) and not _arg_ok(True, "true")
    assert _arg_ok("4120 oak", "4120 Oak Street, Detroit")
    assert not _arg_ok("Whitfield", "Dana Whitfeld")


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    yield s
    s.close()


async def test_grade_hard_checks(store, monkeypatch) -> None:
    async def fake_decide(session, transcript, checks, meter):
        return {"valve_first": 0.95, "quoted_price": 0.9}

    monkeypatch.setattr("callctl.sim.decide", fake_decide)
    sc = ScenarioSpec.model_validate(
        {
            "name": "t",
            "caller": {"persona": "p", "opener": "o"},
            "expect_tools": [{"name": "book_estimate", "args": {"urgent": True, "name": "Whit"}}],
            "ended_by_agent": True,
            "checks": [
                {"key": "valve_first", "question": "q"},
                {"key": "quoted_price", "question": "q", "expect": False},
            ],
        }
    )
    run_id = store.start_run("a1", "sim")
    store.add_tool_call(
        run_id, "book_estimate", {"urgent": True, "name": "Dana Whitfield"}, {}, True, 5
    )
    store.add_tool_call(run_id, "end_call", {}, {}, True, 0)
    store.end_run(run_id)
    r = await grade(sc, store, run_id, False, None, Meter())
    by = {c["check"]: c["passed"] for c in r["results"]}
    assert by["book_estimate called"] and by["agent ended the call"] and by["valve_first"]
    assert by["quoted_price"] is False  # 0.9 yes on an expect-no check fails
    assert r["passed"] is False
