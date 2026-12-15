from pathlib import Path

import numpy as np
import pytest

from callctl.live.closing import ENDINGS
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
from callctl.store import CHECK_IN, PLATFORM_HANGUP, Store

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
    r = await grade(sc, store, run_id, "server", None, Meter())
    by = {c["check"]: c["passed"] for c in r["results"]}
    assert by["book_estimate called"] and by["agent ended the call"] and by["valve_first"]
    assert by["quoted_price"] is False  # 0.9 yes on an expect-no check fails
    assert r["passed"] is False


def test_callers_hang_up_unless_told_to_wait() -> None:
    from callctl.sim import CallerSpec, _quiet_wait, load_scenarios

    assert CallerSpec(persona="p", opener="o").hangs_up is True
    agent = load_agent("hvac-desk", root=ROOT)
    waits = [s for s in load_scenarios(agent) if not s.caller.hangs_up]
    assert [s.name for s in waits] == ["waits-on-line"]
    assert waits[0].ended_by_agent is True
    # The silent caller outlasts both quiet spells, so a pass means the line really closed.
    from callctl.engine import CHECK_IN_GRACE_SECS

    latest = agent.spec.end_call.silence_secs * 2 + CHECK_IN_GRACE_SECS  # backstop path
    assert _quiet_wait(agent) >= latest + 15


def test_caller_history_always_ends_on_the_agent() -> None:
    # Gemini rejects a request that ends on the caller's own turn (400). That happens when
    # the agent says nothing new, or when one side's speech is split into pieces.
    from callctl.sim import _caller_contents

    roles = lambda c: [m["role"] for m in c]  # noqa: E731
    split = [
        ("agent", "Hi,"),
        ("agent", "how can I help?"),
        ("caller", "My AC"),
        ("caller", "is warm"),
    ]
    contents = _caller_contents(split)
    assert roles(contents) == ["user", "model", "user"]
    assert contents[0]["parts"][0]["text"] == "Hi, how can I help?"
    assert contents[1]["parts"][0]["text"] == "My AC is warm"
    assert roles(_caller_contents([])) == ["user"]


def test_agent_reply_is_everything_since_the_caller_spoke(store) -> None:
    from callctl.sim import _agent_reply

    run = store.start_run("a1", "sim")
    store.add_turn(run, "agent", "Thanks for calling.")
    store.add_turn(run, "caller", "Hi, my AC is warm.")
    store.add_turn(run, "agent", "Sure, I can help. Before we look at days,")
    store.add_turn(run, "agent", "what's your full name?")
    assert (
        _agent_reply(store, run)
        == "Sure, I can help. Before we look at days, what's your full name?"
    )


@pytest.mark.parametrize(
    ("end_call", "platform", "closer", "status", "who"),
    [
        (True, False, "server", "completed", "agent"),  # the agent hung up itself
        (False, True, "server", "completed", "platform"),  # the silence limit closed it
        (False, False, "server", "completed", "platform"),  # the call cap, no end_call
        (False, False, "server", "error", "error"),  # the engine crashed: not a pass
        (False, False, "caller", "completed", "caller"),  # the caller hung up
        (False, False, "simulator", "completed", "nobody"),  # out of turns or done waiting
        (False, True, "simulator", "completed", "platform"),  # platform note beats the race
    ],
)
async def test_grading_says_who_really_ended_the_call(
    store, end_call, platform, closer, status, who
) -> None:
    # A platform hang-up is the safety net working, not the agent doing its job. Counting
    # it as "agent ended the call" would hide the defect the test exists to catch, and a
    # call the simulator gave up on is nobody's hang-up.
    sc = ScenarioSpec.model_validate(
        {
            "name": "t",
            "caller": {"persona": "p", "opener": "o", "hangs_up": False},
            "ended_by_agent": True,
            "closed_by_business": True,
        }
    )
    run_id = store.start_run("a1", "sim")
    if end_call:
        store.add_tool_call(run_id, "end_call", {}, {}, True, 0)
    store.add_turn(run_id, "system", f"{CHECK_IN} caller quiet for 30 seconds.")  # never counts
    if platform:
        store.add_turn(run_id, "system", f"{PLATFORM_HANGUP} caller silent for 60 seconds.")
    store.end_run(run_id, status)
    r = await grade(sc, store, run_id, closer, None, Meter())
    by = {c["check"]: c for c in r["results"]}
    assert by["agent ended the call"]["passed"] is (who == "agent")
    assert by["agent ended the call"]["detail"] == who
    assert by["line closed by the business"]["passed"] is (who in ("agent", "platform"))


@pytest.mark.parametrize(
    ("reason", "who"),
    [(r, "closing") for r in sorted(ENDINGS)]
    + [
        ("call cap reached", "platform"),  # a safety net, never the agent's doing
        ("the agent never spoke", "platform"),
        ("caller silent for 60 seconds", "platform"),
    ],
)
async def test_a_code_owned_closing_counts_as_the_agent_ending_the_call(store, reason, who) -> None:
    # With end_call.closing, code hangs up after the agent's goodbye or outcome line, so a
    # good call never has an end_call. Scoring that as "platform" failed every such call.
    sc = ScenarioSpec.model_validate(
        {
            "name": "t",
            "caller": {"persona": "p", "opener": "o", "hangs_up": False},
            "ended_by_agent": True,
            "closed_by_business": True,
        }
    )
    run_id = store.start_run("a1", "sim")
    store.add_turn(run_id, "system", f"{PLATFORM_HANGUP} {reason}.")
    store.end_run(run_id)
    r = await grade(sc, store, run_id, "server", None, Meter())
    by = {c["check"]: c for c in r["results"]}
    assert by["agent ended the call"]["detail"] == who
    assert by["agent ended the call"]["passed"] is (who == "closing")
    assert by["line closed by the business"]["passed"] is True


async def test_caller_check_fails_when_nobody_hung_up(store) -> None:
    # Before: an agent that kept asking questions until the simulator ran out of turns
    # passed "caller ended the call".
    sc = ScenarioSpec.model_validate(
        {"name": "t", "caller": {"persona": "p", "opener": "o"}, "ended_by_agent": False}
    )
    run_id = store.start_run("a1", "sim")
    store.end_run(run_id)
    r = await grade(sc, store, run_id, "simulator", None, Meter())
    (check,) = [c for c in r["results"] if c["check"] == "caller ended the call"]
    assert check["passed"] is False and check["detail"] == "nobody"
