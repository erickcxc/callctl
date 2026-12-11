import pytest

from callctl.cost import price_run
from callctl.store import Store

PRICES = {
    "gemini-3.8-live": {
        "unit": "tokens",
        "audio_in": 3.0,
        "audio_out": 12.0,
        "text_in": 0.75,
        "text_out": 4.5,
    },
    "gpt-live-1": {"unit": "minute", "active": 0.05, "standby": 0.02},
}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    yield s
    s.close()


def _run(store, minutes: float) -> str:
    run_id = store.start_run("a1", "browser")
    store._db.execute(
        "update runs set started_at = '2026-12-10T10:00:00.000+00:00',"
        " ended_at = ?, status = 'completed' where id = ?",
        (f"2026-12-10T10:{int(minutes):02d}:{int(minutes % 1 * 60):02d}.000+00:00", run_id),
    )
    return run_id


def test_token_priced_call(store) -> None:
    run_id = _run(store, 2)
    store.add_usage(run_id, model="models/gemini-3.8-live", kind="session")
    store.add_usage(
        run_id,
        model="models/gemini-3.8-live",
        kind="llm",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        input_audio_tokens=1_000_000,
        output_audio_tokens=500_000,
    )
    c = price_run(store, run_id, PRICES)
    # audio in 3.00 + audio out 6.00 + text out 0.5M * 4.5 = 2.25
    assert c["usd"] == pytest.approx(11.25)
    assert c["minutes"] == pytest.approx(2.0)
    assert c["usd_per_hour"] == pytest.approx(337.5)


def test_session_priced_call_counts_once(store) -> None:
    run_id = _run(store, 3)
    store.add_usage(run_id, model="gpt-live-1", kind="session")
    store.add_usage(run_id, model="gpt-live-1", kind="llm", prompt_tokens=10, completion_tokens=5)
    c = price_run(store, run_id, PRICES)
    assert c["usd"] == pytest.approx(0.15)
    assert c["usd_per_hour"] == pytest.approx(3.0)
    assert c["usd_per_minute"] == pytest.approx(0.05)
    assert c["usd_per_second"] == pytest.approx(0.05 / 60, rel=1e-4)


def test_unknown_model_is_reported_not_guessed(store) -> None:
    run_id = _run(store, 1)
    store.add_usage(run_id, model="mystery-model", kind="llm", prompt_tokens=100)
    c = price_run(store, run_id, PRICES)
    assert c["usd"] == 0
    assert c["unpriced_models"] == ["mystery-model"]


def test_shipped_pricing_has_sources() -> None:
    from callctl.cost import load_pricing

    for name, p in load_pricing().items():
        assert p.get("source", "").startswith("https://"), name
        assert p.get("checked"), name
