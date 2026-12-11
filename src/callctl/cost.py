"""What a call cost: usage captured during the call, priced from pricing.yaml."""

from __future__ import annotations

import math
from datetime import datetime
from importlib import resources
from pathlib import Path

import yaml
from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import (
    LLMUsageMetricsData,
    STTUsageMetricsData,
    TTSUsageMetricsData,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed

from callctl.store import Store


class UsageObserver(BaseObserver):
    """Records every usage metric once, as it passes through the pipeline."""

    def __init__(self, store: Store, run_id: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._store = store
        self._run_id = run_id
        self._seen: set[int] = set()

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if not isinstance(frame, MetricsFrame) or frame.id in self._seen:
            return
        self._seen.add(frame.id)
        for m in frame.data:
            if isinstance(m, LLMUsageMetricsData):
                u = m.value
                self._store.add_usage(
                    self._run_id,
                    model=m.model or m.processor,
                    kind="llm",
                    prompt_tokens=u.prompt_tokens,
                    completion_tokens=u.completion_tokens,
                    input_audio_tokens=u.input_audio_tokens or 0,
                    output_audio_tokens=u.output_audio_tokens or 0,
                )
            elif isinstance(m, STTUsageMetricsData):
                self._store.add_usage(
                    self._run_id,
                    model=m.model or m.processor,
                    kind="stt",
                    audio_seconds=m.value.audio_seconds,
                )
            elif isinstance(m, TTSUsageMetricsData):
                self._store.add_usage(
                    self._run_id, model=m.model or m.processor, kind="tts", characters=m.value
                )


def load_pricing(root: Path | None = None) -> dict:
    prices = yaml.safe_load((resources.files("callctl") / "pricing.yaml").read_text()) or {}
    local = (root or Path.cwd()) / "pricing.yaml"
    if local.exists():
        prices.update(yaml.safe_load(local.read_text()) or {})
    return prices


def _model_key(model: str, prices: dict) -> str | None:
    name = model.removeprefix("models/")
    if name in prices:
        return name
    # e.g. "gemini-3.8-live-001" -> "gemini-3.8-live"
    matches = [k for k in prices if name.startswith(k)]
    return max(matches, key=len) if matches else None


def run_minutes(started: str, ended: str | None) -> float:
    if not ended:
        return 0.0
    a, b = datetime.fromisoformat(started), datetime.fromisoformat(ended)
    return max((b - a).total_seconds(), 0.0) / 60


def rates(usd: float, minutes: float) -> dict:
    """Cost per hour, per minute and per second for a total spent over a duration."""
    if minutes <= 0:
        return {"usd_per_hour": None, "usd_per_minute": None, "usd_per_second": None}
    per_min = usd / minutes
    return {
        "usd_per_hour": round(per_min * 60, 4),
        "usd_per_minute": round(per_min, 6),
        "usd_per_second": round(per_min / 60, 8),
    }


def fmt_rates(r: dict) -> str:
    if r.get("usd_per_hour") is None:
        return "no duration yet"
    return (
        f"${r['usd_per_hour']:.2f}/hour  ${r['usd_per_minute']:.4f}/min"
        f"  ${r['usd_per_second']:.6f}/sec"
    )


def price_run(store: Store, run_id: str, prices: dict | None = None) -> dict:
    """Cost of one call: total, per line item, and the per-hour rate it implies."""
    prices = prices if prices is not None else load_pricing()
    run = store.resolve(run_id)
    minutes = run_minutes(run.started_at, run.ended_at)
    items: list[dict] = []
    unpriced: set[str] = set()
    session_models: set[str] = set()

    for u in store.usage(run.id):
        key = _model_key(u["model"], prices)
        if key is None:
            unpriced.add(u["model"])
            continue
        p = prices[key]
        if p["unit"] == "tokens":
            audio_in = u["input_audio_tokens"]
            audio_out = u["output_audio_tokens"]
            text_in = max(u["prompt_tokens"] - audio_in, 0)
            text_out = max(u["completion_tokens"] - audio_out, 0)
            usd = (
                audio_in * p.get("audio_in", 0)
                + audio_out * p.get("audio_out", 0)
                + text_in * p.get("text_in", 0)
                + text_out * p.get("text_out", 0)
            ) / 1_000_000
            items.append({"model": key, "usd": usd})
        elif p["unit"] in ("minute", "carrier_minute"):
            session_models.add(key)
        elif p["unit"] == "stt_minute":
            items.append({"model": key, "usd": u["audio_seconds"] / 60 * p["rate"]})
        elif p["unit"] == "tts_chars":
            items.append({"model": key, "usd": u["characters"] * p["rate"] / 1_000_000})

    # Session-billed models: priced on call length, once per call.
    for key in session_models:
        p = prices[key]
        if p["unit"] == "carrier_minute":
            # Carriers bill whole minutes per call leg.
            billed = math.ceil(minutes) if minutes > 0 else 0
            items.append({"model": key, "usd": billed * p["rate"]})
        else:
            items.append({"model": key, "usd": minutes * p["active"]})

    by_model: dict[str, float] = {}
    for it in items:
        by_model[it["model"]] = by_model.get(it["model"], 0.0) + it["usd"]
    total = sum(by_model.values())
    return {
        "run": run.id,
        "agent": run.agent,
        "minutes": round(minutes, 3),
        "usd": round(total, 6),
        **rates(total, minutes),
        "by_model": {k: round(v, 6) for k, v in by_model.items()},
        "unpriced_models": sorted(unpriced),
    }
