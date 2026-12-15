"""GPT-Live primary WebSocket events, built in one place.

Field names follow OpenAI's Live API reference (primary WebSocket). Phone audio is 8 kHz
mu-law both ways, the same encoding Twilio media streams use, so audio passes through
without conversion.
"""

from __future__ import annotations

import base64
import hashlib
import json
import uuid
from typing import Any

LIVE_URL = "wss://api.openai.com/v1/live/sessions"
DEFAULT_MODEL = "gpt-live-1.1"  # gpt-live-1 is deprecated (shuts down 2027-06-01)
PHONE_FORMAT = {"type": "audio/pcmu", "rate": 8000}
# Appended context is limited to 500 tokens; keep each append well under it.
APPEND_MAX_CHARS = 1500


def event_id(prefix: str = "evt") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def session_config(
    *, model: str, instructions: str, voice: str | None = None, delegation: dict | None = None
) -> dict[str, Any]:
    """The `session` object of session.start. Model, instructions, audio format and voice
    cannot change once the session has started."""
    audio: dict[str, Any] = {"format": PHONE_FORMAT}
    if voice:
        audio["output"] = {"voice": voice}
    config: dict[str, Any] = {"model": model, "instructions": instructions, "audio": audio}
    if delegation is not None:
        config["delegation"] = delegation
    return config


def fingerprint(config: dict[str, Any]) -> str:
    """A short, stable hash of the whole session config, stored on every run so results
    can be compared by prompt and settings version."""
    canon = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def session_start(config: dict[str, Any], eid: str | None = None) -> dict[str, Any]:
    return {"type": "session.start", "event_id": eid or event_id("start"), "session": config}


def input_audio(ulaw: bytes) -> dict[str, Any]:
    return {"type": "session.input_audio.append", "audio": base64.b64encode(ulaw).decode()}


def _append(kind: str, content: str, eid: str | None) -> dict[str, Any]:
    if len(content) > APPEND_MAX_CHARS:
        raise ValueError(f"{kind} append is {len(content)} chars; the API takes 500 tokens")
    # delegation_id is required and must be null with Responses delegation.
    return {
        "type": f"session.{kind}.append",
        "event_id": eid or event_id(kind),
        "content": content,
        "delegation_id": None,
    }


def instructions_append(content: str, eid: str | None = None) -> dict[str, Any]:
    """Trusted direction from the platform. Can interrupt the model's current speech."""
    return _append("instructions", content, eid)


def thinking_append(content: str, eid: str | None = None) -> dict[str, Any]:
    """Silent context: facts the model may use, not a request to speak."""
    return _append("thinking", content, eid)


def commentary_append(content: str, eid: str | None = None) -> dict[str, Any]:
    """Something for the model to say aloud (it may paraphrase)."""
    return _append("commentary", content, eid)


def say_exactly(text: str) -> str:
    """OpenAI's documented wording for a line read verbatim."""
    return f"Read the following exactly, without an introduction or explanation: <say>{text}</say>"


def session_close(eid: str | None = None) -> dict[str, Any]:
    return {"type": "session.close", "event_id": eid or event_id("close")}


def decode_audio(event: dict[str, Any]) -> bytes:
    return base64.b64decode(event.get("delta") or "")
