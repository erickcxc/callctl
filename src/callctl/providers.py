"""Provider registry: every name an agent spec can use, the key it needs, and how to build it.

Imports are lazy so a missing optional extra only matters for the provider that needs it.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any, Literal

Kind = Literal["realtime", "stt", "llm", "tts"]


class ProviderError(Exception):
    """A provider is unknown, missing its key, or missing its optional extra."""


@dataclass(frozen=True)
class Provider:
    name: str
    kind: Kind
    env: str  # API key env var
    module: str  # import probe for the optional extra
    extra: str | None  # `uv sync --extra <extra>` when the module is missing
    build: Callable[[dict[str, Any], str], Any]  # (options, system_instruction) -> service
    note: str = ""
    # Whether a message added to the context mid-call reaches the model. Pipecat's OpenAI
    # Live service sends only the context it starts with, so later notes never arrive.
    midcall_notes: bool = True
    # Whether the model detects the caller's turns itself. Local voice detection on top of
    # it splits one sentence into two turns.
    own_turns: bool = False

    def key(self) -> str:
        value = os.environ.get(self.env)
        if not value:
            raise ProviderError(f"{self.name}: set {self.env}")
        return value

    def installed(self) -> bool:
        try:
            return find_spec(self.module) is not None
        except (ImportError, ValueError):
            return False

    def status(self) -> str:
        if not self.installed():
            return f"needs extra: uv sync --extra {self.extra}" if self.extra else "not installed"
        if not os.environ.get(self.env):
            return f"needs {self.env}"
        return "ready"


def _opt(options: dict[str, Any], name: str) -> Any:
    return options.get(name) or None


# ---- realtime ----------------------------------------------------------------


def _gemini_live(o: dict[str, Any], system: str):
    from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

    p = REGISTRY["gemini-live"]
    s = GeminiLiveLLMService.Settings(system_instruction=system)
    if _opt(o, "model"):
        s.model = o["model"]
    if _opt(o, "voice"):
        s.voice = o["voice"]
    if _opt(o, "language"):
        s.language = o["language"]
    return GeminiLiveLLMService(api_key=p.key(), settings=s)


# The live model talks; tool calls go to this text model, which OpenAI hosts. Without a
# backend Pipecat declines every delegation, so tools never run.
OPENAI_LIVE_BACKEND = "gpt-5.4-mini"


def _openai_live(o: dict[str, Any], system: str):
    from pipecat.services.openai.live.llm import OpenAILiveLLMService
    from pipecat.services.openai.responses.llm import OpenAIResponsesLLMSettings

    p = REGISTRY["openai-live"]
    s = OpenAILiveLLMService.Settings(system_instruction=system)
    if _opt(o, "model"):
        s.model = o["model"]
    if _opt(o, "voice"):
        s.voice = o["voice"]
    backend = OpenAIResponsesLLMSettings(
        model=_opt(o, "backend_model") or OPENAI_LIVE_BACKEND, system_instruction=system
    )
    return OpenAILiveLLMService(
        api_key=p.key(),
        settings=s,
        delegation=OpenAILiveLLMService.ResponsesDelegation(settings=backend),
    )


def _deepgram(o: dict[str, Any], _system: str):
    from pipecat.services.deepgram.stt import DeepgramSTTService

    s = DeepgramSTTService.Settings()
    if _opt(o, "model"):
        s.model = o["model"]
    return DeepgramSTTService(api_key=REGISTRY["deepgram"].key(), settings=s)


def _openai_stt(o: dict[str, Any], _system: str):
    from pipecat.services.openai.stt import OpenAISTTService

    s = OpenAISTTService.Settings()
    if _opt(o, "model"):
        s.model = o["model"]
    return OpenAISTTService(api_key=REGISTRY["openai-stt"].key(), settings=s)


# ---- language models ---------------------------------------------------------


def _gemini(o: dict[str, Any], system: str):
    from pipecat.services.google.llm import GoogleLLMService

    s = GoogleLLMService.Settings(system_instruction=system)
    if _opt(o, "model"):
        s.model = o["model"]
    return GoogleLLMService(api_key=REGISTRY["gemini"].key(), settings=s)


def _openai_llm(o: dict[str, Any], system: str):
    from pipecat.services.openai.llm import OpenAILLMService

    s = OpenAILLMService.Settings(system_instruction=system)
    if _opt(o, "model"):
        s.model = o["model"]
    return OpenAILLMService(api_key=REGISTRY["openai"].key(), settings=s)


# ---- text to speech ----------------------------------------------------------


def _cartesia(o: dict[str, Any], _system: str):
    from pipecat.services.cartesia.tts import CartesiaTTSService

    if not _opt(o, "voice"):
        raise ProviderError("cartesia: set tts.voice to a Cartesia voice id")
    s = CartesiaTTSService.Settings(voice=o["voice"])
    if _opt(o, "model"):
        s.model = o["model"]
    return CartesiaTTSService(api_key=REGISTRY["cartesia"].key(), settings=s)


def _elevenlabs(o: dict[str, Any], _system: str):
    from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

    if not _opt(o, "voice"):
        raise ProviderError("elevenlabs: set tts.voice to an ElevenLabs voice id")
    s = ElevenLabsTTSService.Settings(voice=o["voice"])
    if _opt(o, "model"):
        s.model = o["model"]
    return ElevenLabsTTSService(api_key=REGISTRY["elevenlabs"].key(), settings=s)


def _openai_tts(o: dict[str, Any], _system: str):
    from pipecat.services.openai.tts import OpenAITTSService

    s = OpenAITTSService.Settings()
    if _opt(o, "voice"):
        s.voice = o["voice"]
    if _opt(o, "model"):
        s.model = o["model"]
    return OpenAITTSService(api_key=REGISTRY["openai-tts"].key(), settings=s)


_ALL = [
    Provider(
        "gemini-live",
        "realtime",
        "GEMINI_API_KEY",
        "google.genai",
        None,
        _gemini_live,
        "Gemini Live, speech to speech",
    ),
    Provider(
        "openai-live",
        "realtime",
        "OPENAI_API_KEY",
        "openai",
        None,
        _openai_live,
        "OpenAI Live (gpt-live-1), speech to speech",
        midcall_notes=False,
        own_turns=True,
    ),
    Provider("deepgram", "stt", "DEEPGRAM_API_KEY", "deepgram", "deepgram", _deepgram),
    Provider("openai-stt", "stt", "OPENAI_API_KEY", "openai", None, _openai_stt),
    Provider("gemini", "llm", "GEMINI_API_KEY", "google.genai", None, _gemini),
    Provider("openai", "llm", "OPENAI_API_KEY", "openai", None, _openai_llm),
    Provider("cartesia", "tts", "CARTESIA_API_KEY", "cartesia", "cartesia", _cartesia),
    Provider("elevenlabs", "tts", "ELEVENLABS_API_KEY", "websockets", None, _elevenlabs),
    Provider("openai-tts", "tts", "OPENAI_API_KEY", "openai", None, _openai_tts),
]

REGISTRY: dict[str, Provider] = {p.name: p for p in _ALL}


def get(name: str, kind: Kind) -> Provider:
    p = REGISTRY.get(name)
    if p is None or p.kind != kind:
        names = ", ".join(x.name for x in _ALL if x.kind == kind)
        raise ProviderError(f"unknown {kind} provider {name!r}; use one of: {names}")
    if not p.installed():
        hint = f": uv sync --extra {p.extra}" if p.extra else ""
        raise ProviderError(f"{name} is not installed{hint}")
    return p


def names(kind: Kind) -> list[str]:
    return [p.name for p in _ALL if p.kind == kind]


def all_providers() -> list[Provider]:
    return list(_ALL)
