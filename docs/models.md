# Model stacks

Bring your own keys. Switch an agent between stacks by editing `mode` in its `agent.yaml`.

| Mode | Providers | Status |
|---|---|---|
| `realtime` | Gemini Live | tested |
| `realtime` | OpenAI Live (`gpt-live-1`) | tools fixed 2026-12-13, retesting |
| `cascaded` | STT: Deepgram, OpenAI. LLM: OpenAI, Gemini. TTS: Cartesia, ElevenLabs, OpenAI | built, not yet tested live |

OpenAI Live talks with the caller and hands tool calls to a text model that OpenAI hosts
(`backend_model` under `realtime`, default `gpt-5.4-mini`). It detects the caller's turns
itself, so callctl runs no local voice detection on it, and it cannot take notes mid-call:
no one-minute warning and no silence check-in, only the hang-up.

`uv run callctl providers` shows which providers are ready on your machine, never key values.
