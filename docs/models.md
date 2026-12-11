# Model stacks

Bring your own keys. Switch an agent between stacks by editing `mode` in its `agent.yaml`.

| Mode | Providers | Status |
|---|---|---|
| `realtime` | Gemini Live | tested |
| `realtime` | OpenAI Live (`gpt-live-1`) | tested |
| `cascaded` | STT: Deepgram, OpenAI. LLM: OpenAI, Gemini. TTS: Cartesia, ElevenLabs, OpenAI | built, not yet tested live |

`uv run callctl providers` shows which providers are ready on your machine, never key values.
