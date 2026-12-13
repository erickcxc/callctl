# Model stacks

Bring your own keys. Switch an agent between stacks by editing `mode` in its `agent.yaml`.

| Mode | Providers | Status |
|---|---|---|
| `realtime` | Gemini Live | tested |
| `realtime` | OpenAI Live (`gpt-live-1`) | tested |
| `cascaded` | STT: Deepgram, OpenAI. LLM: OpenAI, Gemini. TTS: Cartesia, ElevenLabs, OpenAI | built, not yet tested live |

`uv run callctl providers` shows which providers are ready on your machine, never key values.

## OpenAI Live without Pipecat (experimental)

```yaml
mode: realtime
realtime:
  provider: openai-live
  engine: direct   # phone and simulated calls only; default is pipecat
```

With `engine: direct`, callctl talks to OpenAI's Live API itself (`wss://api.openai.com/v1/live/sessions`, `audio/pcmu` at 8 kHz) instead of going through Pipecat. Twilio and the Live API both carry 8 kHz mu-law, so audio passes through unchanged. callctl keeps the parts the API leaves to the client:

- **The greeting goes first**, read verbatim, so the caller never says "hello?" into silence.
- **Playback is tracked.** The API has no end-of-speech event, so every chunk of agent audio is followed by a Twilio mark; the mark comes back once the caller has heard it.
- **Talking over the agent drops its queued audio.** There is no server event for it, so callctl tells Twilio to clear the queue when the caller is heard.
- **Turns split only when the speaker changes.** The API sends transcript fragments with no turn boundaries; a caller spelling a name with pauses stays one turn.
- **Every run records a fingerprint** of the session config (`store.run_config`) and the billable seconds the server reports, and every ending says who closed the line.

Not built yet on this path: tools, the code-owned closing line, and the silence and safety timers. Until they land, use the default engine for anything that books.
