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

- **The greeting goes first.** The agent is told to open with the greeting as soon as the line connects, so the caller does not say "hello?" into silence. The model may still word it its own way; exact wording needs played audio, which comes with the closing line.
- **Playback is tracked.** The API has no end-of-speech event, so every chunk of agent audio is followed by a Twilio mark; the mark comes back once the caller has heard it.
- **Talking over the agent drops its queued audio.** There is no server event for it, so callctl tells Twilio to clear the queue when the caller's words come back from the model's transcript (a moment after they start talking, not instantly).
- **Turns split only when the speaker changes.** The API sends transcript fragments with no turn boundaries; a caller spelling a name with pauses stays one turn.
- **Every run records a fingerprint** of the agent's model, prompt and settings (`store.run_config`), the same on every call of one version, plus the billable seconds the server reports.
- **Every ending is recorded with its cause:** the caller hanging up, the call cap, the server closing the session, or the connection dropping. If anything fails, the session is closed, the run is marked `error` and the call is hung up (on phone calls also through Twilio's API, in case the media stream is half open).
- **Simulated calls play agent audio at talking speed** and answer marks and `clear` the way Twilio does, so turn timing in `callctl test` matches a real phone.

- **Tools run on a backend model.** GPT-Live hands tool use to a Responses model (`realtime.backend_model`, default `gpt-6-luna`; `realtime.backend_reasoning`, default `low`). callctl runs each call with the same handlers as the default engine (webhooks, MCP, `end_call`, `transfer_call`) and records it the same way. Tools run beside the audio, so a slow webhook never stalls the agent's voice. An output goes back before the backend continues, and it continues only when no other call is waiting. A finished call delivered twice runs once. A tool may run for 45 seconds at most. When the call ends, running tools get up to 10 seconds to finish; one cut off is recorded as a failed call, and a call that arrives after the caller is gone is refused, never run.
- **Backend errors.** Only a known set of failure codes is retried, once per failure (the budget resets after a backend turn completes). If the retry fails too, the call ends as a platform hang-up. A failure reported on both the error channel and the backend's own event counts once. Other errors, such as validation notices or a bad append, are logged and the call goes on.
- **Transfer.** Once a transfer has started, callctl closes its stream but does not end the call at the carrier, even if Twilio ends the stream before the transfer request returns, so the person being dialed stays connected. A transfer Twilio refused ends the call normally.
- **Cost.** Backend tokens are priced from the usage each backend turn reports.

Not built yet on this path: the code-owned closing line (until it lands, `end_call` waits for queued audio to play but nothing guarantees a goodbye was said first) and the silence and safety timers. Until they land, use the default engine for anything that books.
