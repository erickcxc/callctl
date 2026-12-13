"""Direct runner for OpenAI GPT-Live (ADR: direct path for openai-live on phone and sim).

callctl speaks the Live API itself here instead of going through Pipecat, so the platform
owns what a model cannot be trusted to do: the turn log, timers, the hang-up and checks
on what was saved. Every event used is from OpenAI's Live API reference; see
docs/models.md for the sources.

- protocol: the JSON events, built and parsed in one place.
- turns: groups transcript fragments into turns, splitting only when the speaker changes.
- session: one Live session over the primary WebSocket.
- bridge: a Twilio media stream wired to a Live session, recorded in the store.
"""
