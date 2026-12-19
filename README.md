# callctl

[![ci](https://github.com/erickcxc/callctl/actions/workflows/ci.yml/badge.svg)](https://github.com/erickcxc/callctl/actions/workflows/ci.yml)

**An open-source AI call center you run from your terminal.**

Voice agents you can test like software.

Most voice agents ship after a few calls by hand. callctl calls them the hard way first: simulated callers on real phone audio, graded on what the agent did and what it said, with the cost of every call measured.

Open source. Built on [Pipecat](https://github.com/pipecat-ai/pipecat). Runs from your terminal.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/hero-phone-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/hero-phone-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-banner-dark.svg">
  <img alt="Animated terminal: the example callctl calls trace from the test suite. book_appointment failed with HTTP 409 window_full, the agent still told the caller &quot;You're all set for nine&quot;, and the trace points at the first failure." src="docs/assets/hero-banner-light.svg" width="100%">
</picture>

<sub>The example trace from the test suite (<code>tests/test_trace.py</code>): a booking that failed while the agent told the caller it worked. See <a href="docs/testing.md#reading-a-bad-call">Reading a bad call</a>.</sub>

## What the tests catch

Found while building the example agents. Each one would have reached a real caller.

| Bug | Fix |
|---|---|
| The caller spelled M-E-N-D-E-S. The agent saved "Mendez". Twice. | Spelled fields are captured letter by letter and joined in code |
| The agent read the booking back, heard "yes", and hung up without saving it | The first hang-up without the outcome is held; the agent checks |
| Caller transcripts arrived late, so saves looked premature | Caller turns are stamped from the first word spoken |
| A caller with a flooding basement was never told it was urgent | Emergency rule in the prompt, graded on every run |
| It booked an electrician job | Scope rule; the test checks that nothing is booked |
| Asked for "tomorrow" on a Friday night, the agent checked Sunday and told the caller the shop was closed | Every call starts with today's date and local time in the agent's time zone |

**A demo proves the happy path. Tests find the rest.**

## Try it

Needs [uv](https://docs.astral.sh/uv/) and a Gemini API key.

```bash
uv sync && cp .env.example .env        # add GEMINI_API_KEY
uv run callctl agents talk front-desk  # talk to it in your browser
uv run callctl test front-desk         # simulated callers; prints the cost estimate first
uv run callctl cost                    # per hour, per minute, per booked job
```

## How it works

```mermaid
flowchart LR
  A[agent.yaml + prompt.md] --> P
  B[Browser] --> P
  T[Phone, Twilio] --> P
  S[Simulated caller] --> P
  P[Pipecat pipeline] --> W[Your tools<br/>webhooks, MCP]
  P --> D[(One call record)]
  D --> R[cost, grading, campaigns]
  C[campaign.yaml + contacts.csv] --> Q[Scheduler] --> T
```

- **Agents are files.** Agents, test scenarios and campaigns are YAML in git. A change to an agent is a reviewed diff.
- **One record per call.** Every channel writes the same turns, tool calls, usage and latency. Cost, grading and campaign results are queries over it.
- **Tests run the production path.** Simulated callers stream 8 kHz phone audio into the same endpoint Twilio uses, so names get misheard the way they do on a real line.
- **Grading has two halves.** What the agent did is checked in code. What it said is scored by a decision model, with a pass bar of 0.7.
- **Rules are tested without a network.** The campaign scheduler takes its dialer and clock as parameters.

## What's included

| | |
|---|---|
| [Models](docs/models.md) | Gemini Live, OpenAI Live (GPT-Live, with an experimental direct engine built on a production agent's patterns), or your own speech-to-text, LLM and text-to-speech stack |
| [Phone](docs/phone.md) | Browser calls, Twilio inbound and outbound, hand-off to a person |
| [Tools](docs/tools.md) | Signed webhooks and MCP servers, every call recorded, and a local scheduling system to book against |
| [Testing](docs/testing.md) | Simulated callers: a panicked caller, a price shopper, a hard-to-spell name and more, graded in code and by a decision model, with a trace of every call; feature flags to roll out a change side by side |
| [Cost](docs/cost.md) | Every call priced from real usage: per hour, minute, second and outcome |
| [Campaigns](docs/campaigns.md) | Calling hours in each contact's time zone, shared do-not-call, retries, a spending limit, resumable without double calls |
| [Privacy](docs/privacy.md) | Card numbers and SSNs redacted before the write; purges that overwrite, crashed calls included |
| [Deploy](docs/deploy.md) | Non-root Docker image, built and run in CI |

Security controls and reporting: [SECURITY.md](SECURITY.md).

## Limits

What it doesn't do yet, so nobody finds out in production:

- **One machine.** The call record is SQLite. It's built for one server, not a cluster.
- **No dashboard.** Commands print text, most also print data with `--json`, and `agents talk` opens a browser call page.
- **Simulated callers are model-written.** Their speech is synthesized and streamed as 8 kHz phone audio, but they aren't yet tuned on recordings of real calls. Callers you can't tell from real ones are the direction.
- **Redaction narrows, it doesn't guarantee.** Numbers spelled out in words or split across turns get through. See [Privacy](docs/privacy.md).
- **Bring your own Twilio.** callctl places and answers calls on your number; it never buys or configures one.

## License

Apache-2.0
