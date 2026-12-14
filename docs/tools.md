# Tools: connect any app

Agents call your systems mid-call. Every call is recorded with its arguments, result and time.

- **Webhooks.** callctl POSTs `{tool, arguments, run_id, agent, channel}` as JSON to your URL. Set `secret_env` and each request is signed (`X-Callctl-Timestamp`, `X-Callctl-Signature: sha256=` HMAC over `timestamp.body`), so your endpoint can reject forgeries and replays.
- **MCP.** List any MCP server by URL (streamable HTTP) or local command (stdio). Its tools show up for the agent, optionally filtered.
- **Built-ins.** `end_call` lets the agent hang up after its goodbye. `transfer_call` hands the caller to a person on phone calls.
- **A quiet caller never holds the line open.** `end_call.silence_secs` (default 30, `0` turns it off, otherwise 5 to 120) is how long the caller can stay quiet after the agent finishes speaking. The first quiet spell gives the agent a note to say goodbye or check the caller is still there; a second one, or no answer from the agent, and the platform hangs up and says so in the trace. Only caller words reset it, not line noise. Models that can't take a note mid-call get one hang-up at twice the limit. The direct GPT-Live engine takes notes; see [Models](models.md) for its timers.
- **Arguments are checked before a webhook sees them.** Names not in `parameters` are dropped, `null`, `undefined` and empty text count as absent, and so do `none`, `n/a` and `unknown` in optional fields; in a required field those can be real answers, and an `enum` choice is always real. Text over 4000 characters is cut, with a warning in the log. Numbers, whole numbers (exact at any size) and true/false values are converted when unambiguous (`"1,200"` to `1200`, `"yes"` to `true`; `"1,5"` and `"1_000"` are refused, not read as 15 and 1000); enum values match regardless of case; a true/false or an object sent to a text field arrives as text (`"true"`, JSON). Anything else, such as `"313-555-1234"` for a number, or a missing `required` value, is refused with a short error the agent can act on ("Not saved. missing: street. Ask the caller, then try again.") and your webhook is not called. A tool that declares no `parameters` gets its arguments as sent. Spelled fields (`spelled: true`) are joined letter by letter, keeping house and unit numbers as given.
- **Secrets stay out of files.** Use `${ENV_VAR}` in URLs and headers; values are read at call time.

```yaml
tools:
  - name: log_callback
    description: Save a callback request for the owner.
    url: https://hooks.example.com/callbacks
    secret_env: CALLCTL_HOOK_SECRET
    parameters:
      name: {type: string}
      phone: {type: string}
    required: [name, phone]
mcp:
  - url: https://mcp.example.com/mcp
    headers: {Authorization: "Bearer ${EXAMPLE_MCP_TOKEN}"}
```

```bash
uv run callctl tools stub            # local receiver that records every webhook call
uv run callctl calls tools           # what the agent called on the last call
```

## Booking into a schedule

A booking agent is only as good as the calendar it books against. `callctl fieldservice serve` runs a local scheduling system that behaves like a field-service platform's API, so agents are tested against real constraints instead of a receiver that always says yes:

- **Open hours in the business's time zone.** Closed days have no windows; windows that already started today are not offered.
- **Arrival windows with limited technicians.** A full window returns `409 window_full` with the open windows that day.
- **Bad requests fail like production.** Past dates, dates too far out, unknown job types, missing fields and times that are not a window return `422` with the reason.
- **Existing bookings.** `seed` in `business.yaml` fills windows before the first call, counted in open days so tests hold on any weekday.

The business lives next to the agent in `business.yaml`. The example `hvac-desk` agent books service visits with two tools, `check_availability` and `book_appointment`:

```bash
uv run callctl fieldservice serve hvac-desk --reset   # for browser or phone calls: http://127.0.0.1:8788
uv run callctl test hvac-desk                         # simulated callers, each with a fresh calendar
uv run callctl fieldservice bookings hvac-desk        # what got booked
```

`callctl test` starts its own copy for each scenario, seeded fresh, so no result depends on what an earlier scenario booked (stop `fieldservice serve` first; they share the port). A server left running re-seeds itself on the first request of a new day, and `POST /reset` re-seeds on demand.

Scenario expectations can use relative dates, resolved in the business's time zone: `{date:+1}`, `{date:next-open}` and `{date:tue}` (the first Tuesday after today, never today). Add `ok: true` to require that the booking succeeded, not just that the agent tried.
