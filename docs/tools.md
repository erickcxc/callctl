# Tools: connect any app

Agents call your systems mid-call. Every call is recorded with its arguments, result and time.

- **Webhooks.** callctl POSTs `{tool, arguments, run_id, agent, channel}` as JSON to your URL. Set `secret_env` and each request is signed (`X-Callctl-Timestamp`, `X-Callctl-Signature: sha256=` HMAC over `timestamp.body`), so your endpoint can reject forgeries and replays.
- **MCP.** List any MCP server by URL (streamable HTTP) or local command (stdio). Its tools show up for the agent, optionally filtered.
- **Built-ins.** `end_call` lets the agent hang up after its goodbye. `transfer_call` hands the caller to a person on phone calls.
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
uv run callctl fieldservice serve hvac-desk --reset   # http://127.0.0.1:8788, re-seeded from today
uv run callctl test hvac-desk                         # simulated callers book against it
uv run callctl fieldservice bookings hvac-desk        # what got booked
```

Scenario expectations can use relative dates, resolved in the business's time zone: `{date:+1}`, `{date:next-open}` and `{date:tue}`. Add `ok: true` to require that the booking succeeded, not just that the agent tried.
