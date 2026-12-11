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
