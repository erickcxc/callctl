# Security

## Reporting

Please report security problems privately through GitHub's "Report a vulnerability" on this repository, not in a public issue. Expect a reply within a few days.

## Controls

callctl is a tool you run on your own machine or server. It is not a hosted service and holds no certification; the controls below are what the code does, each covered by tests.

| Area | Control |
|---|---|
| Inbound webhooks | Twilio requests to `/twilio/voice` and `/twilio/status` must carry a valid `X-Twilio-Signature`; others get 403. |
| Browser calls | They have no login. Without a public URL (`agents talk`) they answer only requests addressed to localhost, so a tunnel or proxy pointed at the port gets nothing. With a public URL they're off unless `--browser` is passed. callctl won't open a tunnel onto a port that's already in use. |
| Media streams | Each call's audio stream needs a one-time token minted for that call SID, compared in constant time. |
| Outbound webhooks | Tool calls can be signed (HMAC-SHA256 over timestamp and body) so receivers can reject forgeries and replays. |
| Secrets | Read from the environment at call time. Never written to agent files, logs or the call database. `doctor` shows set or missing only. |
| Sensitive data | Card numbers (Luhn-checked) and US SSNs, written as digits, are redacted from transcripts and tool calls before the write. Phone and email redaction per agent. Limits in [docs/privacy.md](docs/privacy.md). |
| Retention | `callctl calls purge` deletes old calls and all their records, including calls cut off by a crash. SQLite `secure_delete` overwrites the removed data inside the database file; see [docs/privacy.md](docs/privacy.md) for what it doesn't reach. |
| Outbound calling | Calling hours enforced in each contact's time zone, inside 08:00-21:00. Shared do-not-call list. Per-campaign spending limit, with a reserve held for every call on the line. |
| Logs | INFO by default, which keeps transcripts and tool arguments out; tracebacks don't print variable values. Campaign logs mask phone numbers. |
| Container | Runs as a non-root user. `.env` is excluded from the image. |
| Spend | Paid test runs print an estimate and ask first; CI never places a paid call. |

## Your responsibilities

- Keep `.env` and the `.callctl/` folder (the call database) off shared drives and out of git; both are in `.gitignore`.
- Put `agents serve` behind HTTPS (a tunnel or a reverse proxy). Twilio signatures are checked against the public URL you give it.
- Get consent before calling anyone, and follow the calling rules where you and they are.
- Encrypt the disk the call database lives on if your calls carry data you must protect at rest.
