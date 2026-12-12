# Privacy and data

- **Redacted before the write:** card numbers (checked with the Luhn checksum, so order numbers stay readable) and US Social Security numbers, in transcripts and tool-call records. An SSN is caught in its usual shape (`123-45-6789`, `123 45 6789`, `123.45.6789`), and as any nine digits once the turn, or one of the three before it, mentions a social or SSN, so the answer and the agent's readback are both caught. A tool field named for what it holds (`ssn`, `card_number`) is redacted by its name. Tools still receive what the caller said.
- **Redacted on request:** phone numbers and email addresses, per agent.
- **What redaction can't see:** a number spelled out in words, or read out across several turns. When an SSN is being discussed, other nine-digit numbers in that turn are redacted too. It narrows what is kept; retention is the backstop.
- **Logs:** callctl logs at INFO, which leaves out transcripts and tool arguments; tracebacks don't print variable values, and the reason the agent gives for ending a call is redacted. `CALLCTL_LOG_LEVEL=DEBUG` prints raw caller speech to stderr; don't run it in production.
- **Retention:** `callctl calls purge` deletes calls past each agent's `retain_days` (or `--older-than N`), with their transcripts, tool calls, usage and latency. A call whose process died before it ended is purged too, once it is older than any call can last. SQLite's `secure_delete` is on, so purged text is overwritten inside the database file. The delete's rollback journal (`callctl.db-journal`) is a separate file that SQLite removes without overwriting, so purged text can remain in free disk space, as can backups and whatever the disk keeps. Full-disk encryption covers those.
- **Not covered by purge:**
  - campaign contact lists and their progress (`campaign_contacts`)
  - the do-not-call list, kept on purpose so an opt-out is honored
  - the local scheduling system's bookings (`.callctl/fieldservice/`), which hold the name, address and phone a caller gave
  - the stub receiver's log (`.callctl/stub.jsonl`), which holds raw tool arguments
  - `callctl test` reports (`.callctl/tests`), which hold simulated calls only
- **Keys:** read from the environment at call time, never written to files or printed. `doctor` and `providers` show only set or missing.

```yaml
privacy:
  redact: [phone, email]
  retain_days: 30
```

See [SECURITY.md](../SECURITY.md) for the full list of controls and how to report a problem.
