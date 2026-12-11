# Privacy and data

- **Never stored:** card numbers (checked with the Luhn checksum, so order numbers stay readable) and US Social Security numbers. They are redacted from transcripts and tool-call records before the write. Tools still receive what the caller said.
- **Redacted on request:** phone numbers and email addresses, per agent.
- **Retention:** `callctl calls purge` deletes calls past each agent's `retain_days` (or `--older-than N`), with their transcripts, tool calls, usage and latency. SQLite's `secure_delete` is on, so purged text is overwritten, not left in free pages of the file. A test checks the bytes.
- **Keys:** read from the environment at call time, never written to files or printed. `doctor` and `providers` show only set or missing.

```yaml
privacy:
  redact: [phone, email]
  retain_days: 30
```

See [SECURITY.md](../SECURITY.md) for the full list of controls and how to report a problem.
