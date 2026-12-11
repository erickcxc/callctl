# Campaigns

```bash
uv run callctl campaigns new spring-tuneups --agent front-desk
uv run callctl campaigns validate spring-tuneups       # every bad row, with its line number
uv run callctl campaigns start spring-tuneups --dry-run
uv run callctl campaigns start spring-tuneups          # asks before placing real calls
uv run callctl campaigns status spring-tuneups
uv run callctl campaigns pause spring-tuneups
uv run callctl campaigns optout +13135550100           # never called again, by any campaign
```

A campaign is `campaigns/<name>/campaign.yaml` plus `contacts.csv` (a `phone_number` column, an optional `timezone` column). The scheduler checks its rules again before every dial, not only at start:

- **Calling hours in the contact's own time zone.** The window must sit inside 08:00 to 21:00, the federal TCPA limit; `validate` rejects anything wider.
- **Do-not-call is shared.** A number opted out once is skipped by every campaign, including one already running.
- **Busy and no-answer are retried** after `retry_after_minutes`, up to `max_attempts`. Twilio's signed status callback is the source of truth for calls nobody answered.
- **Spend cap.** No new call starts once the campaign has spent `max_usd`.
- **Resumable.** Progress lives in the call database. Stop it, crash it, run `start` again: nobody is called twice for one attempt, and an attempt cut off mid-call still counts.
- **Outcomes.** With `outcome:` set on the agent, a call that produced it is counted as converted.
- **Numbers without a country code must be US numbers.** A 7-digit local number is rejected, never turned into a valid-looking international one. A test caught that.

Logs show numbers masked (`+1313***0100`). Call only people who agreed to be called.
