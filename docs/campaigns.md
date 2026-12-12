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
- **Spending limit.** A call starts only if the spend so far, plus `call_reserve_usd` for every call on the line (this one included, from any run), stays within `max_usd`. Set the reserve to what your longest call costs; a call that runs past it can still go over.
- **Resumable.** Progress lives in the call database. Stop it, crash it, run `start` again: an attempt cut off mid-call still counts, and the contact is called again only once its lease has run out. The lease outlasts the longest call, so a restart, or a second `start` against the same database, doesn't call someone who may still be on the line. Only the run holding a contact's lease can record its result. A contact with no attempts left is marked failed instead of called again.
- **Errors are shown, not lost.** If a call's result can't be recorded, the contact is marked failed rather than retried (the call may have happened), an answered call is charged its reserve, and the run reports how many. If even that can't be written, the run stops with the error once the calls on the line have finished, and that contact is treated like a call cut off mid-way.
- **Outcomes.** With `outcome:` set on the agent, a call that produced it is counted as converted.
- **Numbers without a country code must be US numbers.** A 7-digit local number is rejected, never turned into a valid-looking international one. A test caught that.

Logs show numbers masked (`+1313***0100`). Call only people who agreed to be called.
