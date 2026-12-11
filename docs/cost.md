# Cost per hour

Every call records its token and minute usage. callctl prices it from `pricing.yaml` (list prices, each with its source and the date it was checked) and reports the hourly rate.

```bash
uv run callctl calls cost      # one call: line items, total, per hour
uv run callctl cost            # per hour across recent calls, by agent and model
```

Prices come from `pricing.yaml`, dated, with a source for each. Provider prices change, so the numbers are always computed fresh from your own calls.

Carrier minutes are rounded up per call, so short calls carry a higher per-minute phone cost. Longer calls can cost more per hour on token-billed models, because each reply re-reads the conversation so far. Run `callctl cost` on your own calls for your real number.
