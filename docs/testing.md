# Testing with simulated callers

```bash
uv run callctl test front-desk            # prints the cost estimate, asks before spending
uv run callctl test front-desk -s burst-pipe-flood --repeat 3 --max-usd 0.50
uv run callctl cost --agent front-desk    # cost per hour and per booked estimate
```

An AI caller phones the agent over the same path a real phone call uses: 8 kHz mu-law audio into the Twilio media-stream endpoint, so names and numbers get misheard the way they do on a real line. No carrier minutes are billed. Each scenario is a YAML file in `agents/<name>/tests/`: who the caller is, what they know, and how they behave (in a panic, pushing for a price, correcting an address).

How a call is graded:

- **What the agent did, checked in code.** The saved record must hold the right name, address and urgency; out-of-scope calls must book nothing. No model involved.
- **What the agent said, checked by a decision model.** Questions such as "in its first reply, did the agent tell the caller to shut off the main water valve?" go to `gemini-decision-1`, which returns a probability for each. A check passes at 0.7 or above. `--grader both` also asks Claude Haiku 5.5, for comparison.
- **Spend is capped.** The estimate prints first, `--max-usd` stops the run, and CI never places a paid call.

The simulated caller's speech is cached, so a rerun mostly pays for the agent itself.

The bugs these tests caught are in the [README](../README.md#what-the-tests-catch).
