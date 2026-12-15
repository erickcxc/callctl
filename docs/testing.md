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
- **Who ended the call, honestly.** Only a successful `end_call`, or a code-owned closing (`end_call.closing`, shown as `closing`), counts as the agent hanging up; how the closing went (spoken, cued but not read, never started) is in the trace. The platform's silence limit or call cap shows as `platform`, an engine failure as `error`, the simulated caller as `caller`, and a call the simulator gave up on as `nobody`. A safety net catching a call is never scored as the agent doing its job. Set `caller.hangs_up: false` for a caller who says goodbye and waits, and `closed_by_business: true` to require the business side to close the line.
- **Spend is capped.** The estimate prints first, `--max-usd` stops the run, and CI never places a paid call.

The simulated caller's speech is cached, so a rerun mostly pays for the agent itself.

The bugs these tests caught are in the [README](../README.md#what-the-tests-catch).

## Reading a bad call

A failed scenario says what went wrong. The trace says where. `callctl calls trace` prints one call top to bottom: every turn with its time from the start of the call, the agent's reply latency, and every tool call with its arguments, result and duration. Failed tool calls carry the reason, and the summary points at the first one.

```text
$ uv run callctl calls trace last
run 4be1c07d2a90  hvac-desk  sim  completed  30s
    1.0s  agent  Thanks for calling, how can I help?
    4.0s  caller Can someone come tomorrow at nine?
    8.0s  agent  (1.40s) Let me check.
    9.0s  tool   check_availability({"date": "2026-12-12"})  ok 40ms
            -> {"windows": []}
   20.0s  tool   book_appointment({"date": "2026-12-12", "window_start": "09:00"})  FAILED HTTP 409 window_full 500ms
            -> {"error": "HTTP 409", "body": {"error": "window_full", "open_windows": []}}
   22.0s  agent  You're all set for nine.

4 turns, 2 tool calls, 1 failed; first failure at 20.0s: book_appointment HTTP 409 window_full
reply latency avg 1.40s, max 1.40s
```

This example comes from the tests: a booking that failed while the agent told the caller it worked. `--json` prints the same trace as data, for scripts and agents.

Timing: caller turns are stamped when the caller starts speaking. Agent turns are stamped when the agent finishes, and tool calls when they start. So a goodbye can appear just after the `end_call` it came before.

## Rolling out a change behind a flag

A fix to a live agent should be testable side by side with the old behavior, and easy to turn off. Declare the flag in `agent.yaml` with its default:

```yaml
flags:
  short_greeting: false
```

Most fixes are prompt changes, so a flag can switch a section of `prompt.md`. The markers are HTML comments, so the prompt still reads cleanly:

```markdown
<!-- if short_greeting -->
Keep the greeting under five words.
<!-- end -->
<!-- if not short_greeting -->
Greet the caller warmly and give the business name.
<!-- end -->
```

Marker lines and dropped sections are cut out whole, so with every flag at its old setting the model gets the prompt exactly as it was before the flag was added. Code reads a flag with `agent.flag("short_greeting")`. A flag that isn't declared fails when the agent loads, in the prompt or on the command line, so a typo can't silently read as off. Set flags per run without editing the file:

```bash
uv run callctl test my-agent --flag short_greeting=off   # the old behavior
uv run callctl test my-agent --flag short_greeting=on    # the change
uv run callctl calls transcript last                    # the header shows the flags in force
```

`talk`, `call`, `serve` and `test` all take `--flag`. The flags in force are saved on every call record, so results from both sides stay comparable after the fact.
