"""Model test for the Live call watch: random calls, checked against the rules the watch promises.

The example tests in test_live_watch.py cover the cases someone thought of. This file drives
`CallWatch` through 2,000 seeded random calls (agent audio, caller words, tools running, a
code-owned closing, stop, time passing) while an observer keeps its own clocks from the same
events. After every look it checks that nothing happened that should not have, or too early;
at the end of each call it lets the call go quiet and checks that what was due did happen, in
time. A failure names the seed and the last events.
"""

import random

from callctl.live.watch import NEVER_SPOKE, STALL_SECS, TICK, WAITING, CallWatch
from callctl.spec import WRAP_UP, Agent, AgentSpec, quiet_note
from callctl.store import CHECK_IN

SEEDS = range(2000)
GREETING = "(greet)"
SAY = "session.instructions.append"
STALL_NOTE = f"{CHECK_IN} agent silent"
QUIET_NOTE = f"{CHECK_IN} caller quiet"


def make_agent(tmp_path, silence: int, cap: int) -> Agent:
    spec = AgentSpec(
        name="desk",
        greeting="Thanks for calling.",
        mode="realtime",
        realtime={"provider": "openai-live", "engine": "direct"},
        end_call={"max_duration_secs": cap, "silence_secs": silence},
    )
    return Agent(spec=spec, path=tmp_path, prompt_text="Be brief.", runs_direct=True)


class Model:
    """The watch on a fake clock, plus an observer that knows only what happened on the line."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.silence = agent.spec.end_call.silence_secs
        self.now = 0.0
        self.busy = False
        self.closing = False
        self.sent: list[tuple[float, dict]] = []
        self.notes: list[tuple[float, str]] = []
        self.ended: list[tuple[float, str]] = []
        self.log: list[str] = []
        # The observer's clocks: when each timer last had a reason to restart.
        self.spoke = False
        self.owed = True  # the agent owes a reply (from the start, and after caller words)
        self.stall_from = 0.0  # start, owed words once the agent has spoken, a nudge, busy
        self.quiet_from = 0.0  # caller words, agent audio, a check-in, busy
        self.nudged = False  # the stall nudge for the current reply is spent
        self.checked = False  # a check-in went out and no caller words came since
        self.stopped = False
        self.during_send = None  # something that happens on the line while a note goes out

        async def send(event):
            self.sent.append((self.now, event))
            # Only the wrap-up note: it goes out before the look decides anything else, so what
            # happens during it is what the rest of the look sees.
            if self.during_send is not None and event.get("content") == WRAP_UP:
                act, self.during_send = self.during_send, None
                act()

        self.watch = CallWatch(
            agent,
            send=send,
            record=lambda n: self.notes.append((self.now, n)),
            end=lambda why: self.ended.append((self.now, why)),
            busy=lambda: self.busy,
            closing=lambda: self.closing,
            greeting=GREETING,
            clock=lambda: self.now,
        )

    def where(self) -> str:
        return f"at t={self.now}: " + " ".join(self.log[-12:])

    # --- events on the line ------------------------------------------------------------------

    def agent_audio(self) -> None:
        self.log.append("agent")
        self.spoke, self.owed, self.nudged = True, False, False
        self.quiet_from = self.now
        self.watch.on_agent_audio()

    def caller_words(self, owes: bool) -> None:
        self.log.append("words" if owes else "ack")
        self.quiet_from = self.now
        self.checked = False
        if owes:
            self.owed = True
            if self.spoke:  # before the agent's first words the stall clock runs from the start
                self.stall_from = self.now
        self.watch.on_caller_words(owes_reply=owes)

    def stop(self) -> None:
        self.log.append("stop")
        self.stopped = True
        self.watch.stop()

    # --- one look ----------------------------------------------------------------------------

    async def look(self) -> None:
        sent, notes, ended = len(self.sent), len(self.notes), len(self.ended)
        was_done = bool(self.ended) or self.stopped
        wraps_before = self._wraps()
        await self.watch.step()
        new_sent, new_notes, new_end = self.sent[sent:], self.notes[notes:], self.ended[ended:]
        w = self.where()
        if was_done:
            assert not new_sent and not new_end, f"acted after the call ended {w}"
            return
        assert len(new_sent) + len(new_end) <= 1, (
            f"one look did {len(new_sent)} sends and {len(new_end)} ends {w}"
        )
        self._check_wrap(w)
        wrapped_now = self._wraps() > wraps_before
        if self.stopped:  # stopped while the wrap-up note went out: nothing more
            assert not new_notes and not new_end, f"acted after a stop mid-send {w}"
            return
        acted = bool(new_notes or new_end)
        for _, event in new_sent:
            if event.get("content") != WRAP_UP:
                assert len(new_notes) == 1, f"sent {event['content']!r} with no note recorded {w}"
        for _, note in new_notes:
            assert len(new_sent) == 1 and new_sent[0][1]["type"] == SAY, f"note, no send {w}"
            said = new_sent[0][1]["content"]
            if note.startswith(STALL_NOTE):
                assert self.owed, f"stall nudge with no reply owed {w}"
                assert not self.nudged, f"second stall nudge for one reply {w}"
                assert self.now - self.stall_from >= STALL_SECS, f"stall nudge too early {w}"
                assert said == (WAITING if self.spoke else GREETING), f"wrong nudge {said!r} {w}"
                self.stall_from, self.nudged = self.now, True
            elif note.startswith(QUIET_NOTE):
                if self.owed and self.spoke and self.nudged:  # handed over on this same look
                    assert self.now - self.stall_from >= STALL_SECS, f"hand-over too early {w}"
                    self.owed = False
                assert self.silence, f"check-in with the quiet timer off {w}"
                assert not self.owed, f"check-in while a reply is owed {w}"
                assert not self.checked, f"second check-in with no caller words {w}"
                assert self.now - self.quiet_from >= self.silence, f"check-in too early {w}"
                assert said == quiet_note(self.agent, self.silence), f"wrong check-in {w}"
                self.quiet_from, self.checked = self.now, True
        if new_end:
            why = new_end[0][1]
            assert not self.busy, f"ended while busy: {why} {w}"
            assert not self.closing, f"ended during a code-owned closing: {why} {w}"
            if why == NEVER_SPOKE:
                assert not self.spoke, f"hung up an agent that has spoken {w}"
                assert self.nudged, f"hung up with no nudge first {w}"
                assert self.now - self.stall_from >= STALL_SECS, f"hung up too early {w}"
            else:
                assert self.checked, f"quiet end with no check-in since the caller spoke {w}"
                assert self.now - self.quiet_from >= self.silence, f"quiet end too early {w}"
            return
        if self.closing:  # a closing owns the end: the timers neither run out nor restart
            return
        if self.busy:  # something is working: the timers hold
            self.quiet_from = self.now
            if self.owed:
                self.stall_from = self.now
            return
        if acted or wrapped_now:  # one thing per look; anything else due waits a look
            return
        # Nothing happened on this look: nothing may be overdue.
        if self.owed and self.now - self.stall_from >= STALL_SECS:
            assert self.spoke and self.nudged, f"stall overdue {w}"
            self.owed = False  # nudged once already: silently handed to the quiet timer
            return
        if not self.owed and self.silence and self.now - self.quiet_from >= self.silence:
            raise AssertionError(f"quiet timer overdue {w}")

    def _wraps(self) -> int:
        wraps = [e for _, e in self.sent if e.get("content") == WRAP_UP]
        assert all(e["type"] != SAY for e in wraps), f"wrap-up sent as speech {self.where()}"
        return len(wraps)

    def _check_wrap(self, w: str) -> None:
        wraps = [t for t, e in self.sent if e.get("content") == WRAP_UP]
        at = self.agent.wrap_up_at
        assert len(wraps) <= 1, f"wrap-up sent twice {w}"
        if at is None:
            assert not wraps, f"wrap-up with a cap too short for one {w}"
        elif wraps:
            assert wraps[0] >= at, f"wrap-up too early {w}"
        else:
            assert self.now < at, f"wrap-up missing at {at} s {w}"

    async def wait(self, secs: float) -> None:
        end_at = self.now + secs
        self.log.append(f"wait{secs:g}")
        while self.now < end_at:
            self.now = min(end_at, self.now + TICK)
            await self.look()

    async def settle(self) -> None:
        """Nothing more happens on the line: whatever the timers owe must now come, in time."""
        if self.ended or self.stopped:
            await self.wait(5)  # and nothing at all after the end
            return
        self.busy = self.closing = False
        self.log.append("settle")
        start, spoke = self.now, self.spoke
        await self.wait(2 * STALL_SECS + 2 * self.silence + 4 * TICK)
        w = self.where()
        if not spoke:
            assert self.ended and self.ended[0][1] == NEVER_SPOKE, f"dead session left open {w}"
            assert self.ended[0][0] <= start + 2 * STALL_SECS + 2 * TICK, f"hung up late {w}"
        elif self.silence:
            assert self.ended, f"quiet caller never ended the call {w}"
        else:
            assert not self.ended, f"no timer should end this call {w}"


async def run_call(seed: int, tmp_path) -> Model:
    rnd = random.Random(seed)
    silence = rnd.choice([0, 5, 10, 30])
    cap = rnd.choice([60, 120, 180, 600])
    m = Model(make_agent(tmp_path, silence, cap))
    for _ in range(rnd.randint(5, 40)):
        if m.ended or m.stopped:
            break
        kind = rnd.choices(
            ["wait", "agent", "words", "ack", "busy", "blip", "closing", "stop", "midsend"],
            [6, 2, 2, 1, 1, 1, 1, 0.2, 0.5],
        )[0]
        if kind == "wait":
            dt = rnd.choice([TICK, 1, 3, STALL_SECS - TICK, STALL_SECS, 12, silence or 7, 45])
            wrap = m.agent.wrap_up_at
            if wrap is not None and m.now < wrap and rnd.random() < 0.3:
                dt = max(TICK, wrap - m.now + rnd.choice([-TICK, 0, TICK]))  # the wrap-up tick
            await m.wait(dt)
        elif kind == "agent":
            m.agent_audio()
        elif kind in ("words", "ack"):
            m.caller_words(owes=kind == "words")
        elif kind == "busy":
            m.busy = not m.busy
            m.log.append(f"busy={m.busy}")
        elif kind == "blip":  # a tool seen working for one look only
            m.log.append("blip")
            m.busy = True
            await m.wait(TICK)
            m.busy = False
        elif kind == "closing":
            m.closing = not m.closing
            m.log.append(f"closing={m.closing}")
        elif kind == "midsend":  # while the wrap-up note goes out, something else happens
            act = rnd.choice(["stop", "closing", "words", "ack"])
            m.log.append(f"midsend={act}")
            m.during_send = {
                "stop": m.stop,
                "closing": lambda: setattr(m, "closing", True),
                "words": lambda: m.caller_words(owes=True),
                "ack": lambda: m.caller_words(owes=False),
            }[act]
        else:
            m.stop()
    m.during_send = None
    await m.settle()
    return m


async def test_random_calls_keep_the_watch_promises(tmp_path):
    for seed in SEEDS:
        try:
            await run_call(seed, tmp_path)
        except AssertionError as e:
            raise AssertionError(f"seed {seed}: {e}") from None


async def test_a_silent_session_ends_even_if_the_caller_keeps_saying_hello(tmp_path):
    """An agent that never speaks is hung up two stall windows after the start, however often
    the caller talks (watch.py: "Hello?" must not keep a dead session alive)."""
    for seed in range(300):
        rnd = random.Random(seed)
        m = Model(make_agent(tmp_path, 30, 600))
        while m.now < 2 * STALL_SECS and not m.ended:
            if rnd.random() < 0.2:
                m.caller_words(owes=rnd.random() < 0.7)
            m.now += TICK
            await m.look()
        assert m.ended and m.ended[0][1] == NEVER_SPOKE, f"seed {seed}: still open at t={m.now}"


async def test_every_timer_due_on_the_wrap_up_tick_keeps_the_promises(tmp_path):
    """Random calls rarely land a timer on the exact wrap-up tick, so line each one up with it:
    the stall nudge, the never-spoke hang-up, the check-in and the quiet end, one tick early,
    on time and one tick late. The observer's checks run on every look."""

    async def talk(m: Model, until: float) -> None:  # a normal conversation
        while m.now < until:
            await m.wait(min(5, until - m.now))
            m.caller_words(owes=False)
            m.agent_audio()

    for shift in (-TICK, 0, TICK):
        # cap 300: the wrap-up note is due at 240 s
        m = Model(make_agent(tmp_path, 0, 300))  # stall nudge due at 240
        await talk(m, 232 + shift)
        m.caller_words(owes=True)
        await m.settle()

        m = Model(make_agent(tmp_path, 10, 300))  # check-in due at 240
        await talk(m, 230 + shift)
        await m.settle()

        m = Model(make_agent(tmp_path, 10, 300))  # quiet end due at 240
        await talk(m, 220 + shift)
        await m.settle()

        m = Model(make_agent(tmp_path, 0, 300))  # a tool seen only on the wrap-up look
        await talk(m, 236)
        m.caller_words(owes=True)
        await m.wait(4 + shift - TICK)
        m.busy = True
        await m.wait(TICK)  # the wrap-up look: the tool must still hold the stall clock
        m.busy = False
        await m.settle()

        # cap 121: the wrap-up note is due at 61 s; a tool holds the stall clock until 45 s,
        # so the greeting nudge comes at 53 s and the never-spoke hang-up falls due at 61 s.
        m = Model(make_agent(tmp_path, 30, 121))
        m.busy = True
        await m.wait(45 + shift)
        m.busy = False
        await m.settle()
        assert m.ended and m.ended[0][1] == NEVER_SPOKE, f"shift {shift}: {m.where()}"
