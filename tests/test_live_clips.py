"""Closing clips rendered in the agent's own voice, against the fake Live API.

A clip is kept only when the session's transcript matches the line word for word, it is
cached under a hash of model, voice and line, and a run with everything cached opens no
session at all, so it costs nothing.
"""

import array
import asyncio
import base64
import re
import wave

import pytest
from fake_live import FakeLive

from callctl.live import clips, protocol
from callctl.live.clips import Renderer, clip_rel, exact, trim, ulaw_to_pcm24k
from callctl.live.session import LiveSession
from callctl.spec import CLIP_RATE, Agent, AgentSpec, SpecError

OUTCOME_LINE = "You're all set for Friday. Thanks for calling, goodbye."
FALLBACK_LINE = "Thanks for calling. Goodbye."
LOUD = bytes([0x00, 0x80]) * 800  # 0.2 s of loud mu-law at 8 kHz
MODEL = protocol.DEFAULT_MODEL


@pytest.fixture(autouse=True)
def fast_clock(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    monkeypatch.setattr(clips, "LINE_WAIT", 1.0)
    monkeypatch.setattr(clips, "LINE_QUIET", 0.1)
    monkeypatch.setattr(clips, "FIXTURE_MARGIN", 0.5)
    monkeypatch.setattr(clips, "SETTLE_GAP", 0.2)
    monkeypatch.setattr(clips, "CLOSE_ALLOW", 0.5)


def make_agent(tmp_path, voice="cedar", **closing) -> Agent:
    spec = AgentSpec.model_validate(
        {
            "name": "desk",
            "greeting": "Thanks for calling.",
            "mode": "realtime",
            "realtime": {"provider": "openai-live", "engine": "direct", "voice": voice},
            "tools": [
                {
                    "name": "book_visit",
                    "description": "Book the visit.",
                    "url": "http://127.0.0.1:1/hooks/book_visit",
                    "parameters": {"day": {"type": "string"}},
                }
            ],
            "outcome": {"tool": "book_visit", "name": "booked visit"},
            "end_call": {
                "closing": {"outcome": OUTCOME_LINE, "fallback": FALLBACK_LINE, **closing}
            },
        }
    )
    return Agent(spec=spec, path=tmp_path, prompt_text="You answer the phone.")


def reader(
    misreads: dict[str, list[str]] | None = None,
    fixture: str = "played",
    tail: bytes = b"",
    mute: bool = False,
):
    """A Live server that speaks each line it is cued with, misreading it first as many
    times as `misreads` says, and answers a fixture as `fixture` says. `tail` is audio a
    misread sends late, after the renderer's quiet window; `mute` sends words, no audio."""
    misreads = {k: list(v) for k, v in (misreads or {}).items()}

    async def late(fake):
        await asyncio.sleep(0.15)  # past LINE_QUIET (0.1), inside SETTLE_GAP (0.2)
        await fake.emit(
            {"type": "session.output_audio.delta", "delta": base64.b64encode(tail).decode()}
        )

    async def script(event, fake):
        kind = event["type"]
        if kind == "session.instructions.append":
            line = re.search(r"<say>(.*)</say>", event["content"]).group(1)
            misread = bool(misreads.get(line))
            heard = misreads[line].pop(0) if misread else line
            if misread and tail:
                asyncio.create_task(late(fake))
            for chunk in () if mute else (LOUD[:800], LOUD[800:]):
                await fake.emit(
                    {
                        "type": "session.output_audio.delta",
                        "delta": base64.b64encode(chunk).decode(),
                    }
                )
            await fake.emit({"type": "session.output_transcript.delta", "delta": heard})
        elif kind == "session.output_audio.fixture.play":
            eid = event["event_id"]
            if fixture == "foreign":  # events for some other clip must not count
                for k in ("playing", "played"):
                    await fake.emit(
                        {
                            "type": f"session.output_audio.fixture.{k}",
                            "client_event_id": "fx_other",
                        }
                    )
                return
            if fixture == "rejected":
                await fake.emit(
                    {"type": "error", "error": {"code": "invalid_audio", "client_event_id": eid}}
                )
                return
            await fake.emit(
                {"type": "session.output_audio.fixture.playing", "client_event_id": eid}
            )
            if fixture == "played":
                await fake.emit(
                    {"type": "session.output_audio.fixture.played", "client_event_id": eid}
                )

    return script


async def run(agent, fake, **kw):
    return await Renderer(agent, MODEL, session=LiveSession(url=fake.url)).render(**kw)


def wav_shape(path):
    with wave.open(str(path), "rb") as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


# --- rendering --------------------------------------------------------------------------


async def test_each_line_is_rendered_in_the_agents_voice_and_cached(tmp_path):
    agent = make_agent(tmp_path)
    async with FakeLive(script=reader(), seconds=9) as fake:
        report = await run(agent, fake)
    start = fake.of("session.start")[0]["session"]
    assert start["model"] == MODEL
    assert start["audio"]["output"]["voice"] == "cedar"  # the voice the calls use
    assert [(r.name, r.status, r.tries) for r in report.lines] == [
        ("outcome", "rendered", 1),
        ("fallback", "rendered", 1),
    ]
    for r in report.lines:
        assert r.path == clip_rel(MODEL, "cedar", r.line)
        channels, width, rate, frames = wav_shape(tmp_path / r.path)
        assert (channels, width, rate) == (1, 2, CLIP_RATE)
        assert frames > 0
    assert report.seconds == 9  # billable seconds, from session.closed
    assert fake.of("session.input_audio.append")  # the session hears a quiet line


async def test_a_run_with_every_line_cached_opens_no_session(tmp_path):
    agent = make_agent(tmp_path)
    async with FakeLive(script=reader()) as fake:
        await run(agent, fake)
    async with FakeLive(script=reader()) as fake:
        report = await run(agent, fake)
        assert not fake.connected.is_set()  # no session, so no cost
    assert [r.status for r in report.lines] == ["cached", "cached"]
    assert report.seconds is None


async def test_force_renders_again(tmp_path):
    agent = make_agent(tmp_path)
    async with FakeLive(script=reader()) as fake:
        await run(agent, fake)
    async with FakeLive(script=reader()) as fake:
        report = await run(agent, fake, force=True, check_fixture=False)
    assert [r.status for r in report.lines] == ["rendered", "rendered"]


async def test_a_misread_line_is_tried_again_and_only_the_exact_reading_is_kept(tmp_path):
    agent = make_agent(tmp_path)
    misread = "Thanks so much for calling. Goodbye."
    async with FakeLive(script=reader({FALLBACK_LINE: [misread]})) as fake:
        report = await run(agent, fake)
    fallback = report.lines[1]
    assert (fallback.status, fallback.tries, fallback.heard) == ("rendered", 2, [misread])


async def test_a_line_never_read_exactly_fails_and_writes_nothing(tmp_path):
    agent = make_agent(tmp_path)
    wrong = ["Thanks for calling.", "Goodbye, thanks.", "Thanks for calling, bye."]
    async with FakeLive(script=reader({FALLBACK_LINE: wrong})) as fake:
        report = await run(agent, fake)
    fallback = report.lines[1]
    assert (fallback.status, fallback.tries) == ("failed", clips.RENDER_TRIES)
    assert fallback.heard == wrong
    assert fallback.why == "the words did not match the line"
    assert not (tmp_path / fallback.path).exists()
    assert report.lines[0].status == "rendered"  # one bad line does not sink the other


async def test_the_session_never_runs_past_its_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(clips, "SESSION_CAP", 1.6)  # minus CLOSE_ALLOW (0.5): one 1 s try fits
    agent = make_agent(tmp_path)
    async with FakeLive(script=reader({OUTCOME_LINE: ["no"] * 3})) as fake:
        report = await run(agent, fake)
    outcome, fallback = report.lines
    assert outcome.status == fallback.status == "failed"
    assert (outcome.tries, fallback.tries) == (1, 0)
    assert "session cap" in outcome.why and "session cap" in fallback.why
    assert fake.of("session.close")


def test_lines_with_a_clip_of_their_own_are_not_rendered(tmp_path):
    agent = make_agent(tmp_path, outcome_audio="own.wav")
    assert clips.lines_to_render(agent) == {"fallback": FALLBACK_LINE}


def test_editing_a_line_or_voice_changes_the_cache_key():
    base = clip_rel(MODEL, "cedar", FALLBACK_LINE)
    assert clip_rel(MODEL, "cedar", FALLBACK_LINE + " ") != base
    assert clip_rel(MODEL, "marin", FALLBACK_LINE) != base
    assert clip_rel(MODEL + "-other", "cedar", FALLBACK_LINE) != base


# --- the playback check -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expect"),
    [
        ("played", {"accepted": True, "played": True, "error": None}),
        ("foreign", {"accepted": False, "played": False, "error": None}),
        ("playing", {"accepted": True, "played": False, "error": None}),
        ("rejected", {"accepted": False, "played": False, "error": "invalid_audio"}),
    ],
)
async def test_the_playback_check_reports_what_the_api_did(tmp_path, answer, expect):
    agent = make_agent(tmp_path)
    async with FakeLive(script=reader(fixture=answer)) as fake:
        report = await run(agent, fake)
    play = fake.of("session.output_audio.fixture.play")
    assert len(play) == 1
    pcm = base64.b64decode(play[0]["audio"])
    assert pcm == clips.load_clip(tmp_path, report.lines[0].path)  # the rendered clip
    assert {k: report.fixture[k] for k in expect} == expect
    assert report.fixture["audio_during_playback_secs"] == 0  # the fake sends none back


async def test_no_playback_check_when_asked_not_to(tmp_path):
    async with FakeLive(script=reader()) as fake:
        report = await run(make_agent(tmp_path), fake, check_fixture=False)
    assert not fake.of("session.output_audio.fixture.play")
    assert report.fixture is None


# --- audio ------------------------------------------------------------------------------


def test_mulaw_silence_converts_to_silence_at_three_times_the_rate():
    pcm = ulaw_to_pcm24k(b"\xff" * 80)
    assert len(pcm) == 80 * 3 * 2
    assert set(pcm) == {0}


def test_trim_cuts_silence_around_speech_and_keeps_a_short_pad():
    quiet = b"\x00\x00" * CLIP_RATE  # one second of silence each side
    speech = ulaw_to_pcm24k(LOUD)
    trimmed = trim(quiet + speech + quiet)
    pad = int(0.1 * CLIP_RATE) * 2
    assert abs(len(trimmed) - (len(speech) + 2 * pad)) <= 8
    assert trim(quiet) == b""


def test_exact_means_the_same_words_in_order():
    assert exact(FALLBACK_LINE, "thanks for calling goodbye")
    assert not exact(FALLBACK_LINE, "Goodbye. Thanks for calling.")
    assert not exact(FALLBACK_LINE, "Thanks for calling. Goodbye. Have a nice day.")
    assert not exact(FALLBACK_LINE, "")


async def test_render_stops_cleanly_if_the_session_cannot_start(tmp_path):
    from callctl.live.session import LiveError

    async with FakeLive(start_error={"code": "invalid_voice"}) as fake:
        with pytest.raises(LiveError):
            await run(make_agent(tmp_path, voice="nope"), fake)
    assert not list(tmp_path.glob("clips/*"))


# --- the command ------------------------------------------------------------------------


def write_agent(root, closing: dict) -> None:
    import yaml

    folder = root / "agents" / "desk"
    folder.mkdir(parents=True)
    spec = make_agent(folder).spec.model_dump(mode="json", exclude_none=True)
    spec["end_call"]["closing"] = closing
    (folder / "agent.yaml").write_text(yaml.safe_dump(spec))
    (folder / "prompt.md").write_text("You answer the phone.")


def test_the_command_reports_cached_clips_without_opening_a_session(tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from callctl.cli import app
    from callctl.live import protocol

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(protocol, "LIVE_URL", "ws://127.0.0.1:1")  # any session would fail
    write_agent(tmp_path, {"outcome": OUTCOME_LINE})
    folder = tmp_path / "agents" / "desk"
    clips.write_wav(folder / clip_rel(MODEL, "cedar", OUTCOME_LINE), b"\x10\x00" * 2400)
    result = CliRunner().invoke(app, ["agents", "clips", "desk", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert [(r["name"], r["status"]) for r in data["lines"]] == [("outcome", "cached")]
    assert data["seconds"] is None and data["usd"] is None


def test_the_command_refuses_an_agent_with_no_lines_to_render(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from callctl.cli import app

    monkeypatch.chdir(tmp_path)
    write_agent(tmp_path, {"goodbye": r"\bbye\b"})
    result = CliRunner().invoke(app, ["agents", "clips", "desk"])
    assert result.exit_code == 1
    assert "no closing lines" in result.output


# --- second review ----------------------------------------------------------------------


def test_mulaw_decodes_to_the_g711_values():
    pcm = ulaw_to_pcm24k(bytes([0x00, 0x00, 0x80, 0x80, 0x7F, 0x7F]))
    samples = array.array("h", pcm)
    assert samples[0] == -32124 and samples[6] == 32124 and samples[12] == 0


def test_upsampling_interpolates_between_samples():
    # two 8 kHz samples, 0 then about 3000 (mu-law 0xCF): the 24 kHz ramp climbs in thirds
    pcm = ulaw_to_pcm24k(bytes([0xFF, 0xCF]))
    a, b, c, d = array.array("h", pcm)[:4]
    assert a == 0 and 0 < b < c < d
    assert abs(b - d / 3) <= 1 and abs(c - 2 * d / 3) <= 1


def test_words_match_curly_apostrophes_and_any_script():
    assert exact("You're all set.", "You\u2019re all set.")
    assert exact("Gracias, adi\u00f3s.", "gracias adi\u00f3s")
    assert exact("\u8c22\u8c22\u518d\u89c1", "\u8c22\u8c22\u518d\u89c1\u3002")
    assert not exact("\u8c22\u8c22\u518d\u89c1", "\u8c22\u8c22")


async def test_a_late_tail_from_a_misread_never_lands_in_the_kept_clip(tmp_path):
    tail = b"\x10" * 4000  # distinct audio the misread sends late
    agent = make_agent(tmp_path)
    async with FakeLive(script=reader({FALLBACK_LINE: ["Thanks."]}, tail=tail)) as fake:
        report = await run(agent, fake, check_fixture=False)
    fallback = report.lines[1]
    assert (fallback.status, fallback.tries) == ("rendered", 2)
    kept = clips.load_clip(tmp_path, fallback.path)
    assert len(kept) < len(ulaw_to_pcm24k(LOUD + tail))  # only this try's audio


async def test_words_with_no_audio_are_reported_as_such(tmp_path, monkeypatch):
    monkeypatch.setattr(clips, "LINE_WAIT", 0.3)  # every try waits this out
    async with FakeLive(script=reader(mute=True)) as fake:
        report = await run(make_agent(tmp_path), fake)
    assert {r.why for r in report.lines} == {"no audio came back"}
    assert not list(tmp_path.glob("clips/*.wav"))


def test_a_damaged_rendered_clip_is_skipped_not_fatal(tmp_path):
    rel = clip_rel(MODEL, "cedar", FALLBACK_LINE)
    (tmp_path / "clips").mkdir()
    (tmp_path / rel).write_text("version https://git-lfs.github.com/spec/v1\n")
    assert clips.cached(tmp_path, MODEL, "cedar", FALLBACK_LINE) is None


async def test_a_damaged_rendered_clip_is_rendered_again(tmp_path):
    agent = make_agent(tmp_path)
    rel = clip_rel(MODEL, "cedar", FALLBACK_LINE)
    (tmp_path / "clips").mkdir()
    (tmp_path / rel).write_text("not audio")
    async with FakeLive(script=reader()) as fake:
        report = await run(agent, fake, check_fixture=False)
    assert report.lines[1].status == "rendered"
    assert clips.cached(tmp_path, MODEL, "cedar", FALLBACK_LINE)


def test_a_clip_is_never_written_outside_the_agent_folder(tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "clips").symlink_to(outside)
    with pytest.raises(SpecError):
        clips.write_wav(agent_dir / "clips" / "x.wav", b"\x00\x00", root=agent_dir)
    assert not list(outside.iterdir())


async def test_a_lost_session_is_still_reported_as_opened(tmp_path):
    async def drop_on_cue(event, fake):
        if event["type"] == "session.instructions.append":
            await fake.drop()

    async with FakeLive(script=drop_on_cue) as fake:
        report = await run(make_agent(tmp_path), fake)
    assert report.opened and report.seconds is None
    assert {r.why for r in report.lines} == {"the Live session closed"}


async def test_a_model_that_never_stops_talking_cannot_push_past_the_cap(tmp_path, monkeypatch):
    import time

    monkeypatch.setattr(clips, "SESSION_CAP", 2.6)  # closing (0.5) included
    talking = []

    async def talker(event, fake):
        if event["type"] == "session.instructions.append":
            talking.append(asyncio.create_task(babble(fake)))

    async def babble(fake):
        try:
            for _ in range(200):  # audio every 50 ms, never a quiet spell
                await fake.emit(
                    {"type": "session.output_audio.delta", "delta": base64.b64encode(LOUD).decode()}
                )
                await asyncio.sleep(0.05)
        except Exception:
            pass

    async with FakeLive(script=talker) as fake:
        began = time.monotonic()
        report = await run(make_agent(tmp_path), fake)
        took = time.monotonic() - began
        for t in talking:
            t.cancel()
    assert took <= 2.6 + 0.3  # the cap, closing included, with scheduling slack
    assert all(r.status == "failed" for r in report.lines)
    assert report.lines[0].noisy and "never went quiet" in report.lines[0].why
