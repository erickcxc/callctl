"""callctl command line."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import webbrowser
from importlib import resources
from pathlib import Path
from typing import NoReturn

import typer
from dotenv import load_dotenv

from callctl import __version__, providers
from callctl.spec import NAME_RE, Agent, SpecError, agents_root, list_agents, load_agent
from callctl.store import Store

app = typer.Typer(
    help="An open-source AI call center you run from your terminal.",
    no_args_is_help=True,
    add_completion=False,
)
agents_app = typer.Typer(help="Create, check and talk to agents.", no_args_is_help=True)
calls_app = typer.Typer(help="Read past calls: transcripts and latency.", no_args_is_help=True)
app.add_typer(agents_app, name="agents")
app.add_typer(calls_app, name="calls")
tools_app = typer.Typer(help="Test the tools agents call.", no_args_is_help=True)
app.add_typer(tools_app, name="tools")
fieldservice_app = typer.Typer(
    help="A local field-service scheduling system for booking agents.", no_args_is_help=True
)
app.add_typer(fieldservice_app, name="fieldservice")

PROVIDER_ENV = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "deepgram": "DEEPGRAM_API_KEY",
    "elevenlabs": "ELEVENLABS_API_KEY",
    "cartesia": "CARTESIA_API_KEY",
    "twilio": "TWILIO_AUTH_TOKEN",
    "telnyx": "TELNYX_API_KEY",
    "plivo": "PLIVO_AUTH_TOKEN",
}

JsonOpt = typer.Option(False, "--json", help="Print JSON.")
ScenarioOpt = typer.Option(None, "--scenario", "-s", help="Only these scenarios.")
FlagOpt = typer.Option(
    None, "--flag", help="Set a feature flag for this run: name=on or name=off. Repeatable."
)
StubOutOpt = typer.Option(Path(".callctl/stub.jsonl"), help="Append every request here.")


def _fail(msg: str, code: int = 1) -> NoReturn:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(code)


def _out(data, as_json: bool, text: str) -> None:
    typer.echo(json.dumps(data, indent=2) if as_json else text)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"callctl {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show version and exit."
    ),
) -> None:
    """callctl."""
    load_dotenv(Path.cwd() / ".env")
    # Pipecat logs every transcription and TTS line at DEBUG, unredacted. Stay at INFO
    # unless asked, so raw caller speech doesn't end up in stderr or a service's log.
    from loguru import logger

    logger.remove()
    # diagnose=False: a traceback never prints local variables, so tool arguments stay out.
    level = os.environ.get("CALLCTL_LOG_LEVEL", "INFO").upper()
    logger.add(sys.stderr, level=level, diagnose=False)


@app.command()
def doctor() -> None:
    """Check the local setup. Shows which provider keys are set, never their values."""
    ok = sys.version_info >= (3, 11)
    typer.echo(f"python   {sys.version.split()[0]}  {'ok' if ok else 'needs 3.11+'}")
    for name, env in PROVIDER_ENV.items():
        state = "set" if os.environ.get(env) else "missing"
        typer.echo(f"{name:<9}{env:<22}{state}")
    tunnel = "found" if shutil.which("cloudflared") else "not installed"
    typer.echo(f"tunnel   cloudflared  {tunnel}")
    if not ok:
        raise typer.Exit(1)


@app.command("providers")
def providers_cmd(as_json: bool = JsonOpt) -> None:
    """List every provider an agent can use, and whether it is ready here."""
    rows = [
        {
            "name": p.name,
            "kind": p.kind,
            "env": p.env,
            "status": p.status(),
            "note": p.note,
        }
        for p in providers.all_providers()
    ]
    text = "\n".join(f"{r['kind']:<9}{r['name']:<17}{r['status']:<32}{r['note']}" for r in rows)
    _out(rows, as_json, text)


# ---- agents ----------------------------------------------------------------


@agents_app.command("new")
def agents_new(name: str = typer.Argument(..., help="Agent name, e.g. front-desk.")) -> None:
    """Scaffold an example agent in agents/<name>/."""
    if not NAME_RE.match(name):
        _fail("name must be lowercase letters, digits and dashes")
    dest = agents_root() / name
    if dest.exists():
        _fail(f"{dest} already exists")
    dest.mkdir(parents=True)
    tpl = resources.files("callctl") / "templates"
    (dest / "agent.yaml").write_text((tpl / "agent.yaml").read_text().format(name=name))
    (dest / "prompt.md").write_text((tpl / "prompt.md").read_text())
    typer.echo(f"created {dest}/agent.yaml and prompt.md")
    typer.echo(f"next: callctl agents talk {name}")


@agents_app.command("list")
def agents_list(as_json: bool = JsonOpt) -> None:
    """List agents in ./agents."""
    rows = []
    for path in list_agents():
        try:
            a = load_agent(str(path))
            rows.append({"name": a.spec.name, "mode": a.spec.mode, "ok": True, "error": None})
        except SpecError as e:
            rows.append({"name": path.name, "mode": None, "ok": False, "error": str(e)})
    text = "\n".join(
        f"{r['name']:<24}{r['mode'] or '-':<10}{'ok' if r['ok'] else 'INVALID'}" for r in rows
    )
    _out(rows, as_json, text or "no agents yet: callctl agents new <name>")


@agents_app.command("validate")
def agents_validate(name: str, as_json: bool = JsonOpt) -> None:
    """Check an agent's spec and prompt file."""
    try:
        a = load_agent(name)
    except SpecError as e:
        if as_json:
            typer.echo(json.dumps({"ok": False, "error": str(e)}))
            raise typer.Exit(1) from None
        _fail(str(e))
    from callctl.tools import env_refs

    unset = sorted(v for v in env_refs(a) if not os.environ.get(v))
    tools = [t.name for t in a.spec.tools] + [f"mcp:{m.url or m.command}" for m in a.spec.mcp]
    data = {"ok": True, "name": a.spec.name, "tools": tools, "unset_env": unset}
    text = f"{a.spec.name}: valid"
    if tools:
        text += f"\n  tools: {', '.join(tools)}"
    if unset:
        text += f"\n  not set (needed at call time): {', '.join(unset)}"
    data["timezone"] = a.spec.timezone or a.business_timezone
    if not data["timezone"]:
        text += (
            "\n  no timezone: the agent is told this machine's date and time"
            " (UTC on most servers); set timezone in agent.yaml"
        )
    _out(data, as_json, text)


@agents_app.command("clips")
def agents_clips(
    name: str,
    force: bool = typer.Option(False, "--force", help="Render again even when cached."),
    check: bool = typer.Option(
        True, "--check/--no-check", help="Play one clip back and report how the API took it."
    ),
    as_json: bool = JsonOpt,
) -> None:
    """Render the agent's closing lines as clips in its own voice (OpenAI Live, paid).

    Opens one Live session, at most 60 seconds, only for lines not already cached. A clip
    is kept only when the transcript matches the line word for word."""
    import asyncio

    from callctl.cost import _model_key, load_pricing
    from callctl.live import clips, protocol
    from callctl.live.session import LiveError

    a = _load_ready(name)
    if not clips.lines_to_render(a):
        _fail("no closing lines without a clip of their own; set end_call.closing in agent.yaml")
    model = a.spec.realtime.model or protocol.DEFAULT_MODEL
    try:
        report = asyncio.run(clips.Renderer(a, model).render(force=force, check_fixture=check))
    except LiveError as e:
        _fail(str(e))
    except SpecError as e:
        _fail(f"{e} (render it again with --force)")
    rows = [vars(r) for r in report.lines]
    usd = None
    if report.seconds is not None:
        prices = load_pricing()
        key = _model_key(model, prices)
        rate = (prices.get(key) or {}).get("active") if key else None
        usd = round(report.seconds / 60 * rate, 4) if rate else None
    data = {
        "lines": rows,
        "session_opened": report.opened,
        "seconds": report.seconds,
        "usd": usd,
        "fixture": report.fixture,
    }
    text = []
    for r in report.lines:
        text.append(f"{r.name}: {r.status}" + (f" ({r.path})" if r.status != "failed" else ""))
        if r.status == "failed":
            text.append(f"  {r.why} after {r.tries} tries")
            text += [f"  heard: {h!r}" for h in r.heard]
    if report.seconds is not None:
        text.append(f"session: {report.seconds:.0f} s" + (f", about ${usd}" if usd else ""))
    elif report.opened:
        text.append("session: lost before it closed; billable seconds unknown")
    if report.fixture:
        f = report.fixture
        text.append(
            f"playback check: accepted={f['accepted']} played={f['played']}"
            + (f" error={f['error']}" if f["error"] else "")
        )
    _out(data, as_json, "\n".join(text))
    if any(r.status == "failed" for r in report.lines):
        raise typer.Exit(1)


@agents_app.command("show")
def agents_show(name: str, as_json: bool = JsonOpt) -> None:
    """Show an agent's resolved spec."""
    try:
        a = load_agent(name)
    except SpecError as e:
        _fail(str(e))
    data = a.spec.model_dump()
    _out(data, as_json, json.dumps(data, indent=2))


@agents_app.command("talk")
def agents_talk(
    name: str,
    port: int = typer.Option(7860, help="Local port."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the browser."),
    flag: list[str] = FlagOpt,
) -> None:
    """Talk to an agent in your browser (local, no phone number)."""
    try:
        agent = load_agent(name).with_flags(flag)
    except SpecError as e:
        _fail(str(e))
    problems = []
    for kind, name in agent.providers():
        try:
            providers.get(name, kind).key()
        except providers.ProviderError as e:
            problems.append(str(e))
    if problems:
        _fail("; ".join(problems))

    import uvicorn

    from callctl.server import create_app

    store = Store()
    url = f"http://localhost:{port}/client/"
    typer.echo(f"talking to {agent.spec.name} at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        uvicorn.run(create_app(agent, store), host="127.0.0.1", port=port, log_level="warning")
    finally:
        store.close()


def _load_ready(name: str, flags: list[str] | None = None) -> Agent:
    """Load an agent and check its provider keys, or exit with the problems."""
    try:
        agent = load_agent(name).with_flags(flags)
    except SpecError as e:
        _fail(str(e))
    problems = []
    for kind, prov in agent.providers():
        try:
            providers.get(prov, kind).key()
        except providers.ProviderError as e:
            problems.append(str(e))
    if problems:
        _fail("; ".join(problems))
    return agent


def _phone_ready() -> None:
    from callctl.telephony import TelephonyError, check_env

    try:
        check_env()
    except TelephonyError as e:
        _fail(f"phone: {e}")


@agents_app.command("serve")
def agents_serve(
    name: str,
    port: int = typer.Option(7860, help="Local port."),
    host: str = typer.Option(
        "127.0.0.1", help="Interface to bind. 0.0.0.0 inside a container, behind a proxy."
    ),
    public_url: str | None = typer.Option(None, help="Your public HTTPS URL, if you have one."),
    tunnel_: bool = typer.Option(
        False, "--tunnel", help="Open a public URL (cloudflared, else ngrok)."
    ),
    browser: bool = typer.Option(
        False,
        "--browser",
        help="Also serve browser calls on the public URL. They have no login: anyone with the"
        " URL can talk to the agent and spend on its models.",
    ),
    flag: list[str] = FlagOpt,
) -> None:
    """Answer phone calls. Prints the URL to set on your number."""
    import uvicorn

    from callctl.server import create_app
    from callctl.tunnel import TunnelError, open_tunnel

    agent = _load_ready(name, flag)
    _phone_ready()
    if not public_url and not tunnel_:
        _fail("pass --public-url or --tunnel so Twilio can reach this machine")
    store = Store()
    try:
        tunnel = open_tunnel(port) if tunnel_ else None
        with tunnel or _Null():
            url = (tunnel.url if tunnel else public_url) or ""
            typer.echo(
                f"{agent.spec.name} is answering. Set your Twilio number's voice webhook to:"
            )
            typer.echo(f"  POST {url.rstrip('/')}/twilio/voice")
            typer.echo("callctl does not change your number's settings. Ctrl+C to stop.")
            if browser:
                typer.echo(f"browser calls are open to anyone with {url.rstrip('/')}/client/")
            uvicorn.run(
                create_app(agent, store, public_url=url, browser=browser),
                host=host,
                port=port,
                log_level="warning",
            )
    except TunnelError as e:
        _fail(str(e))
    finally:
        store.close()


@agents_app.command("call")
def agents_call(
    name: str,
    to: str = typer.Option(..., help="Number to call, E.164 (e.g. +13135550100)."),
    from_: str | None = typer.Option(
        None, "--from", help="Your Twilio number. Default: TWILIO_PHONE_NUMBER."
    ),
    port: int = typer.Option(7860, help="Local port."),
    public_url: str | None = typer.Option(None, help="Your public HTTPS URL, if you have one."),
    flag: list[str] = FlagOpt,
) -> None:
    """Place one outbound call with an agent, then print the transcript and cost.

    Real call: the carrier bills it. Opens a tunnel unless --public-url is given.
    """
    import asyncio

    import uvicorn

    from callctl.server import create_app
    from callctl.spec import E164_RE
    from callctl.telephony import TelephonyError, dial
    from callctl.tunnel import TunnelError, open_tunnel

    agent = _load_ready(name, flag)
    _phone_ready()
    from_ = from_ or os.environ.get("TWILIO_PHONE_NUMBER")
    if not E164_RE.match(to):
        _fail("--to must be E.164, e.g. +13135550100")
    if not from_ or not E164_RE.match(from_):
        _fail("--from must be E.164, e.g. +13135550100")
    store = Store()
    done: dict = {}

    async def main(url: str) -> None:
        finished = asyncio.Event()

        def on_end(run_id, _call_sid=None):
            done["run"] = run_id
            finished.set()

        server = uvicorn.Server(
            uvicorn.Config(
                create_app(agent, store, public_url=url, on_call_end=on_end),
                host="127.0.0.1",
                port=port,
                log_level="warning",
            )
        )
        serve = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.05)
        try:
            sid = await dial(to, from_, url)
            typer.echo(f"calling {to} from {from_} (call {sid})...")
            await asyncio.wait_for(finished.wait(), agent.spec.end_call.max_duration_secs + 120)
        finally:
            server.should_exit = True
            await serve

    try:
        tunnel = None if public_url else open_tunnel(port)
        with tunnel or _Null():
            asyncio.run(main((tunnel.url if tunnel else public_url) or ""))
    except (TunnelError, TelephonyError) as e:
        _fail(str(e))
    except TimeoutError:
        _fail("the call did not connect or finish in time")
    finally:
        run_id = done.get("run")
        if run_id:
            from callctl.cost import fmt_rates, price_run

            c = price_run(store, run_id)
            typer.echo(f"\ncall ended: run {run_id}, {c['minutes']:.2f} min, ${c['usd']:.4f}")
            typer.echo(f"  {fmt_rates(c)}  (see: callctl calls transcript {run_id})")
        store.close()


@app.command("test")
def run_tests(
    name: str,
    scenario: list[str] = ScenarioOpt,
    repeat: int = typer.Option(1, min=1, max=10, help="Runs per scenario (pass every time)."),
    max_usd: float = typer.Option(2.0, help="Stop starting calls once spend reaches this."),
    yes: bool = typer.Option(False, "--yes", help="Skip the cost confirmation."),
    grader: str = typer.Option(
        "gemini", help="gemini, claude, or both (gemini decides; claude recorded to compare)."
    ),
    flag: list[str] = FlagOpt,
    as_json: bool = JsonOpt,
) -> None:
    """Simulated calls against an agent, graded on what it did. Prints the cost first."""
    import asyncio

    import aiohttp

    from callctl.sim import estimate_per_call, load_scenarios, scheduling, simulate

    agent = _load_ready(name, flag)
    graders = {"gemini": ("gemini",), "claude": ("claude",), "both": ("gemini", "claude")}.get(
        grader
    )
    if not graders:
        _fail("--grader must be gemini, claude or both")
    if not os.environ.get("GEMINI_API_KEY"):
        _fail("GEMINI_API_KEY is needed for the simulated caller and grading")
    if "claude" in graders and not os.environ.get("ANTHROPIC_API_KEY"):
        _fail("ANTHROPIC_API_KEY is needed for the claude grader")
    try:
        scenarios = load_scenarios(agent, scenario or None)
    except ValueError as e:
        _fail(str(e))
    if not scenarios:
        _fail(f"no scenarios in {agent.path / 'tests'}")
    store = Store()
    per_call, basis = estimate_per_call(store)
    n = len(scenarios) * repeat
    typer.echo(
        f"{n} simulated calls ({len(scenarios)} scenarios x {repeat}), about "
        f"${per_call * n:.2f} at most (${per_call:.3f} per call: {basis}). Cap: ${max_usd:.2f}."
    )
    if not yes and not typer.confirm("Run them?"):
        raise typer.Exit(0)

    cache = Path(".callctl/tts-cache")
    results: list[dict] = []

    async def main() -> None:
        spent = 0.0
        async with aiohttp.ClientSession() as session:
            for sc in scenarios:
                for i in range(repeat):
                    if spent + per_call > max_usd:
                        typer.echo(f"stopping: next call could pass the ${max_usd:.2f} cap")
                        return
                    typer.echo(f"  {sc.name} #{i + 1} ...", nl=False)
                    try:
                        async with scheduling(agent):
                            r = await simulate(agent, sc, store, session, cache, graders)
                    except Exception as e:  # one broken call should not stop the suite
                        r = {"scenario": sc.name, "passed": False, "error": str(e), "results": []}
                    r["attempt"] = i + 1
                    spent += r.get("usd_total", 0.0)
                    results.append(r)
                    typer.echo(" PASS" if r["passed"] else " FAIL")
                    for c in r["results"]:
                        if not c["passed"]:
                            typer.echo(f"      x {c['check']}: {json.dumps(c['detail'])[:160]}")
                    if r.get("error"):
                        typer.echo(f"      error: {r['error'][:200]}")

    asyncio.run(main())
    out = Path(".callctl/tests")
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"{name}-{stamp}.json").write_text(json.dumps(results, indent=2))

    by: dict[str, list[bool]] = {}
    for r in results:
        by.setdefault(r["scenario"], []).append(r["passed"])
    always = sum(all(v) for v in by.values())
    total = sum(r.get("usd_total", 0) for r in results)
    minutes = sum(r.get("minutes", 0) for r in results)
    agent_usd = sum(r.get("usd_agent", 0) for r in results)
    summary = {
        "scenarios_passing_every_run": f"{always}/{len(by)}",
        "calls": len(results),
        "minutes": round(minutes, 2),
        "usd_total": round(total, 4),
        "usd_agent": round(agent_usd, 4),
        "usd_test_harness": round(total - agent_usd, 4),
        "agent_usd_per_minute": round(agent_usd / minutes, 4) if minutes else None,
        "report": str(out / f"{name}-{stamp}.json"),
    }
    text = (
        f"\n{summary['scenarios_passing_every_run']} scenarios passed every run, "
        f"{len(results)} calls, {minutes:.1f} min\n"
        f"cost ${total:.4f}: agent ${agent_usd:.4f}, caller + grading ${total - agent_usd:.4f}\n"
        f"report: {summary['report']}"
    )
    _out({"summary": summary, "results": results}, as_json, text)
    store.close()
    if always < len(by):
        raise typer.Exit(1)


@app.command("grade")
def grade_compare(
    name: str,
    report: Path,
    as_json: bool = JsonOpt,
) -> None:
    """Re-grade the calls in a test report with Gemini Decision and Claude, side by side."""
    import asyncio

    import aiohttp

    from callctl.sim import compare_graders, load_scenarios

    agent = _load_ready(name)
    for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        if not os.environ.get(key):
            _fail(f"{key} is needed")
    scen = {s.name: s for s in load_scenarios(agent)}
    runs = [r for r in json.loads(report.read_text()) if r.get("run") and r["scenario"] in scen]
    store = Store()
    out: list[dict] = []

    async def main() -> None:
        async with aiohttp.ClientSession() as session:
            for r in runs:
                rows = await compare_graders(store, scen[r["scenario"]], r["run"], session)
                out.extend({"scenario": r["scenario"], "run": r["run"], **x} for x in rows)

    asyncio.run(main())
    lines = [f"{'scenario':24} {'check':26} {'gemini':>7} {'claude':>7}  agree"]
    lines += [
        f"{x['scenario'][:24]:24} {x['check'][:26]:26} {x['gemini']:7.3f} {x['claude']:7.3f}  "
        f"{'yes' if x['agree'] else 'NO'}"
        for x in out
    ]
    agree = sum(x["agree"] for x in out)
    lines.append(f"\nagree on {agree}/{len(out)} checks (probability the expected answer is right)")
    _out(out, as_json, "\n".join(lines))
    store.close()


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---- calls -----------------------------------------------------------------


@calls_app.command("list")
def calls_list(
    limit: int = typer.Option(20, max=100),
    agent: str | None = typer.Option(None, help="Only this agent."),
    as_json: bool = JsonOpt,
) -> None:
    """List recent calls."""
    store = Store()
    runs = store.runs(limit=limit, agent=agent)
    rows = [r.__dict__ for r in runs]
    text = "\n".join(
        f"{r.id}  {r.started_at[:19]}  {r.agent:<20}{r.channel:<9}{r.status}" for r in runs
    )
    _out(rows, as_json, text or "no calls yet")


def _resolve(store: Store, run_ref: str):
    try:
        return store.resolve(run_ref)
    except KeyError as e:
        _fail(str(e.args[0]))


@calls_app.command("transcript")
def calls_transcript(
    run: str = typer.Argument("last", help="Run id or prefix, or 'last'."),
    as_json: bool = JsonOpt,
) -> None:
    """Print a call's transcript."""
    store = Store()
    r = _resolve(store, run)
    turns = store.turns(r.id)
    calls = store.tool_calls(r.id)
    events = [
        (t["at"], f"{t['role']:>6}: {t['text']}{'  [interrupted]' if t['interrupted'] else ''}")
        for t in turns
    ]
    events += [
        (
            c["at"],
            f"  tool: {c['name']}({json.dumps(c['arguments'])})"
            f" -> {'ok' if c['ok'] else 'failed'} {c['ms']:.0f}ms",
        )
        for c in calls
    ]
    text = "\n".join(line for _, line in sorted(events, key=lambda e: e[0]))
    flags = store.run_flags(r.id)
    shown = " ".join(f"{k}={'on' if v else 'off'}" for k, v in sorted(flags.items()))
    _out(
        {"run": r.__dict__, "flags": flags, "turns": turns, "tool_calls": calls},
        as_json,
        f"run {r.id} ({r.agent}) {r.status}{'  flags: ' + shown if shown else ''}\n{text}",
    )


@calls_app.command("tools")
def calls_tools(
    run: str = typer.Argument("last", help="Run id or prefix, or 'last'."),
    as_json: bool = JsonOpt,
) -> None:
    """Every tool the agent called on a call: arguments, result, time."""
    store = Store()
    r = _resolve(store, run)
    calls = store.tool_calls(r.id)
    text = "\n".join(
        f"{c['name']} {'ok' if c['ok'] else 'FAILED'} {c['ms']:.0f}ms\n"
        f"  args:   {json.dumps(c['arguments'])}\n  result: {json.dumps(c['result'])[:300]}"
        for c in calls
    )
    _out(calls, as_json, text or f"run {r.id}: no tool calls")


@calls_app.command("trace")
def calls_trace(
    run: str = typer.Argument("last", help="Run id or prefix, or 'last'."),
    as_json: bool = JsonOpt,
) -> None:
    """One call top to bottom: turns, tool calls with results, latency, the first failure."""
    from callctl import trace

    store = Store()
    r = _resolve(store, run)
    t = trace.build(store, r.id)
    _out(t, as_json, trace.render(t))


@tools_app.command("stub")
def tools_stub(
    port: int = typer.Option(8787, help="Port to listen on (127.0.0.1 only)."),
    out: Path = StubOutOpt,
    secret_env: str | None = typer.Option(
        None, help="Env var with the HMAC secret; requests with a bad signature get 401."
    ),
) -> None:
    """A local webhook receiver for testing tools: records each call and answers ok."""
    from callctl.stub import serve_stub

    serve_stub(port, out, secret_env)


@fieldservice_app.command("serve")
def fieldservice_serve(
    name: str = typer.Argument(..., help="Agent whose business.yaml describes the business."),
    port: int = typer.Option(8788, help="Port to listen on (127.0.0.1 only)."),
    reset: bool = typer.Option(False, "--reset", help="Drop bookings and re-seed from today."),
) -> None:
    """A local scheduling system: open hours, arrival windows, full windows, bad requests."""
    from callctl.fieldservice import serve

    try:
        agent = load_agent(name)
    except SpecError as e:
        _fail(str(e))
    try:
        serve(agent.path, agent.spec.name, port, reset)
    except (FileNotFoundError, ValueError) as e:
        _fail(str(e))


@fieldservice_app.command("bookings")
def fieldservice_bookings(name: str, as_json: bool = JsonOpt) -> None:
    """Appointments booked so far (seeded bookings left out)."""
    from callctl.fieldservice import state_path

    try:
        name = load_agent(name).spec.name  # accepts a path, like serve does
    except SpecError as e:
        _fail(str(e))
    f = state_path(name)
    if not f.exists():
        _fail(f"no bookings yet for {name}: start it with callctl fieldservice serve {name}")
    rows = [b for b in json.loads(f.read_text())["bookings"] if not b.get("seeded")]
    text = "\n".join(
        f"{b['date']} {b['window_start']}  {b['job_type']:<17} "
        f"{b.get('first_name', '')} {b.get('last_name', '')}, {b.get('address', '')}"
        for b in rows
    )
    _out(rows, as_json, text or "no bookings")


@calls_app.command("cost")
def calls_cost(
    run: str = typer.Argument("last", help="Run id or prefix, or 'last'."),
    as_json: bool = JsonOpt,
) -> None:
    """What a call cost at list prices, and the hourly rate it implies."""
    from callctl.cost import fmt_rates, price_run

    store = Store()
    r = _resolve(store, run)
    c = price_run(store, r.id)
    lines = [f"run {r.id} ({r.agent})  {c['minutes']:.2f} min"]
    lines += [f"  {m:<22}${usd:.4f}" for m, usd in c["by_model"].items()]
    lines.append(f"  {'total':<22}${c['usd']:.4f}")
    lines.append(f"  {'rate':<22}{fmt_rates(c)}")
    if c["unpriced_models"]:
        lines.append(f"  no price for: {', '.join(c['unpriced_models'])} (add to pricing.yaml)")
    _out(c, as_json, "\n".join(lines))


@app.command("cost")
def cost_summary(
    agent: str | None = typer.Option(None, help="Only this agent."),
    limit: int = typer.Option(100, max=1000, help="How many recent calls to include."),
    as_json: bool = JsonOpt,
) -> None:
    """Cost per hour, minute and second across recent calls, by agent and model."""
    from callctl.cost import fmt_rates, price_run, rates
    from callctl.sim import SIM_MODELS

    store = Store()
    groups: dict[str, dict] = {}
    skipped = 0
    outcome_tools: dict[str, tuple[str, str] | None] = {}

    def outcome_of(agent_name: str) -> tuple[str, str] | None:
        if agent_name not in outcome_tools:
            try:
                oc = load_agent(agent_name).spec.outcome
                outcome_tools[agent_name] = (oc.tool, oc.name) if oc else None
            except Exception:
                outcome_tools[agent_name] = None
        return outcome_tools[agent_name]

    for r in store.runs(limit=limit, agent=agent):
        if not r.ended_at:
            continue
        if not store.usage(r.id):
            skipped += 1
            continue
        c = price_run(store, r.id)
        models = ", ".join(sorted(m for m in c["by_model"] if m not in SIM_MODELS)) or "unpriced"
        key = f"{r.agent} | {r.channel} | {models}"
        g = groups.setdefault(
            key, {"calls": 0, "minutes": 0.0, "usd": 0.0, "outcomes": 0, "outcome": None}
        )
        g["calls"] += 1
        g["minutes"] += c["minutes"]
        # Simulated calls: count only the agent's spend, not the test caller and grader.
        g["usd"] += c["usd"] - sum(v for m, v in c["by_model"].items() if m in SIM_MODELS)
        oc = outcome_of(r.agent)
        if oc:
            g["outcome"] = oc[1]
            g["outcomes"] += any(t["name"] == oc[0] and t["ok"] for t in store.tool_calls(r.id))
    rows = [
        {
            "group": k,
            "calls": v["calls"],
            "minutes": round(v["minutes"], 2),
            "usd": round(v["usd"], 4),
            **rates(v["usd"], v["minutes"]),
            "outcome": v["outcome"],
            "outcomes": v["outcomes"],
            "usd_per_outcome": round(v["usd"] / v["outcomes"], 4) if v["outcomes"] else None,
        }
        for k, v in groups.items()
    ]
    lines = []
    for row in rows:
        line = (
            f"{row['group']:<52}{row['calls']:>4} calls {row['minutes']:>7.1f} min"
            f"  ${row['usd']:.4f}  {fmt_rates(row)}"
        )
        if row["outcome"]:
            per = f"${row['usd_per_outcome']:.4f}" if row["usd_per_outcome"] else "n/a"
            line += f"\n{'':<52}{row['outcomes']:>4} {row['outcome']}s, {per} per {row['outcome']}"
        lines.append(line)
    text = "\n".join(lines)
    if skipped:
        text += f"\n({skipped} older calls have no usage recorded and are not counted)"
    _out(rows, as_json, text.strip() or "no finished calls yet")


@calls_app.command("purge")
def calls_purge(
    older_than: int | None = typer.Option(
        None, help="Days. Default: each agent's privacy.retain_days."
    ),
    agent: str | None = typer.Option(None, help="Only this agent."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
) -> None:
    """Delete old calls with their transcripts, tool calls, usage and latency."""
    from datetime import UTC, datetime, timedelta

    if older_than is not None:
        if older_than < 1:
            _fail("--older-than must be at least 1 day")
        targets = [(agent, older_than)]
    else:
        targets = []
        for path in list_agents():
            spec = load_agent(str(path)).spec
            if (not agent or spec.name == agent) and spec.privacy.retain_days:
                targets.append((spec.name, spec.privacy.retain_days))
        if not targets:
            _fail("no --older-than given and no agent sets privacy.retain_days")
    plan = ", ".join(f"{a or 'all agents'} older than {d} days" for a, d in targets)
    if not yes:
        typer.confirm(f"Delete calls: {plan}? This cannot be undone.", abort=True)
    store = Store()
    total = 0
    for name, days in targets:
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="milliseconds")
        total += store.purge(cutoff, name)
    store.close()
    typer.echo(f"deleted {total} calls")


@calls_app.command("latency")
def calls_latency(
    run: str = typer.Argument("last", help="Run id or prefix, or 'last'."),
    as_json: bool = JsonOpt,
) -> None:
    """Show response time per turn: caller stops speaking to agent starts speaking."""
    store = Store()
    r = _resolve(store, run)
    lat = store.latencies(r.id)
    turns = [x["seconds"] for x in lat if x["kind"] == "turn"]
    first = next((x["seconds"] for x in lat if x["kind"] == "first_speech"), None)
    summary = {
        "turns": len(turns),
        "avg": round(sum(turns) / len(turns), 3) if turns else None,
        "p50": round(sorted(turns)[len(turns) // 2], 3) if turns else None,
        "max": round(max(turns), 3) if turns else None,
        "first_speech": round(first, 3) if first is not None else None,
    }
    lines = [f"run {r.id} ({r.agent})"]
    if first is not None:
        lines.append(f"first speech after connect  {first:.2f}s")
    lines += [f"turn {i + 1:<3} {s:.2f}s" for i, s in enumerate(turns)]
    if turns:
        lines.append(
            f"avg {summary['avg']:.2f}s  p50 {summary['p50']:.2f}s  max {summary['max']:.2f}s"
        )
    _out({"run": r.id, "summary": summary, "points": lat}, as_json, "\n".join(lines))


# ---- campaigns -------------------------------------------------------------

campaigns_app = typer.Typer(
    help="Outbound campaigns: a contact list, calling hours, retries.", no_args_is_help=True
)
app.add_typer(campaigns_app, name="campaigns")

CAMPAIGN_YAML = """\
name: {name}
agent: {agent}
contacts: contacts.csv     # phone_number column required; timezone column optional
timezone: America/New_York # for contacts without one
window:                    # local time for each contact, inside 08:00-21:00 (TCPA)
  start: "09:00"
  end: "20:00"
  days: [mon, tue, wed, thu, fri, sat]
concurrency: 1             # calls on the line at once
max_attempts: 2            # busy and no-answer are retried
retry_after_minutes: 120
max_usd: 5.0               # spending limit for the whole campaign
call_reserve_usd: 1.0      # held back per call on the line; set to your longest call's cost
"""


def _load_campaign(name: str):
    from callctl.campaign import load_campaign

    try:
        return load_campaign(name)
    except SpecError as e:
        _fail(str(e))


@campaigns_app.command("new")
def campaigns_new(
    name: str = typer.Argument(..., help="Campaign name, e.g. spring-tuneups."),
    agent: str = typer.Option(..., help="Agent that places the calls."),
) -> None:
    """Scaffold campaigns/<name>/ with campaign.yaml and an empty contacts.csv."""
    from callctl.campaign import campaigns_root

    if not NAME_RE.match(name):
        _fail("name must be lowercase letters, digits and dashes")
    dest = campaigns_root() / name
    if dest.exists():
        _fail(f"{dest} already exists")
    dest.mkdir(parents=True)
    (dest / "campaign.yaml").write_text(CAMPAIGN_YAML.format(name=name, agent=agent))
    (dest / "contacts.csv").write_text("phone_number,timezone,first_name\n")
    typer.echo(f"created {dest}/campaign.yaml and contacts.csv")
    typer.echo(f"next: add contacts, then callctl campaigns start {name} --dry-run")


@campaigns_app.command("list")
def campaigns_list(as_json: bool = JsonOpt) -> None:
    """Campaigns in this folder and their progress."""
    from callctl.campaign import Book, list_campaigns

    store = Store()
    book = Book(store)
    rows = [book.summary(p.name) for p in list_campaigns()]
    store.close()
    text = "\n".join(
        f"{r['campaign']:<24}{'paused ' if r['paused'] else ''}"
        + "  ".join(f"{k} {v}" for k, v in sorted(r["status"].items()))
        + f"  ${r['usd']:.4f}"
        for r in rows
    )
    _out(rows, as_json, text or "no campaigns yet (callctl campaigns new NAME --agent AGENT)")


@campaigns_app.command("validate")
def campaigns_validate(name: str) -> None:
    """Check the campaign file, its agent and every contact row."""
    c = _load_campaign(name)
    try:
        load_agent(c.spec.agent)
    except SpecError as e:
        _fail(f"agent {c.spec.agent!r}: {e}")
    typer.echo(f"{c.spec.name}: {len(c.contacts)} contacts, {len(c.rejected)} rejected")
    for r in c.rejected:
        typer.echo(f"  {r}")
    if c.rejected:
        raise typer.Exit(1)


@campaigns_app.command("status")
def campaigns_status(name: str, as_json: bool = JsonOpt) -> None:
    """Progress, results, spend and when the next contact may be called."""
    from datetime import UTC, datetime

    from callctl.campaign import Book, plan

    c = _load_campaign(name)
    store = Store()
    book = Book(store)
    s = book.summary(name)
    p = plan(c, book, datetime.now(UTC))
    store.close()
    s["due_now"] = len(p.due)
    s["next_at"] = p.later[0][1].isoformat() if p.later else None
    lines = [f"{name}{'  (paused)' if s['paused'] else ''}  spent ${s['usd']:.4f}"]
    lines += [f"  {k:<12}{v}" for k, v in sorted(s["status"].items())]
    if s["results"]:
        lines.append("  results: " + ", ".join(f"{k} {v}" for k, v in sorted(s["results"].items())))
    nxt = f", next at {s['next_at']}" if s["next_at"] else ""
    lines.append(f"  due now {s['due_now']}{nxt}")
    _out(s, as_json, "\n".join(lines))


@campaigns_app.command("pause")
def campaigns_pause(name: str) -> None:
    """Stop starting new calls. Calls on the line finish; start resumes."""
    from callctl.campaign import Book

    store = Store()
    Book(store).set_paused(name, True)
    store.close()
    typer.echo(f"{name} paused")


@campaigns_app.command("optout")
def campaigns_optout(phone: str = typer.Argument(..., help="Number that asked not to be called.")):
    """Add a number to the do-not-call list shared by every campaign."""
    from callctl.campaign import Book, mask, normalize_phone

    num = normalize_phone(phone)
    if not num:
        _fail("not a phone number")
    store = Store()
    Book(store).add_dnc(num)
    store.close()
    typer.echo(f"{mask(num)} will not be called by any campaign")


@campaigns_app.command("start")
def campaigns_start(
    name: str,
    dry_run: bool = typer.Option(False, "--dry-run", help="Show who would be called; dial no one."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
    wait: bool = typer.Option(False, help="Stay up for retries and the next calling window."),
    from_: str | None = typer.Option(
        None, "--from", help="Caller ID. Default: the campaign's from, then TWILIO_PHONE_NUMBER."
    ),
    port: int = typer.Option(7860, help="Local port."),
    public_url: str | None = typer.Option(None, help="Your public HTTPS URL, if you have one."),
) -> None:
    """Run the campaign: call every due contact under its rules. Real calls are billed."""
    import asyncio
    from datetime import UTC, datetime, timedelta

    from callctl.campaign import UNANSWERED, Book, CallResult, mask, plan, run
    from callctl.cost import price_run
    from callctl.spec import E164_RE

    c = _load_campaign(name)
    store = Store()
    book = Book(store)
    book.sync(c)
    p = plan(c, book, datetime.now(UTC))
    s = book.summary(name)
    left = c.spec.max_usd - s["usd"]
    typer.echo(
        f"{name}: {len(c.contacts)} contacts ({len(c.rejected)} rejected rows), "
        f"due now {len(p.due)}, later {len(p.later)}, "
        f"skipped {s['status'].get('skipped', 0)}, budget left ${left:.2f}"
    )
    if p.later:
        typer.echo(f"  next outside-hours contact opens at {p.later[0][1].isoformat()}")
    # With --wait, stay up for contacts that open later or are held by a call still live.
    later_work = wait and (p.later or book.live(name, datetime.now(UTC)))
    if dry_run or not (p.due or later_work):
        for phone in p.due:
            typer.echo(f"  would call {mask(phone)}")
        store.close()
        return
    agent = _load_ready(c.spec.agent)
    _phone_ready()
    caller_id = from_ or c.spec.from_number or os.environ.get("TWILIO_PHONE_NUMBER")
    if not caller_id or not E164_RE.match(caller_id):
        _fail("--from must be E.164, e.g. +13135550100")
    if left <= 0:
        _fail(f"budget spent (${s['usd']:.2f} of ${c.spec.max_usd:.2f}); raise max_usd to go on")
    if not yes:
        typer.confirm(
            f"Place up to {len(p.due)} real calls now (the carrier bills them; "
            f"each call holds ${c.spec.call_reserve_usd:.2f} of the ${c.spec.max_usd:.2f} limit). "
            "Only call people who agreed to be called. "
            "Go?",
            abort=True,
        )
    book.set_paused(name, False)
    outcome_tool = agent.spec.outcome.tool if agent.spec.outcome else None

    async def main(url: str) -> None:
        import uvicorn

        from callctl.server import create_app
        from callctl.telephony import dial

        loop = asyncio.get_running_loop()
        waiters: dict[str, asyncio.Future] = {}
        early: dict[str, CallResult] = {}

        def settle(sid: str, res: CallResult) -> None:
            f = waiters.get(sid)
            if f is None:
                early.setdefault(sid, res)
            elif not f.done():
                f.set_result(res)

        def on_end(run_id, sid):
            settle(sid, CallResult("answered", run_id))

        def on_status(sid, status):
            if status in UNANSWERED:
                settle(sid, CallResult(status))
            elif status == "completed":
                # Answered but no session ended in time: the media stream never connected.
                loop.call_later(20, settle, sid, CallResult("failed"))

        async def place(phone: str) -> CallResult:
            sid = await dial(phone, caller_id, url)
            if sid in early:
                return early.pop(sid)
            waiters[sid] = loop.create_future()
            try:
                limit = agent.spec.end_call.max_duration_secs + 180
                return await asyncio.wait_for(waiters[sid], limit)
            except TimeoutError:
                return CallResult("failed")
            finally:
                waiters.pop(sid, None)

        server = uvicorn.Server(
            uvicorn.Config(
                create_app(
                    agent, store, public_url=url, on_call_end=on_end, on_call_status=on_status
                ),
                host="127.0.0.1",
                port=port,
                log_level="warning",
            )
        )
        serve = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.05)
        try:
            while True:
                out = await run(
                    c,
                    store,
                    place,
                    price=lambda rid: price_run(store, rid)["usd"],
                    outcome_tool=outcome_tool,
                    log=typer.echo,
                    # Outlasts place(): the 15s dial request, the longest call and its 180s
                    # wait, with room to spare, so a restart doesn't reclaim a live call.
                    lease=timedelta(seconds=agent.spec.end_call.max_duration_secs + 600),
                )
                typer.echo(f"stopped: {out.stopped} after {out.calls} calls")
                if out.errors:
                    typer.echo(f"{out.errors} results could not be recorded; marked failed")
                if not (wait and out.stopped == "waiting" and out.next_at):
                    break
                pause_s = max(1.0, (out.next_at - datetime.now(UTC)).total_seconds())
                typer.echo(f"waiting until {out.next_at.isoformat()}")
                await asyncio.sleep(pause_s)
        finally:
            server.should_exit = True
            await serve

    from callctl.telephony import TelephonyError
    from callctl.tunnel import TunnelError, open_tunnel

    try:
        tunnel = None if public_url else open_tunnel(port)
        with tunnel or _Null():
            asyncio.run(main((tunnel.url if tunnel else public_url) or ""))
    except (TunnelError, TelephonyError) as e:
        _fail(str(e))
    except KeyboardInterrupt:
        typer.echo(
            "interrupted; run start again to resume. Contacts whose call was cut off are held "
            f"for {(agent.spec.end_call.max_duration_secs + 600) // 60} minutes in case the call "
            "is still live."
        )
    finally:
        s = book.summary(name)
        counts = ", ".join(f"{k} {v}" for k, v in s["status"].items())
        typer.echo(f"spent ${s['usd']:.4f}; {counts}")
        store.close()
