"""Turn an agent spec into a running Pipecat pipeline."""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import EndFrame, LLMMessagesAppendFrame, LLMRunFrame, TTSSpeakFrame
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

from callctl import providers
from callctl.cost import UsageObserver
from callctl.spec import Agent
from callctl.store import CHECK_IN, PLATFORM_HANGUP, Store, now
from callctl.tools import ToolConfigError, build_tools

CONNECTED = "(The call has connected.)"


WRAP_UP = (
    "(One minute is left on this call. Finish what you are doing, confirm anything you"
    " saved, and say a short goodbye.)"
)


async def call_timer(worker, agent: Agent, run_id: str, sleep=asyncio.sleep) -> None:
    """End the call at the agent's cap, warning it one minute before. The note joins the
    context without making the agent speak, so it never talks over the caller; the agent
    reads it on its next reply."""
    cap, warn_at = agent.spec.end_call.max_duration_secs, agent.wrap_up_at
    elapsed = 0
    if warn_at is not None:
        await sleep(warn_at)
        elapsed = warn_at
        logger.info(f"run {run_id}: one minute left, telling the agent")
        await worker.queue_frame(
            LLMMessagesAppendFrame([{"role": "user", "content": WRAP_UP}], run_llm=False)
        )
    await sleep(cap - elapsed)
    logger.info(f"run {run_id}: max duration reached, ending")
    await worker.queue_frame(EndFrame())


# How long the agent gets to answer the check-in before the line closes anyway, in case
# the model answers the note with nothing and the idle timer (which restarts only when
# the agent speaks) never fires again.
CHECK_IN_GRACE_SECS = 20


def quiet_note(agent: Agent, secs: int) -> str:
    """The note for a quiet caller, worded for the tools this agent really has."""
    close = (
        "say a short goodbye and call end_call"
        if agent.spec.end_call.tool
        else "say a short goodbye"
    )
    return (
        f"(The caller has said nothing for {secs} seconds. If the conversation is finished,"
        f" {close}. Otherwise ask once, briefly, if they are still there.)"
    )


class SilenceWatch:
    """Hang up on a caller who has gone quiet (#4).

    Pipecat's idle timer fires once the agent has finished speaking and the caller has
    said nothing for agent.silence_timeout seconds. The first quiet spell gives the agent a
    note so it can close the call itself (a goodbye it forgot, or a check that the caller
    is still there). A second one, with no caller words between, ends the call. If the
    agent answers the note with nothing, a backstop ends the call after silence_secs plus
    a grace period. Providers that can't take a note mid-call get no check: their timeout
    is already doubled, and the first quiet spell ends the call. Only caller words reset
    the watch, so line noise or a cough does not buy endless check-ins.
    """

    def __init__(self, worker, agent: Agent, store: Store, run_id: str) -> None:
        self.worker, self.agent, self.store, self.run_id = worker, agent, store, run_id
        self.checked = False
        self.ended = False
        self._backstop: asyncio.Task | None = None

    def on_caller(self) -> None:
        """The caller said something (a real transcript, not just sound)."""
        self.checked = False
        self._cancel_backstop()

    def on_caller_sound(self) -> None:
        """The caller started a turn. It may be words or noise, so the check-in stays
        spent; but the backstop must never hang up on someone mid-sentence. If the turn
        was only noise, Pipecat restarts the idle timer and the next idle ends the call."""
        self._cancel_backstop()

    def _cancel_backstop(self) -> None:
        task = self._backstop
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()
        self._backstop = None

    async def on_idle(self) -> str:
        if self.ended:
            return "ended"
        secs = self.agent.spec.end_call.silence_secs
        if self.agent.silence_checks and not self.checked:
            self.checked = True
            logger.info(f"run {self.run_id}: caller quiet for {secs}s, asking the agent")
            self.store.add_turn(
                self.run_id, "system", f"{CHECK_IN} caller quiet for {secs} seconds."
            )
            await self.worker.queue_frame(
                LLMMessagesAppendFrame(
                    [{"role": "user", "content": quiet_note(self.agent, secs)}], run_llm=True
                )
            )
            delay = secs + CHECK_IN_GRACE_SECS
            self._backstop = asyncio.create_task(self._end_later(delay))
            return "checked"
        return await self._end(f"caller silent for {secs * 2} seconds")

    async def _end_later(self, delay: float) -> None:
        await asyncio.sleep(delay)
        await self._end(f"no answer for {delay:.0f} seconds after the check-in")

    async def _end(self, why: str) -> str:
        if self.ended:
            return "ended"
        self.ended = True
        self._cancel_backstop()
        logger.info(f"run {self.run_id}: {why}, ending")
        self.store.add_turn(self.run_id, "system", f"{PLATFORM_HANGUP} {why}.")
        await self.worker.queue_frame(EndFrame())
        return "ended"

    def stop(self) -> None:
        self._cancel_backstop()


def watch_silence(user_agg, silence: SilenceWatch) -> None:
    """Feed the aggregator's turn events to the silence watch. Only real caller words
    reset it; a turn that starts on noise and produces no transcript does not."""

    @user_agg.event_handler("on_user_turn_idle")
    async def _on_idle(_agg):
        await silence.on_idle()

    @user_agg.event_handler("on_user_turn_started")
    async def _on_sound(_agg, *_args):
        silence.on_caller_sound()

    @user_agg.event_handler("on_user_turn_message_added")
    async def _on_words(_agg, message):
        if message.content and message.content != CONNECTED:
            silence.on_caller()


def user_params(agent: Agent) -> LLMUserAggregatorParams:
    """How the caller's turns are found. A model that detects turns itself (OpenAI Live)
    decides them alone and handles being talked over; everything else uses local voice
    detection."""
    idle = agent.silence_timeout or 0
    if agent.spec.mode == "realtime" and providers.REGISTRY[agent.spec.realtime.provider].own_turns:
        return LLMUserAggregatorParams(
            user_turn_strategies=ExternalUserTurnStrategies(enable_interruptions=False),
            user_idle_timeout=idle,
        )
    return LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer(), user_idle_timeout=idle)


class EngineError(Exception):
    """The engine cannot start a session (missing key, unsupported provider)."""


def build_services(agent: Agent, caller: str | None = None) -> list:
    """Build the processing services for the agent's mode, in pipeline order."""
    try:
        if agent.spec.mode == "realtime":
            rt = agent.spec.realtime
            p = providers.get(rt.provider, "realtime")
            return [
                p.build(
                    rt.model_dump(), agent.system_instruction(with_greeting=True, caller=caller)
                )
            ]
        c = agent.spec.cascaded
        system = agent.system_instruction(with_greeting=False, caller=caller)
        stt = providers.get(c.stt.provider, "stt").build(c.stt.model_dump(), system)
        llm = providers.get(c.llm.provider, "llm").build(c.llm.model_dump(), system)
        tts = providers.get(c.tts.provider, "tts").build(c.tts.model_dump(), system)
        return [stt, llm, tts]
    except providers.ProviderError as e:
        raise EngineError(str(e)) from e


async def run_session(
    agent: Agent,
    transport: BaseTransport,
    store: Store,
    channel: str,
    do_transfer=None,
    carrier: list[str] | None = None,
    caller: str | None = None,
) -> str:
    """Run one conversation to the end. Returns the run id."""
    if not agent.timezone_set:
        logger.warning(
            f"{agent.spec.name}: no timezone set, so the agent is told this machine's date and"
            " time. On a server that is usually UTC. Set timezone in agent.yaml."
        )
    services = build_services(agent, caller)
    realtime = agent.spec.mode == "realtime"
    run_id = store.start_run(
        agent.spec.name,
        channel,
        redact=tuple(agent.spec.privacy.redact),
        flags=agent.spec.flags,
    )
    logger.info(f"run {run_id} started: agent={agent.spec.name} channel={channel}")
    # Record which models served the call, so session-billed models are priced
    # even if they report no token usage.
    for svc in services:
        model = getattr(getattr(svc, "_settings", None), "model", None)
        if isinstance(model, str) and model:
            store.add_usage(run_id, model=model, kind="session")
    for line in carrier or []:
        store.add_usage(run_id, model=line, kind="carrier")

    try:
        schemas, mcp_clients = await build_tools(agent, store, run_id, channel, do_transfer, caller)
    except (ToolConfigError, OSError) as e:
        store.end_run(run_id, "error")
        raise EngineError(f"tools: {e}") from e
    tools = ToolsSchema(standard_tools=schemas) if schemas else None

    messages: list[Any]
    if realtime:
        # The realtime model speaks the greeting itself (it is in the system instruction).
        messages = [{"role": "user", "content": CONNECTED}]
    else:
        # Cascaded: the greeting is spoken by TTS directly and recorded as the first turn.
        messages = [{"role": "assistant", "content": agent.spec.greeting}]
    context = LLMContext(messages, tools=tools) if tools else LLMContext(messages)
    # See user_params: OpenAI Live decides turns alone; other realtime models get local VAD
    # turn frames so latency can be measured; cascaded agents take their turns from VAD.
    user_agg, assistant_agg = LLMContextAggregatorPair(context, user_params=user_params(agent))

    if realtime:
        stages = [transport.input(), user_agg, *services, transport.output(), assistant_agg]
    else:
        stt, llm, tts = services
        stages = [transport.input(), stt, user_agg, llm, tts, transport.output(), assistant_agg]
    pipeline = Pipeline(stages)

    latency = UserBotLatencyObserver()
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        observers=[latency, UsageObserver(store, run_id)],
    )

    silence = SilenceWatch(worker, agent, store, run_id)
    watch_silence(user_agg, silence)

    @latency.event_handler("on_latency_measured")
    async def _on_latency(_obs, seconds: float):
        store.add_latency(run_id, "turn", seconds)

    @latency.event_handler("on_first_bot_speech_latency")
    async def _on_first(_obs, seconds: float):
        store.add_latency(run_id, "first_speech", seconds)

    # Speech-to-speech models deliver the caller's transcript late, sometimes after the
    # agent has already acted on it. Stamp caller turns with when the caller started
    # talking, so transcripts (and graders) see the true order of events.
    caller_started: list[str] = []

    @user_agg.event_handler("on_user_turn_started")
    async def _on_user_started(_agg, *_args):
        if not caller_started:
            caller_started.append(now())

    @user_agg.event_handler("on_user_turn_message_added")
    async def _on_user(_agg, message):
        if message.content and message.content != CONNECTED:
            at = caller_started[0] if caller_started else None
            store.add_turn(run_id, "caller", message.content, at=at)
        caller_started.clear()

    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def _on_bot(_agg, message):
        if message.content:
            store.add_turn(run_id, "agent", message.content, interrupted=message.interrupted)

    @transport.event_handler("on_client_connected")
    async def _on_connected(_t, _client):
        if realtime:
            await worker.queue_frames([LLMRunFrame()])
        else:
            store.add_turn(run_id, "agent", agent.spec.greeting)
            await worker.queue_frames([TTSSpeakFrame(agent.spec.greeting, append_to_context=False)])

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnected(_t, _client):
        await worker.cancel(reason="caller hung up")

    timer = asyncio.create_task(call_timer(worker, agent, run_id))
    status = "completed"
    try:
        runner = PipelineRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await runner.run()
    except Exception:
        status = "error"
        logger.exception(f"run {run_id} failed")
        raise
    finally:
        timer.cancel()
        silence.stop()
        for client in mcp_clients:
            try:
                await client.close()
            except Exception:
                logger.warning("an MCP connection did not close cleanly")
        store.end_run(run_id, status)
        logger.info(f"run {run_id} ended: {status}")
    return run_id
