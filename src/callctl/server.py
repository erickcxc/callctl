"""Engine server: phone calls over Twilio, and browser calls over WebRTC with a prebuilt
client page. Browser calls are on by default only when nothing is public."""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, Request, WebSocket
from fastapi.responses import RedirectResponse, Response
from loguru import logger
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from callctl import telephony
from callctl.engine import run_session
from callctl.spec import Agent
from callctl.store import Store

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def create_app(
    agent: Agent,
    store: Store,
    public_url: str | None = None,
    on_call_end=None,
    sim: bool = False,
    on_call_status=None,
    browser: bool | None = None,
) -> FastAPI:
    """Phone calls only when public_url is set (Twilio needs it). Browser calls by default
    only without one: the browser routes have no login, so on a public URL anyone who finds
    it could talk to the agent, run its tools and spend on its models. Pass browser=True
    to serve them anyway. Without public_url they answer only requests addressed to
    localhost, so a tunnel or proxy someone points at the port gets nothing.

    on_call_end(run_id, call_sid) fires when a phone session ends.
    on_call_status(call_sid, status) fires on Twilio's final status callback, which is the
    only signal for calls nobody answered (busy, no-answer, failed, canceled).
    """
    handler = SmallWebRTCRequestHandler()
    sessions: set[str] = set()
    tokens = telephony.StreamTokens()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await handler.close()

    app = FastAPI(lifespan=lifespan)
    # Simulations mint stream tokens directly instead of going through Twilio.
    app.state.tokens = tokens

    async def _session(connection: SmallWebRTCConnection) -> None:
        transport = SmallWebRTCTransport(
            webrtc_connection=connection,
            params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
        )
        try:
            await run_session(agent, transport, store, channel="browser")
        except Exception as e:  # logged in run_session; keep the server alive
            logger.error(f"session ended with error: {e}")

    async def _offer(request: SmallWebRTCRequest, background: BackgroundTasks):
        async def on_connection(connection: SmallWebRTCConnection):
            background.add_task(_session, connection)

        return await handler.handle_web_request(
            request=request, webrtc_connection_callback=on_connection
        )

    @app.get("/health")
    async def health():
        return {"ok": True, "agent": agent.spec.name}

    local_only = browser is None and public_url is None
    if browser is None:
        browser = public_url is None
    if local_only:

        @app.middleware("http")
        async def localhost_only(request: Request, call_next):
            # A tunnel or reverse proxy forwards its own public Host; a local browser sends
            # localhost. Health checks stay open.
            host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]").lower()
            if request.url.path != "/health" and host not in LOCAL_HOSTS:
                return Response(status_code=404)
            return await call_next(request)

    if not browser:

        @app.get("/", include_in_schema=False)
        async def root_off():
            return Response(
                "Browser calls are off on a public URL (they have no login). "
                "Start with --browser to serve them anyway.\n",
                media_type="text/plain",
                status_code=404,
            )

    if browser:

        @app.get("/", include_in_schema=False)
        async def root():
            return RedirectResponse(url="/client/")

        @app.get("/status")
        async def status():
            # The prebuilt client reads this to pick a transport.
            return {"status": "ready", "transports": ["webrtc"]}

        @app.post("/start")
        async def start(_request: Request):
            session_id = str(uuid.uuid4())
            sessions.add(session_id)
            return {"sessionId": session_id}

        @app.post("/api/offer")
        async def offer(request: SmallWebRTCRequest, background: BackgroundTasks):
            return await _offer(request, background)

        @app.patch("/api/offer")
        async def patch(request: SmallWebRTCPatchRequest):
            await handler.handle_patch_request(request)
            return {"status": "success"}

        @app.api_route("/sessions/{session_id}/{path:path}", methods=["POST", "PATCH"])
        async def session_proxy(
            session_id: str, path: str, request: Request, background: BackgroundTasks
        ):
            if session_id not in sessions or not path.endswith("api/offer"):
                return Response(status_code=404)
            data = await request.json()
            if request.method == "POST":
                return await _offer(
                    SmallWebRTCRequest(
                        sdp=data["sdp"],
                        type=data["type"],
                        pc_id=data.get("pc_id"),
                        restart_pc=data.get("restart_pc"),
                    ),
                    background,
                )
            await handler.handle_patch_request(
                SmallWebRTCPatchRequest(
                    pc_id=data["pc_id"],
                    candidates=[IceCandidate(**c) for c in data.get("candidates", [])],
                )
            )
            return {"status": "success"}

    @app.post("/twilio/voice")
    async def twilio_voice(request: Request):
        if not public_url:
            return Response(status_code=404)
        form = {k: str(v) for k, v in (await request.form()).items()}
        url = public_url.rstrip("/") + "/twilio/voice"
        if not telephony.valid_twilio_request(url, form, request.headers.get("x-twilio-signature")):
            logger.warning("rejected /twilio/voice: bad or missing Twilio signature")
            return Response(status_code=403)
        call_sid = form.get("CallSid", "")
        direction = "outbound" if form.get("Direction", "").startswith("outbound") else "inbound"
        # The person on the other end: From on inbound calls, To on outbound ones.
        caller = form.get("To" if direction == "outbound" else "From", "")
        twiml = telephony.stream_twiml(public_url, tokens.mint(call_sid), direction, caller)
        return Response(content=twiml, media_type="application/xml")

    @app.post("/twilio/status")
    async def twilio_status(request: Request):
        if not public_url:
            return Response(status_code=404)
        form = {k: str(v) for k, v in (await request.form()).items()}
        url = public_url.rstrip("/") + "/twilio/status"
        if not telephony.valid_twilio_request(url, form, request.headers.get("x-twilio-signature")):
            logger.warning("rejected /twilio/status: bad or missing Twilio signature")
            return Response(status_code=403)
        if on_call_status:
            on_call_status(form.get("CallSid", ""), form.get("CallStatus", ""))
        return Response(status_code=204)

    @app.websocket("/twilio/stream")
    async def twilio_stream(ws: WebSocket):
        from pipecat.runner.utils import parse_telephony_websocket
        from pipecat.serializers.twilio import TwilioFrameSerializer
        from pipecat.transports.websocket.fastapi import (
            FastAPIWebsocketParams,
            FastAPIWebsocketTransport,
        )

        await ws.accept()
        kind, call = await parse_telephony_websocket(ws)
        params = call.get("body", {}) or {}
        call_sid = call["call_id"]
        if kind != "twilio" or not tokens.redeem(params.get("token"), call_sid):
            logger.warning("rejected media stream: no valid token")
            await ws.close(code=1008)
            return
        direction = params.get("direction", "inbound")
        channel = "sim" if sim else f"phone:{direction}"
        carrier = None if sim else [f"twilio-us-{direction}", "twilio-media-streams"]
        rt = agent.spec.realtime
        if agent.spec.mode == "realtime" and rt.engine == "direct":
            from callctl.live.bridge import run_live_call

            live_run: str | None = None
            try:
                live_run = await run_live_call(
                    agent,
                    ws,
                    call["stream_id"],
                    store,
                    channel=channel,
                    caller=params.get("caller") or None,
                    carrier=carrier,
                    end_call=None if sim else (lambda: telephony.hang_up(call_sid)),
                    do_transfer=None if sim else (lambda n: telephony.transfer(call_sid, n)),
                )
            except Exception as e:
                logger.error(f"phone session ended with error: {e}")
            finally:
                if on_call_end:
                    on_call_end(live_run, call_sid)
            return
        serializer = TwilioFrameSerializer(
            stream_sid=call["stream_id"],
            call_sid=call_sid,
            account_sid="" if sim else os.environ["TWILIO_ACCOUNT_SID"],
            auth_token="" if sim else os.environ["TWILIO_AUTH_TOKEN"],
            # A simulated call has no Twilio leg to hang up.
            params=TwilioFrameSerializer.InputParams(auto_hang_up=not sim),
        )
        transport = FastAPIWebsocketTransport(
            websocket=ws,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                add_wav_header=False,
                serializer=serializer,
            ),
        )

        async def do_transfer(number: str) -> bool:
            return await telephony.transfer(call_sid, number)

        run_id = None
        try:
            run_id = await run_session(
                agent,
                transport,
                store,
                channel=channel,
                do_transfer=None if sim else do_transfer,
                carrier=carrier,
                caller=params.get("caller") or None,
            )
        except Exception as e:
            logger.error(f"phone session ended with error: {e}")
        finally:
            if on_call_end:
                on_call_end(run_id, call_sid)

    if browser:
        from pipecat_ai_prebuilt.frontend import PipecatPrebuiltUI

        app.mount("/client", PipecatPrebuiltUI)
    return app
