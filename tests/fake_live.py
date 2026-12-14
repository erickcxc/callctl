"""A scripted stand-in for the GPT-Live primary WebSocket, for tests with no network.

It speaks the documented protocol: session.start -> session.started, each context append
-> its .appended ack, session.close -> session.closed with usage. Tests push any other
server event with `emit`, and read what the client sent from `received`.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from websockets.asyncio.server import serve


class FakeLive:
    def __init__(
        self,
        *,
        start_error: dict | None = None,
        seconds: int = 42,
        refuse: int | None = None,
        script: Any = None,
    ) -> None:
        # script(event, fake): an async hook run on every client event after the built-in
        # replies, for tests that need the server to answer (speak a line, play a clip).
        self.script = script
        self.refuse = refuse  # answer the HTTP upgrade with this status (401, 429, 500)
        self.received: list[dict[str, Any]] = []
        self.auth: str | None = None
        self.start_error = start_error
        self.seconds = seconds
        self._conn: Any = None
        self._server: Any = None
        self.connected = asyncio.Event()
        self.url = ""

    async def __aenter__(self) -> FakeLive:
        def check(conn: Any, request: Any) -> Any:
            if self.refuse:
                return conn.respond(self.refuse, "refused\n")
            return None

        self._server = await serve(self._handle, "127.0.0.1", 0, process_request=check)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._server.close()
        await self._server.wait_closed()

    def types(self) -> list[str]:
        return [e["type"] for e in self.received]

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.received if e["type"] == kind]

    async def emit(self, event: dict[str, Any]) -> None:
        await self.connected.wait()
        await self._conn.send(json.dumps(event))

    async def drop(self) -> None:
        """Close the socket with no session.closed, like a lost connection."""
        await self._conn.close()

    async def _handle(self, conn: Any) -> None:
        self._conn = conn
        self.auth = conn.request.headers.get("Authorization")
        self.connected.set()
        try:
            async for raw in conn:
                event = json.loads(raw)
                self.received.append(event)
                kind = event["type"]
                eid = event.get("event_id")
                if kind == "session.start":
                    if self.start_error:
                        await conn.send(json.dumps({"type": "error", "error": self.start_error}))
                        await conn.close()
                        return
                    session = {"id": "live_test", "status": "active", **event["session"]}
                    await conn.send(json.dumps({"type": "session.started", "session": session}))
                elif kind.endswith(".append") and kind != "session.input_audio.append":
                    ack = kind.removesuffix(".append") + ".appended"
                    await conn.send(
                        json.dumps({"type": ack, "client_event_id": eid, "start_ms": 0})
                    )
                if self.script and kind != "session.close":
                    await self.script(event, self)
                if kind == "session.close":
                    await conn.send(
                        json.dumps(
                            {
                                "type": "session.closed",
                                "reason": "close_requested",
                                "client_event_id": eid,
                                "usage": {"seconds": self.seconds},
                            }
                        )
                    )
                    await conn.close()
                    return
        except Exception:
            pass


class FakeTwilio:
    """The Twilio side of a media stream, as the server's accepted websocket sees it."""

    def __init__(self) -> None:
        self.inbox: asyncio.Queue[str] = asyncio.Queue()
        self.sent: list[dict[str, Any]] = []
        self.closed = False

    async def receive_text(self) -> str:
        if self.closed:
            raise RuntimeError("closed")
        return await self.inbox.get()

    async def send_text(self, text: str) -> None:
        if self.closed:
            raise RuntimeError("closed")
        self.sent.append(json.loads(text))

    async def close(self) -> None:
        self.closed = True

    def push(self, msg: dict[str, Any]) -> None:
        self.inbox.put_nowait(json.dumps(msg))

    def of(self, event: str) -> list[dict[str, Any]]:
        return [m for m in self.sent if m.get("event") == event]


def fn_call(call_id: str, name: str, args: dict | str) -> dict:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {
        "type": "response.event",
        "delegation_id": "del_1",
        "event": {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            },
        },
    }


async def until(cond, timeout: float = 3.0) -> None:
    for _ in range(int(timeout / 0.01)):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met in time")
