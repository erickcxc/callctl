"""One GPT-Live session over the primary WebSocket.

Send `session.start`, wait for `session.started`, then stream audio and context while a
reader task hands every server event to the handlers registered for its type. Closing
sends `session.close` and waits for `session.closed`, which carries the reason and the
billable seconds; a socket that drops without it did not finalize cleanly.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger

from callctl.live import protocol

Handler = Callable[[dict[str, Any]], Awaitable[None] | None]


class LiveError(Exception):
    """The Live session could not start or failed."""


class LiveSession:
    def __init__(self, url: str | None = None, key_env: str = "OPENAI_API_KEY") -> None:
        self.url = url or protocol.LIVE_URL
        self.key_env = key_env
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._handlers: dict[str, list[Handler]] = {}
        self._started = asyncio.Event()
        self._closed = asyncio.Event()
        self.session: dict[str, Any] = {}
        self.closed: dict[str, Any] | None = None  # the session.closed event
        self.errors: list[dict[str, Any]] = []

    def on(self, event_type: str, handler: Handler) -> None:
        """Run `handler` for every server event of this type ("*" for all)."""
        self._handlers.setdefault(event_type, []).append(handler)

    @property
    def open(self) -> bool:
        return self._ws is not None and not self._closed.is_set()

    async def start(self, config: dict[str, Any], timeout: float = 10) -> dict[str, Any]:
        from websockets.asyncio.client import connect

        key = os.environ.get(self.key_env)
        if not key:
            raise LiveError(f"{self.key_env} is not set")
        from websockets.exceptions import InvalidStatus, WebSocketException

        try:
            self._ws = await connect(
                self.url,
                additional_headers={"Authorization": f"Bearer {key}"},
                max_size=None,
                open_timeout=timeout,
            )
        except InvalidStatus as e:  # 401 bad key, 429 rate limit, 5xx
            raise LiveError(
                f"the Live API refused the connection: HTTP {e.response.status_code}"
            ) from e
        except (OSError, TimeoutError, WebSocketException) as e:
            raise LiveError(f"cannot reach the Live API: {e}") from e
        self._reader = asyncio.create_task(self._read())
        await self.send(protocol.session_start(config))
        started = asyncio.ensure_future(self._started.wait())
        closed = asyncio.ensure_future(self._closed.wait())
        done, pending = await asyncio.wait(
            {started, closed}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        for t in pending:
            t.cancel()
        if not self._started.is_set():
            await self._shutdown()
            why = self.errors[-1] if self.errors else "no session.started in time"
            raise LiveError(f"session did not start: {why}")
        return self.session

    async def send(self, event: dict[str, Any]) -> None:
        if self._ws is None or self._closed.is_set():
            return
        try:
            await self._ws.send(json.dumps(event))
        except Exception as e:  # the socket died; the reader records the close
            logger.debug(f"live send failed: {e}")

    async def close(self, timeout: float = 5) -> dict[str, Any] | None:
        """Ask the server to close and wait for session.closed (reason and usage)."""
        if self._ws is not None and not self._closed.is_set():
            await self.send(protocol.session_close())
            try:
                await asyncio.wait_for(self._closed.wait(), timeout)
            except TimeoutError:
                logger.warning("live session: no session.closed in time")
        await self._shutdown()
        return self.closed

    async def wait_closed(self) -> None:
        await self._closed.wait()

    @property
    def lost(self) -> bool:
        """The socket closed without session.closed: the server never finalized."""
        return self._closed.is_set() and self.closed is None

    async def _shutdown(self) -> None:
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
        if self._reader and self._reader is not asyncio.current_task():
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        self._closed.set()

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                await self._dispatch(event)
        except Exception as e:
            logger.debug(f"live socket closed: {e}")
        finally:
            self._closed.set()

    async def _dispatch(self, event: dict[str, Any]) -> None:
        kind = event.get("type", "")
        if kind == "session.started":
            self.session = event.get("session") or {}
            self._started.set()
        elif kind == "session.closed":
            self.closed = event
        elif kind == "error":
            self.errors.append(event.get("error") or event)
            logger.warning(f"live error: {event.get('error') or event}")
        for handler in [*self._handlers.get(kind, []), *self._handlers.get("*", [])]:
            try:
                result = handler(event)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.exception(f"live handler for {kind} failed")
        if kind == "session.closed":
            self._closed.set()
