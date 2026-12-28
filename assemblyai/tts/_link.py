"""How a Text-to-Speech session notices that its connection is lost."""

import asyncio
import socket
import threading
import time
from typing import Any, Optional

# Seconds between two WebSocket pings to the API.
PING_INTERVAL = 10.0


class LinkWatch:
    """
    Pings the API, and drops the connection when nothing has come back for two
    pings, an answer included: 20 to 30 seconds after it was lost. A link that
    died without being closed (a lost network, a dropped NAT mapping, a hung
    proxy) reports nothing itself, so its audio would be waited for without
    end.

    The API answers pings also while it has nothing to send, so a silent
    session is not a lost one. Nor is a slow one: there the answer waits
    behind the audio, so a frame counts as well.

    `listen()` notes when a frame arrives. That can be long before the session
    takes it in, since a handler first plays what came before it.
    """

    def __init__(self) -> None:
        self.lost = False
        self._heard_at = 0.0
        self._pinged_at = 0.0
        self._unanswered = 0

    def listen(self, ws: Any) -> None:
        """Notes when `recv()` of websockets' threading client returns."""

        recv = ws.recv

        def noted() -> Any:
            raw = recv()
            self._heard_at = time.monotonic()
            return raw

        ws.recv = noted

    def listen_async(self, ws: Any) -> None:
        """The same for websockets' asyncio client."""

        recv = ws.recv

        async def noted() -> Any:
            raw = await recv()
            self._heard_at = time.monotonic()
            return raw

        ws.recv = noted

    def run(self, ws: Any, stopped: threading.Event) -> None:
        """Watches websockets' threading client, on a thread of its own."""

        pong: Optional[threading.Event] = None
        while not stopped.wait(PING_INTERVAL):
            if self._is_lost(pong is None or pong.is_set()):
                try:  # ends the receiver's `recv()`
                    ws.socket.shutdown(socket.SHUT_RDWR)
                except OSError:  # closed already
                    pass
                return
            try:
                pong = ws.ping()
            except Exception:  # the connection has ended
                return

    async def run_async(self, ws: Any, stopped: asyncio.Event) -> None:
        """Watches websockets' asyncio client, as a task of its own."""

        pong: Any = None
        while True:
            try:
                await asyncio.wait_for(stopped.wait(), timeout=PING_INTERVAL)
                return
            except asyncio.TimeoutError:
                pass
            if self._is_lost(pong is None or pong.done()):
                ws.transport.abort()
                return
            try:
                pong = await ws.ping()
            except Exception:  # the connection has ended
                return
            # A ping still open when the connection ends gets an exception,
            # which asyncio logs unless it is looked at.
            pong.add_done_callback(lambda done: done.cancelled() or done.exception())

    def _is_lost(self, answered: bool) -> bool:
        """Called before each ping: whether the last ones brought nothing."""

        heard = answered or self._heard_at > self._pinged_at
        self._unanswered = 0 if heard else self._unanswered + 1
        self._pinged_at = time.monotonic()
        self.lost = self._unanswered == 2
        return self.lost
