"""An event handler that is still busy while the server keeps sending events."""

import asyncio
import contextlib
import json
import threading
import time

import pytest
import websockets
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from assemblyai.streaming.v3 import (
    AsyncRealTimeTranscriber,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriber,
    RealTimeTranscriberOptions,
    _base,
)

_PARAMS = RealTimeParameters(sample_rate=16000)
_EVENTS = 100

needs_max_queue = pytest.mark.skipif(
    int(websockets.__version__.split(".")[0]) < 14,
    reason="the sync client of websockets < 14 has no max_queue",
)


@contextlib.contextmanager
def _server():
    """Sends events, then pings and records whether the pong came."""
    ponged = []
    done = threading.Event()

    def handler(ws):
        with contextlib.suppress(ConnectionClosed):
            for order in range(_EVENTS):
                ws.send(json.dumps({"type": "SpeechStarted", "timestamp": order}))
                done.wait(0.005)
            ponged.append(ws.ping().wait(2))
            done.set()
            ws.recv(timeout=5)

    with serve(handler, "127.0.0.1", 0, close_timeout=0.1) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.socket.getsockname()[1]
        options = RealTimeTranscriberOptions(
            api_key="test", api_host=f"ws://127.0.0.1:{port}", connect_timeout=5
        )
        yield options, ponged, done


@needs_max_queue
def test_pings_are_answered_while_a_handler_is_busy():
    with _server() as (options, ponged, done):
        transcriber = RealTimeTranscriber(options)
        transcriber.on(RealTimeEvents.SpeechStarted, lambda *_: done.wait(5))
        transcriber.connect(_PARAMS)
        assert done.wait(5)
        transcriber.disconnect()

    assert ponged == [True]


@pytest.mark.asyncio
async def test_async_pings_are_answered_while_a_handler_is_busy():
    with _server() as (options, ponged, done):
        transcriber = AsyncRealTimeTranscriber(options)

        async def busy(*_):
            while not done.is_set():
                await asyncio.sleep(0.01)

        transcriber.on(RealTimeEvents.SpeechStarted, busy)
        await transcriber.connect(_PARAMS)
        await busy()
        await transcriber.disconnect()

    assert ponged == [True]


def test_a_busy_handler_is_not_taken_for_a_dead_network(monkeypatch):
    # Given: a handler that is busy for longer than a pong may take
    monkeypatch.setattr(_base, "_PING_INTERVAL_SEC", 0.2)
    monkeypatch.setattr(_base, "_LOST_AFTER_SEC", 0.5)
    events, errors = [], []

    def busy_once(_, event):
        events.append(event)
        if len(events) == 1:
            time.sleep(2)

    with _server() as (options, _, done):
        transcriber = RealTimeTranscriber(options)
        transcriber.on(RealTimeEvents.SpeechStarted, busy_once)
        transcriber.on(RealTimeEvents.Error, lambda _, e: errors.append(e))
        transcriber.connect(_PARAMS)
        assert done.wait(5)
        time.sleep(2)
        transcriber.disconnect()

    # Then: the session goes on, and no event is lost
    assert errors == []
    assert len(events) == _EVENTS


@pytest.mark.asyncio
async def test_async_a_busy_handler_is_not_taken_for_a_dead_network(monkeypatch):
    monkeypatch.setattr(_base, "_PING_INTERVAL_SEC", 0.2)
    monkeypatch.setattr(_base, "_LOST_AFTER_SEC", 0.5)
    events, errors = [], []

    async def busy_once(_, event):
        events.append(event)
        if len(events) == 1:
            await asyncio.sleep(2)

    with _server() as (options, _, _done):
        transcriber = AsyncRealTimeTranscriber(options)
        transcriber.on(RealTimeEvents.SpeechStarted, busy_once)
        transcriber.on(RealTimeEvents.Error, lambda _, e: errors.append(e))
        await transcriber.connect(_PARAMS)
        await asyncio.sleep(4)
        await transcriber.disconnect()

    assert errors == []
    assert len(events) == _EVENTS
