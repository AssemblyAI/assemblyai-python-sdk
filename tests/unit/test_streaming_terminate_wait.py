"""How long ``disconnect(terminate=True)`` waits for the end of the session."""

import contextlib
import json
import threading
import time

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from assemblyai.streaming.v3 import (
    AsyncRealTimeTranscriber,
    Encoding,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriber,
    RealTimeTranscriberOptions,
)

_PARAMS = RealTimeParameters(sample_rate=16000)


def _silence(seconds):
    return b"\x00" * int(32000 * seconds)


@contextlib.contextmanager
def _server(answers_after, terminate_timeout=0.5, stays_open=False):
    """Silent for ``answers_after`` seconds after Terminate, then sends a last
    event and the Termination, and closes the connection unless ``stays_open``."""

    def handler(ws):
        with contextlib.suppress(ConnectionClosed):
            while "Terminate" not in str(ws.recv()):
                pass
            with contextlib.suppress(TimeoutError):
                ws.recv(timeout=answers_after)
            ws.send(json.dumps({"type": "SpeechStarted", "timestamp": 1}))
            ws.send(json.dumps({"type": "Termination"}))
            if stays_open:
                ws.recv(timeout=5)

    with serve(handler, "127.0.0.1", 0, close_timeout=0.1) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield RealTimeTranscriberOptions(
            api_key="test",
            api_host=f"ws://127.0.0.1:{server.socket.getsockname()[1]}",
            connect_timeout=5,
            terminate_timeout=terminate_timeout,
        )


def _record(transcriber):
    events = []
    for event in RealTimeEvents:
        transcriber.on(event, lambda _, e, name=event.name: events.append((name, e)))
    return events


def _names(events):
    return [name for name, _ in events]


def test_terminate_waits_for_audio_sent_faster_than_real_time():
    # Given: 3 s of audio sent at once, which the server works off in 1.5 s
    with _server(answers_after=1.5) as options:
        transcriber = RealTimeTranscriber(options)
        events = _record(transcriber)
        transcriber.connect(_PARAMS)
        transcriber.stream([_silence(0.5)] * 6)

        # When: disconnecting with a terminate_timeout of 0.5 s
        transcriber.disconnect(terminate=True)

    # Then: the end of the session is not cut off
    assert _names(events) == ["SpeechStarted", "Termination"]


def test_terminate_that_gives_up_is_reported_as_an_error():
    # Given: next to no audio, and a server that does not answer
    with _server(answers_after=10) as options:
        transcriber = RealTimeTranscriber(options)
        events = _record(transcriber)
        transcriber.connect(_PARAMS)
        transcriber.stream(_silence(0.1))

        # When: disconnecting
        started = time.monotonic()
        transcriber.disconnect(terminate=True)
        took = time.monotonic() - started

    # Then: the wait ends after terminate_timeout, and the app hears about it
    assert took < 5
    assert _names(events) == ["Error"]
    assert "last turns may be missing" in str(events[0][1])


@pytest.mark.parametrize("stays_open", [False, True])
def test_terminate_dispatches_what_arrived_while_a_handler_was_busy(stays_open):
    # Given: a handler that takes longer than terminate_timeout, and a server
    # that has answered meanwhile
    with _server(answers_after=0, stays_open=stays_open) as options:
        transcriber = RealTimeTranscriber(options)
        transcriber.on(RealTimeEvents.SpeechStarted, lambda *_: time.sleep(1))
        events = _record(transcriber)
        transcriber.connect(_PARAMS)
        transcriber.stream(_silence(0.1))

        # When: disconnecting
        transcriber.disconnect(terminate=True)

    # Then: the message behind the busy handler is not lost, and since it says
    # that the session has ended, there is no Error
    assert _names(events) == ["SpeechStarted", "Termination"]


def test_terminate_gives_up_although_events_keep_coming():
    # Given: a server that goes on sending events after Terminate
    def handler(ws):
        with contextlib.suppress(ConnectionClosed):
            while "Terminate" not in str(ws.recv()):
                pass
            for order in range(50):
                ws.send(json.dumps({"type": "SpeechStarted", "timestamp": order}))
                with contextlib.suppress(TimeoutError):
                    ws.recv(timeout=0.2)

    with serve(handler, "127.0.0.1", 0, close_timeout=0.1) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        transcriber = RealTimeTranscriber(
            RealTimeTranscriberOptions(
                api_key="test",
                api_host=f"ws://127.0.0.1:{server.socket.getsockname()[1]}",
                connect_timeout=5,
                terminate_timeout=0.5,
            )
        )
        events = _record(transcriber)
        transcriber.connect(_PARAMS)
        transcriber.stream(_silence(0.1))

        # When: disconnecting
        started = time.monotonic()
        transcriber.disconnect(terminate=True)
        took = time.monotonic() - started

    # Then: the wait ends after terminate_timeout
    assert took < 5
    assert _names(events)[-1] == "Error"


def test_terminate_timeout_of_zero_does_not_wait():
    with _server(answers_after=10, terminate_timeout=0) as options:
        transcriber = RealTimeTranscriber(options)
        events = _record(transcriber)
        transcriber.connect(_PARAMS)
        transcriber.stream([_silence(0.5)] * 20)

        started = time.monotonic()
        transcriber.disconnect(terminate=True)

    assert time.monotonic() - started < 5
    assert _names(events) == []


@pytest.mark.asyncio
async def test_async_terminate_waits_for_audio_sent_faster_than_real_time():
    with _server(answers_after=1.5) as options:
        transcriber = AsyncRealTimeTranscriber(options)
        events = _record(transcriber)
        await transcriber.connect(_PARAMS)
        await transcriber.stream([_silence(0.5)] * 6)

        await transcriber.disconnect(terminate=True)

    assert _names(events) == ["SpeechStarted", "Termination"]


@pytest.mark.asyncio
async def test_async_terminate_that_gives_up_is_reported_as_an_error():
    with _server(answers_after=10) as options:
        transcriber = AsyncRealTimeTranscriber(options)
        events = _record(transcriber)
        await transcriber.connect(_PARAMS)
        await transcriber.stream(_silence(0.1))

        started = time.monotonic()
        await transcriber.disconnect(terminate=True)
        took = time.monotonic() - started

    assert took < 5
    assert _names(events) == ["Error"]
    assert "last turns may be missing" in str(events[0][1])


@pytest.mark.asyncio
async def test_async_terminate_timeout_of_zero_does_not_wait():
    with _server(answers_after=10, terminate_timeout=0) as options:
        transcriber = AsyncRealTimeTranscriber(options)
        events = _record(transcriber)
        await transcriber.connect(_PARAMS)
        await transcriber.stream([_silence(0.5)] * 20)

        started = time.monotonic()
        await transcriber.disconnect(terminate=True)

    assert time.monotonic() - started < 5
    assert _names(events) == []


@pytest.mark.parametrize(
    ("params", "seconds"),
    [
        (RealTimeParameters(sample_rate=16000), 2),
        (RealTimeParameters(sample_rate=8000, encoding=Encoding.pcm_mulaw), 8),
        # The size of compressed audio does not give its duration
        (RealTimeParameters(encoding=Encoding.ogg_opus), 0),
    ],
)
def test_the_wait_follows_the_duration_of_the_audio(params, seconds):
    transcriber = RealTimeTranscriber(
        RealTimeTranscriberOptions(api_key="test", terminate_timeout=5)
    )
    transcriber._set_audio_format(params)
    transcriber._note_sent(b"\x00" * 64000)

    left = transcriber._termination_wait_left(time.monotonic())
    assert left == pytest.approx(5 + seconds, abs=0.5)


def test_audio_sent_in_real_time_adds_nothing_to_the_wait():
    transcriber = RealTimeTranscriber(
        RealTimeTranscriberOptions(api_key="test", terminate_timeout=5)
    )
    transcriber._set_audio_format(_PARAMS)
    for _ in range(5):
        transcriber._note_sent(_silence(0.05))
        time.sleep(0.05)

    left = transcriber._termination_wait_left(time.monotonic())
    assert left == pytest.approx(5, abs=0.2)
