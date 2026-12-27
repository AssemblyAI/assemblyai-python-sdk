"""A network that goes away without closing the connection.

A local server accepts the connection and then does nothing, so no ping is
answered. It does not read either, so once the socket buffers are full the
client's next send blocks, as it does when nothing acknowledges the packets.
"""

import asyncio
import re
import socket
import threading
import time

import pytest
from websockets.sync.server import serve
from websockets.utils import accept_key

from assemblyai.streaming.v3 import (
    AsyncRealTimeTranscriber,
    Encoding,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriber,
    RealTimeTranscriberOptions,
    _base,
    async_client,
    client,
)

# An encoding whose duration the client does not know, so that the amount of
# audio does not add to the time disconnect(terminate=True) waits.
_PARAMS = RealTimeParameters(encoding=Encoding.ogg_opus)
# More than the buffers of both sockets take.
_A_LOT_OF_AUDIO = [b"\x00" * 65536] * 300


def _options(port):
    return RealTimeTranscriberOptions(
        api_key="test",
        api_host=f"ws://127.0.0.1:{port}",
        connect_timeout=5,
        terminate_timeout=0.2,
    )


@pytest.fixture
def dead_options():
    """Options for a server that does nothing after the handshake."""
    listener = socket.create_server(("127.0.0.1", 0))
    connections = []

    def accept():
        connection, _ = listener.accept()
        connections.append(connection)
        key = re.search(rb"(?i)sec-websocket-key: (\S+)", connection.recv(8192))[1]
        connection.sendall(
            b"HTTP/1.1 101 Switching Protocols\r\n"
            b"Upgrade: websocket\r\nConnection: Upgrade\r\n"
            b"Sec-WebSocket-Accept: " + accept_key(key.decode()).encode() + b"\r\n\r\n"
        )

    threading.Thread(target=accept, daemon=True).start()
    yield _options(listener.getsockname()[1])
    for open_socket in (listener, *connections):
        open_socket.close()


@pytest.fixture
def silent_options():
    """Options for a server that answers pings, and sends nothing else."""

    def read(ws):
        for _ in ws:
            pass

    with serve(read, "127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield _options(server.socket.getsockname()[1])


@pytest.fixture(autouse=True)
def short_close_wait(monkeypatch):
    for module in (client, async_client):
        monkeypatch.setattr(module, "_CLOSE_WAIT_SEC", 0.5)


@pytest.fixture
def short_limits(monkeypatch):
    monkeypatch.setattr(_base, "_PING_INTERVAL_SEC", 0.2)
    monkeypatch.setattr(_base, "_LOST_AFTER_SEC", 0.5)


@pytest.mark.parametrize("audio", [_A_LOT_OF_AUDIO, []], ids=["send blocks", "idle"])
def test_a_dead_network_is_reported_as_an_error(dead_options, short_limits, audio):
    # Given: a session on a network that is gone
    transcriber = RealTimeTranscriber(dead_options)
    errors = []
    reported = threading.Event()
    transcriber.on(
        RealTimeEvents.Error, lambda _, e: (errors.append(e), reported.set())
    )
    transcriber.connect(_PARAMS)
    transcriber.stream(audio)

    # Then: the Error handler hears about it once, and disconnect() returns
    assert reported.wait(10)
    transcriber.disconnect(terminate=True)
    assert [error.code for error in errors] == [1006]
    assert "Connection lost" in str(errors[0])
    assert not transcriber._write_thread.is_alive()
    assert not transcriber._read_thread.is_alive()


def test_a_silent_server_is_not_taken_for_a_dead_network(silent_options, short_limits):
    transcriber = RealTimeTranscriber(silent_options)
    errors = []
    transcriber.on(RealTimeEvents.Error, lambda _, e: errors.append(e))
    transcriber.connect(_PARAMS)

    time.sleep(3)

    assert errors == []
    assert transcriber._read_thread.is_alive()
    transcriber.disconnect()


def test_a_late_pong_is_no_loss_while_messages_arrive():
    # Given: a ping whose answer is overdue, since a slow uplink is still busy
    # with the audio before it
    transcriber = RealTimeTranscriber(_options(0))
    transcriber._pinged_at = time.monotonic() - 60
    transcriber._pong_received = lambda: False
    assert transcriber._connection_lost()

    # When: a message comes in
    transcriber._heard_at = time.monotonic()

    # Then: the connection is in use
    assert not transcriber._connection_lost()


@pytest.mark.parametrize("terminate", [True, False])
def test_disconnect_returns_while_a_send_is_blocked(dead_options, terminate):
    # Given: a session whose sends block
    transcriber = RealTimeTranscriber(dead_options)
    transcriber.connect(_PARAMS)
    transcriber.stream(_A_LOT_OF_AUDIO)
    time.sleep(0.5)

    # When: disconnecting
    disconnecting = threading.Thread(
        target=transcriber.disconnect, args=(terminate,), daemon=True
    )
    disconnecting.start()

    # Then: it returns, and leaves no thread behind
    disconnecting.join(timeout=10)
    assert not disconnecting.is_alive()
    assert not transcriber._write_thread.is_alive()
    assert not transcriber._read_thread.is_alive()


def test_a_dead_network_ends_the_wait_for_the_last_turns(dead_options, short_limits):
    # Given: a minute of audio that was sent at once
    transcriber = RealTimeTranscriber(dead_options)
    errors = []
    transcriber.on(RealTimeEvents.Error, lambda _, e: errors.append(e))
    transcriber.connect(RealTimeParameters(sample_rate=16000))
    transcriber.stream(b"\x00" * 64000)
    transcriber._note_sent(b"\x00" * 32000 * 60)

    # When: disconnecting
    started = time.monotonic()
    transcriber.disconnect(terminate=True)

    # Then: the wait ends when the connection is lost
    assert time.monotonic() - started < 10
    assert [error.code for error in errors] == [1006]


@pytest.mark.asyncio
@pytest.mark.parametrize("audio", [_A_LOT_OF_AUDIO, []], ids=["send blocks", "idle"])
async def test_async_a_dead_network_is_reported_as_an_error(
    dead_options, short_limits, audio
):
    transcriber = AsyncRealTimeTranscriber(dead_options)
    errors = []
    reported = asyncio.Event()
    transcriber.on(
        RealTimeEvents.Error, lambda _, e: (errors.append(e), reported.set())
    )
    await transcriber.connect(_PARAMS)
    await transcriber.stream(audio)

    await asyncio.wait_for(reported.wait(), 10)
    await asyncio.wait_for(transcriber.disconnect(terminate=True), 10)
    assert [error.code for error in errors] == [1006]
    assert "Connection lost" in str(errors[0])


@pytest.mark.asyncio
async def test_async_a_silent_server_is_not_taken_for_a_dead_network(
    silent_options, short_limits
):
    transcriber = AsyncRealTimeTranscriber(silent_options)
    errors = []
    transcriber.on(RealTimeEvents.Error, lambda _, e: errors.append(e))
    await transcriber.connect(_PARAMS)

    await asyncio.sleep(3)

    assert errors == []
    assert not transcriber._read_task.done()
    await transcriber.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminate", [True, False])
async def test_async_disconnect_returns_while_a_send_is_blocked(
    dead_options, terminate
):
    transcriber = AsyncRealTimeTranscriber(dead_options)
    await transcriber.connect(_PARAMS)
    await transcriber.stream(_A_LOT_OF_AUDIO)
    await asyncio.sleep(0.5)

    await asyncio.wait_for(transcriber.disconnect(terminate=terminate), 10)


@pytest.mark.asyncio
async def test_async_a_dead_network_ends_the_wait_for_the_last_turns(
    dead_options, short_limits
):
    transcriber = AsyncRealTimeTranscriber(dead_options)
    errors = []
    transcriber.on(RealTimeEvents.Error, lambda _, e: errors.append(e))
    await transcriber.connect(RealTimeParameters(sample_rate=16000))
    await transcriber.stream(b"\x00" * 64000)
    transcriber._note_sent(b"\x00" * 32000 * 60)

    await asyncio.wait_for(transcriber.disconnect(terminate=True), 10)
    assert [error.code for error in errors] == [1006]
