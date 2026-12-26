import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from types import SimpleNamespace

import pytest
from websockets.exceptions import InvalidStatus

from assemblyai.streaming.v3 import (
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriber,
    RealTimeTranscriberOptions,
)


class Socket:
    def __init__(self):
        self.incoming = queue.Queue()
        self.incoming.put(
            json.dumps(
                {
                    "type": "Begin",
                    "id": "offline-session",
                    "expires_at": "2030-01-01T00:00:00Z",
                }
            )
        )
        self.sent = []
        self.audio_sent = threading.Event()
        self.closed = False

    def recv(self, timeout=1):
        try:
            return self.incoming.get(timeout=min(timeout, 0.05))
        except queue.Empty:
            raise TimeoutError

    def send(self, data):
        assert not self.closed
        self.sent.append(data)
        if isinstance(data, bytes):
            self.audio_sent.set()
        elif json.loads(data)["type"] == "Terminate":
            self.incoming.put(json.dumps({"type": "Termination"}))

    def close(self):
        self.closed = True


@pytest.fixture
def client():
    transcriber = RealTimeTranscriber(
        RealTimeTranscriberOptions(
            api_key="offline-test",
            max_connection_retries=0,
            connection_retry_delay=0,
        )
    )
    yield transcriber
    transcriber.disconnect()
    transcriber._client._http_client.close()
    assert not transcriber._read_thread.is_alive()
    assert not transcriber._write_thread.is_alive()


def params():
    return RealTimeParameters(sample_rate=16000, speech_model="universal-3-5-pro")


@pytest.mark.parametrize("disconnect_first", [False, True])
def test_repeated_connect_does_not_allocate_socket(client, mocker, disconnect_first):
    socket = Socket()
    connect = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect", return_value=socket
    )
    begun = threading.Event()
    client.on(RealTimeEvents.Begin, lambda c, e: begun.set())
    client.connect(params())
    assert begun.wait(2)
    client.stream(b"\0" * 3200)
    assert socket.audio_sent.wait(2)
    assert socket.sent == [b"\0" * 3200]
    if disconnect_first:
        client.disconnect()
        assert socket.closed
    with pytest.raises(RuntimeError) as error:
        client.connect(params())
    assert connect.call_count == 1
    assert "create a new instance" in str(error.value)
    client.disconnect()
    assert socket.closed


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("offline timeout"), InvalidStatus(SimpleNamespace(status_code=401))],
)
def test_failed_handshake_consumes_client(client, mocker, failure):
    connect = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect", side_effect=failure
    )
    errors = []
    client.on(RealTimeEvents.Error, lambda c, e: errors.append(e))
    client.connect(params())
    assert len(errors) == 1
    with pytest.raises(RuntimeError, match="create a new instance"):
        client.connect(params())
    assert connect.call_count == 1


def test_concurrent_connect_reserves_before_handshake(client, mocker):
    entered = threading.Event()
    release = threading.Event()
    socket = Socket()

    def handshake(*args, **kwargs):
        assert not entered.is_set(), "unexpected second handshake"
        entered.set()
        assert release.wait(2)
        return socket

    connect = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect", side_effect=handshake
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(client.connect, params())
        try:
            assert entered.wait(2)
            with pytest.raises(RuntimeError, match="create a new instance"):
                client.connect(params())
        finally:
            release.set()
            first.result(timeout=3)
    assert connect.call_count == 1
    client.disconnect()
    assert socket.closed


def test_internal_handshake_retry_still_streams(client, mocker):
    client._options.max_connection_retries = 1
    socket = Socket()
    connect = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        side_effect=[TimeoutError("offline timeout"), socket],
    )
    terminated = threading.Event()
    client.on(RealTimeEvents.Termination, lambda c, e: terminated.set())
    client.connect(params())
    client.stream(b"\0" * 3200)
    assert socket.audio_sent.wait(2)
    client.disconnect(terminate=True)
    assert terminated.is_set()
    assert socket.closed
    assert connect.call_count == 2


@pytest.mark.parametrize("thread_name", ["_read_thread", "_write_thread"])
def test_thread_start_failure_closes_owned_socket(client, mocker, thread_name):
    socket = Socket()
    connect = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect", return_value=socket
    )
    mocker.patch.object(
        getattr(client, thread_name), "start", side_effect=RuntimeError("cannot start")
    )
    with pytest.raises(RuntimeError, match="cannot start"):
        client.connect(params())
    assert socket.closed
    with pytest.raises(RuntimeError, match="create a new instance"):
        client.connect(params())
    assert connect.call_count == 1


@pytest.mark.parametrize("terminate", [False, True])
def test_disconnect_during_handshake_ends_the_session(client, mocker, terminate):
    # Given: a connect() held inside the handshake
    entered = threading.Event()
    release = threading.Event()
    socket = Socket()

    def handshake(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return socket

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect", side_effect=handshake
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        connecting = executor.submit(client.connect, params())
        try:
            assert entered.wait(2)
            # When: another thread disconnects, then the handshake completes
            disconnecting = executor.submit(client.disconnect, terminate=terminate)
            wait([disconnecting], timeout=0.2)
        finally:
            release.set()
        wait([connecting, disconnecting], timeout=3)

    # Then: the session that opened after disconnect() is ended, by closing the
    # socket or by the queued Terminate (the server then closes)
    terminated = any("Terminate" in str(message) for message in socket.sent)
    assert socket.closed or terminated


def test_disconnect_during_handshake_stops_the_retries(client, mocker):
    # Given: a first attempt that is still running when disconnect() is called
    client._options.max_connection_retries = 1
    entered = threading.Event()
    release = threading.Event()
    socket = Socket()

    def handshake(*args, **kwargs):
        if entered.is_set():
            return socket
        entered.set()
        assert release.wait(2)
        raise TimeoutError("offline timeout")

    connect = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect", side_effect=handshake
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        connecting = executor.submit(client.connect, params())
        try:
            assert entered.wait(2)
            # When: another thread disconnects, then the attempt fails
            disconnecting = executor.submit(client.disconnect)
            wait([disconnecting], timeout=0.2)
        finally:
            release.set()
        wait([connecting, disconnecting], timeout=3)

    # Then: no new session is opened after the disconnect
    assert connect.call_count == 1


def test_connect_after_disconnect_does_not_open_a_session(client, mocker):
    # Given: a client that was disconnected before it connected
    connect = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect", return_value=Socket()
    )
    client.disconnect()

    # When: it connects
    client.connect(params())

    # Then: no session is opened
    assert connect.call_count == 0
