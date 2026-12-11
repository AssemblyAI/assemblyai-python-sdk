import asyncio
import json
import logging
from urllib.parse import urlencode

import pytest
from pytest_httpx import HTTPXMock
from pytest_mock import MockFixture
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.frames import Close

from assemblyai.streaming.v3 import (
    AsyncStreamingClient,
    SpeechModel,
    StreamingClientOptions,
    StreamingEvents,
    StreamingParameters,
    StreamingPiiPolicy,
)
from assemblyai.streaming.v3.models import TerminateSession

pytestmark = pytest.mark.asyncio


def _default_params() -> StreamingParameters:
    return StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
    )


class _FakeAsyncWebSocket:
    """Programmable async websocket stand-in for driving AsyncStreamingClient
    in tests. Inbound messages are queued via ``push_message`` /
    ``push_close``; outbound sends accumulate in ``sent``.
    """

    def __init__(self, send_raises=None):
        self._inbound: "asyncio.Queue[object]" = asyncio.Queue()
        self._send_raises = send_raises
        self.sent: list = []
        self.send_call_count = 0
        self.close_call_count = 0
        self._closed = False

    def push_message(self, data) -> None:
        self._inbound.put_nowait(data)

    def push_close(self, exc: BaseException) -> None:
        self._inbound.put_nowait(exc)

    async def recv(self):
        item = await self._inbound.get()
        if isinstance(item, BaseException):
            raise item
        return item

    async def send(self, data) -> None:
        self.send_call_count += 1
        if self._send_raises is not None:
            # As with websockets, once send() has raised the close, recv()
            # returns the frames already received and then raises it too.
            self.push_close(self._send_raises)
            raise self._send_raises
        self.sent.append(data)

    async def close(self) -> None:
        self.close_call_count += 1
        self._closed = True


def _patch_connect(mocker: MockFixture, fake_ws):
    """Patch ``websocket_connect_async`` to return the given fake websocket."""

    async def fake_connect(uri, additional_headers=None, **_kwargs):
        fake_connect.uri = uri
        fake_connect.additional_headers = additional_headers
        return fake_ws

    fake_connect.uri = None
    fake_connect.additional_headers = None
    mocker.patch(
        "assemblyai.streaming.v3.async_client.websocket_connect_async",
        new=fake_connect,
    )
    return fake_connect


async def _wait_for_tasks(client: AsyncStreamingClient, timeout: float = 2.0) -> None:
    """Wait until both read/write tasks have exited and stop is set. Raises
    ``AssertionError`` on timeout so stalls fail tests deterministically
    instead of silently passing."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        read_done = client._read_task is None or client._read_task.done()
        write_done = client._write_task is None or client._write_task.done()
        if read_done and write_done and client._stop_event.is_set():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(
        f"AsyncStreamingClient read/write tasks did not finish within {timeout}s"
    )


async def test_client_connect_builds_uri_and_headers(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    fake_connect = _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    params = _default_params()
    await client.connect(params)

    expected_qs = urlencode(
        {
            "sample_rate": params.sample_rate,
            "speech_model": str(params.speech_model),
        }
    )
    assert fake_connect.uri == f"wss://api.example.com/v3/ws?{expected_qs}"
    assert fake_connect.additional_headers["Authorization"] == "test"
    assert fake_connect.additional_headers["AssemblyAI-Version"] == "2025-05-12"
    assert "AssemblyAI/1.0" in fake_connect.additional_headers["User-Agent"]

    await client.disconnect()


async def test_client_connect_with_token(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    fake_connect = _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(token="tok-value", api_host="api.example.com")
    )
    await client.connect(_default_params())

    assert fake_connect.additional_headers["Authorization"] == "tok-value"

    await client.disconnect()


async def test_client_connect_with_speaker_labels_revision_interval(
    mocker: MockFixture,
):
    # Given: speaker_labels plus a mid-stream revision cadence
    fake_ws = _FakeAsyncWebSocket()
    fake_connect = _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    # When: connecting
    await client.connect(
        StreamingParameters(
            sample_rate=16000,
            speech_model=SpeechModel.universal_streaming_english,
            speaker_labels=True,
            speaker_labels_revision_interval_ms=120_000,
        )
    )

    # Then: the query string carries the GA param name and value
    assert "speaker_labels=True" in fake_connect.uri
    assert "speaker_labels_revision_interval_ms=120000" in fake_connect.uri

    await client.disconnect()


async def test_client_connect_with_granular_location_pii_policies(
    mocker: MockFixture,
):
    # Given: client + granular location PII policies
    fake_ws = _FakeAsyncWebSocket()
    fake_connect = _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    # When: connecting
    await client.connect(
        StreamingParameters(
            sample_rate=16000,
            speech_model=SpeechModel.universal_streaming_english,
            redact_pii=True,
            redact_pii_policies=[
                StreamingPiiPolicy.location_city,
                StreamingPiiPolicy.location_state,
            ],
        )
    )

    # Then: query string carries both granular location policies
    assert "redact_pii=True" in fake_connect.uri
    assert "location_city" in fake_connect.uri
    assert "location_state" in fake_connect.uri

    await client.disconnect()


async def test_client_connect_with_extended_pii_policies(
    mocker: MockFixture,
):
    # Given: client + extended entity PII policies
    fake_ws = _FakeAsyncWebSocket()
    fake_connect = _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    # When: connecting
    await client.connect(
        StreamingParameters(
            sample_rate=16000,
            speech_model=SpeechModel.universal_streaming_english,
            redact_pii=True,
            redact_pii_policies=[
                StreamingPiiPolicy.corporate_action,
                StreamingPiiPolicy.financial_metric,
                StreamingPiiPolicy.medical_code,
                StreamingPiiPolicy.product,
            ],
        )
    )

    # Then: query string carries extended policies
    assert "redact_pii=True" in fake_connect.uri
    assert "corporate_action" in fake_connect.uri
    assert "financial_metric" in fake_connect.uri
    assert "medical_code" in fake_connect.uri
    assert "product" in fake_connect.uri

    await client.disconnect()


async def test_stream_bytes_writes_to_socket(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    await client.stream(b"\x00" * 320)

    # Give the write task a moment to drain the queue.
    for _ in range(50):
        if fake_ws.sent:
            break
        await asyncio.sleep(0.01)

    assert fake_ws.sent == [b"\x00" * 320]

    await client.disconnect()


async def test_stream_sync_iterable(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    chunks = [b"a", b"bb", b"ccc"]
    await client.stream(iter(chunks))

    for _ in range(50):
        if len(fake_ws.sent) == 3:
            break
        await asyncio.sleep(0.01)

    assert fake_ws.sent == chunks

    await client.disconnect()


async def test_stream_async_iterable(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    async def gen():
        for chunk in (b"x", b"yy", b"zzz"):
            yield chunk

    await client.stream(gen())

    for _ in range(50):
        if len(fake_ws.sent) == 3:
            break
        await asyncio.sleep(0.01)

    assert fake_ws.sent == [b"x", b"yy", b"zzz"]

    await client.disconnect()


async def test_disconnect_terminate_sends_terminate_then_closes(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    # Short terminate_timeout: this fake server never replies with a
    # TerminationEvent, so disconnect's graceful wait should time out fast.
    client = AsyncStreamingClient(
        StreamingClientOptions(
            api_key="test", api_host="api.example.com", terminate_timeout=0.2
        )
    )
    await client.connect(_default_params())

    await client.disconnect(terminate=True)

    sent_terminate = [
        s for s in fake_ws.sent if isinstance(s, str) and "Terminate" in s
    ]
    assert len(sent_terminate) == 1
    assert fake_ws.close_call_count >= 1


async def test_disconnect_terminate_waits_for_termination_event(mocker: MockFixture):
    # Given: a server that replies to the Terminate frame with a
    # TerminationEvent (as in production).
    termination_json = json.dumps(
        {
            "type": "Termination",
            "audio_duration_seconds": 12,
            "session_duration_seconds": 13,
        }
    )

    class _TerminateAwareAsyncWS(_FakeAsyncWebSocket):
        async def send(self, data) -> None:
            await super().send(data)
            if isinstance(data, str) and '"Terminate"' in data:
                self.push_message(termination_json)

    fake_ws = _TerminateAwareAsyncWS()
    _patch_connect(mocker, fake_ws)
    received = []

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Termination, lambda c, e: received.append(e))
    await client.connect(_default_params())

    # When: disconnecting gracefully
    await client.disconnect(terminate=True)

    # Then: the TerminationEvent was dispatched before disconnect returned.
    assert len(received) == 1
    assert received[0].audio_duration_seconds == 12


async def test_begin_event_dispatched_to_handler(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    received = []

    def on_begin(_client, event):
        received.append(event)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Begin, on_begin)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps(
            {
                "type": "Begin",
                "id": "abc",
                "expires_at": "2030-01-01T00:00:00",
            }
        )
    )

    for _ in range(50):
        if received:
            break
        await asyncio.sleep(0.01)

    assert len(received) == 1
    assert received[0].id == "abc"

    await client.disconnect()


async def test_async_handler_is_awaited(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    seen = []

    async def on_begin(_client, event):
        await asyncio.sleep(0)
        seen.append(event.id)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Begin, on_begin)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps(
            {"type": "Begin", "id": "async-id", "expires_at": "2030-01-01T00:00:00"}
        )
    )

    for _ in range(50):
        if seen:
            break
        await asyncio.sleep(0.01)

    assert seen == ["async-id"]

    await client.disconnect()


async def test_sync_and_async_handlers_can_mix(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    sync_seen = []
    async_seen = []

    def sync_handler(_client, event):
        sync_seen.append(event.id)

    async def async_handler(_client, event):
        async_seen.append(event.id)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Begin, sync_handler)
    client.on(StreamingEvents.Begin, async_handler)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps({"type": "Begin", "id": "mix", "expires_at": "2030-01-01T00:00:00"})
    )

    for _ in range(50):
        if sync_seen and async_seen:
            break
        await asyncio.sleep(0.01)

    assert sync_seen == ["mix"]
    assert async_seen == ["mix"]

    await client.disconnect()


async def test_error_event_then_close_fires_only_once(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.ERROR)
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    received = []

    def on_error(_client, err):
        received.append(err)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, on_error)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps({"type": "Error", "error": "Invalid API key", "error_code": 4001})
    )
    fake_ws.push_close(ConnectionClosed(rcvd=Close(4001, "Not Authorized"), sent=None))

    await _wait_for_tasks(client)

    assert len(received) == 1
    assert str(received[0]) == "Invalid API key"
    assert received[0].code == 4001

    error_logs = [
        rec
        for rec in caplog.records
        if "Streaming error" in rec.message and "4001" in rec.message
    ]
    close_logs = [
        rec
        for rec in caplog.records
        if "Connection closed" in rec.message and "4001" in rec.message
    ]
    assert len(error_logs) == 1
    # ``_report_server_error`` closes the websocket locally and sets stop, so
    # the read loop exits before the pushed trailing close is recv'd. No close
    # log is emitted in this path — the Error event already captured the cause.
    assert close_logs == []

    await client.disconnect()


async def test_server_error_without_trailing_close_tears_down(mocker: MockFixture):
    """Regression: a server ``Error`` frame with no trailing close must still
    drive the read loop to exit. Without local teardown in
    ``_report_server_error``, ``await ws.recv()`` would block indefinitely."""
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    received = []

    def on_error(_client, err):
        received.append(err)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, on_error)
    await client.connect(_default_params())

    # Push an Error frame and nothing else — no trailing close.
    fake_ws.push_message(
        json.dumps({"type": "Error", "error": "boom", "error_code": 4002})
    )

    # If teardown is missing this raises AssertionError after timeout.
    await _wait_for_tasks(client)

    assert len(received) == 1
    assert received[0].code == 4002
    assert fake_ws.close_call_count >= 1

    await client.disconnect()


async def test_clean_close_emits_no_error_or_log(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.ERROR)
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    received = []

    def on_error(_client, err):
        received.append(err)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, on_error)
    await client.connect(_default_params())

    fake_ws.push_close(ConnectionClosed(rcvd=Close(1000, "session ended"), sent=None))

    await _wait_for_tasks(client)

    assert received == []
    error_logs = [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert error_logs == []

    await client.disconnect()


async def test_turn_handler_exception_does_not_kill_read_task(mocker: MockFixture):
    """A raising Turn handler must not propagate out of the read task; the
    next inbound message should still be delivered."""
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    seen = []

    def bad_handler(_client, _turn):
        raise RuntimeError("boom")

    def good_handler(_client, turn):
        seen.append(turn.end_of_turn)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Turn, bad_handler)
    client.on(StreamingEvents.Turn, good_handler)
    await client.connect(_default_params())

    turn_payload = {
        "type": "Turn",
        "turn_order": 1,
        "turn_is_formatted": False,
        "end_of_turn": False,
        "transcript": "hello",
        "end_of_turn_confidence": 0.5,
        "words": [],
    }
    fake_ws.push_message(json.dumps(turn_payload))
    fake_ws.push_message(json.dumps({**turn_payload, "turn_order": 2}))

    for _ in range(100):
        if len(seen) == 2:
            break
        await asyncio.sleep(0.01)

    assert seen == [False, False]

    await client.disconnect()


async def test_warning_handler_exception_does_not_kill_read_task(mocker: MockFixture):
    """A raising Warning handler must not propagate out of the read task."""
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    received = []

    def bad_handler(_client, _warning):
        raise RuntimeError("boom")

    def good_handler(_client, warning):
        received.append(warning.warning_code)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Warning, bad_handler)
    client.on(StreamingEvents.Warning, good_handler)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps({"type": "Warning", "warning": "first", "warning_code": 1})
    )
    fake_ws.push_message(
        json.dumps({"type": "Warning", "warning": "second", "warning_code": 2})
    )

    for _ in range(100):
        if len(received) == 2:
            break
        await asyncio.sleep(0.01)

    assert received == [1, 2]

    await client.disconnect()


async def test_stream_before_connect_raises_runtime_error():
    """``stream()`` called before ``connect()`` must raise RuntimeError rather
    than silently dropping data. Silent drop would diverge from the sync client
    (which buffers pre-connect data) in a way that's easy to miss — explicit
    failure surfaces the misuse."""
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    async def gen():
        yield b"x"

    for data in (b"\x00" * 10, iter([b"a", b"b"]), gen()):
        with pytest.raises(RuntimeError, match="not connected"):
            await client.stream(data)


async def test_set_params_before_connect_raises_runtime_error():
    from assemblyai.streaming.v3 import (
        StreamingSessionParameters,
    )

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    with pytest.raises(RuntimeError, match="not connected"):
        await client.set_params(StreamingSessionParameters(min_turn_silence=200))


async def test_force_endpoint_before_connect_raises_runtime_error():
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    with pytest.raises(RuntimeError, match="not connected"):
        await client.force_endpoint()


async def test_stream_after_close_is_noop(mocker: MockFixture):
    """Post-close ``stream()`` must stay a silent no-op so user cleanup paths
    (e.g. a finally block draining a queue) don't have to wrap each call in
    try/except. Pre-connect raise + post-close no-op gives both: misuse is
    loud, cleanup is quiet."""
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    # Simulate a clean close — read task exits, _stop_event is set.
    fake_ws.push_close(ConnectionClosed(rcvd=Close(1000, "bye"), sent=None))
    await _wait_for_tasks(client)

    # No raise: post-close stream is safe for cleanup.
    await client.stream(b"\x00" * 10)
    await client.disconnect()


async def test_handler_exception_does_not_block_shutdown(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    def bad_handler(_client, _err):
        raise RuntimeError("boom")

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, bad_handler)
    await client.connect(_default_params())

    fake_ws.push_close(ConnectionClosed(rcvd=Close(1011, "server error"), sent=None))

    await _wait_for_tasks(client)
    # If the handler exception had escaped, _wait_for_tasks would time out.
    assert client._read_task.done()

    await client.disconnect()


@pytest.mark.parametrize(
    "code, reason, expected_message, expected_reason",
    [
        (
            3006,
            "Invalid parameter: keyterms_prompt exceeds 100 terms",
            "Input validation error: Invalid parameter: keyterms_prompt exceeds 100 terms",
            "Invalid parameter: keyterms_prompt exceeds 100 terms",
        ),
        (3006, "", "Input validation error", None),
        (1008, "Invalid API key", "Invalid API key", "Invalid API key"),
    ],
)
async def test_close_error_keeps_the_server_close_reason(
    mocker: MockFixture, code, reason, expected_message, expected_reason
):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)
    received = []

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, lambda _client, err: received.append(err))
    await client.connect(_default_params())

    fake_ws.push_close(ConnectionClosed(rcvd=Close(code, reason), sent=None))
    await _wait_for_tasks(client)

    assert len(received) == 1
    assert str(received[0]) == expected_message
    assert received[0].code == code
    assert received[0].reason == expected_reason

    await client.disconnect()


async def test_invalid_status_during_connect_dispatches_error(mocker: MockFixture):
    received = []

    def on_error(_client, err):
        received.append(err)

    response = type("R", (), {"status_code": 401})()
    err = InvalidStatus(response=response)

    async def failing_connect(*_args, **_kwargs):
        raise err

    mocker.patch(
        "assemblyai.streaming.v3.async_client.websocket_connect_async",
        new=failing_connect,
    )

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, on_error)

    await client.connect(_default_params())

    assert len(received) == 1
    assert received[0].code == 401
    assert "HTTP 401" in str(received[0])


async def test_terminate_session_bypasses_stop_gate(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    # Pre-set stop, then queue a TerminateSession directly. The write loop must
    # still send it before exiting.
    client._stop_event.set()
    await client._write_queue.put(TerminateSession())

    for _ in range(100):
        if fake_ws.send_call_count >= 1:
            break
        await asyncio.sleep(0.01)

    assert fake_ws.send_call_count >= 1
    assert any(isinstance(s, str) and "Terminate" in s for s in fake_ws.sent)

    await client.disconnect()


async def test_create_temporary_token(mocker: MockFixture):
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    captured = {}

    async def fake_get(self, url, params=None):
        captured["url"] = url
        captured["params"] = params

        class R:
            def raise_for_status(self_inner):
                pass

            def json(self_inner):
                return {"token": "tmp-tok"}

        return R()

    mocker.patch("httpx.AsyncClient.get", new=fake_get)

    token = await client.create_temporary_token(
        expires_in_seconds=60, max_session_duration_seconds=600
    )
    assert token == "tmp-tok"
    assert captured["url"] == "/v3/token"
    assert captured["params"] == {
        "expires_in_seconds": 60,
        "max_session_duration_seconds": 600,
    }

    await client._client.aclose()


async def test_create_temporary_token_forwards_zero_expires(mocker: MockFixture):
    """Regression: ``expires_in_seconds=0`` must reach the server (so it can
    reject it with a clear error) rather than being silently dropped by a
    falsy check."""
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    captured = {}

    async def fake_get(self, url, params=None):
        captured["params"] = params

        class R:
            def raise_for_status(self_inner):
                pass

            def json(self_inner):
                return {"token": "tmp-tok"}

        return R()

    mocker.patch("httpx.AsyncClient.get", new=fake_get)

    await client.create_temporary_token(expires_in_seconds=0)

    assert captured["params"] == {"expires_in_seconds": 0}

    await client._client.aclose()


@pytest.mark.parametrize(
    "api_host, expected_url",
    [
        ("api.example.com", "https://api.example.com/v3/token?expires_in_seconds=60"),
        (
            "wss://api.example.com",
            "https://api.example.com/v3/token?expires_in_seconds=60",
        ),
        ("ws://127.0.0.1:8080", "http://127.0.0.1:8080/v3/token?expires_in_seconds=60"),
    ],
)
async def test_create_temporary_token_derives_http_scheme_from_api_host(
    httpx_mock: HTTPXMock, api_host: str, expected_url: str
):
    httpx_mock.add_response(json={"token": "tmp-tok"})
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host=api_host)
    )

    assert await client.create_temporary_token(expires_in_seconds=60) == "tmp-tok"
    assert str(httpx_mock.get_request().url) == expected_url

    await client._client.aclose()


async def test_connect_twice_raises(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    with pytest.raises(RuntimeError, match="already been connected"):
        await client.connect(_default_params())

    await client.disconnect()


async def test_connect_after_handshake_failure_raises(mocker: MockFixture):
    """Regression: a failed connect leaves ``_connection_closed_reported`` set
    and ``_stop_event`` set. A second ``connect()`` attempt on the same client
    must surface a clear error, not silently produce a dead read/write loop."""
    response = type("R", (), {"status_code": 401})()
    err = InvalidStatus(response=response)

    async def failing_connect(*_args, **_kwargs):
        raise err

    mocker.patch(
        "assemblyai.streaming.v3.async_client.websocket_connect_async",
        new=failing_connect,
    )

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    await client.connect(_default_params())

    with pytest.raises(RuntimeError, match="already been connected"):
        await client.connect(_default_params())


async def test_set_params_enqueues_update_configuration(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    from assemblyai.streaming.v3.models import (
        StreamingSessionParameters,
    )

    await client.set_params(
        StreamingSessionParameters(end_of_turn_confidence_threshold=0.5)
    )

    for _ in range(100):
        update_frames = [
            s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
        ]
        if update_frames:
            break
        await asyncio.sleep(0.01)

    update_frames = [
        s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
    ]
    assert len(update_frames) == 1
    payload = json.loads(update_frames[0])
    assert payload["type"] == "UpdateConfiguration"
    assert payload["end_of_turn_confidence_threshold"] == 0.5

    await client.disconnect()


async def test_set_params_with_agent_context(mocker: MockFixture):
    # Given: a connected async streaming client
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    from assemblyai.streaming.v3.models import (
        StreamingSessionParameters,
    )

    # When: set_params is called with agent_context mid-stream
    await client.set_params(
        StreamingSessionParameters(agent_context="What is your account number?")
    )

    for _ in range(100):
        update_frames = [
            s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
        ]
        if update_frames:
            break
        await asyncio.sleep(0.01)

    # Then: an UpdateConfiguration frame carrying agent_context is sent
    update_frames = [
        s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
    ]
    assert len(update_frames) == 1
    payload = json.loads(update_frames[0])
    assert payload["type"] == "UpdateConfiguration"
    assert payload["agent_context"] == "What is your account number?"

    await client.disconnect()


async def test_set_params_with_language_codes(mocker: MockFixture):
    # Given: a connected async streaming client
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    from assemblyai.streaming.v3.models import (
        StreamingSessionParameters,
    )

    # When: set_params is called with language_codes mid-stream
    await client.set_params(StreamingSessionParameters(language_codes=["en", "es"]))

    for _ in range(100):
        update_frames = [
            s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
        ]
        if update_frames:
            break
        await asyncio.sleep(0.01)

    # Then: an UpdateConfiguration frame carrying language_codes is sent
    update_frames = [
        s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
    ]
    assert len(update_frames) == 1
    payload = json.loads(update_frames[0])
    assert payload["type"] == "UpdateConfiguration"
    assert payload["language_codes"] == ["en", "es"]

    await client.disconnect()


async def test_set_params_with_empty_language_codes_clears_steering(
    mocker: MockFixture,
):
    # Given: a connected async streaming client
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    from assemblyai.streaming.v3.models import (
        StreamingSessionParameters,
    )

    # When: set_params is called with an empty language_codes list (the
    # server-side "clear steering" signal)
    await client.set_params(StreamingSessionParameters(language_codes=[]))

    for _ in range(100):
        update_frames = [
            s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
        ]
        if update_frames:
            break
        await asyncio.sleep(0.01)

    # Then: the empty list survives serialization (exclude_none must not drop
    # it) so the server can clear steering
    update_frames = [
        s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
    ]
    assert len(update_frames) == 1
    payload = json.loads(update_frames[0])
    assert payload["type"] == "UpdateConfiguration"
    assert payload["language_codes"] == []

    await client.disconnect()


async def test_set_params_with_session_heartbeat(mocker: MockFixture):
    # Given: a connected async streaming client
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    from assemblyai.streaming.v3.models import (
        StreamingSessionParameters,
    )

    # When: set_params is called with session_heartbeat mid-stream
    await client.set_params(StreamingSessionParameters(session_heartbeat=True))

    for _ in range(100):
        update_frames = [
            s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
        ]
        if update_frames:
            break
        await asyncio.sleep(0.01)

    # Then: an UpdateConfiguration frame carrying session_heartbeat is sent
    update_frames = [
        s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
    ]
    assert len(update_frames) == 1
    payload = json.loads(update_frames[0])
    assert payload["type"] == "UpdateConfiguration"
    assert payload["session_heartbeat"] is True

    await client.disconnect()


async def test_heartbeat_event_dispatched_to_handler(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    received = []

    def on_heartbeat(_client, event):
        received.append(event)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Heartbeat, on_heartbeat)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps(
            {
                "type": "Heartbeat",
                "total_audio_received_ms": 45000,
                "total_duration_ms": 45205,
                "realtime_factor": 0.9964,
                "max_speech_probability": 0.999954,
            }
        )
    )

    for _ in range(50):
        if received:
            break
        await asyncio.sleep(0.01)

    from assemblyai.streaming.v3.models import HeartbeatEvent

    assert len(received) == 1
    assert isinstance(received[0], HeartbeatEvent)
    assert received[0].total_audio_received_ms == 45000
    assert received[0].total_duration_ms == 45205
    assert received[0].realtime_factor == 0.9964
    assert received[0].max_speech_probability == 0.999954

    await client.disconnect()


async def test_set_params_with_acknowledge_silence(mocker: MockFixture):
    # Given: a connected async streaming client
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    from assemblyai.streaming.v3.models import (
        StreamingSessionParameters,
    )

    # When: set_params is called with acknowledge_silence mid-stream
    await client.set_params(StreamingSessionParameters(acknowledge_silence=True))

    for _ in range(100):
        update_frames = [
            s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
        ]
        if update_frames:
            break
        await asyncio.sleep(0.01)

    # Then: an UpdateConfiguration frame carrying acknowledge_silence is sent
    update_frames = [
        s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
    ]
    assert len(update_frames) == 1
    payload = json.loads(update_frames[0])
    assert payload["type"] == "UpdateConfiguration"
    assert payload["acknowledge_silence"] is True

    await client.disconnect()


async def test_silence_event_dispatched_to_handler(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    received = []

    def on_silence(_client, event):
        received.append(event)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Silence, on_silence)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps(
            {
                "type": "Silence",
                "start_ms": 12000,
                "end_ms": 13000,
            }
        )
    )

    for _ in range(50):
        if received:
            break
        await asyncio.sleep(0.01)

    from assemblyai.streaming.v3.models import SilenceEvent

    assert len(received) == 1
    assert isinstance(received[0], SilenceEvent)
    assert received[0].start_ms == 12000
    assert received[0].end_ms == 13000

    await client.disconnect()


async def test_force_endpoint_enqueues_force_endpoint_frame(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    await client.force_endpoint()

    for _ in range(100):
        force_frames = [
            s for s in fake_ws.sent if isinstance(s, str) and "ForceEndpoint" in s
        ]
        if force_frames:
            break
        await asyncio.sleep(0.01)

    force_frames = [
        s for s in fake_ws.sent if isinstance(s, str) and "ForceEndpoint" in s
    ]
    assert len(force_frames) == 1
    payload = json.loads(force_frames[0])
    assert payload["type"] == "ForceEndpoint"

    await client.disconnect()


async def test_keep_alive_before_connect_raises_runtime_error():
    # Given: a client that has never connected
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    # When/Then: keep_alive raises rather than silently dropping the frame
    with pytest.raises(RuntimeError, match="not connected"):
        await client.keep_alive()


async def test_keep_alive_sends_keep_alive_frame(mocker: MockFixture):
    # Given: a connected async client over a fake websocket
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    # When: keep_alive is called
    await client.keep_alive()

    # Then: a single KeepAlive frame is written to the websocket
    for _ in range(100):
        keep_alive_frames = [
            s for s in fake_ws.sent if isinstance(s, str) and "KeepAlive" in s
        ]
        if keep_alive_frames:
            break
        await asyncio.sleep(0.01)

    keep_alive_frames = [
        s for s in fake_ws.sent if isinstance(s, str) and "KeepAlive" in s
    ]
    assert len(keep_alive_frames) == 1
    payload = json.loads(keep_alive_frames[0])
    assert payload["type"] == "KeepAlive"

    await client.disconnect()


async def test_warning_event_dispatched_to_handler(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    received = []

    def on_warning(_client, event):
        received.append(event)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Warning, on_warning)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps({"type": "Warning", "warning": "slow audio", "warning_code": 1234})
    )

    for _ in range(100):
        if received:
            break
        await asyncio.sleep(0.01)

    assert len(received) == 1
    assert received[0].warning == "slow audio"
    assert received[0].warning_code == 1234

    await client.disconnect()


async def test_termination_event_sets_stop_and_dispatches(mocker: MockFixture):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    received = []

    def on_termination(_client, event):
        received.append(event)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Termination, on_termination)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps(
            {
                "type": "Termination",
                "audio_duration_seconds": 12,
                "session_duration_seconds": 15,
            }
        )
    )

    # Termination sets stop_event but doesn't close the socket; wait for the
    # handler to fire and stop_event to flip.
    for _ in range(100):
        if received and client._stop_event is not None and client._stop_event.is_set():
            break
        await asyncio.sleep(0.01)

    assert len(received) == 1
    assert client._stop_event is not None
    assert client._stop_event.is_set()

    await client.disconnect()


async def test_disconnect_before_connect_is_safe_noop(mocker: MockFixture):
    """``disconnect()`` is safe before ``connect()``. With the httpx client
    lazy-constructed (no work done in ``__init__``), there is nothing to close
    on a never-used client, so ``aclose`` should not be invoked."""
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    closed = []

    async def fake_aclose(self):
        closed.append(True)

    mocker.patch("httpx.AsyncClient.aclose", new=fake_aclose)

    await client.disconnect()

    # Nothing was ever instantiated, so nothing to close.
    assert closed == []
    assert client._read_task is None
    assert client._write_task is None


async def test_construct_only_does_not_instantiate_httpx_client(
    mocker: MockFixture,
):
    """Constructing an ``AsyncStreamingClient`` and never calling
    ``connect()`` / ``create_temporary_token()`` / ``disconnect()`` must not
    instantiate an ``httpx.AsyncClient`` — otherwise an unused client leaks
    the pool. The HTTP client should be built lazily on first use."""
    import httpx

    constructed = []
    real_init = httpx.AsyncClient.__init__

    def counting_init(self, *args, **kwargs):
        constructed.append(True)
        return real_init(self, *args, **kwargs)

    mocker.patch.object(httpx.AsyncClient, "__init__", counting_init)

    AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    assert constructed == [], (
        "AsyncStreamingClient should not eagerly instantiate httpx.AsyncClient; "
        "got constructions: " + str(constructed)
    )


async def test_async_context_manager_calls_disconnect_on_exit(mocker: MockFixture):
    """``async with AsyncStreamingClient(opts) as c:`` must invoke
    ``disconnect()`` on block exit so callers can't forget cleanup."""
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    async with AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    ) as client:
        await client.connect(_default_params())
        await client.stream(b"\x00" * 32)

    # On exit, disconnect should have torn down read/write tasks.
    assert client._read_task is not None and client._read_task.done()
    assert client._write_task is not None and client._write_task.done()
    assert client._stop_event is not None and client._stop_event.is_set()


async def test_async_context_manager_disconnect_runs_on_exception(
    mocker: MockFixture,
):
    """Exception inside the ``async with`` body must still trigger
    ``disconnect()`` so the websocket / http client don't leak when user
    code raises."""
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    class _Boom(Exception):
        pass

    client_ref = {}

    with pytest.raises(_Boom):
        async with AsyncStreamingClient(
            StreamingClientOptions(api_key="test", api_host="api.example.com")
        ) as client:
            client_ref["c"] = client
            await client.connect(_default_params())
            raise _Boom()

    client = client_ref["c"]
    assert client._stop_event is not None and client._stop_event.is_set()
    assert client._websocket is None or fake_ws.close_call_count >= 1


async def test_disconnect_closes_http_client_when_used(mocker: MockFixture):
    """Once the lazy ``httpx.AsyncClient`` has been instantiated (by a call
    that goes through HTTP — e.g. ``create_temporary_token``), ``disconnect``
    must close it so the pool doesn't leak."""
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    async def fake_get(self, url, params=None):
        class _R:
            def raise_for_status(self):
                pass

            def json(self):
                return {"token": "t"}

        return _R()

    mocker.patch("httpx.AsyncClient.get", new=fake_get)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())
    # Force the http client to be instantiated.
    await client.create_temporary_token(expires_in_seconds=60)

    closed = []

    async def fake_aclose(self):
        closed.append(True)

    mocker.patch("httpx.AsyncClient.aclose", new=fake_aclose)

    await client.disconnect()

    assert closed == [True]


async def test_server_error_dedups_concurrent_write_side_close(mocker: MockFixture):
    """Regression: a slow async ``on_error`` handler must not race a concurrent
    write-side ``ConnectionClosed`` into a duplicate dispatch. The
    ``_server_error_reported`` flag is set synchronously before the first
    ``await`` in ``_report_server_error`` — this test locks in that ordering."""
    close_exc = ConnectionClosed(rcvd=Close(1011, "send-side close"), sent=None)
    fake_ws = _FakeAsyncWebSocket(send_raises=close_exc)
    _patch_connect(mocker, fake_ws)

    received = []
    handler_started = asyncio.Event()
    handler_release = asyncio.Event()

    async def slow_on_error(_client, err):
        received.append(err)
        handler_started.set()
        await handler_release.wait()

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, slow_on_error)
    await client.connect(_default_params())

    # Push a server Error frame; the read task enters the slow handler.
    fake_ws.push_message(
        json.dumps({"type": "Error", "error": "boom", "error_code": 4002})
    )
    await asyncio.wait_for(handler_started.wait(), timeout=1.0)

    # While the handler is parked, trigger a write-side close concurrently.
    await client.stream(b"\x00" * 32)
    for _ in range(50):
        if fake_ws.send_call_count >= 1:
            break
        await asyncio.sleep(0.01)

    # Release the handler; the read task finishes dispatch and exits.
    handler_release.set()

    await _wait_for_tasks(client)

    assert len(received) == 1, (
        f"expected exactly one on_error despite concurrent write-side close, "
        f"got {received}"
    )
    assert received[0].code == 4002

    await client.disconnect()


async def test_disconnect_during_slow_handler_tears_down(mocker: MockFixture):
    """Regression: ``disconnect()`` while an async handler is parked in a long
    ``await`` must cleanly cancel the read task. ``CancelledError`` is a
    ``BaseException`` (not ``Exception``), so it propagates through
    ``_invoke_handler`` and out of the read task — ``disconnect()`` then
    completes the cleanup."""
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    handler_started = asyncio.Event()

    async def slow_handler(_client, _event):
        handler_started.set()
        await asyncio.sleep(60)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Begin, slow_handler)
    await client.connect(_default_params())

    fake_ws.push_message(
        json.dumps({"type": "Begin", "id": "abc", "expires_at": "2030-01-01T00:00:00"})
    )
    await asyncio.wait_for(handler_started.wait(), timeout=1.0)

    # disconnect() should not hang waiting for the parked sleep — the read
    # task is cancelled, CancelledError propagates, and disconnect returns.
    await asyncio.wait_for(client.disconnect(), timeout=2.0)

    assert client._read_task.done()


async def test_write_side_close_is_dispatched_when_read_short_circuits_on_stop(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    """Regression: if the read task observes ``_stop_event`` at the top of its
    loop (e.g. after processing a buffered message) before its next ``recv()``
    raises, the write task must still dispatch the connection-closed event.
    Previously the write task only set stop and exited, so this close went
    unreported."""
    caplog.set_level(logging.ERROR)

    close_exc = ConnectionClosed(rcvd=Close(1011, "send-side close"), sent=None)
    fake_ws = _FakeAsyncWebSocket(send_raises=close_exc)
    _patch_connect(mocker, fake_ws)

    received = []

    def on_error(_client, err):
        received.append(err)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, on_error)
    await client.connect(_default_params())

    # Queue a write so the write task hits send() and raises ConnectionClosed.
    await client.stream(b"\x00" * 32)

    # Wait for write task to finish dispatching the close.
    for _ in range(200):
        if received:
            break
        await asyncio.sleep(0.01)

    assert len(received) == 1, (
        f"expected exactly one on_error from write-side close, got {received}"
    )
    assert received[0].code == 1011

    await client.disconnect()


def _turn_json(order: int, text: str) -> str:
    return json.dumps(
        {
            "type": "Turn",
            "turn_order": order,
            "turn_is_formatted": True,
            "end_of_turn": True,
            "transcript": text,
            "end_of_turn_confidence": 0.9,
            "words": [],
        }
    )


async def test_final_turn_and_error_frame_survive_a_write_side_close(
    mocker: MockFixture,
):
    # Given: the server sends Turn 0, Turn 1, an Error frame and its close, and
    # the write task sees the close while the Turn 0 handler is still running
    close_exc = ConnectionClosed(
        rcvd=Close(1011, "See Error message for details"), sent=None
    )
    fake_ws = _FakeAsyncWebSocket(send_raises=close_exc)
    _patch_connect(mocker, fake_ws)
    events = []
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    async def on_turn(_client, turn):
        events.append(f"Turn {turn.turn_order}")
        if turn.turn_order == 0:
            await asyncio.wait({client._write_task}, timeout=2.0)

    client.on(StreamingEvents.Turn, on_turn)
    client.on(
        StreamingEvents.Error, lambda _client, e: events.append(f"Error {e.code}: {e}")
    )
    await client.connect(_default_params())

    # When: audio is queued and the server's frames arrive
    await client.stream(bytes(320))
    fake_ws.push_message(_turn_json(0, "first turn"))
    fake_ws.push_message(_turn_json(1, "second turn"))
    fake_ws.push_message(
        json.dumps(
            {
                "type": "Error",
                "error_code": 1011,
                "error": "Transcription worker lost; please reconnect",
            }
        )
    )
    fake_ws.push_close(close_exc)
    await _wait_for_tasks(client)

    # Then: the final Turn is delivered and on_error carries the Error frame's
    # message rather than the close reason
    assert client._write_task.done()
    assert events == [
        "Turn 0",
        "Turn 1",
        "Error 1011: Transcription worker lost; please reconnect",
    ]

    await client.disconnect()


_ASYNC_CONNECT_PATH = (
    "assemblyai.streaming.v3.async_client."
    "websocket_connect_async"
)


async def test_connect_retries_transient_failure_then_succeeds(mocker: MockFixture):
    # Given: the handshake fails twice transiently, then succeeds (default 2
    # retries → 3 attempts).
    fake_ws = _FakeAsyncWebSocket()
    attempts = {"n": 0}

    async def flaky_connect(uri, additional_headers=None, **_kwargs):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TimeoutError()
        return fake_ws

    mocker.patch(_ASYNC_CONNECT_PATH, new=flaky_connect)
    errors = []
    client = AsyncStreamingClient(
        StreamingClientOptions(
            api_key="test", api_host="api.example.com", connection_retry_delay=0
        )
    )
    client.on(StreamingEvents.Error, lambda c, e: errors.append(e))

    # When: connect() retries through the transient failures.
    await client.connect(_default_params())

    # Then: it makes three attempts, binds the websocket, and reports no error.
    assert attempts["n"] == 3
    assert client._websocket is fake_ws
    assert errors == []

    await client.disconnect()


async def test_connect_exhausts_retries_then_reports_error(mocker: MockFixture):
    # Given: the handshake fails transiently on every attempt.
    attempts = {"n": 0}

    async def failing_connect(*_args, **_kwargs):
        attempts["n"] += 1
        raise TimeoutError()

    mocker.patch(_ASYNC_CONNECT_PATH, new=failing_connect)
    errors = []
    client = AsyncStreamingClient(
        StreamingClientOptions(
            api_key="test",
            api_host="api.example.com",
            max_connection_retries=2,
            connection_retry_delay=0,
        )
    )
    client.on(StreamingEvents.Error, lambda c, e: errors.append(e))

    # When: connect() exhausts all attempts.
    await client.connect(_default_params())

    # Then: it makes 1 + max_connection_retries attempts and dispatches one error.
    assert attempts["n"] == 3
    assert len(errors) == 1


async def test_connect_timeout_is_honored_then_retried(mocker: MockFixture):
    # Given: a handshake that hangs past the (tiny) configured connect_timeout.
    attempts = {"n": 0}

    async def hanging_connect(*_args, **_kwargs):
        attempts["n"] += 1
        await asyncio.sleep(10)

    mocker.patch(_ASYNC_CONNECT_PATH, new=hanging_connect)
    errors = []
    client = AsyncStreamingClient(
        StreamingClientOptions(
            api_key="test",
            api_host="api.example.com",
            connect_timeout=0.01,
            max_connection_retries=1,
            connection_retry_delay=0,
        )
    )
    client.on(StreamingEvents.Error, lambda c, e: errors.append(e))

    # When: connect() aborts each hung attempt at the timeout and retries once.
    await client.connect(_default_params())

    # Then: both attempts time out and a single error is reported.
    assert attempts["n"] == 2
    assert len(errors) == 1


async def test_connect_timeout_above_the_websockets_default_reaches_websockets(
    mocker: MockFixture,
):
    # Given: websockets' connect recorded, and a connect_timeout above its
    # 10 s default open_timeout
    fake_ws = _FakeAsyncWebSocket()
    calls = []

    async def ws_connect(uri, **kwargs):
        calls.append(kwargs)
        return fake_ws

    mocker.patch("assemblyai.streaming.v3.async_client._ws_connect", new=ws_connect)
    client = AsyncStreamingClient(
        StreamingClientOptions(
            api_key="test", api_host="api.example.com", connect_timeout=20.0
        )
    )

    # When: the client connects
    await client.connect(_default_params())

    # Then: websockets bounds the handshake by connect_timeout, not its default
    assert [kwargs["open_timeout"] for kwargs in calls] == [20.0]

    await client.disconnect()


async def test_connect_does_not_retry_invalid_status(mocker: MockFixture):
    # Given: the server rejects the handshake at the HTTP layer (401).
    attempts = {"n": 0}
    response = type("R", (), {"status_code": 401})()

    async def failing_connect(*_args, **_kwargs):
        attempts["n"] += 1
        raise InvalidStatus(response=response)

    mocker.patch(_ASYNC_CONNECT_PATH, new=failing_connect)
    errors = []
    client = AsyncStreamingClient(
        StreamingClientOptions(
            api_key="test",
            api_host="api.example.com",
            max_connection_retries=5,
            connection_retry_delay=0,
        )
    )
    client.on(StreamingEvents.Error, lambda c, e: errors.append(e))

    # When: connect() is called.
    await client.connect(_default_params())

    # Then: the HTTP rejection is not retried — a single attempt, single error.
    assert attempts["n"] == 1
    assert len(errors) == 1
    assert errors[0].code == 401


async def test_an_http_rejection_from_the_installed_websockets_client_is_not_retried():
    # Given: a local server that answers every WebSocket upgrade with HTTP 401,
    # reached through whichever websockets client is installed (the legacy one
    # raises InvalidStatusCode, the current one InvalidStatus)
    attempts = []

    async def reject(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        attempts.append(1)
        writer.write(
            b"HTTP/1.1 401 Unauthorized\r\n"
            b"Content-Length: 0\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(reject, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    errors = []
    client = AsyncStreamingClient(
        StreamingClientOptions(
            api_key="test",
            api_host=f"ws://127.0.0.1:{port}",
            connection_retry_delay=0,
        )
    )
    client.on(StreamingEvents.Error, lambda c, e: errors.append(e))

    # When: connect() is called
    try:
        await client.connect(_default_params())
    finally:
        server.close()
        await server.wait_closed()

    # Then: one handshake, and on_error gets the HTTP status
    assert len(attempts) == 1
    assert [(e.code, str(e)) for e in errors] == [
        (401, "WebSocket handshake rejected (HTTP 401)")
    ]


@pytest.mark.parametrize("wrap", [bytearray, memoryview])
async def test_stream_accepts_bytes_like_buffer(mocker: MockFixture, wrap):
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)

    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    await client.stream(wrap(b"\x01\x02\x03"))
    await client.stream(iter([wrap(b"ab"), wrap(b"cd")]))

    for _ in range(50):
        if len(fake_ws.sent) >= 3:
            break
        await asyncio.sleep(0.01)

    assert fake_ws.sent == [b"\x01\x02\x03", b"ab", b"cd"]

    await client.disconnect()


async def _wait_for_update_frames(fake_ws) -> list:
    for _ in range(100):
        update_frames = [
            s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
        ]
        if update_frames:
            return update_frames
        await asyncio.sleep(0.01)
    return []


async def test_set_params_sends_mode(mocker: MockFixture):
    # Given: a connected async streaming client
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    from assemblyai.streaming.v3.models import (
        StreamingMode,
        StreamingSessionParameters,
    )

    # When: set_params switches to manual mode with a new silence cap
    await client.set_params(
        StreamingSessionParameters(mode=StreamingMode.manual, max_turn_silence=1500)
    )

    # Then: one UpdateConfiguration frame carries both fields
    update_frames = await _wait_for_update_frames(fake_ws)
    assert len(update_frames) == 1
    assert json.loads(update_frames[0]) == {
        "type": "UpdateConfiguration",
        "mode": "manual",
        "max_turn_silence": 1500,
    }

    await client.disconnect()


async def test_update_configuration_sends_keyword_fields(mocker: MockFixture):
    # Given: a connected async streaming client
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    # When: update_configuration is called with keyword arguments
    await client.update_configuration(mode="balanced", continuous_partials=True)

    # Then: one UpdateConfiguration frame carries both fields
    update_frames = await _wait_for_update_frames(fake_ws)
    assert len(update_frames) == 1
    assert json.loads(update_frames[0]) == {
        "type": "UpdateConfiguration",
        "mode": "balanced",
        "continuous_partials": True,
    }

    await client.disconnect()


async def test_update_configuration_unknown_field_raises_and_sends_nothing(
    mocker: MockFixture,
):
    # Given: a connected async streaming client
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    # When/Then: an unknown keyword raises
    with pytest.raises(ValueError, match="max_turn_silense"):
        await client.update_configuration(max_turn_silense=1500)

    # Then: no UpdateConfiguration frame is sent
    await asyncio.sleep(0.05)
    assert not [
        s for s in fake_ws.sent if isinstance(s, str) and "UpdateConfiguration" in s
    ]

    await client.disconnect()


async def test_set_params_warns_on_format_turns_and_still_sends_it(
    mocker: MockFixture, caplog
):
    # Given: a connected async streaming client
    fake_ws = _FakeAsyncWebSocket()
    _patch_connect(mocker, fake_ws)
    client = AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    await client.connect(_default_params())

    # When: update_configuration carries format_turns
    with caplog.at_level(logging.WARNING, logger="assemblyai.streaming.v3._base"):
        await client.update_configuration(format_turns=True, max_turn_duration=30000)

    # Then: a warning is logged and the frame still carries both fields
    assert [r.getMessage() for r in caplog.records] == [
        "`format_turns` only takes effect at connect; the server ignores it "
        "in a mid-session UpdateConfiguration."
    ]
    update_frames = await _wait_for_update_frames(fake_ws)
    assert len(update_frames) == 1
    assert json.loads(update_frames[0]) == {
        "type": "UpdateConfiguration",
        "format_turns": True,
        "max_turn_duration": 30000,
    }

    await client.disconnect()


# --------------------------------------------------------------------------- #
# Graceful disconnect lets in-flight Termination / Error handlers finish
# --------------------------------------------------------------------------- #
_TERMINATION_JSON = json.dumps(
    {"type": "Termination", "audio_duration_seconds": 7, "session_duration_seconds": 8}
)


class _GracefulAsyncWS(_FakeAsyncWebSocket):
    """Answers ``Terminate`` with ``reply`` (a JSON string, or an exception to
    raise from ``recv()``), optionally after ``reply_delay`` seconds. Like a
    real connection, ``recv()`` raises ``ConnectionClosed`` once closed."""

    def __init__(self, reply=_TERMINATION_JSON, reply_delay=0.0):
        super().__init__()
        self._reply = reply
        self._reply_delay = reply_delay

    async def send(self, data) -> None:
        await super().send(data)
        if isinstance(data, str) and '"Terminate"' in data:
            push = (
                self.push_close
                if isinstance(self._reply, BaseException)
                else self.push_message
            )
            if self._reply_delay:
                asyncio.get_running_loop().call_later(
                    self._reply_delay, push, self._reply
                )
            else:
                push(self._reply)

    async def close(self) -> None:
        await super().close()
        self.push_close(ConnectionClosed(rcvd=Close(1000, ""), sent=None))


def _graceful_client(mocker: MockFixture, fake_ws, **options) -> AsyncStreamingClient:
    _patch_connect(mocker, fake_ws)
    return AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com", **options)
    )


async def test_disconnect_terminate_awaits_async_termination_handler(
    mocker: MockFixture,
):
    # Given: an async Termination handler that suspends until released.
    client = _graceful_client(mocker, _GracefulAsyncWS())
    started, release, finished = asyncio.Event(), asyncio.Event(), []

    async def on_termination(_client, event):
        started.set()
        await release.wait()
        finished.append(event.audio_duration_seconds)

    client.on(StreamingEvents.Termination, on_termination)
    await client.connect(_default_params())

    # When: a graceful disconnect runs while the handler is suspended.
    disconnect = asyncio.create_task(client.disconnect(terminate=True))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await asyncio.wait({disconnect}, timeout=0.2)

    # Then: disconnect is still waiting for the handler, which completes once
    # released instead of being cancelled mid-await.
    assert not disconnect.done(), "disconnect() cancelled the Termination handler"
    release.set()
    await asyncio.wait_for(disconnect, timeout=1.0)
    assert finished == [7]
    assert client._read_task.done() and not client._read_task.cancelled()


async def test_disconnect_terminate_awaits_async_error_handler_on_close(
    mocker: MockFixture,
):
    # Given: the server answers Terminate with an abnormal close, and the
    # async on_error handler suspends until released.
    close_exc = ConnectionClosed(rcvd=Close(1011, "server boom"), sent=None)
    client = _graceful_client(mocker, _GracefulAsyncWS(reply=close_exc))
    started, release, finished = asyncio.Event(), asyncio.Event(), []

    async def on_error(_client, error):
        started.set()
        await release.wait()
        finished.append(error.code)

    client.on(StreamingEvents.Error, on_error)
    await client.connect(_default_params())

    disconnect = asyncio.create_task(client.disconnect(terminate=True))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await asyncio.wait({disconnect}, timeout=0.2)

    assert not disconnect.done(), "disconnect() cancelled the on_error handler"
    release.set()
    await asyncio.wait_for(disconnect, timeout=1.0)
    assert finished == [1011]


async def test_async_with_exit_awaits_async_termination_handler(mocker: MockFixture):
    # Given: a Termination handler that finishes only after the loop has run
    # other callbacks (one ``call_soon`` round trip, then a short timer).
    fake_ws = _GracefulAsyncWS()
    _patch_connect(mocker, fake_ws)
    finished = []

    async def on_termination(_client, event):
        done = asyncio.Event()
        asyncio.get_running_loop().call_later(0.05, done.set)
        await done.wait()
        finished.append(event.session_duration_seconds)

    # When: the ``async with`` block exits normally (disconnect(terminate=True)).
    async with AsyncStreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    ) as client:
        client.on(StreamingEvents.Termination, on_termination)
        await client.connect(_default_params())
        await client.stream(b"\x00" * 32)

    # Then: the handler ran to completion before the block returned.
    assert finished == [8]


async def test_disconnect_terminate_handler_exception_does_not_skip_later_handlers(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    client = _graceful_client(mocker, _GracefulAsyncWS())
    order = []

    async def failing(_client, _event):
        done = asyncio.Event()
        asyncio.get_running_loop().call_later(0.05, done.set)
        await done.wait()
        order.append("failing")
        raise RuntimeError("handler bug")

    async def second(_client, _event):
        await asyncio.sleep(0)
        order.append("second")

    client.on(StreamingEvents.Termination, failing)
    client.on(StreamingEvents.Termination, second)
    await client.connect(_default_params())

    with caplog.at_level(logging.ERROR):
        await asyncio.wait_for(client.disconnect(terminate=True), timeout=2.0)

    assert order == ["failing", "second"]
    assert "on_termination handler raised" in caplog.text


@pytest.mark.parametrize("inner_terminate", [False, True])
async def test_disconnect_called_inside_termination_handler(
    mocker: MockFixture, inner_terminate: bool
):
    # Given: a Termination handler that itself calls disconnect() while the
    # outer graceful disconnect is waiting for it.
    fake_ws = _GracefulAsyncWS()
    client = _graceful_client(mocker, fake_ws, terminate_timeout=1.0)
    finished = []

    async def on_termination(c, _event):
        await c.disconnect(terminate=inner_terminate)
        finished.append("after-inner-disconnect")

    client.on(StreamingEvents.Termination, on_termination)
    await client.connect(_default_params())

    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.wait_for(client.disconnect(terminate=True), timeout=3.0)

    # Then: no deadlock or budget-long stall, the handler finished, and
    # exactly one Terminate frame was sent.
    assert loop.time() - start < 0.5
    assert finished == ["after-inner-disconnect"]
    assert [s for s in fake_ws.sent if isinstance(s, str) and "Terminate" in s] == [
        '{"type":"Terminate"}'
    ]
    assert fake_ws.close_call_count >= 1


async def test_disconnect_terminate_inside_write_side_on_error_does_not_self_wait(
    mocker: MockFixture,
):
    # Given: a write-side close dispatched on the write task, whose on_error
    # handler calls disconnect(terminate=True) — the write task would then
    # wait on itself.
    close_exc = ConnectionClosed(rcvd=Close(1011, "send-side close"), sent=None)

    class _SendSideClosedWS(_GracefulAsyncWS):
        # websockets raises ConnectionClosed from send() only once the
        # connection is lost, so a pending recv() fails with it too.
        async def send(self, data) -> None:
            self.push_close(close_exc)
            raise close_exc

    fake_ws = _SendSideClosedWS()
    client = _graceful_client(mocker, fake_ws, terminate_timeout=1.0)
    returned = asyncio.Event()
    elapsed = []

    async def on_error(c, _error):
        loop = asyncio.get_running_loop()
        start = loop.time()
        await c.disconnect(terminate=True)
        elapsed.append(loop.time() - start)
        returned.set()

    client.on(StreamingEvents.Error, on_error)
    await client.connect(_default_params())
    await client.stream(b"\x00" * 32)

    await asyncio.wait_for(returned.wait(), timeout=5.0)
    assert elapsed[0] < 0.5, f"disconnect() inside on_error took {elapsed[0]:.2f}s"


async def test_disconnect_terminate_bounds_slow_termination_handler(
    mocker: MockFixture,
):
    # Given: a Termination handler that never finishes on its own.
    client = _graceful_client(mocker, _GracefulAsyncWS(), terminate_timeout=0.3)
    started, cancelled = asyncio.Event(), []

    async def on_termination(_client, _event):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    client.on(StreamingEvents.Termination, on_termination)
    await client.connect(_default_params())

    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.wait_for(client.disconnect(terminate=True), timeout=3.0)
    elapsed = loop.time() - start

    # Then: disconnect still returns within terminate_timeout (plus slack)
    # and cancels the stuck handler.
    assert started.is_set()
    assert 0.25 <= elapsed < 0.6, f"elapsed {elapsed:.2f}s"
    assert cancelled == [True]
    assert client._read_task.done()


async def test_disconnect_terminate_shares_one_budget_for_late_termination(
    mocker: MockFixture,
):
    # Given: Termination arrives 0.6s after Terminate and its handler hangs.
    # Waiting for the event and for the handler must share one
    # terminate_timeout (1.0s), not spend it twice (~1.6s).
    client = _graceful_client(
        mocker, _GracefulAsyncWS(reply_delay=0.6), terminate_timeout=1.0
    )
    started = asyncio.Event()

    async def on_termination(_client, _event):
        started.set()
        await asyncio.Event().wait()

    client.on(StreamingEvents.Termination, on_termination)
    await client.connect(_default_params())

    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.wait_for(client.disconnect(terminate=True), timeout=5.0)
    elapsed = loop.time() - start

    assert started.is_set()
    assert elapsed < 1.35, f"elapsed {elapsed:.2f}s exceeds one terminate_timeout"
