"""Tests for the asyncio Text-to-Speech WebSocket session."""

import asyncio
import base64
import json
import ssl
from types import SimpleNamespace
from typing import Any, AsyncIterable, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

import pytest
import pytest_asyncio
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.frames import Close

import assemblyai as aai
from assemblyai.streaming.v3 import _tls
from assemblyai.streaming.v3.async_client import _WS_HEADER_KW

pytestmark = pytest.mark.asyncio

aai.settings.api_key = "test"

_BEGIN = {
    "type": "Begin",
    "id": "sess-1",
    "expires_at": 1789556741,
    "configuration": {"model": "assemblyai-tts-1"},
}
_TERMINATION = {
    "type": "Termination",
    "session_duration_seconds": 3,
    "total_input_char_length": 20,
    "audio_duration_seconds": 1.5,
}


class _Rejected(Exception):
    """A handshake answered with an HTTP status, as the current clients raise."""

    def __init__(self, status: int) -> None:
        super().__init__(f"server rejected WebSocket connection: HTTP {status}")
        self.response = SimpleNamespace(status_code=status)


class _LegacyRejected(Exception):
    """The same, as the legacy client of websockets 11 and 12 raises it."""

    def __init__(self, status: int) -> None:
        super().__init__(f"server rejected WebSocket connection: HTTP {status}")
        self.status_code = status


_HANDSHAKE_FAILURES = [
    pytest.param(_Rejected(503), 503, True, id="503"),
    pytest.param(_Rejected(502), 502, True, id="502"),
    pytest.param(_Rejected(401), 401, False, id="401"),
    pytest.param(_LegacyRejected(429), 429, True, id="legacy-429"),
    pytest.param(_LegacyRejected(403), 403, False, id="legacy-403"),
    pytest.param(
        ConnectionRefusedError(111, "Connection refused"), None, True, id="refused"
    ),
    pytest.param(TimeoutError("timed out"), None, True, id="timeout"),
    pytest.param(asyncio.TimeoutError(), None, True, id="asyncio-timeout"),
    pytest.param(ValueError("not a WebSocket URI"), None, False, id="bad-uri"),
]


_INACTIVITY_TIMEOUT = {
    "type": "Error",
    "error_code": 3006,
    "error": "No message received for 120 seconds; the idle session was closed.",
    "error_type": "inactivity_timeout",
    "retryable": True,
    "param": None,
    "retry_after_seconds": None,
}
_INPUT_RATE_EXCEEDED = {
    "type": "Error",
    "error_code": 3010,
    "error": "Text arrived faster than it can be spoken.",
    "error_type": "input_rate_exceeded",
    "retryable": False,
    "param": None,
    "retry_after_seconds": None,
}


class _FakeAsyncServer:
    def __init__(self, begin: Optional[dict] = _BEGIN, answer_flush: bool = True):
        self.sent: List[dict] = []
        self.inbox: "asyncio.Queue[Any]" = asyncio.Queue()
        self.closed = False
        self.text = ""
        self.flush_id = 0
        self.answer_flush = answer_flush
        self.answer_terminate = True
        self.closing: Optional[List[Any]] = None
        if begin is not None:
            self.push(begin)

    def close_on_next_send(self, code: int, error: Optional[dict] = None) -> None:
        """The API closes the session: the next send raises, and the reader
        has yet to take in the frames that came first."""
        self.closing = ([error] if error else []) + [
            ConnectionClosedError(Close(code, "See Error message for details"), None)
        ]

    def push(self, item: Any) -> None:
        self.inbox.put_nowait(json.dumps(item) if isinstance(item, dict) else item)

    async def send(self, raw: str) -> None:
        if self.closing is not None:
            closing, self.closing = self.closing, None
            for item in closing:
                self.push(item)
            raise ConnectionClosedError(closing[-1].rcvd, None)
        frame = json.loads(raw)
        self.sent.append(frame)
        kind = frame["type"]
        if kind == "Generate":
            self.text += frame["text"]
        elif kind == "Flush":
            if self.answer_flush:
                audio = base64.b64encode(self.text.encode()).decode()
                self.push({"type": "Audio", "audio": audio, "flush_id": self.flush_id})
                self.push(
                    {
                        "type": "FlushDone",
                        "flush_id": self.flush_id,
                        "audio_duration_ms": 80,
                    }
                )
            self.flush_id += 1
            self.text = ""
        elif kind == "Cancel":
            self.flush_id += 1
            self.text = ""
            self.push({"type": "Cancelled", "audio_duration_seconds": 0.1})
        elif kind == "Terminate" and self.answer_terminate:
            self.push(_TERMINATION)
            self.push(ConnectionClosedOK(Close(1000, "Session ended"), None))

    async def recv(self) -> str:
        item = await self.inbox.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self) -> None:
        self.closed = True
        self.push(ConnectionClosedOK(Close(1000, ""), None))


async def _drain(items: AsyncIterable[Any], timeout: float = 5.0) -> List[Any]:
    """Collects `items`, failing the test if it does not end in time."""

    async def collect() -> List[Any]:
        return [item async for item in items]

    return await asyncio.wait_for(collect(), timeout)


@pytest_asyncio.fixture
async def server(mocker):
    # Built inside the running loop: on Python 3.9 an asyncio.Queue binds to
    # the loop that exists when it is created.
    fake = _FakeAsyncServer()

    async def connect(uri, additional_headers, **_kwargs):
        connect.uri = uri
        connect.headers = additional_headers
        return fake

    mocker.patch(
        "assemblyai.tts.v1.async_session.websocket_connect_async", side_effect=connect
    )
    fake.connect = connect
    return fake


async def test_async_with_connects_speaks_and_terminates(server):
    async with aai.AsyncTTSSession(
        config=aai.TTSConfig(voice_id="aai-alba")
    ) as session:
        assert session.begin is not None and session.begin.id == "sess-1"
        chunks = await _drain(session.speak("Hello there."))

    assert b"".join(chunks) == b"Hello there."
    assert parse_qs(urlsplit(server.connect.uri).query)["voice_id"] == ["aai-alba"]
    assert server.connect.headers["Authorization"] == "test"
    assert [f["type"] for f in server.sent] == ["Generate", "Flush", "Terminate"]
    assert session.termination is not None
    assert server.closed


async def test_pipelined_requests_and_cancel(server):
    async with aai.AsyncTTSSession() as session:
        await session.generate("One. ")
        first = await session.flush()
        second = await session.flush()
        assert b"".join(await _drain(session.audio(first))) == b"One. "
        assert b"".join(await _drain(session.audio(second))) == b""

        server.answer_flush = False
        third = await session.flush()
        await session.cancel()
        assert await _drain(session.audio(third)) == []


def _word_timings_frame(kind: str, flush_id: int = 0) -> dict:
    return {
        "type": kind,
        "flush_id": flush_id,
        "audio_start_ms": 0,
        "words": [{"word": "Hello", "start": 265, "end": 530, "confidence": 0.9}],
    }


@pytest.mark.parametrize("value", [None, True, False])
async def test_word_timestamps_is_sent_under_its_own_name(server, recwarn, value):
    async with aai.AsyncTTSSession(word_timestamps=value):
        pass

    query = parse_qs(urlsplit(server.connect.uri).query)
    assert query["word_timestamps"] == ["true" if value else "false"]
    assert "word_boundaries" not in query
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


@pytest.mark.parametrize("value", [True, False])
async def test_word_boundaries_maps_to_word_timestamps_with_a_warning(server, value):
    with pytest.warns(DeprecationWarning, match="use word_timestamps") as record:
        session = aai.AsyncTTSSession(word_boundaries=value)
    assert record[0].filename == __file__

    async with session:
        pass

    query = parse_qs(urlsplit(server.connect.uri).query)
    assert query["word_timestamps"] == [str(value).lower()]
    assert "word_boundaries" not in query


async def test_word_timestamps_and_word_boundaries_that_disagree_are_refused(server):
    with pytest.raises(ValueError, match="word_timestamps.*word_boundaries"):
        aai.AsyncTTSSession(word_timestamps=False, word_boundaries=True)

    assert not hasattr(server.connect, "uri")  # nothing connected


@pytest.mark.parametrize("frame", ["WordTimestamps", "WordBoundaries"])
async def test_both_word_timings_frames_reach_both_handler_names(server, frame):
    new = []
    old = []

    async def on_new(event):
        new.append(event)

    async with aai.AsyncTTSSession(word_timestamps=True) as session:
        session.on(aai.TTSEvents.WordTimestamps, on_new)
        with pytest.warns(DeprecationWarning, match="TTSEvents.WordTimestamps"):
            session.on(aai.TTSEvents.WordBoundaries, old.append)
        await _drain(session.speak("Hello there."))
        server.push(_word_timings_frame(frame))

    assert len(new) == 1
    assert isinstance(new[0], aai.TTSWordTimestampsEvent)
    assert new[0].words[0].word == "Hello"
    assert old == new


async def test_async_begin_reports_word_timestamps_under_the_earlier_keys(mocker):
    fake = _FakeAsyncServer(
        begin={
            **_BEGIN,
            "configuration": {
                "word_boundaries": False,
                "word_boundaries_requested": True,
            },
        }
    )

    async def connect(uri, additional_headers, **_kwargs):
        return fake

    mocker.patch(
        "assemblyai.tts.v1.async_session.websocket_connect_async", side_effect=connect
    )

    async with aai.AsyncTTSSession(word_timestamps=True) as session:
        assert session.begin is not None
        assert session.begin.word_timestamps is False
        assert session.begin.word_timestamps_requested is True


async def test_an_error_before_begin_raises_from_async_with(mocker):
    fake = _FakeAsyncServer(begin=None)
    fake.push(
        {
            "type": "Error",
            "error_code": 3009,
            "error": "Too many sessions",
            "error_type": "rate_limited",
            "retryable": True,
            "param": None,
            "retry_after_seconds": 17,
        }
    )

    async def connect(uri, additional_headers, **_kwargs):
        return fake

    mocker.patch(
        "assemblyai.tts.v1.async_session.websocket_connect_async", side_effect=connect
    )

    with pytest.raises(aai.TTSError) as exc_info:
        async with aai.AsyncTTSSession():
            pass
    assert exc_info.value.error_code == "rate_limited"
    assert exc_info.value.retry_after == 17
    assert exc_info.value.body["close_code"] == 3009
    assert fake.closed


@pytest.mark.parametrize("failure, status, retryable", _HANDSHAKE_FAILURES)
async def test_a_failed_handshake_keeps_its_status_and_says_if_retryable(
    mocker, failure, status, retryable
):
    async def connect(uri, additional_headers, **_kwargs):
        raise failure

    mocker.patch(
        "assemblyai.tts.v1.async_session.websocket_connect_async", side_effect=connect
    )
    with pytest.raises(aai.TTSError, match="handshake failed") as exc_info:
        async with aai.AsyncTTSSession():
            pass
    assert exc_info.value.status_code == status
    assert exc_info.value.retryable is retryable
    assert exc_info.value.__cause__ is failure


async def test_handlers_may_be_coroutines(server):
    received = []

    async def on_audio(event):
        received.append(event.audio)

    async with aai.AsyncTTSSession() as session:
        session.on(aai.TTSEvents.Audio, on_audio)
        await session.generate("Pushed.")
        flush_id = await session.flush()
        with pytest.raises(RuntimeError, match="Audio handler"):
            await session.audio(flush_id).__anext__()
        await asyncio.sleep(0.05)

    assert received == [b"Pushed."]


async def test_the_error_reaches_waiters_before_the_error_handler(server):
    app_saw_error = asyncio.Event()
    handler_waited: List[bool] = []

    async def on_error(error: aai.TTSError) -> None:
        try:  # waits on the app
            await asyncio.wait_for(app_saw_error.wait(), 5)
            handler_waited.append(True)
        except asyncio.TimeoutError:
            handler_waited.append(False)

    with pytest.raises(aai.TTSError):
        async with aai.AsyncTTSSession() as session:
            session.on(aai.TTSEvents.Error, on_error)
            server.answer_flush = False
            flush_id = await session.flush()
            server.push(_INPUT_RATE_EXCEEDED)
            try:
                await _drain(session.audio(flush_id), timeout=3)
            finally:
                app_saw_error.set()

    assert handler_waited == [True]


async def test_waiting_from_a_handler_raises_instead_of_deadlocking(server):
    refused: List[str] = []

    async def speak_next(event: aai.TTSFlushDoneEvent) -> None:
        try:
            [chunk async for chunk in session.speak("Next.")]
        except RuntimeError as exc:
            refused.append(str(exc))
        try:
            await session.terminate()
        except RuntimeError as exc:
            refused.append(str(exc))

    async with aai.AsyncTTSSession(terminate_timeout=3) as session:
        session.on(aai.TTSEvents.FlushDone, speak_next)
        assert b"".join(await _drain(session.speak("Hi."))) == b"Hi."

    assert len(refused) == 2
    assert all("from a session handler" in message for message in refused)
    assert [f for f in server.sent if f["type"] == "Flush"] == [{"type": "Flush"}]


@pytest.mark.skipif(
    not hasattr(asyncio.Task, "cancelling"),
    reason="Task.cancelling() is new in Python 3.11",
)
async def test_a_handler_awaiting_a_task_it_cancelled_does_not_end_the_session(
    server, caplog
):
    reminder = asyncio.create_task(asyncio.sleep(60))
    finished: List[int] = []

    async def stop_reminder(event: aai.TTSFlushDoneEvent) -> None:
        reminder.cancel()
        await reminder  # raises CancelledError

    async with aai.AsyncTTSSession(terminate_timeout=3) as session:
        session.on(aai.TTSEvents.FlushDone, stop_reminder)
        session.on(aai.TTSEvents.FlushDone, lambda e: finished.append(e.flush_id))
        assert b"".join(await _drain(session.speak("One."))) == b"One."
        await asyncio.sleep(0.05)  # the handlers have run
        assert b"".join(await _drain(session.speak("Two."))) == b"Two."

    assert finished == [0, 1]
    assert session.termination is not None
    assert "handler for FlushDone raised" in caplog.text


async def test_cancelling_the_reader_during_a_handler_ends_both(server):
    """`asyncio.run()` cancels every task when it ends, and waits for them."""

    in_handler = asyncio.Event()

    async def busy_handler(event: aai.TTSFlushDoneEvent) -> None:
        in_handler.set()
        await asyncio.sleep(30)

    session = aai.AsyncTTSSession()
    await session.connect()
    session.on(aai.TTSEvents.FlushDone, busy_handler)
    await session.flush()
    await asyncio.wait_for(in_handler.wait(), 5)

    assert session._reader is not None
    session._reader.cancel()
    await asyncio.wait({session._reader}, timeout=5)

    assert session._reader.cancelled()
    await session.close()


async def test_a_lost_connection_raises_a_retryable_error(server):
    with pytest.raises(aai.TTSError) as exc_info:
        async with aai.AsyncTTSSession() as session:
            server.answer_flush = False
            flush_id = await session.flush()
            server.push(ConnectionClosedError(None, None))  # abnormal: no close frame
            await _drain(session.audio(flush_id))
    assert exc_info.value.retryable is True
    assert exc_info.value.body["close_code"] == 1006


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize(
    "code, retryable",
    [
        (1011, True),
        (1012, True),
        (3005, True),
        (3008, True),
        (3009, True),
        (3006, False),
        (3010, False),
    ],
)
async def test_a_close_without_an_error_frame_is_retryable_by_its_code(
    server, code, retryable
):
    with pytest.raises(aai.TTSError) as exc_info:
        async with aai.AsyncTTSSession() as session:
            server.answer_flush = False
            flush_id = await session.flush()
            server.push(ConnectionClosedError(Close(code, "Upstream failed"), None))
            await _drain(session.audio(flush_id))

    assert exc_info.value.retryable is retryable
    assert exc_info.value.body == {"close_code": code, "reason": "Upstream failed"}


async def test_a_socket_error_is_a_retryable_lost_connection(server):
    with pytest.raises(aai.TTSError) as exc_info:
        async with aai.AsyncTTSSession() as session:
            server.answer_flush = False
            flush_id = await session.flush()
            server.push(OSError("Connection reset by peer"))
            await _drain(session.audio(flush_id))

    assert exc_info.value.retryable is True
    assert exc_info.value.body == {"close_code": 1006, "reason": ""}


async def test_a_failure_in_the_reader_still_ends_the_iteration(server, mocker):
    mocker.patch(
        "assemblyai.tts.v1.async_session.error_from_close",
        side_effect=RuntimeError("bug"),
    )
    with pytest.raises(aai.TTSError, match="reader failed"):
        async with aai.AsyncTTSSession() as session:
            server.answer_flush = False
            flush_id = await session.flush()
            server.push(ConnectionClosedError(None, None))
            await _drain(session.audio(flush_id))


async def test_a_send_the_api_closed_raises_the_sessions_error(server):
    with pytest.raises(aai.TTSError) as exc_info:
        async with aai.AsyncTTSSession() as session:
            server.close_on_next_send(3010, _INPUT_RATE_EXCEEDED)
            await session.generate("Too much, too fast.")

    assert exc_info.value.error_code == "input_rate_exceeded"
    assert exc_info.value.retryable is False
    assert exc_info.value is session.error


async def test_a_send_on_a_bare_close_raises_a_tts_error(server):
    with pytest.raises(aai.TTSError) as exc_info:
        async with aai.AsyncTTSSession() as session:
            server.close_on_next_send(1012)
            await session.flush()

    assert exc_info.value.retryable is True
    assert exc_info.value.body["close_code"] == 1012


@pytest.mark.parametrize(
    "code, error",
    [
        pytest.param(3010, _INPUT_RATE_EXCEEDED, id="error-frame"),
        pytest.param(1012, None, id="bare-close"),
    ],
)
async def test_a_send_error_caught_inside_async_with_is_not_raised_twice(
    server, code, error
):
    seen = []
    async with aai.AsyncTTSSession() as session:
        server.close_on_next_send(code, error)
        try:
            await session.generate("Too much, too fast.")
        except aai.TTSError as err:
            seen.append(err)
    assert len(seen) == 1
    assert seen[0] is session.error


async def test_a_cancel_drops_every_pipelined_request(server):
    server.answer_flush = False
    async with aai.AsyncTTSSession() as session:
        first = await session.flush()
        second = await session.flush()
        await session.cancel()
        assert await _drain(session.audio(first)) == []
        assert await _drain(session.audio(second)) == []


async def test_an_overflow_drops_audio_but_never_the_end_of_a_request(
    server, mocker, caplog
):
    mocker.patch("assemblyai.tts.v1.async_session.PULL_QUEUE_FRAMES", 6)
    server.answer_flush = False
    done: List[int] = []
    async with aai.AsyncTTSSession() as session:
        session.on(aai.TTSEvents.FlushDone, lambda event: done.append(event.flush_id))
        flush_ids = [await session.flush() for _ in range(3)]
        for flush_id in flush_ids:  # 4 frames each, all before anything is read
            for _ in range(4):
                server.push({"type": "Audio", "audio": "AA==", "flush_id": flush_id})
            server.push(
                {"type": "FlushDone", "flush_id": flush_id, "audio_duration_ms": 320}
            )
        for _ in range(500):
            if len(done) == 3:
                break
            await asyncio.sleep(0.01)

        got = [await _drain(session.audio(flush_id)) for flush_id in flush_ids]

    # 12 frames for room for 6: the oldest 6 went, every request still ended
    assert [len(chunks) for chunks in got] == [0, 2, 4]
    assert "oldest are being dropped" in caplog.text


async def test_a_session_object_can_be_reused(mocker):
    fakes = [_FakeAsyncServer(), _FakeAsyncServer()]

    async def connect(uri, additional_headers, **_kwargs):
        return fakes.pop(0)

    mocker.patch(
        "assemblyai.tts.v1.async_session.websocket_connect_async", side_effect=connect
    )
    session = aai.AsyncTTSSession()
    async with session:
        assert b"".join(await _drain(session.speak("One."))) == b"One."
    async with session:
        assert b"".join(await _drain(session.speak("Two."))) == b"Two."


async def test_a_cancelled_connect_leaves_nothing_open(mocker):
    slow = _FakeAsyncServer(begin=None)  # Begin never comes
    fakes = [slow, _FakeAsyncServer()]

    async def connect(uri, additional_headers, **_kwargs):
        return fakes.pop(0)

    mocker.patch(
        "assemblyai.tts.v1.async_session.websocket_connect_async", side_effect=connect
    )
    session = aai.AsyncTTSSession()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(session.connect(), 0.3)

    assert slow.closed
    assert session._reader is not None and session._reader.done()
    begin = await asyncio.wait_for(session.connect(), 5)  # not "already connected"
    assert begin.id == "sess-1"
    await session.close()


async def test_a_cancelled_terminate_still_closes(server):
    server.answer_terminate = False
    session = aai.AsyncTTSSession(terminate_timeout=30)
    await session.connect()
    ending = asyncio.create_task(session.terminate())
    await asyncio.sleep(0.05)
    ending.cancel()
    await asyncio.wait({ending}, timeout=5)

    assert ending.cancelled()
    assert server.closed
    assert session._ws is None


async def test_a_cancelled_close_propagates_the_cancellation(server):
    in_handler = asyncio.Event()

    async def busy_handler(event):
        in_handler.set()
        await asyncio.sleep(30)

    session = aai.AsyncTTSSession(terminate_timeout=30)
    await session.connect()
    session.on(aai.TTSEvents.FlushDone, busy_handler)
    await session.flush()
    await asyncio.wait_for(in_handler.wait(), 5)

    closing = asyncio.create_task(session.close())
    await asyncio.sleep(0.05)  # close() now waits for the busy reader
    closing.cancel()
    await asyncio.wait({closing}, timeout=5)

    assert closing.cancelled()
    await asyncio.sleep(0)
    assert session._reader is not None and session._reader.done()


def _connect_to(mocker, *fakes: "_FakeAsyncServer") -> None:
    queued = list(fakes)

    async def connect(uri, additional_headers, **_kwargs):
        return queued.pop(0)

    mocker.patch(
        "assemblyai.tts.v1.async_session.websocket_connect_async", side_effect=connect
    )


async def test_connect_after_the_api_ended_the_session_opens_a_new_one(mocker):
    first, second = _FakeAsyncServer(), _FakeAsyncServer()
    _connect_to(mocker, first, second)
    session = aai.AsyncTTSSession()
    await session.connect()
    first.push(_INACTIVITY_TIMEOUT)
    first.push(
        ConnectionClosedError(Close(3006, "See Error message for details"), None)
    )
    await asyncio.wait_for(session._stopped.wait(), 5)
    assert session.error is not None and session.error.retryable is True

    await session.connect()  # no close() needed first
    assert first.closed
    assert session.error is None
    assert b"".join(await _drain(session.speak("Hello again."))) == b"Hello again."
    await session.terminate()


async def test_connect_on_a_live_session_is_refused(server):
    async with aai.AsyncTTSSession() as session:
        with pytest.raises(RuntimeError, match="already connected"):
            await session.connect()


async def test_connect_right_after_close_gave_up_on_a_handler(mocker):
    first, second = _FakeAsyncServer(), _FakeAsyncServer()
    _connect_to(mocker, first, second)
    in_handler = asyncio.Event()

    async def busy_handler(event):
        in_handler.set()
        await asyncio.sleep(30)

    session = aai.AsyncTTSSession(terminate_timeout=0.1)
    await session.connect()
    session.on(aai.TTSEvents.Cancelled, busy_handler)
    await session.cancel()
    await asyncio.wait_for(in_handler.wait(), 5)
    await session.close()  # gives up on the busy reader and cancels it

    await asyncio.wait_for(session.connect(), 5)  # at once
    await asyncio.sleep(0.05)
    assert not session._stopped.is_set()
    assert b"".join(await _drain(session.speak("Hi."))) == b"Hi."
    await session.terminate()


@pytest.mark.parametrize(
    "limit, allowed, refused", [(4000, 4000, 4001), (500, 500, 501)]
)
async def test_generate_follows_the_limit_begin_reports(
    mocker, limit, allowed, refused
):
    begin = dict(_BEGIN, configuration={"limits": {"max_generate_text_length": limit}})
    _connect_to(mocker, _FakeAsyncServer(begin=begin))
    async with aai.AsyncTTSSession() as session:
        await session.generate("x" * allowed)
        with pytest.raises(ValueError, match=f"{limit}-character"):
            await session.generate("x" * refused)


@pytest.mark.parametrize("configuration", [None, "missing"])
async def test_a_begin_without_configuration_opens_the_session(mocker, configuration):
    begin = {k: v for k, v in _BEGIN.items() if k != "configuration"}
    if configuration != "missing":
        begin["configuration"] = configuration
    _connect_to(mocker, _FakeAsyncServer(begin=begin))
    async with aai.AsyncTTSSession() as session:
        assert session.begin is not None and session.begin.configuration == {}
        assert b"".join(await _drain(session.speak("Hi."))) == b"Hi."


async def test_audio_before_connect_says_the_session_is_not_open(server):
    with pytest.raises(RuntimeError, match="not open"):
        await _drain(aai.AsyncTTSSession().audio())


async def test_a_path_prefix_in_the_host_setting_is_kept(server, monkeypatch):
    monkeypatch.setattr(aai.settings, "tts_base_url", "https://proxy.example.com/tts/")
    async with aai.AsyncTTSSession():
        pass
    assert server.connect.uri.startswith("wss://proxy.example.com/tts/v1/ws?")


@pytest.mark.parametrize(
    "config",
    [aai.TTSConfig(container="wav"), aai.TTSConfig(bit_rate=64000)],
    ids=["wav", "bit_rate"],
)
async def test_http_only_options_are_refused_when_the_session_is_built(config):
    with pytest.raises(ValueError, match="wav container and bit_rate"):
        aai.AsyncTTSSession(config=config)


@pytest.mark.parametrize("encoding", ["mp3", aai.TTSEncoding.mp3], ids=["str", "enum"])
async def test_mp3_is_refused_when_the_session_is_built(encoding):
    with pytest.raises(ValueError, match="mp3"):
        aai.AsyncTTSSession(config=aai.TTSConfig(encoding=encoding))


async def test_a_raw_container_is_what_a_session_streams(server):
    async with aai.AsyncTTSSession(config=aai.TTSConfig(container="raw")):
        pass
    assert "container" not in parse_qs(urlsplit(server.connect.uri).query)


async def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    monkeypatch.setattr(aai.settings, "api_key", None)
    with pytest.raises(ValueError, match="api_key= or token="):
        aai.AsyncTTSSession()


async def test_a_failure_nobody_read_is_raised_when_the_block_ends(server):
    with pytest.raises(aai.TTSError) as exc_info:
        async with aai.AsyncTTSSession() as session:
            session.on(aai.TTSEvents.Audio, lambda e: None)
            server.answer_flush = False
            await session.generate("Never read.")
            await session.flush()
            server.push(
                {
                    "type": "Error",
                    "error_code": 3010,
                    "error": "Too fast",
                    "error_type": "input_rate_exceeded",
                    "retryable": False,
                    "param": None,
                    "retry_after_seconds": None,
                }
            )
            await asyncio.wait_for(session._stopped.wait(), 2)
    assert exc_info.value.error_code == "input_rate_exceeded"


async def test_speak_splits_long_text_across_generate_frames(server):
    async with aai.AsyncTTSSession() as session:
        text = "a" * 2000 + "b" * 500
        assert b"".join([c async for c in session.speak(text)]) == text.encode()
    sent = [f["text"] for f in server.sent if f["type"] == "Generate"]
    assert [len(t) for t in sent] == [2000, 500]


async def test_a_stale_audio_iterator_ends_when_the_session_reconnects(mocker):
    first, second = _FakeAsyncServer(answer_flush=False), _FakeAsyncServer()
    servers = [first, second]

    async def connect(uri, additional_headers, **_kwargs):
        return servers.pop(0)

    mocker.patch(
        "assemblyai.tts.v1.async_session.websocket_connect_async", side_effect=connect
    )
    session = aai.AsyncTTSSession()
    await session.connect()
    stale = session.audio(await session.flush())
    first.push(ConnectionClosedError(Close(3006, "idle"), None))
    await asyncio.wait_for(session._stopped.wait(), 2)
    with pytest.raises(aai.TTSError):
        await stale.__anext__()

    await session.connect()
    assert [c async for c in stale] == []
    assert b"".join([c async for c in session.speak("NEW")]) == b"NEW"
    await session.terminate()


async def test_cancel_ends_a_reader_following_the_request_being_written(server):
    server.answer_flush = False
    async with aai.AsyncTTSSession() as session:
        reading = asyncio.ensure_future(_collect(session.audio()))
        await asyncio.sleep(0)  # let the reader start before the text
        await session.generate("Interrupted before the flush.")
        await session.cancel()
        assert await asyncio.wait_for(reading, 3) == []
        server.answer_flush = True
        assert b"".join([c async for c in session.speak("Next.")]) == b"Next."


async def _collect(iterator):
    return [chunk async for chunk in iterator]


def _record_websockets_connect(mocker) -> List[Tuple[str, dict]]:
    """Replaces the websockets asyncio connect, under the session's seam, with
    a recorder that answers every connect with a new `_FakeAsyncServer`."""

    calls: List[Tuple[str, dict]] = []

    async def connect(uri: str, **kwargs: Any) -> _FakeAsyncServer:
        calls.append((uri, kwargs))
        return _FakeAsyncServer()

    mocker.patch("assemblyai.streaming.v3.async_client._ws_connect", new=connect)
    return calls


async def test_sessions_over_wss_share_the_process_tls_context(mocker):
    # Given: websockets' connect recorded, and the default https:// host
    calls = _record_websockets_connect(mocker)

    # When: two sessions connect one after the other
    for text in ("One.", "Two."):
        async with aai.AsyncTTSSession() as session:
            got = b"".join([c async for c in session.speak(text)])
            assert got == text.encode()

    # Then: both connected over wss:// with the one shared context, which
    # spares asyncio building a new default context per connection
    assert len(calls) == 2
    shared = _tls._shared_tls_context()
    for uri, kwargs in calls:
        assert uri.startswith("wss://tts.us.assemblyai.com/v1/ws?")
        assert kwargs["ssl"] is shared
        assert kwargs[_WS_HEADER_KW]["Authorization"] == "test"
    assert isinstance(shared, ssl.SSLContext)
    assert shared.verify_mode == ssl.CERT_REQUIRED
    assert shared.check_hostname is True


async def test_a_session_over_ws_passes_no_tls_context(mocker, monkeypatch):
    # Given: a plain http:// host, which a session reaches over ws://
    monkeypatch.setattr(aai.settings, "tts_base_url", "http://localhost:8080")
    calls = _record_websockets_connect(mocker)

    # When: a session connects
    async with aai.AsyncTTSSession():
        pass

    # Then: no TLS argument is passed, which websockets rejects for ws://
    [(uri, kwargs)] = calls
    assert uri.startswith("ws://localhost:8080/v1/ws?")
    assert "ssl" not in kwargs


async def test_a_connect_timeout_above_the_websockets_default_reaches_websockets(
    mocker,
):
    # Given: websockets' connect recorded
    calls = _record_websockets_connect(mocker)

    # When: a session with a connect_timeout above websockets' 10 s default
    # open_timeout connects
    async with aai.AsyncTTSSession(connect_timeout=20.0):
        pass

    # Then: websockets bounds the handshake by connect_timeout, not its default
    [(_, kwargs)] = calls
    assert kwargs["open_timeout"] == 20.0
