"""Both Text-to-Speech session classes over a real WebSocket: what the app is
told when the API stops answering, never begins, or a request is read twice."""

import asyncio
import base64
import json
import socket
import threading
import time
from typing import Any, Callable, Iterator, List

import pytest
from websockets.sync.server import serve

import assemblyai as aai
from assemblyai.tts._link import LinkWatch

aai.settings.api_key = "test"

_AUDIO = base64.b64encode(b"\x01\x02").decode()
_TERMINATION = {
    "type": "Termination",
    "session_duration_seconds": 3,
    "total_input_char_length": 20,
    "audio_duration_seconds": 1.5,
}


class _LocalApi:
    """
    The API on a local port, behind a relay. Once `dark` is set, the relay
    keeps its connections open and passes nothing on, like a lost network.
    """

    def __init__(self) -> None:
        self.dark = threading.Event()
        self.begins = True
        self._server = serve(self._speak, "127.0.0.1", 0)
        self._relay = socket.create_server(("127.0.0.1", 0))
        self._open: List[socket.socket] = [self._relay]
        self.url = f"http://127.0.0.1:{self._relay.getsockname()[1]}"
        for target in (self._server.serve_forever, self._accept):
            threading.Thread(target=target, daemon=True).start()

    def _speak(self, ws: Any) -> None:
        if self.begins:
            ws.send(json.dumps({"type": "Begin", "id": "sess-1", "expires_at": 1}))
        flush_id = 0
        for raw in ws:
            kind = json.loads(raw)["type"]
            if kind == "Flush":
                audio = {"type": "Audio", "flush_id": flush_id, "audio": _AUDIO}
                done = {"type": "FlushDone", "audio_duration_ms": 80}
                ws.send(json.dumps(audio))
                ws.send(json.dumps({**done, "flush_id": flush_id}))
                flush_id += 1
            elif kind == "Terminate":
                ws.send(json.dumps(_TERMINATION))
                return

    def _accept(self) -> None:
        try:
            while True:
                client, _ = self._relay.accept()
                api = socket.create_connection(self._server.socket.getsockname())
                self._open += [client, api]
                for ends in ((client, api), (api, client)):
                    threading.Thread(
                        target=self._pass_on, args=ends, daemon=True
                    ).start()
        except OSError:  # the test is over
            pass

    def _pass_on(self, source: socket.socket, target: socket.socket) -> None:
        try:
            while not self.dark.is_set():
                data = source.recv(65536)
                if self.dark.is_set():
                    return
                if not data:
                    target.shutdown(socket.SHUT_WR)
                    return
                target.sendall(data)
        except OSError:
            pass

    def close(self) -> None:
        for end in self._open:
            try:
                end.shutdown(socket.SHUT_RDWR)  # wakes a thread that waits on it
            except OSError:
                pass
            end.close()
        self._server.shutdown()


@pytest.fixture
def api(monkeypatch) -> Iterator[_LocalApi]:
    local = _LocalApi()
    monkeypatch.setattr(aai.settings, "tts_base_url", local.url)
    yield local
    local.close()


def _run(app: Callable[[], Any], timeout: float = 10.0) -> Any:
    """What `app()` returns or raises, on a thread, in case it never does."""

    ended: List[Any] = []

    def run() -> None:
        try:
            ended.append(app())
        except Exception as exc:
            ended.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    if not ended:
        pytest.fail(f"the app still waits after {timeout} s")
    return ended[0]


def _read_sync(api: _LocalApi) -> None:
    with aai.TTSSession() as session:
        api.dark.set()
        list(session.speak("Hello."))


def _leave_sync(api: _LocalApi) -> None:
    with aai.TTSSession() as session:
        session.on(aai.TTSEvents.Audio, lambda event: None)
        api.dark.set()
        session.generate("Hello.")
        session.flush()


def _read_async(api: _LocalApi) -> None:
    async def app() -> None:
        async with aai.AsyncTTSSession() as session:
            api.dark.set()
            async for _ in session.speak("Hello."):
                pass

    asyncio.run(app())


def _leave_async(api: _LocalApi) -> None:
    async def app() -> None:
        async with aai.AsyncTTSSession() as session:
            session.on(aai.TTSEvents.Audio, lambda event: None)
            api.dark.set()
            await session.generate("Hello.")
            await session.flush()

    asyncio.run(app())


@pytest.mark.parametrize("app", [_read_sync, _leave_sync, _read_async, _leave_async])
def test_a_lost_link_ends_the_session_with_a_retryable_error(
    api, app, caplog, monkeypatch
):
    monkeypatch.setattr("assemblyai.tts._link.PING_INTERVAL", 0.1)

    # When: nothing passes any more, while the app reads or leaves the block
    error = _run(lambda: app(api))

    # Then: the app hears of it, and can open a new session
    assert isinstance(error, aai.TTSError)
    assert str(error) == "Connection closed (code=1006): no answer to WebSocket pings"
    assert error.retryable is True
    assert error.body is not None and error.body["close_code"] == 1006
    assert error.request_id == "sess-1"
    logged = [r for r in caplog.records if not r.name.startswith("websockets")]
    assert logged == []


def _pause_sync() -> List[bytes]:
    with aai.TTSSession() as session:
        time.sleep(2)
        return list(session.speak("Hello."))


def _pause_async() -> List[bytes]:
    async def app() -> List[bytes]:
        async with aai.AsyncTTSSession() as session:
            await asyncio.sleep(2)
            return [chunk async for chunk in session.speak("Hello.")]

    return asyncio.run(app())


@pytest.mark.parametrize("app", [_pause_sync, _pause_async])
def test_a_session_that_is_only_silent_goes_on(api, app, monkeypatch):
    # Given: nobody says anything for longer than a lost link would last
    monkeypatch.setattr("assemblyai.tts._link.PING_INTERVAL", 0.5)

    # When / Then: the session still speaks, and its pinger ends with it
    assert _run(app) == [b"\x01\x02"]
    deadline = time.monotonic() + 5
    while any("pinger" in thread.name for thread in threading.enumerate()):
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _ping_interval_sync() -> Any:
    with aai.TTSSession() as session:
        return getattr(session._ws, "ping_interval", None)


def _ping_interval_async() -> Any:
    async def app() -> Any:
        async with aai.AsyncTTSSession() as session:
            return session._ws.ping_interval

    return asyncio.run(app())


@pytest.mark.parametrize("app", [_ping_interval_sync, _ping_interval_async])
def test_websockets_does_not_ping_as_well(api, app):
    # it takes a slow connection for a lost one, however much audio arrives
    assert _run(app) is None


class _FakeConnection:
    """Answers pings or not; a frame may come in after each."""

    def __init__(self, answers: bool, frames: bool) -> None:
        self.socket = self
        self.answers, self.frames = answers, frames
        self.pings, self.dropped = 0, False

    def recv(self) -> str:
        return "{}"

    def ping(self) -> threading.Event:
        self.pings += 1
        if self.pings > 5:
            raise ConnectionError("the test is over")
        if self.frames:
            self.recv()
        pong = threading.Event()
        if self.answers:
            pong.set()
        return pong

    def shutdown(self, how: int) -> None:
        self.dropped = True


@pytest.mark.parametrize(
    "answers, frames, dropped",
    [
        pytest.param(False, False, True, id="dead"),
        pytest.param(True, False, False, id="silent"),
        pytest.param(False, True, False, id="slow"),  # answers wait behind audio
    ],
)
def test_a_link_is_dropped_when_nothing_comes_back(
    answers, frames, dropped, monkeypatch
):
    monkeypatch.setattr("assemblyai.tts._link.PING_INTERVAL", 0.01)
    ws = _FakeConnection(answers, frames)
    watch = LinkWatch()
    watch.listen(ws)

    watch.run(ws, threading.Event())

    assert (watch.lost, ws.dropped) == (dropped, dropped)
    assert ws.pings == (2 if dropped else 6)


def _connect_sync() -> None:
    aai.TTSSession(connect_timeout=0.3).connect()


def _connect_async() -> None:
    async def app() -> None:
        await aai.AsyncTTSSession(connect_timeout=0.3).connect()

    asyncio.run(app())


@pytest.mark.parametrize("app", [_connect_sync, _connect_async])
def test_a_session_that_does_not_begin_in_time_is_retryable(api, app):
    api.begins = False
    error = _run(app)
    assert isinstance(error, aai.TTSError)
    assert "did not begin in time" in str(error)
    assert error.retryable is True


def _read_in_order_sync(order: List[int]) -> List[bytes]:
    with aai.TTSSession() as session:
        for text in ("One.", "Two."):
            session.generate(text)
            session.flush()
        return [b"".join(session.audio(flush_id)) for flush_id in order]


def _read_in_order_async(order: List[int]) -> List[bytes]:
    async def app() -> List[bytes]:
        async with aai.AsyncTTSSession() as session:
            for text in ("One.", "Two."):
                await session.generate(text)
                await session.flush()
            read = []
            for flush_id in order:
                chunks = [chunk async for chunk in session.audio(flush_id)]
                read.append(b"".join(chunks))
            return read

    return asyncio.run(app())


@pytest.mark.parametrize("read", [_read_in_order_sync, _read_in_order_async])
@pytest.mark.parametrize("order", [[1, 0], [0, 0]], ids=["later first", "twice"])
def test_reading_a_request_already_read_past_raises_at_once(api, read, order):
    error = _run(lambda: read(order))
    assert isinstance(error, ValueError)
    assert "flush_id 0 is no longer readable" in str(error)


@pytest.mark.parametrize("read", [_read_in_order_sync, _read_in_order_async])
def test_requests_read_in_order_are_complete(api, read):
    assert _run(lambda: read([0, 1])) == [b"\x01\x02", b"\x01\x02"]


def _talk_sync(api: _LocalApi) -> int:
    played: List[Any] = []

    def play(event: Any) -> None:
        time.sleep(0.05)
        played.append(event)

    with pytest.raises(aai.TTSError, match="1006"):
        with aai.TTSSession() as session:
            session.on(aai.TTSEvents.Audio, play)
            for _ in range(60):  # 3 s to play, all of it here within moments
                session.generate("Hello.")
                session.flush()
            time.sleep(0.5)
            api.dark.set()
            while len(played) < 60:
                session.keep_alive()
                time.sleep(0.05)
    return len(played)


def _talk_async(api: _LocalApi) -> int:
    played: List[Any] = []

    async def play(event: Any) -> None:
        await asyncio.sleep(0.05)
        played.append(event)

    async def app() -> None:
        async with aai.AsyncTTSSession() as session:
            session.on(aai.TTSEvents.Audio, play)
            for _ in range(60):
                await session.generate("Hello.")
                await session.flush()
            await asyncio.sleep(0.5)
            api.dark.set()
            while len(played) < 60:
                await session.keep_alive()
                await asyncio.sleep(0.05)

    with pytest.raises(aai.TTSError, match="1006"):
        asyncio.run(app())
    return len(played)


@pytest.mark.parametrize("talk", [_talk_sync, _talk_async])
def test_a_send_raises_while_a_handler_still_plays(api, talk, monkeypatch):
    # Given: audio that has arrived and still plays when the link is lost
    monkeypatch.setattr("assemblyai.tts._link.PING_INTERVAL", 0.1)

    # When / Then: the app that goes on sending hears of it before the end
    assert _run(lambda: talk(api)) < 60


def _lose_once_open(api: _LocalApi, session: Any) -> None:
    def lose() -> None:
        while session._ws is None:
            time.sleep(0.01)
        api.dark.set()

    threading.Thread(target=lose, daemon=True).start()


def _begin_sync(api: _LocalApi) -> None:
    session = aai.TTSSession(connect_timeout=None)
    _lose_once_open(api, session)
    session.connect()


def _begin_async(api: _LocalApi) -> None:
    async def app() -> None:
        session = aai.AsyncTTSSession(connect_timeout=None)
        _lose_once_open(api, session)
        await session.connect()

    asyncio.run(app())


@pytest.mark.parametrize("app", [_begin_sync, _begin_async])
def test_a_link_lost_before_begin_is_noticed_without_a_timeout(api, app, monkeypatch):
    monkeypatch.setattr("assemblyai.tts._link.PING_INTERVAL", 0.1)
    api.begins = False
    error = _run(lambda: app(api))
    assert isinstance(error, aai.TTSError)
    assert "no answer to WebSocket pings" in str(error)
    assert error.retryable is True
