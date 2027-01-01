import asyncio
import json
import logging
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Union
from urllib.parse import urlsplit

from ... import _audio
from ... import async_client as _async_client
from .._base_ws import (
    HANDLER_WAIT,
    INACTIVITY_TIMEOUT,
    PULL_QUEUE_FRAMES,
    TERMINATE_TIMEOUT,
    PullBuffer,
    PullItem,
    build_uri,
    check_session_config,
    check_text_frame,
    failure_in,
    handshake_error,
    max_generate_chars,
    resolve_settings,
    resolve_word_timestamps,
)
from .._link import LinkWatch
from .models import TTSConfig, TTSError
from .ws_models import (
    TTSBeginEvent,
    TTSEvents,
    TTSTerminationEvent,
    close_code_and_reason,
    error_from_close,
    error_from_frame,
    event_name,
    handler_name,
    parse_event,
)

__all__ = ["AsyncTTSSession"]

logger = logging.getLogger(__name__)

_Handler = Callable[[Any], Any]


def websocket_connect_async(
    uri: str,
    additional_headers: Dict[str, Optional[str]],
    open_timeout: Optional[float] = 10.0,
) -> Any:
    """Opens an asyncio websocket with whichever websockets client the
    streaming client uses, importing it lazily so `import assemblyai` does
    not load websockets. Tests patch this.

    `wss://` connects use the process's shared TLS context
    (`_shared_tls_context()`), built by the first connect. Given no context,
    asyncio would build a new one, loading the CA certificates, for every
    connection.
    """

    from ...streaming.v3._tls import _shared_tls_context
    from ...streaming.v3.async_client import _WS_HEADER_KW, _ws_connect

    kwargs: Dict[str, Any] = {
        _WS_HEADER_KW: additional_headers,
        "open_timeout": open_timeout,
        "ping_interval": None,  # the session pings the API: `LinkWatch`
    }
    if urlsplit(uri).scheme == "wss":
        kwargs["ssl"] = _shared_tls_context()
    return _ws_connect(uri, **kwargs)


class AsyncTTSSession:
    """
    A Text-to-Speech WebSocket session for asyncio: the counterpart of
    `TTSSession`.

    Open it with `async with`, which connects and waits for `Begin`.
    `generate()`, `flush()`, `cancel()` and `keep_alive()` are coroutines;
    `speak()` and `audio()` are async iterators of audio bytes. Handlers
    registered with `on()` may be plain functions or coroutines; they run on
    the session's reader task, so, as with `TTSSession`, they may send but
    not wait on the session (`speak()`, `audio()`, `terminate()`).

    Example:
        ```python
        async with aai.AsyncTTSSession(config=aai.TTSConfig(voice_id="aai-montgomery")) as session:
            async for chunk in session.speak("Hello there."):
                await play(chunk)
        ```
    """

    def __init__(
        self,
        config: Optional[TTSConfig] = None,
        *,
        client: Optional[_async_client.AsyncClient] = None,
        api_key: Optional[str] = None,
        token: Optional[str] = None,
        word_timestamps: Optional[bool] = None,
        word_boundaries: Optional[bool] = None,
        inactivity_timeout: Optional[int] = None,
        connect_timeout: float = 10.0,
        terminate_timeout: float = TERMINATE_TIMEOUT,
    ) -> None:
        """Creates a session; see `TTSSession.__init__` for the arguments."""

        _audio.check_config(type(self).__name__, config, TTSConfig)
        self.config = config or TTSConfig()
        check_session_config(self.config)
        self._settings = resolve_settings(
            type(self).__name__, client.settings if client else None, api_key, token
        )
        self._token = token
        self._word_timestamps = resolve_word_timestamps(
            word_timestamps, word_boundaries
        )
        self._inactivity_timeout = inactivity_timeout
        self._connect_timeout = connect_timeout
        self._terminate_timeout = terminate_timeout
        self._handler_wait = (
            HANDLER_WAIT
            if terminate_timeout is None
            else min(terminate_timeout, HANDLER_WAIT)
        )

        self._handlers: Dict[str, List[_Handler]] = {}
        self._ws: Any = None
        # Created in `connect()`, so they bind to the running loop.
        self._reader: Optional["asyncio.Task[None]"] = None
        self._receiver: Optional["asyncio.Task[None]"] = None
        self._begun: Any = None
        self._stopped: Any = None
        self._queue: Any = None
        self._queue_ready: Any = None
        self._next_flush_id = 0
        self._cancel_ids: List[int] = []
        self._cancelled_before = -1
        self._drop_warned = False
        # `time.monotonic()` when the last frame of the API was taken in, and
        # when the last frame was sent.
        self._heard_at = 0.0
        self._sent_at = 0.0
        self.begin: Optional[TTSBeginEvent] = None
        self.termination: Optional[TTSTerminationEvent] = None
        self.error: Optional[TTSError] = None

    def on(self, event: Union[TTSEvents, str], handler: _Handler) -> None:
        """
        Registers `handler(event)`, a function or coroutine function.

        `TTSEvents.WordBoundaries` is a deprecated alias of `WordTimestamps`:
        its handlers receive the same events.
        """

        self._handlers.setdefault(handler_name(event), []).append(handler)

    async def connect(self) -> TTSBeginEvent:
        """Opens the socket and waits for `Begin`; see `TTSSession.connect`."""

        self._check_not_in_handler("connect()")
        if self._ws is not None:
            if not self._stopped.is_set():
                raise RuntimeError("the session is already connected")
            await self.close()  # the previous connection has ended
        reader = self._reader
        if reader is not None and not reader.done():
            # Its reader would write into the new connection's state.
            await asyncio.wait({reader}, timeout=self._connect_timeout)
            if not reader.done():
                raise RuntimeError(
                    "a handler of the previous connection is still running"
                )
        self._begun = asyncio.Event()
        self._link = LinkWatch()
        self._stopped = asyncio.Event()
        self._queue = PullBuffer(PULL_QUEUE_FRAMES)
        self._queue_ready = asyncio.Event()
        self._next_flush_id = 0
        self._cancel_ids = []
        self._cancelled_before = -1
        self._drop_warned = False
        self._sent_at = time.monotonic()
        self.begin = None
        self.termination = None
        self.error = None
        self._error_raised = False
        # The API's `Error`, known once the connection has ended, while the
        # frames that came before it may still wait for a handler.
        self._failure: Optional[TTSError] = None

        uri, headers = build_uri(
            self._settings.tts_base_url,
            self.config,
            token=self._token,
            api_key=self._settings.api_key,
            word_timestamps=self._word_timestamps,
            inactivity_timeout=self._inactivity_timeout,
        )
        try:
            self._ws = await asyncio.wait_for(
                websocket_connect_async(
                    uri, headers, open_timeout=self._connect_timeout
                ),
                timeout=self._connect_timeout,
            )
        except Exception as exc:  # the handshake failed
            await self.close()  # ends any audio() waiting on the fresh state
            raise handshake_error(exc) from exc

        self._link.listen_async(self._ws)
        self._reader = asyncio.create_task(self._read_loop())
        self._pinger = asyncio.create_task(
            self._link.run_async(self._ws, self._stopped)
        )
        try:
            await asyncio.wait_for(self._begun.wait(), timeout=self._connect_timeout)
        except asyncio.TimeoutError:
            await self.close()
            raise TTSError(
                "The session did not begin in time", retryable=True
            ) from None
        except BaseException:  # cancelled: leave no socket or reader behind
            await self.close()
            raise
        if self.error is not None:
            await self.close()
            raise self._surfaced()
        if self.begin is None:
            await self.close()
            raise TTSError("The session closed before it began")
        return self.begin

    async def terminate(self) -> Optional[TTSTerminationEvent]:
        """Ends the session cleanly; see `TTSSession.terminate`."""

        self._check_not_in_handler("terminate()")
        if self._ws is None:
            return None
        try:
            if not self._stopped.is_set():
                try:
                    await self._send({"type": "Terminate"})
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(
                        self._stopped.wait(), timeout=self._terminate_timeout
                    )
                except asyncio.TimeoutError:
                    await self._wait_while_frames_come()
        finally:
            await self.close()
        return self.termination

    async def close(self) -> None:
        """Closes the socket without `Terminate`."""

        ws, self._ws = self._ws, None
        if self._stopped is not None:
            self._stopped.set()
        if self._begun is not None:
            self._begun.set()
        if self._queue is not None:
            self._put(("closed", None, None))
        reader = self._reader
        if reader is asyncio.current_task():
            reader = None
        try:
            if ws is not None:
                try:
                    await ws.close()
                except Exception:
                    pass
            if reader is not None and not reader.done():
                await asyncio.wait({reader}, timeout=self._handler_wait)
        finally:
            # Also when the caller is cancelled, which then propagates.
            if reader is not None and not reader.done():
                reader.cancel()
            if self._receiver is not None:
                self._receiver.cancel()

    async def __aenter__(self) -> "AsyncTTSSession":
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, *exc: object) -> None:
        if exc_type is not None:
            await self.close()
            return
        await self.terminate()
        if self.error is not None and not self._error_raised:
            raise self._surfaced()

    async def generate(self, text: str) -> None:
        """Appends `text` to the current request; see `TTSSession.generate`."""

        check_text_frame(text, max_generate_chars(self.begin))
        await self._send({"type": "Generate", "text": text})

    async def flush(self) -> int:
        """Concludes the current request and returns its `flush_id`."""

        flush_id = self._next_flush_id
        self._next_flush_id += 1
        await self._send({"type": "Flush"})
        return flush_id

    async def cancel(self) -> None:
        """Barge-in; see `TTSSession.cancel`."""

        cancel_id = self._next_flush_id
        self._next_flush_id += 1
        self._cancel_ids.append(cancel_id)
        self._cancelled_before = max(self._cancelled_before, cancel_id)
        await self._send({"type": "Cancel"})

    async def keep_alive(self) -> None:
        """Restarts the API's idle timer; see `TTSSession.keep_alive`."""

        await self._send({"type": "KeepAlive"})

    async def speak(self, text: str) -> AsyncIterator[bytes]:
        """
        Speaks one text and yields its audio; see `TTSSession.speak`.

        Unlike `TTSSession.speak()`, nothing is sent until iteration starts,
        so pipeline requests with `generate()`, `flush()` and `audio()`.
        """

        self._check_not_in_handler("speak()")
        check_text_frame(text, 0)
        limit = max_generate_chars(self.begin) or max(len(text), 1)
        for start in range(0, len(text), limit):
            await self.generate(text[start : start + limit])
        flush_id = await self.flush()
        async for chunk in self.audio(flush_id):
            yield chunk

    async def audio(self, flush_id: Optional[int] = None) -> AsyncIterator[bytes]:
        """
        Yields the audio of request `flush_id`; see `TTSSession.audio`.

        Without `flush_id`, the request being written now, so a task can
        play it while another still sends text.
        """

        self._check_not_in_handler("audio()")
        if self._queue is None:
            raise RuntimeError("the session is not open")
        if flush_id is None:
            flush_id = self._next_flush_id  # the request being written now
        elif flush_id > self._next_flush_id:
            raise ValueError(f"flush_id {flush_id} has not been flushed yet")
        if TTSEvents.Audio.value in self._handlers:
            raise RuntimeError(
                "audio goes to the registered Audio handler; pull with audio() "
                "or speak() only without one"
            )
        connection = self._queue  # this connection's; a reconnect makes a new one
        connection.read = True
        while True:
            if self._queue is not connection:
                return
            # A Cancel drops every request before it and the text being
            # written, whose id it takes.
            if flush_id <= self._cancelled_before:
                return
            connection.check_unread(flush_id)
            item = await self._get(timeout=0.5)
            if item is None:
                if self._stopped.is_set():
                    if self.error is not None:
                        raise self._surfaced()
                    return
                continue
            kind, ident, payload = item
            if kind == "audio":
                if ident == flush_id:
                    await self._stay_active()
                    yield payload
            elif kind == "done":
                if ident == flush_id:
                    return
            elif kind == "cancelled":
                if ident >= flush_id:
                    return
            elif kind == "error":
                raise self._surfaced()
            elif kind == "closed":
                if self.error is not None:
                    raise self._surfaced()
                return

    async def _wait_while_frames_come(self) -> None:
        """See `TTSSession._wait_while_frames_come`."""

        while not self._stopped.is_set():
            wait = self._heard_at + self._terminate_timeout - time.monotonic()
            if wait <= 0:
                if self._terminate_timeout:  # 0 asks for no wait
                    logger.warning(
                        "AsyncTTSSession: no Termination within the terminate_timeout of "
                        "%g s, so any audio still to come was dropped",
                        self._terminate_timeout,
                    )
                return
            try:
                await asyncio.wait_for(self._stopped.wait(), timeout=wait)
            except asyncio.TimeoutError:
                pass

    async def _stay_active(self) -> None:
        """Sends a `KeepAlive` when one is due; see `TTSSession._stay_active`."""

        ws = self._ws
        idle_time = self._inactivity_timeout or INACTIVITY_TIMEOUT
        if ws is None or time.monotonic() - self._sent_at < idle_time / 2:
            return
        self._sent_at = time.monotonic()
        try:
            await ws.send(json.dumps({"type": "KeepAlive"}))
        except Exception:  # the reader reports a connection that was lost
            pass

    def _surfaced(self) -> TTSError:
        """The session's error, marked as raised to the caller."""

        if self.error is None:
            raise RuntimeError("the session has no error")
        self._error_raised = True
        return self.error

    def _check_not_in_handler(self, method: str) -> None:
        """Refuses a method that waits on the reader when the reader, running
        a handler, is the caller: it would wait for itself."""

        if self._reader is not None and asyncio.current_task() is self._reader:
            raise RuntimeError(
                f"{method} cannot be called from a session handler: it waits "
                "for the session's reader, which runs the handlers"
            )

    def _put(self, item: PullItem) -> None:
        """Queues an item for `audio()`; see `PullBuffer` for what is dropped."""

        dropped = self._queue.append(item)
        self._queue_ready.set()
        if dropped and not self._drop_warned:
            self._drop_warned = True
            logger.warning(
                "AsyncTTSSession: over %d audio frames are waiting and nothing reads "
                "them, so the oldest are being dropped; read them with speak() "
                "or audio(), or register an Audio handler",
                self._queue.max_audio,
            )

    async def _get(self, timeout: float) -> Optional[PullItem]:
        """The next item for `audio()`; `None` when none came in `timeout` s."""

        if not self._queue:
            self._queue_ready.clear()
            try:
                await asyncio.wait_for(self._queue_ready.wait(), timeout)
            except asyncio.TimeoutError:
                return None
        return self._queue.popleft()

    async def _fail(self, error: TTSError) -> None:
        first = self.error is None
        if first:
            if error.request_id is None and self.begin is not None:
                error.request_id = self.begin.id
            self.error = error
        # Waiters learn of the failure before any handler runs.
        self._put(("error", None, self.error))
        self._stopped.set()
        self._begun.set()
        if first:
            await self._emit(TTSEvents.Error, error)

    async def _send(self, frame: Dict[str, Any]) -> None:
        from websockets.exceptions import ConnectionClosed

        ws = self._ws
        if ws is None or self._stopped.is_set():
            if self.error is not None:
                raise self._surfaced()
            raise RuntimeError(
                "the session is not open: use `with` / `async with`, or connect()"
            )
        self._sent_at = time.monotonic()
        try:
            await ws.send(json.dumps(frame))
        except ConnectionClosed as exc:
            error = await self._closed_error(ws, exc)
            in_handler = asyncio.current_task() is self._reader
            if frame["type"] != "Terminate" and not in_handler:
                # The app sees it here, so leaving the block does not raise it again.
                self._error_raised = True
            raise error from exc

    async def _closed_error(self, ws: Any, exc: Exception) -> Exception:
        """
        What a send on a socket that closed raises: the API's error, known to
        the receiver or, once it has taken in the frames that arrived before
        the close, to the reader.
        """

        if self._failure is None and asyncio.current_task() is not self._reader:
            try:
                await asyncio.wait_for(self._stopped.wait(), timeout=1)
            except asyncio.TimeoutError:
                pass
        if self.error is not None:
            return self._surfaced()
        code, reason = close_code_and_reason(exc)
        if self._ws is not ws or code == 1000:  # closed by close() or cleanly
            return RuntimeError("the session is not open")
        error = self._failure or error_from_close(code, reason)
        if error.request_id is None and self.begin is not None:
            error.request_id = self.begin.id
        return error

    async def _read_loop(self) -> None:
        try:
            await self._read_frames()
        except Exception as exc:  # a failure in the reader itself
            await self._fail(TTSError(f"The session's reader failed: {exc!r}"))
        finally:
            # However the reader ended, nothing may wait for it any longer.
            if not self._stopped.is_set():
                self._stopped.set()
                self._begun.set()
                self._put(("closed", None, None))

    async def _receive(self, ws: Any, frames: "asyncio.Queue[Any]") -> None:
        """Takes every frame off the socket as it arrives; see
        `TTSSession._receive`."""

        raw: Any = None
        try:
            while True:
                raw = await ws.recv()
                frames.put_nowait(raw)
        except Exception as exc:
            if self._ws is ws:
                self._failure = failure_in(raw)  # an `Error` is the last frame
            frames.put_nowait(exc)

    async def _read_frames(self) -> None:
        ws = self._ws
        if ws is None:  # closed already
            return
        frames: "asyncio.Queue[Any]" = asyncio.Queue()
        self._receiver = asyncio.create_task(self._receive(ws, frames))
        while not self._stopped.is_set():
            raw = await frames.get()
            if isinstance(raw, Exception):  # the connection ended
                await self._on_closed(raw)
                return
            self._heard_at = time.monotonic()
            if isinstance(raw, bytes):
                continue
            try:
                data = json.loads(raw)
            except ValueError:
                logger.warning("ignoring a non-JSON frame")
                continue
            if isinstance(data, dict):
                try:
                    await self._dispatch(data)
                except Exception as exc:  # a frame this SDK cannot read
                    await self._fail(TTSError(f"Unreadable frame from the API: {exc}"))
                    return

    async def _dispatch(self, data: Dict[str, Any]) -> None:
        kind = data.get("type")
        if kind == "Error":
            await self._fail(error_from_frame(data))
            return
        event = parse_event(data)
        if event is None:
            return
        if kind == "Begin":
            self.begin = event
            self._begun.set()
        elif kind == "Audio":
            if TTSEvents.Audio.value not in self._handlers:
                self._put(("audio", event.flush_id, event.audio))
            else:
                await self._stay_active()
        elif kind == "FlushDone":
            self._put(("done", event.flush_id, None))
        elif kind == "Cancelled":
            cancel_id = self._cancel_ids.pop(0) if self._cancel_ids else -1
            self._put(("cancelled", cancel_id, None))
        elif kind == "Termination":
            self.termination = event
        await self._emit(event_name(kind), event)
        if kind == "Termination":
            self._stopped.set()
            self._put(("closed", None, None))

    async def _on_closed(self, exc: Exception) -> None:
        if self._stopped.is_set():
            return
        code, reason = close_code_and_reason(exc)
        if self._link.lost:
            reason = "no answer to WebSocket pings"
        error = None
        if code != 1000 and self.error is None:
            error = error_from_close(code, reason)
            if self.begin is not None:
                error.request_id = self.begin.id
            self.error = error
        self._stopped.set()
        self._begun.set()
        self._put(("closed", None, None))
        if error is not None:
            await self._emit(TTSEvents.Error, error)

    async def _emit(self, event: Union[TTSEvents, str], payload: Any) -> None:
        for handler in self._handlers.get(str(event), ()):
            try:
                result = handler(payload)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.exception("AsyncTTSSession handler for %s raised", event)
