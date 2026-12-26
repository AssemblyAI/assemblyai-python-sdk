import inspect
import logging
import queue
import threading
import time
import weakref
from typing import Any, Dict, Generator, Iterable, Optional, Union
from urllib.parse import urlsplit

import httpx
import websockets
from pydantic import BaseModel
from websockets.sync.client import ClientConnection
from websockets.sync.client import connect as _ws_sync_connect

from ._base import (
    _as_bytes_chunk,
    _BaseStreamingClient,
    _build_headers,
    _build_http_base_url,
    _build_uri,
    _dump_model,
    _dump_model_json,
    _emit_param_warnings,
    _normalize_min_turn_silence,
    _resolve_options,
    _user_agent,
    _warn_connect_only_session_params,
)
from ._tls import _create_tls_context
from .models import (
    ErrorEvent,
    EventMessage,
    ForceEndpoint,
    KeepAlive,
    OperationMessage,
    RealTimeError,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeSessionParameters,
    RealTimeTranscriberOptions,
    TerminateSession,
    TerminationEvent,
    UpdateConfiguration,
    WarningEvent,
)

logger = logging.getLogger(__name__)

# The sync ``connect()`` TLS parameter is ``ssl`` from websockets 13 on and
# ``ssl_context`` before (``setup.py`` allows ``websockets>=11.0``).
_WS_SSL_KW = (
    "ssl" if "ssl" in inspect.signature(_ws_sync_connect).parameters else "ssl_context"
)

# Threads that only serve a streaming session, across all clients. On their own
# they are no reason to keep a program running.
_SESSION_THREADS: "weakref.WeakSet[threading.Thread]" = weakref.WeakSet()

# How long after the last message from the caller a session counts as unused,
# once the program has ended. Until then a daemon thread or an audio library's
# callback may still be streaming.
_UNUSED_AFTER_SECONDS = 2.0


def _program_ended() -> bool:
    """Whether the main thread and every other non-daemon thread have finished,
    leaving only session threads for the interpreter to wait on."""
    # `main_thread()` alone isn't enough: before Python 3.13 it is the thread
    # that first imported `threading`, which an embedding host may have ended.
    if threading.main_thread().is_alive() or not getattr(
        threading, "_SHUTTING_DOWN", True
    ):
        return False
    return not any(
        thread.is_alive() and not thread.daemon and thread not in _SESSION_THREADS
        for thread in threading.enumerate()
    )


def websocket_connect(uri: str, **kwargs: Any) -> ClientConnection:
    """Open a sync websocket connection with ``websockets.sync.client.connect``.

    ``wss://`` URIs use the context from ``_create_tls_context()``. Module-level
    indirection so tests can patch a single attribute.
    """
    if urlsplit(uri).scheme == "wss":
        kwargs[_WS_SSL_KW] = _create_tls_context()
    return _ws_sync_connect(uri, **kwargs)


class RealTimeTranscriber(_BaseStreamingClient):
    def __init__(
        self,
        options: Optional[RealTimeTranscriberOptions] = None,
        *,
        api_key: Optional[str] = None,
    ):
        """Create a streaming transcriber.

        Args:
            ``options``: the full client configuration — credentials, host,
                timeouts, retries.
            ``api_key``: the API key to authenticate with. On its own it
                builds ``RealTimeTranscriberOptions`` with every other option left
                at its default. Passed alongside ``options`` it takes
                precedence, replacing the key while every other field is
                carried over; the ``options`` object itself is left untouched.

        Raises:
            ValueError: if neither ``options`` nor ``api_key`` is given.
        """
        options = _resolve_options(options, api_key)

        super().__init__(options)

        self._client = _HTTPClient(api_host=options.api_host, api_key=options.api_key)

        self._write_queue: queue.Queue[OperationMessage] = queue.Queue()
        self._write_thread = threading.Thread(target=self._write_message)
        self._read_thread = threading.Thread(target=self._run_read_loop)
        self._stop_event = threading.Event()
        self._connect_lock = threading.Lock()
        self._connect_started = False
        # Deliberate single-slot shared-memory handoff: the write thread parks
        # a ConnectionClosed here and the read thread drains it. Synchronization
        # is provided by `_stop_event.set()` (write side) + `recv(timeout=1)`
        # (read side), which together give a happens-before within ~1s.
        self._pending_close_error: Optional[Exception] = None
        self._last_used = 0.0

    def connect(self, params: RealTimeParameters) -> None:
        """Open the WebSocket session and start the read/write threads.

        Blocks until the handshake completes. A transient handshake failure
        (timeout, network drop) is retried up to
        ``options.max_connection_retries`` times before the failure is
        reported. If the server rejects the handshake at the HTTP layer (auth
        error, etc.) ``Error`` is dispatched to any
        ``on(RealTimeEvents.Error, ...)`` handler rather than raised, so
        registration order matters: call ``on()`` before ``connect()``.

        Returns without opening a session if ``disconnect()`` was called.

        Each instance is single-use, including after a failed handshake.
        Create a new instance for a new connection.
        """
        # Reserve before the handshake, including while another caller is
        # connecting. The read/write threads cannot be started a second time.
        with self._connect_lock:
            if self._connect_started:
                raise RuntimeError(
                    "RealTimeTranscriber has already been connected; "
                    "create a new instance for a new connection."
                )
            self._connect_started = True

        _emit_param_warnings(params)

        uri = _build_uri(self._options.api_host, params)
        headers = _build_headers(self._options)
        options = self._options

        for attempt in range(options.max_connection_retries + 1):
            if self._stop_event.is_set():
                logger.debug("Disconnected before the connection opened")
                return
            try:
                self._websocket = websocket_connect(
                    uri,
                    additional_headers=headers,
                    open_timeout=options.connect_timeout,
                )
                break
            except websockets.exceptions.InvalidStatus as exc:
                # HTTP-level rejection (auth, quota, bad request): a retry
                # would hit the same response, so fail fast.
                status_code = getattr(
                    getattr(exc, "response", None), "status_code", None
                )
                self._report_connection_closed(
                    RealTimeError(
                        message=f"WebSocket handshake rejected (HTTP {status_code})",
                        code=status_code,
                    )
                )
                return
            except (
                websockets.exceptions.InvalidHandshake,
                websockets.exceptions.ConnectionClosed,
                OSError,
                TimeoutError,
            ) as exc:
                if attempt < options.max_connection_retries:
                    logger.debug(
                        "WebSocket connect attempt %d/%d failed (%s); retrying",
                        attempt + 1,
                        options.max_connection_retries + 1,
                        exc,
                    )
                    if options.connection_retry_delay > 0:
                        time.sleep(options.connection_retry_delay)
                    continue
                self._report_connection_closed(exc)
                return

        # disconnect() may have run during the handshake, when there was no
        # socket for it to close yet.
        if self._stop_event.is_set():
            self._close_websocket()
            return

        _SESSION_THREADS.update((self._write_thread, self._read_thread))
        # Not a daemon thread before websockets 13.
        receiver = getattr(self._websocket, "recv_events_thread", None)
        if isinstance(receiver, threading.Thread):
            _SESSION_THREADS.add(receiver)

        self._last_used = time.monotonic()
        try:
            self._write_thread.start()
            self._read_thread.start()
        except Exception:
            self.disconnect()
            raise

        logger.debug("Connected to WebSocket server")

    def disconnect(self, terminate: bool = False) -> None:
        """Stop the read/write threads and close the WebSocket.

        Pass ``terminate=True`` for a graceful close — the client sends a
        ``TerminateSession`` frame and waits up to ``options.terminate_timeout``
        seconds for the server's ``TerminationEvent`` (which reports total
        audio duration). Without ``terminate=True`` the WebSocket is closed
        without notifying the server.

        Called while ``connect()`` is still running, it makes ``connect()``
        return without leaving a session open.

        If the program ends without calling this, normally or on an exception,
        its open sessions are closed as with ``terminate=True`` once no audio
        has been sent for 2 seconds.
        """
        # Enqueue Terminate even when stop is already set: `_write_message`
        # bypasses the stop gate for TerminateSession so the frame still
        # reaches the server when the write thread is alive.
        if terminate:
            self._write_queue.put(TerminateSession())
            # Don't stop the read thread yet — the server sends the final Turn
            # and TerminationEvent after receiving Terminate. Every terminal
            # path sets `_stop_event` (TerminationEvent via `_handle_message`,
            # server close, server error), so waiting on it here lets those
            # messages dispatch before teardown.
            if (
                self._read_thread.is_alive()
                and threading.current_thread() is not self._read_thread
            ):
                self._stop_event.wait(timeout=self._options.terminate_timeout)

        self._stop_event.set()

        current = threading.current_thread()
        for thread in (self._read_thread, self._write_thread):
            if thread is current or not thread.is_alive():
                continue
            try:
                thread.join()
            except RuntimeError as exc:
                logger.debug("Thread join skipped: %s", exc)

        self._close_websocket()

    def _close_websocket(self) -> None:
        if not self._websocket:
            return
        try:
            self._websocket.close()
        except (OSError, websockets.exceptions.WebSocketException) as exc:
            logger.debug("Error closing websocket: %s", exc)

    def stream(
        self,
        data: Union[
            bytes, bytearray, memoryview, Generator[bytes, None, None], Iterable[bytes]
        ],
    ) -> None:
        """Send audio bytes to the server.

        Accepts a raw ``bytes``, ``bytearray`` or ``memoryview`` buffer, or any
        (sync) iterable of those.
        Returns once all chunks are enqueued — the write thread does the
        actual sending. After ``disconnect()`` (or a connection drop) this
        becomes a silent no-op.
        """
        if self._stop_event.is_set():
            return

        if isinstance(data, (bytes, bytearray, memoryview)):
            self._enqueue(bytes(data))
            return

        for chunk in data:
            if self._stop_event.is_set():
                return
            self._enqueue(_as_bytes_chunk(chunk))

    def set_params(self, params: RealTimeSessionParameters):
        message_dict = _normalize_min_turn_silence(_dump_model(params))
        _warn_connect_only_session_params(message_dict)
        message = UpdateConfiguration(**message_dict)
        self._enqueue(message)

    def update_configuration(self, **kwargs: Any) -> None:
        """Keyword form of `set_params`: `update_configuration(mode="manual")`
        equals `set_params(RealTimeSessionParameters(mode="manual"))`."""
        self.set_params(RealTimeSessionParameters(**kwargs))

    def force_endpoint(self):
        message = ForceEndpoint()
        self._enqueue(message)

    def keep_alive(self):
        message = KeepAlive()
        self._enqueue(message)

    def _enqueue(self, message: OperationMessage) -> None:
        self._last_used = time.monotonic()
        self._write_queue.put(message)

    def _write_message(self) -> None:
        while True:
            if not self._websocket:
                raise ValueError("Not connected to the WebSocket server")

            try:
                data = self._write_queue.get(timeout=1)
            except queue.Empty:
                if self._stop_event.is_set():
                    return
                continue

            # TerminateSession bypasses the stop gate so disconnect(terminate=True)
            # can always send it, even when stop is set between put() and the
            # write loop's next iteration.
            is_terminate = isinstance(data, TerminateSession)
            if not is_terminate and self._stop_event.is_set():
                return

            try:
                if isinstance(data, bytes):
                    self._websocket.send(data)
                elif isinstance(data, BaseModel):
                    self._websocket.send(_dump_model_json(data))
                else:
                    raise ValueError(f"Attempted to send invalid message: {type(data)}")
            except websockets.exceptions.ConnectionClosed as exc:
                # Defer reporting to the read thread so all on_error dispatch
                # happens on a single thread (no cross-thread dedup race).
                self._pending_close_error = exc
                self._stop_event.set()
                return

            if is_terminate:
                return

    def _run_read_loop(self) -> None:
        try:
            self._read_message()
        except BaseException:
            # Such as sys.exit() in a handler: without a reader, nothing else
            # would end the session.
            self._stop_event.set()
            self._close_websocket()
            raise

    def _read_message(self) -> None:
        exit_deadline: Optional[float] = None
        while True:
            if not self._websocket:
                raise ValueError("Not connected to the WebSocket server")

            # Nobody is left to call disconnect(): end the session here, or
            # this thread would keep the process, and the session, open.
            if exit_deadline is None:
                unused_for = time.monotonic() - self._last_used
                if (
                    unused_for >= _UNUSED_AFTER_SECONDS
                    and not self._stop_event.is_set()
                    and _program_ended()
                ):
                    self._write_queue.put(TerminateSession())
                    exit_deadline = time.monotonic() + self._options.terminate_timeout
            elif time.monotonic() >= exit_deadline:
                self._stop_event.set()

            # After a write-thread close, keep reading past stop: recv() still
            # returns the frames received before the close (a final Turn, the
            # server's Error) and then raises the close itself.
            if self._stop_event.is_set() and self._pending_close_error is None:
                if exit_deadline is not None:
                    self._close_websocket()
                return

            try:
                message_data = self._websocket.recv(timeout=1)
            except TimeoutError:
                if self._pending_close_error is not None:
                    pending, self._pending_close_error = self._pending_close_error, None
                    self._report_connection_closed(pending)
                    return
                continue
            except websockets.exceptions.ConnectionClosed as exc:
                self._report_connection_closed(exc)
                return

            message = self._read_event(message_data)

            if isinstance(message, ErrorEvent):
                self._report_server_error(message)
            elif isinstance(message, WarningEvent):
                self._handle_warning(message)
            elif message:
                self._handle_message(message)

            # The last turns are still arriving: wait for the next one.
            if exit_deadline is not None:
                exit_deadline = time.monotonic() + self._options.terminate_timeout

    def _handle_message(self, message: EventMessage) -> None:
        if isinstance(message, TerminationEvent):
            self._stop_event.set()

        event_type = RealTimeEvents[message.type]

        for handler in self._handlers[event_type]:
            try:
                handler(self, message)
            except Exception:
                logger.exception("on_%s handler raised", event_type.name.lower())

    def _handle_warning(self, warning: WarningEvent):
        logger.warning(
            "Streaming warning (code=%s): %s", warning.warning_code, warning.warning
        )
        for handler in self._handlers[RealTimeEvents.Warning]:
            try:
                handler(self, warning)
            except Exception:
                logger.exception("on_warning handler raised")

    def _report_server_error(self, error: ErrorEvent) -> None:
        self._server_error_reported = True
        streaming_error = RealTimeError(
            message=error.error,
            code=error.error_code,
        )
        logger.error("Streaming error: %s (code=%s)", error.error, error.error_code)
        self._dispatch_error(streaming_error)
        # Tear down locally so a server that sends Error without a trailing
        # close frame doesn't leave the read loop spinning in recv(timeout=1)
        # forever. `_close_websocket` is idempotent; if the trailing close
        # does arrive, `_report_connection_closed` will dedup via
        # `_server_error_reported`.
        self._close_websocket()
        self._stop_event.set()

    def _report_connection_closed(
        self,
        error: Union[
            RealTimeError,
            ErrorEvent,
            websockets.exceptions.ConnectionClosed,
            OSError,
        ],
    ) -> None:
        # Idempotent: defensive guard in case future callers (e.g. another
        # connect-time error path) reach this method twice.
        if self._connection_closed_reported:
            return
        self._connection_closed_reported = True
        self._stop_event.set()

        streaming_error = self._build_connection_closed_error(error)

        # Clean close (code 1000) → no streaming_error, nothing to report.
        if streaming_error is None:
            self._close_websocket()
            return

        if isinstance(error, websockets.exceptions.ConnectionClosed):
            reason = error.reason or "no reason given"
            logger.error("Connection closed: %s (code=%s)", reason, error.code)
        else:
            logger.error(
                "Connection failed: %s (code=%s)",
                streaming_error,
                streaming_error.code,
            )

        # If a server Error frame already fired on_error, the close is the
        # effect, not a new cause — log it (above) but skip the duplicate
        # user-visible error.
        if not self._server_error_reported:
            self._dispatch_error(streaming_error)

        self._close_websocket()

    def _dispatch_error(self, error: RealTimeError) -> None:
        for handler in self._handlers[RealTimeEvents.Error]:
            try:
                handler(self, error)
            except Exception:
                logger.exception("on_error handler raised")

    def create_temporary_token(
        self,
        expires_in_seconds: int,
        max_session_duration_seconds: Optional[int] = None,
    ) -> str:
        return self._client.create_temporary_token(
            expires_in_seconds=expires_in_seconds,
            max_session_duration_seconds=max_session_duration_seconds,
        )


# Alias: the former name for `RealTimeTranscriber`, bound to the same object.
StreamingClient = RealTimeTranscriber


class _HTTPClient:
    def __init__(self, api_host: str, api_key: Optional[str] = None):
        headers = {"User-Agent": f"{httpx._client.USER_AGENT} {_user_agent()}"}

        if api_key:
            headers["Authorization"] = api_key

        self._http_client = httpx.Client(
            base_url=_build_http_base_url(api_host),
            headers=headers,
        )

    def create_temporary_token(
        self,
        expires_in_seconds: int,
        max_session_duration_seconds: Optional[int] = None,
    ) -> str:
        # ``expires_in_seconds`` is required per the type; always forward it
        # so passing ``0`` reaches the server (where it can be validated)
        # instead of being silently dropped by a falsy check.
        params: Dict[str, Any] = {"expires_in_seconds": expires_in_seconds}

        if max_session_duration_seconds is not None:
            params["max_session_duration_seconds"] = max_session_duration_seconds

        response = self._http_client.get(
            "/v3/token",
            params=params,
        )

        response.raise_for_status()
        return response.json()["token"]
