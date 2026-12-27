import inspect
import logging
import queue
import socket
import threading
import time
from typing import Any, Dict, Generator, Iterable, Optional, Union
from urllib.parse import urlsplit

import httpx
import websockets
from pydantic import BaseModel
from websockets.sync.client import ClientConnection
from websockets.sync.client import connect as _ws_sync_connect

from ._base import (
    _CLOSE_WAIT_SEC,
    _MAX_QUEUE,
    _as_bytes_chunk,
    _BaseStreamingClient,
    _build_headers,
    _build_http_base_url,
    _build_uri,
    _connection_lost_error,
    _dump_model,
    _dump_model_json,
    _emit_param_warnings,
    _normalize_min_turn_silence,
    _resolve_options,
    _termination_missing_error,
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

# Settings of the connection, as far as the installed websockets has them.
_WS_SETTINGS: Dict[str, Any] = {
    name: value
    for name, value in (
        ("close_timeout", _CLOSE_WAIT_SEC),
        # The write thread sends the pings.
        ("ping_interval", None),
        ("max_queue", _MAX_QUEUE),
    )
    if name in inspect.signature(_ws_sync_connect).parameters
}

# The sync ``connect()`` TLS parameter is ``ssl`` from websockets 13 on and
# ``ssl_context`` before (``setup.py`` allows ``websockets>=11.0``).
_WS_SSL_KW = (
    "ssl" if "ssl" in inspect.signature(_ws_sync_connect).parameters else "ssl_context"
)


def websocket_connect(uri: str, **kwargs: Any) -> ClientConnection:
    """Open a sync websocket connection with ``websockets.sync.client.connect``.

    ``wss://`` URIs use the context from ``_create_tls_context()``. Module-level
    indirection so tests can patch a single attribute.
    """
    kwargs = {**_WS_SETTINGS, **kwargs}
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
        self._read_thread = threading.Thread(target=self._read_message)
        self._stop_event = threading.Event()
        self._connect_lock = threading.Lock()
        self._connect_started = False
        # Deliberate single-slot shared-memory handoff: the write thread parks
        # a ConnectionClosed here and the read thread drains it. Synchronization
        # is provided by `_stop_event.set()` (write side) + `recv(timeout=1)`
        # (read side), which together give a happens-before within ~1s.
        self._pending_close_error: Optional[Exception] = None
        # Cleared during a send.
        self._send_done = threading.Event()
        self._send_done.set()

    def connect(self, params: RealTimeParameters) -> None:
        """Open the WebSocket session and start the read/write threads.

        Blocks until the handshake completes. A transient handshake failure
        (timeout, network drop) is retried up to
        ``options.max_connection_retries`` times before the failure is
        reported. If the server rejects the handshake at the HTTP layer (auth
        error, etc.) ``Error`` is dispatched to any
        ``on(RealTimeEvents.Error, ...)`` handler rather than raised, so
        registration order matters: call ``on()`` before ``connect()``.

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
        self._set_audio_format(params)

        uri = _build_uri(self._options.api_host, params)
        headers = _build_headers(self._options)
        options = self._options

        for attempt in range(options.max_connection_retries + 1):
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
        ``TerminateSession`` frame and waits for the last turns and the
        server's ``TerminationEvent`` (which reports total audio duration).
        If that has not come ``options.terminate_timeout`` seconds after the
        server can be through with the audio, an ``Error`` is dispatched.
        Without ``terminate=True`` the WebSocket is closed without notifying
        the server.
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
                self._wait_for_termination()

        self._stop_event.set()
        # The write thread ends only when its send does.
        self._end_blocked_send()

        current = threading.current_thread()
        for thread in (self._read_thread, self._write_thread):
            if thread is current or not thread.is_alive():
                continue
            try:
                thread.join()
            except RuntimeError as exc:
                logger.debug("Thread join skipped: %s", exc)

        self._close_websocket()

    def _wait_for_termination(self) -> None:
        if not self._options.terminate_timeout:
            return
        asked_at = time.monotonic()
        while not self._stop_event.is_set():
            left = self._termination_wait_left(asked_at)
            if left <= 0:
                # The read thread dispatches the messages it already has, which
                # can wait for a handler, and then reports this.
                self._pending_close_error = _termination_missing_error(
                    time.monotonic() - asked_at
                )
                return
            if not self._write_thread.is_alive():
                try:
                    self._send(b"")
                except websockets.exceptions.ConnectionClosed:
                    pass  # the read thread reports it
            self._stop_event.wait(timeout=min(left, 1))

    def _close_websocket(self) -> None:
        if not self._websocket:
            return
        # `close()` waits for the send in progress.
        self._end_blocked_send()
        try:
            self._websocket.close()
        except (OSError, websockets.exceptions.WebSocketException) as exc:
            logger.debug("Error closing websocket: %s", exc)

    def _end_blocked_send(self) -> None:
        """Drop the connection if the send in progress does not finish soon."""
        if not self._send_done.wait(timeout=_CLOSE_WAIT_SEC):
            self._drop_connection()

    def _drop_connection(self) -> None:
        """End the connection without a closing handshake.

        Wakes a thread that is blocked in a send, which `close()` does not do.
        """
        sock = getattr(self._websocket, "socket", None)
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError as exc:
            logger.debug("Error shutting down the socket: %s", exc)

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
            self._write_queue.put(bytes(data))
            return

        for chunk in data:
            if self._stop_event.is_set():
                return
            self._write_queue.put(_as_bytes_chunk(chunk))

    def set_params(self, params: RealTimeSessionParameters):
        message_dict = _normalize_min_turn_silence(_dump_model(params))
        _warn_connect_only_session_params(message_dict)
        message = UpdateConfiguration(**message_dict)
        self._write_queue.put(message)

    def update_configuration(self, **kwargs: Any) -> None:
        """Keyword form of `set_params`: `update_configuration(mode="manual")`
        equals `set_params(RealTimeSessionParameters(mode="manual"))`."""
        self.set_params(RealTimeSessionParameters(**kwargs))

    def force_endpoint(self):
        message = ForceEndpoint()
        self._write_queue.put(message)

    def keep_alive(self):
        message = KeepAlive()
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
                data = b""

            # TerminateSession bypasses the stop gate so disconnect(terminate=True)
            # can always send it, even when stop is set between put() and the
            # write loop's next iteration.
            is_terminate = isinstance(data, TerminateSession)
            if not is_terminate and self._stop_event.is_set():
                return

            try:
                if isinstance(data, bytes):
                    self._send(data)
                elif isinstance(data, BaseModel):
                    self._send(_dump_model_json(data))
                else:
                    raise ValueError(f"Attempted to send invalid message: {type(data)}")
            except websockets.exceptions.ConnectionClosed as exc:
                # Defer reporting to the read thread so all on_error dispatch
                # happens on a single thread (no cross-thread dedup race).
                self._pending_close_error = exc
                self._stop_event.set()
                return
            self._note_sent(data)

            if is_terminate:
                return

    def _send(self, frame: Union[bytes, str]) -> None:
        """Send ``frame``, after a ping if one is due.

        An empty ``frame`` is not sent: the server ends the session on it.
        """
        if not self._websocket:
            raise ValueError("Not connected to the WebSocket server")
        self._send_started_at = time.monotonic()
        self._send_done.clear()
        try:
            if self._ping_due():
                self._pinged_at = time.monotonic()
                self._pong_received = self._websocket.ping().is_set
            if frame:
                self._websocket.send(frame)
        finally:
            self._send_started_at = None
            self._send_done.set()

    def _read_message(self) -> None:
        while True:
            if not self._websocket:
                raise ValueError("Not connected to the WebSocket server")

            # After a write-thread close, or when no Termination came in time,
            # keep reading past stop: recv() still returns the frames received
            # before (a final Turn, the server's Error).
            if self._stop_event.is_set() and self._pending_close_error is None:
                return

            # When no Termination came in time, only the messages that are here
            # already: more can keep coming for a minute.
            gave_up = isinstance(self._pending_close_error, RealTimeError)
            try:
                message_data = self._websocket.recv(timeout=0.1 if gave_up else 1)
            except TimeoutError:
                if self._pending_close_error is not None:
                    pending, self._pending_close_error = self._pending_close_error, None
                    self._report_connection_closed(pending)
                    return
                if self._connection_lost():
                    self._drop_connection()
                    self._report_connection_closed(_connection_lost_error())
                    return
                continue
            except websockets.exceptions.ConnectionClosed as exc:
                self._report_connection_closed(exc)
                return

            self._heard_at = time.monotonic()
            message = self._read_event(message_data)

            if isinstance(message, ErrorEvent):
                self._report_server_error(message)
            elif isinstance(message, WarningEvent):
                self._handle_warning(message)
            elif message:
                self._handle_message(message)
                if isinstance(message, TerminationEvent):
                    return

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
