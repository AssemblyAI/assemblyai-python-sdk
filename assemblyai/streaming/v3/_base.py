"""Sync/async-agnostic core for streaming v3 clients.

Houses the pieces that are *exactly* the same between the threaded
``RealTimeTranscriber`` and the asyncio-based ``AsyncRealTimeTranscriber``:

- Wire-format helpers (``_dump_model``, ``_parse_model``, ``_build_uri``,
  ``_build_headers``, parameter normalization, user-agent construction).
- Inbound message parsing (``_read_event``, ``_parse_message``,
  ``_parse_event_type``).
- Connection-closed error mapping (``_build_connection_closed_error``).
- The ``_BaseStreamingClient`` base class with shared init state and
  the ``on(...)`` handler-registration entrypoint.

Subclasses must implement the I/O loops (``_read_*`` / ``_write_*``) plus
``connect``, ``disconnect``, ``stream``, ``set_params``, ``force_endpoint``,
and ``create_temporary_token``. Sync subclasses use plain methods; async
subclasses use ``async def``. The sync/async return-type divergence is
why those methods aren't ``@abstractmethod`` on this base.
"""

import json
import logging
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar, Union
from urllib.parse import urlencode

import websockets
from pydantic import BaseModel, ValidationError

from assemblyai import __version__

from .models import (
    BeginEvent,
    Encoding,
    ErrorEvent,
    EventMessage,
    HeartbeatEvent,
    LLMGatewayResponseEvent,
    RealTimeError,
    RealTimeErrorCodes,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriberOptions,
    SilenceEvent,
    SpeakerRevisionEvent,
    SpeechStartedEvent,
    TerminationEvent,
    TurnEvent,
    WarningEvent,
)

logger = logging.getLogger(__name__)


# A network that goes away without closing the connection is noticed by what does
# not come back. A ping is sent every 10 seconds. The connection is lost when
# nothing has been received for 20 seconds, and the answer to a ping, or room for
# a send, has been missing for as long. The operating system gives up only after
# about 15 minutes. websockets' own keepalive waits behind a blocked send, and
# takes a slow uplink that is busy with audio for a dead one.
_PING_INTERVAL_SEC = 10.0
_LOST_AFTER_SEC = 20.0

# Seconds that closing waits: for the send in progress, and for the other end's
# half of the closing handshake.
_CLOSE_WAIT_SEC = 2.0

# By default websockets stops reading the connection while 16 messages wait for
# ``recv()``. The server's pings would then stay unanswered while an event
# handler is busy. A number, since websockets 13.0 to 14.0 do not take ``None``.
_MAX_QUEUE = sys.maxsize

# Bytes per sample of the encodings whose size gives their duration.
_SAMPLE_BYTES = {Encoding.pcm_s16le: 2, Encoding.pcm_mulaw: 1}


_M = TypeVar("_M", bound=BaseModel)


def _connection_lost_error() -> RealTimeError:
    return RealTimeError(
        message=(
            "Connection lost: no answer from the server for "
            f"{_LOST_AFTER_SEC:.0f} seconds"
        ),
        code=1006,
    )


def _termination_missing_error(waited: float) -> RealTimeError:
    return RealTimeError(
        message=(
            "The last turns may be missing: the session did not end within "
            f"{waited:.1f} seconds of disconnect(terminate=True)"
        ),
    )


def _dump_model(model: BaseModel) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude_none=True)
    return model.dict(exclude_none=True)


def _dump_model_json(model: BaseModel) -> str:
    if hasattr(model, "model_dump_json"):
        return model.model_dump_json(exclude_none=True)
    return model.json(exclude_none=True)


def _parse_model(model_class: Type[_M], data: Dict[str, Any]) -> _M:
    if hasattr(model_class, "model_validate"):
        return model_class.model_validate(data)
    return model_class.parse_obj(data)


def _int_or_none(value: Any) -> Optional[int]:
    """Returns ``value`` when it is an integer, else ``None``."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _describe_parse_failure(exc: Exception) -> str:
    """Names what failed to parse, for a log line.

    Leaves out the exception's own text. pydantic v2 puts the rejected input
    in it, and for a ``Turn`` that input is the transcript.
    """
    if isinstance(exc, ValidationError):
        try:
            return "; ".join(
                f"{'.'.join(str(part) for part in error['loc'])}: {error['type']}"
                for error in exc.errors()
            )
        except Exception:
            pass
    return type(exc).__name__


def _normalize_min_turn_silence(params_dict: dict) -> dict:
    """Collapse `min_end_of_turn_silence_when_confident` into `min_turn_silence` so only
    one wire key is ever sent. Emits deprecation warnings."""
    old = params_dict.pop("min_end_of_turn_silence_when_confident", None)
    if old is None:
        return params_dict
    if "min_turn_silence" in params_dict:
        logger.warning(
            "[Deprecation Warning] Both `min_end_of_turn_silence_when_confident` and "
            "`min_turn_silence` are set. Using `min_turn_silence`; "
            "`min_end_of_turn_silence_when_confident` is deprecated."
        )
    else:
        logger.warning(
            "[Deprecation Warning] `min_end_of_turn_silence_when_confident` is "
            "deprecated and will be removed in a future release. Please use "
            "`min_turn_silence` instead."
        )
        params_dict["min_turn_silence"] = old
    return params_dict


def _warn_connect_only_session_params(params_dict: dict) -> None:
    """Warn for fields `set_params` sends that the server applies only at
    connect. The fields are still sent."""
    for key in ("format_turns", "filter_profanity"):
        if params_dict.get(key) is not None:
            logger.warning(
                f"`{key}` only takes effect at connect; the server ignores it "
                "in a mid-session UpdateConfiguration."
            )


def _normalize_voice_focus(params_dict: dict) -> dict:
    """Collapse `noise_suppression_model` / `noise_suppression_threshold` into
    `voice_focus` / `voice_focus_threshold` so only the new wire keys are sent.
    Emits deprecation warnings."""
    for old_key, new_key in (
        ("noise_suppression_model", "voice_focus"),
        ("noise_suppression_threshold", "voice_focus_threshold"),
    ):
        old = params_dict.pop(old_key, None)
        if old is None:
            continue
        if new_key in params_dict:
            logger.warning(
                f"[Deprecation Warning] Both `{old_key}` and `{new_key}` are set. "
                f"Using `{new_key}`; `{old_key}` is deprecated."
            )
        else:
            logger.warning(
                f"[Deprecation Warning] `{old_key}` is deprecated and will be removed "
                f"in a future release. Please use `{new_key}` instead."
            )
            params_dict[new_key] = old
    return params_dict


def _user_agent() -> str:
    vi = sys.version_info
    python_version = f"{vi.major}.{vi.minor}.{vi.micro}"
    return (
        f"AssemblyAI/1.0 (sdk=Python/{__version__} runtime_env=Python/{python_version})"
    )


def _emit_param_warnings(params: RealTimeParameters) -> None:
    if params.speech_model == "u3-pro":
        logger.warning(
            "[Deprecation Warning] The speech model `u3-pro` is deprecated and will be removed in a future release. "
            "Please use `u3-rt-pro` instead."
        )
    if params.speech_model == "whisper-rt":
        logger.warning(
            "[Deprecation Warning] The speech model `whisper-rt` is deprecated and retires on March 31, 2027. "
            "Please use `assemblyai-stt-3-7-realtime` instead. "
            "It supports fewer languages, so check that yours is covered before switching."
        )
    if params.customer_support_audio_capture:
        logger.warning(
            "`customer_support_audio_capture=True` will record session audio. "
            "Only enable this when explicitly coordinating with AssemblyAI support."
        )
    if params.language_code is not None:
        logger.warning(
            "[Deprecation Warning] `language_code` is deprecated and will be removed in a future release. "
            "Please use `language_codes` instead."
        )


def _build_uri(host: str, params: RealTimeParameters) -> str:
    params_dict = _normalize_voice_focus(
        _normalize_min_turn_silence(_dump_model(params))
    )
    # JSON-encode list and dict parameters for proper API compatibility (e.g.,
    # keyterms_prompt, llm_gateway)
    for key, value in params_dict.items():
        if isinstance(value, list):
            params_dict[key] = json.dumps(value)
        elif isinstance(value, dict):
            params_dict[key] = json.dumps(value)

    params_encoded = urlencode(params_dict)

    if host.startswith(("ws://", "wss://")):
        return f"{host}/v3/ws?{params_encoded}"
    return f"wss://{host}/v3/ws?{params_encoded}"


def _build_http_base_url(host: str) -> str:
    if host.startswith("ws://"):
        return "http://" + host[len("ws://") :]
    if host.startswith("wss://"):
        return "https://" + host[len("wss://") :]
    return "https://" + host


def _build_headers(options: RealTimeTranscriberOptions) -> Dict[str, Optional[str]]:
    # Matches the pre-refactor sync behavior: ``Authorization`` is left as the
    # raw value (may be ``None`` when neither ``token`` nor ``api_key`` is set,
    # which surfaces the misconfiguration through the websockets/httpx layer).
    return {
        "Authorization": options.token or options.api_key,
        "User-Agent": _user_agent(),
        "AssemblyAI-Version": "2025-05-12",
    }


def _resolve_options(
    options: Optional[RealTimeTranscriberOptions],
    api_key: Optional[str],
) -> RealTimeTranscriberOptions:
    """Returns the options a streaming client is configured with.

    ``api_key`` takes precedence: given alongside ``options``, it replaces
    the key on a copy of ``options`` and every other field is carried over
    as the caller set it. The caller's ``options`` object is never mutated.

    Args:
        ``options``: an explicit ``RealTimeTranscriberOptions``, or ``None``.
            Returned as-is when no ``api_key`` accompanies it.
        ``api_key``: an API key, or ``None``. On its own it builds options
            with every other field left at its default.

    Raises:
        ValueError: if neither is given.
    """

    if options is not None:
        if api_key is not None:
            # pydantic v2 renamed `copy(update=...)` to `model_copy(update=...)`.
            if hasattr(options, "model_copy"):
                return options.model_copy(update={"api_key": api_key})

            return options.copy(update={"api_key": api_key})

        return options

    if api_key is not None:
        return RealTimeTranscriberOptions(api_key=api_key)

    raise ValueError(
        "Please provide credentials: pass api_key= to the client, or pass "
        "options=RealTimeTranscriberOptions(api_key=...) — or "
        "options=RealTimeTranscriberOptions(token=...) for a temporary token."
    )


def _as_bytes_chunk(chunk: Any) -> Any:
    """Copies a ``bytearray`` or ``memoryview`` chunk to ``bytes``.

    The write loops only send ``bytes`` frames, so other bytes-like audio
    buffers are converted when they are enqueued. Anything else passes through.
    """
    if isinstance(chunk, (bytearray, memoryview)):
        return bytes(chunk)
    return chunk


class _BaseStreamingClient:
    """Sync/async-agnostic core for streaming clients.

    Subclasses must implement: ``connect``, ``disconnect``, ``stream``,
    ``set_params``, ``force_endpoint``, ``create_temporary_token``, plus
    the I/O loops (``_read_*`` / ``_write_*``). Sync subclasses use plain
    methods; async subclasses use ``async def`` — the return-type
    divergence is why these aren't ``@abstractmethod`` on this base.
    """

    def __init__(self, options: RealTimeTranscriberOptions):
        self._options = options
        self._handlers: Dict[RealTimeEvents, List[Callable]] = {
            event: [] for event in RealTimeEvents.__members__.values()
        }
        # Dedup flags for one-time error dispatch. ``_report_connection_closed``
        # and ``_report_server_error`` perform their flag check + set
        # synchronously (no ``await`` / yield between them) before any
        # dispatch, so even when both I/O tasks/threads race to report the
        # same close only the first caller executes the dispatch body.
        # - Threading: the read thread is the sole dispatcher; the write
        #   thread stages closes via ``_pending_close_error`` for the read
        #   thread to drain.
        # - Asyncio: either task may call the report function; the sync
        #   check-and-set inside the function gives the dedup atomicity.
        self._connection_closed_reported = False
        self._server_error_reported = False
        self._websocket: Optional[Any] = None
        # When the send in progress began, ``None`` between sends.
        self._send_started_at: Optional[float] = None
        # When the last message was received.
        self._heard_at = 0.0
        # When the last ping was sent, and whether its answer has come.
        self._pinged_at = time.monotonic()
        self._pong_received: Callable[[], bool] = lambda: True
        # ``None`` for an encoding whose size does not give its duration.
        self._audio_bytes_per_sec: Optional[int] = None
        # When a server that works in real time is through with what was sent.
        self._server_done_at = 0.0

    def on(self, event: RealTimeEvents, handler: Callable) -> None:
        """Register a handler for a streaming event.

        ``event`` is a value from ``RealTimeEvents`` (``Begin``, ``Turn``,
        ``Termination``, ``SpeechStarted``, ``Error``, ``Warning``,
        ``LLMGatewayResponse``). ``handler`` is invoked as
        ``handler(client, event)``. For ``AsyncRealTimeTranscriber``, async
        handlers are awaited inline on the read task. Exceptions raised by
        handlers are logged and swallowed — they do not terminate the
        session.
        """
        if event in RealTimeEvents.__members__.values() and callable(handler):
            self._handlers[event].append(handler)

    @staticmethod
    def _parse_event_type(message_type: Optional[Any]) -> Optional[RealTimeEvents]:
        if not isinstance(message_type, str):
            return None
        try:
            return RealTimeEvents[message_type]
        except KeyError:
            return None

    @classmethod
    def _parse_message(cls, data: Dict[str, Any]) -> Optional[EventMessage]:
        if "type" in data:
            event_type = cls._parse_event_type(data.get("type"))

            if event_type == RealTimeEvents.Begin:
                return _parse_model(BeginEvent, data)
            elif event_type == RealTimeEvents.Termination:
                return _parse_model(TerminationEvent, data)
            elif event_type == RealTimeEvents.Turn:
                return _parse_model(TurnEvent, data)
            elif event_type == RealTimeEvents.SpeechStarted:
                return _parse_model(SpeechStartedEvent, data)
            elif event_type == RealTimeEvents.LLMGatewayResponse:
                return _parse_model(LLMGatewayResponseEvent, data)
            elif event_type == RealTimeEvents.SpeakerRevision:
                return _parse_model(SpeakerRevisionEvent, data)
            elif event_type == RealTimeEvents.Heartbeat:
                return _parse_model(HeartbeatEvent, data)
            elif event_type == RealTimeEvents.Silence:
                return _parse_model(SilenceEvent, data)
            elif event_type == RealTimeEvents.Error:
                return _parse_model(ErrorEvent, data)
            elif event_type == RealTimeEvents.Warning:
                return _parse_model(WarningEvent, data)
            else:
                return None
        elif "error" in data:
            return _parse_model(ErrorEvent, data)
        return None

    @classmethod
    def _read_event(cls, message_data: Any) -> Optional[EventMessage]:
        """Decode and parse one inbound frame. No frame content makes it raise.

        Both read loops call this. An exception that left a read loop would
        end the read thread or task without an ``Error`` event, and the
        session would deliver nothing more while audio was still being sent.

        Returns ``None``, after logging a warning, for a frame to skip: one
        that is not JSON, is not a JSON object, has an unsupported type, or
        fails to parse. An ``Error`` or ``Termination`` message that fails to
        parse is not skipped; see ``_terminal_event_from_unreadable``.
        """
        try:
            data = json.loads(message_data)
        except Exception as exc:
            # ``JSONDecodeError``; ``UnicodeDecodeError`` for a binary frame
            # that is not UTF-8; ``RecursionError`` for JSON nested too deep.
            logger.warning(f"Failed to decode message: {exc}")
            return None

        if not isinstance(data, dict):
            logger.warning(
                "Ignoring message that is not a JSON object: %s",
                type(data).__name__,
            )
            return None

        # Logged only when it is a string: any other value is message content.
        message_type = data.get("type")
        if not isinstance(message_type, str):
            message_type = None

        try:
            message = cls._parse_message(data)
        except Exception as exc:
            # pydantic ``ValidationError``; pydantic v1 also lets some
            # conversion errors through, such as ``OverflowError``.
            logger.warning(
                "Failed to parse %s message (%s)",
                message_type,
                _describe_parse_failure(exc),
            )
            return cls._terminal_event_from_unreadable(data)

        if message is None:
            logger.warning("Unsupported event type: %s", message_type)

        return message

    @classmethod
    def _terminal_event_from_unreadable(
        cls, data: Dict[str, Any]
    ) -> Optional[EventMessage]:
        """Rebuild an ``Error`` or ``Termination`` message that failed to parse.

        Both end the session. Skipping one would hide the failure, or the
        end, that the server reported, so each is rebuilt from the fields
        that can be read. Returns ``None`` for any other message.
        """
        event_type = cls._parse_event_type(data.get("type"))

        if event_type == RealTimeEvents.Termination:
            return TerminationEvent(
                audio_duration_seconds=_int_or_none(data.get("audio_duration_seconds")),
                session_duration_seconds=_int_or_none(
                    data.get("session_duration_seconds")
                ),
            )

        if event_type == RealTimeEvents.Error or (
            "type" not in data and "error" in data
        ):
            error = data.get("error")
            return ErrorEvent(
                error=(
                    error
                    if isinstance(error, str) and error
                    else "The server reported an error the client could not read"
                ),
                error_code=_int_or_none(data.get("error_code")),
            )

        return None

    def _ping_due(self) -> bool:
        return (
            self._pong_received()
            and time.monotonic() - self._pinged_at >= _PING_INTERVAL_SEC
        )

    def _connection_lost(self) -> bool:
        lost_since = time.monotonic() - _LOST_AFTER_SEC
        if self._heard_at > lost_since:
            return False
        send_started_at = self._send_started_at
        return (send_started_at is not None and send_started_at < lost_since) or (
            self._pinged_at < lost_since and not self._pong_received()
        )

    def _set_audio_format(self, params: RealTimeParameters) -> None:
        sample_bytes = _SAMPLE_BYTES.get(params.encoding or Encoding.pcm_s16le)
        if sample_bytes and params.sample_rate:
            self._audio_bytes_per_sec = sample_bytes * params.sample_rate

    def _note_sent(self, data: Any) -> None:
        """Move ``_server_done_at`` on by what the write loop has just sent."""
        seconds = 0.0
        if isinstance(data, bytes) and self._audio_bytes_per_sec:
            seconds = len(data) / self._audio_bytes_per_sec
        self._server_done_at = max(self._server_done_at, time.monotonic()) + seconds

    def _termination_wait_left(self, asked_at: float) -> float:
        """Seconds until ``disconnect(terminate=True)``, called at ``asked_at``,
        stops waiting for the ``TerminationEvent``.

        ``terminate_timeout`` starts when the server can be through with the
        audio: it works off audio that was sent faster than real time at little
        more than real time, and can be silent for several seconds meanwhile.
        """
        starts_at = max(asked_at, self._server_done_at)
        return starts_at + self._options.terminate_timeout - time.monotonic()

    @staticmethod
    def _build_connection_closed_error(
        error: Union[
            RealTimeError,
            ErrorEvent,
            websockets.exceptions.ConnectionClosed,
            OSError,
        ],
    ) -> Optional[RealTimeError]:
        if isinstance(error, RealTimeError):
            return error
        if isinstance(error, ErrorEvent):
            return RealTimeError(message=error.error, code=error.error_code)
        if isinstance(error, websockets.exceptions.ConnectionClosed):
            if error.code == 1000:
                return None
            reason = error.reason or None
            if error.code is not None and error.code in RealTimeErrorCodes:
                message = RealTimeErrorCodes[error.code]
                if reason and reason != message:
                    message = f"{message}: {reason}"
            else:
                message = reason or f"Connection closed (code={error.code})"
            return RealTimeError(message=message, code=error.code, reason=reason)
        return RealTimeError(message=f"Connection failed: {error}")
