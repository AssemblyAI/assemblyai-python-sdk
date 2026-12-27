"""Models of the Text-to-Speech WebSocket API: the frames a session receives.

The client frames (`Generate`, `Flush`, `Cancel`, `KeepAlive`, `Terminate`) are
plain dicts; the server frames are the events below, dispatched to handlers
registered with `TTSSession.on()`.
"""

import base64
import warnings
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union

try:
    # pydantic v2 import (`model_validator` exists only in v2)
    from pydantic import BaseModel, Field, model_validator  # noqa: F401

    pydantic_v2 = True
except ImportError:
    # pydantic v1 import (fallback for Python < 3.14)
    from pydantic import BaseModel, Field

    pydantic_v2 = False

from .models import TTSError

__all__ = [
    "TTSAudioEvent",
    "TTSBeginEvent",
    "TTSCancelledEvent",
    "TTSEvents",
    "TTSFlushDoneEvent",
    "TTSTerminationEvent",
    "TTSWord",
    "TTSWordBoundariesEvent",
    "TTSWordTimestampsEvent",
]

# Close codes after which the same session parameters can succeed on a new
# connection, for a close that came without an `Error` frame: a lost
# connection, a transient check failure, a server restart, a server-side
# failure, an expired session and the account's session limit.
_RETRYABLE_CLOSE_CODES = frozenset({1006, 1011, 1012, 3005, 3008, 3009})
# The code of a connection that ended without a close frame.
_ABNORMAL_CLOSURE = 1006

_M = TypeVar("_M", bound=BaseModel)


def _parse(model: Type[_M], data: Dict[str, Any]) -> _M:
    if hasattr(model, "model_validate"):
        return model.model_validate(data)
    return model.parse_obj(data)


class TTSEvents(str, Enum):
    """The server frames of a session, as `TTSSession.on()` names them."""

    Begin = "Begin"
    "Handler receives a `TTSBeginEvent`."
    Audio = "Audio"
    "Handler receives a `TTSAudioEvent`; registering one turns off pulling."
    FlushDone = "FlushDone"
    "Handler receives a `TTSFlushDoneEvent`."
    WordTimestamps = "WordTimestamps"
    "Handler receives a `TTSWordTimestampsEvent`, after the request's `FlushDone`."
    WordBoundaries = "WordBoundaries"
    """Deprecated: the earlier name of `WordTimestamps`. A handler registered
    under it receives the same `TTSWordTimestampsEvent`s."""
    Cancelled = "Cancelled"
    "Handler receives a `TTSCancelledEvent`."
    Termination = "Termination"
    "Handler receives a `TTSTerminationEvent`."
    Error = "Error"
    "Handler receives the `TTSError` that ended the session."

    def __str__(self):
        return self.value


class TTSBeginEvent(BaseModel):
    """The first frame of a session: it is open and configured."""

    id: str
    "The session id. Quote it in support requests."

    expires_at: int
    "Unix time in seconds at which the session's maximum duration ends."

    configuration: Dict[str, Any] = Field(default_factory=dict)
    """The session as created: the effective connect parameters, `model`,
    `voice_id`, `session_ttl_sec`, `limits` and more. An open set; empty
    when the API sends none. The word timings keys are there under both their
    current names (`word_timestamps`, `word_timestamps_requested`) and their
    earlier ones (`word_boundaries`, `word_boundaries_requested`), whichever
    the API answered with."""

    @property
    def word_timestamps(self) -> Optional[bool]:
        """
        Whether the session sends `WordTimestamps` events: the
        `word_timestamps` key of `configuration`, or `word_boundaries` from a
        server that still answers with the earlier name. `False` although the
        session asked for them means the service cannot supply them for this
        session. `None` when the server reports neither.
        """

        return _configured_flag(self.configuration, "word_timestamps")

    @property
    def word_timestamps_requested(self) -> Optional[bool]:
        """
        Whether the session asked for word timings: the
        `word_timestamps_requested` key of `configuration`, or
        `word_boundaries_requested` from a server that still answers with the
        earlier name. `None` when the server reports neither.
        """

        return _configured_flag(self.configuration, "word_timestamps_requested")


class TTSAudioEvent(BaseModel):
    """A piece of a request's audio."""

    flush_id: int
    "The request the audio belongs to."

    audio: bytes = Field(..., repr=False)
    "Raw codec bytes (no header), decoded from the frame's base64."


class TTSFlushDoneEvent(BaseModel):
    """A request's audio has all been delivered."""

    flush_id: int
    audio_duration_ms: int
    "The playback duration of the request's audio; `0` for nothing to speak."


class TTSWord(BaseModel):
    word: str
    """One unit of the request's text, verbatim, punctuation attached: a
    whitespace-delimited token, except in `japanese`, `chinese` and
    `cantonese`, where each Han, hiragana or katakana character is a unit of
    its own and a run of other letters or digits stays whole (`我用iPhone15`
    gives `我`, `用`, `iPhone15`). In every language the words joined give
    the text without its whitespace."""
    start: int
    """Milliseconds on the session's whole audio timeline, not the request's:
    subtract the event's `audio_start_ms` for a time within the request."""
    end: int
    confidence: float


class TTSWordTimestampsEvent(BaseModel):
    """
    Word timings of a request: best effort, at most one per request.

    Arrives after the request's `FlushDone`, so usually after its `audio()`
    iteration has ended, and possibly after the next request's first audio;
    match it by `flush_id`. `start` and `end` count from the start of the
    session's audio; `start - audio_start_ms` is the time within the request.
    In Japanese, Chinese and Cantonese a long request often gets no timings:
    flush every sentence or two to keep them.
    """

    flush_id: int
    audio_start_ms: int
    "Where the request's audio starts on the session's timeline."
    words: List[TTSWord]


TTSWordBoundariesEvent = TTSWordTimestampsEvent
"Deprecated: the earlier name of `TTSWordTimestampsEvent`, the same class."


class TTSCancelledEvent(BaseModel):
    """The answer to a `Cancel`."""

    audio_duration_seconds: float
    "Audio streamed for the cancelled request before it stopped."

    total_input_char_length: Optional[int] = None
    """The session's billed characters through this `Cancel`: a running total
    for the session, not a count for the cancelled request. The last total is
    in `TTSTerminationEvent`. `None` when the server does not report it."""


class TTSTerminationEvent(BaseModel):
    """The session's summary, after `Terminate`."""

    session_duration_seconds: int
    total_input_char_length: int
    "The billed characters."
    audio_duration_seconds: float
    voice_expires_at: Optional[int] = None


# The type of a word timings frame: the API names it after the setting the
# session sent, `word_timestamps` or the earlier `word_boundaries`.
_WORD_TIMESTAMPS_FRAMES = frozenset({"WordTimestamps", "WordBoundaries"})

# The word timings keys of `Begin.configuration`, each with its earlier name.
_WORD_TIMESTAMPS_KEYS = (
    ("word_timestamps", "word_boundaries"),
    ("word_timestamps_requested", "word_boundaries_requested"),
)


def _configured_flag(configuration: Dict[str, Any], key: str) -> Optional[bool]:
    """
    A word timings flag of `Begin.configuration`, under its current name or,
    from a server that answers with the earlier names, its `word_boundaries`
    counterpart; `None` when neither is a boolean.
    """

    earlier = key.replace("word_timestamps", "word_boundaries")
    for name in (key, earlier):
        value = configuration.get(name)
        if isinstance(value, bool):
            return value
    return None


def _with_both_names(configuration: Dict[str, Any]) -> Dict[str, Any]:
    """
    `configuration` with each word timings key under both its names. The API
    answers with the names of the setting the client sent, so code that reads
    the earlier ones keeps working now that the session sends
    `word_timestamps`.
    """

    filled = dict(configuration)
    for key, earlier in _WORD_TIMESTAMPS_KEYS:
        if key in configuration:
            filled.setdefault(earlier, configuration[key])
        elif earlier in configuration:
            filled[key] = configuration[earlier]
    return filled


def handler_name(event: Union[TTSEvents, str]) -> str:
    """
    The name `on()` files a handler under. The deprecated `WordBoundaries`
    is filed under `WordTimestamps`, with a `DeprecationWarning`, so its
    handlers receive the same events.

    Raises:
        ValueError: for a name that is not one of `TTSEvents`.
    """

    name = str(event)
    if name not in TTSEvents.__members__:
        raise ValueError(
            f"unknown event {name!r}; one of {', '.join(TTSEvents.__members__)}"
        )
    if name == TTSEvents.WordBoundaries.value:
        warnings.warn(
            "TTSEvents.WordBoundaries is deprecated; use TTSEvents.WordTimestamps",
            DeprecationWarning,
            stacklevel=3,
        )
        return TTSEvents.WordTimestamps.value
    return name


def event_name(kind: Any) -> str:
    """The `TTSEvents` name whose handlers receive a server frame of type `kind`."""

    if kind in _WORD_TIMESTAMPS_FRAMES:
        return TTSEvents.WordTimestamps.value
    return str(kind)


def parse_event(data: Dict[str, Any]) -> Any:
    """The event model for a server frame, or `None` for an unknown type."""

    kind = data.get("type")
    if kind == "Audio":
        return TTSAudioEvent(
            flush_id=data["flush_id"], audio=base64.b64decode(data["audio"])
        )
    if kind == "Begin":
        return _parse(
            TTSBeginEvent,
            {
                **data,
                "configuration": _with_both_names(data.get("configuration") or {}),
            },
        )
    if kind == "FlushDone":
        return _parse(TTSFlushDoneEvent, data)
    if kind in _WORD_TIMESTAMPS_FRAMES:
        return _parse(TTSWordTimestampsEvent, data)
    if kind == "Cancelled":
        return _parse(TTSCancelledEvent, data)
    if kind == "Termination":
        return _parse(TTSTerminationEvent, data)
    return None


def error_from_frame(data: Dict[str, Any]) -> TTSError:
    """
    The `TTSError` for an `Error` frame. `body` keeps the frame, plus
    `close_code`: the code of the close that follows it (the frame's
    `error_code`), under the same key as for a close without a frame.
    """

    retry_after = data.get("retry_after_seconds")
    body = dict(data)
    body.setdefault("close_code", data.get("error_code"))
    return TTSError(
        data.get("error") or "text-to-speech session failed",
        error_code=data.get("error_type"),
        param=data.get("param"),
        retryable=data.get("retryable"),
        retry_after=int(retry_after) if isinstance(retry_after, (int, float)) else None,
        body=body,
    )


def close_code_and_reason(exc: BaseException) -> Tuple[int, str]:
    """
    The code and reason of the close frame the API sent, from the exception
    that ended the connection; `1006` and no reason when none arrived.
    """

    rcvd = getattr(exc, "rcvd", None)
    if rcvd is None:
        return _ABNORMAL_CLOSURE, ""
    return int(rcvd.code), rcvd.reason or ""


def error_from_close(code: Optional[int], reason: str) -> TTSError:
    """The `TTSError` for a connection closed without a clean `Termination`."""

    if code is None:
        code = _ABNORMAL_CLOSURE
    text = f"Connection closed (code={code})"
    if reason:
        text = f"{text}: {reason}"
    return TTSError(
        text,
        retryable=code in _RETRYABLE_CLOSE_CODES,
        body={"close_code": code, "reason": reason},
    )
