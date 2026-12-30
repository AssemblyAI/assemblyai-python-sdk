"""Sync/async-agnostic core for the prerecorded v2 product.

Houses the pieces that are exactly the same for the threaded ``Transcriber``
and the asyncio ``AsyncTranscriber``:

- ``TranscriptFields``, the read-only view over a fetched ``TranscriptResponse``.
- ``_BaseTranscript`` and ``_BaseTranscriber``, the bases both concurrency
  models inherit.
- ``_raise_for_status``, so both transports raise the same error per endpoint.
- The poll-retry policy (which failures are transient, and how long to wait
  before re-polling), so the sync and async pollers cannot drift apart.

Subclasses implement the I/O. Sync subclasses use plain methods; async
subclasses use ``async def``. That return-type divergence is why the I/O
methods are not ``@abstractmethod`` here.
"""

import random
from typing import ClassVar, Dict, List, Optional, Type, Union
from urllib.parse import urlparse

import httpx

from ... import api as _root_api
from ... import types

# The statuses a transcript stops changing at. Both pollers loop until one.
TERMINAL_STATUSES = (
    types.TranscriptStatus.completed,
    types.TranscriptStatus.error,
)

# The statuses a failed poll is worth retrying: the request was rate limited,
# or the server could not answer right now. Everything else (401/402/403/404,
# and anything that fails to parse) is permanent, so the poller surfaces it at
# once rather than sleeping on it.
RETRYABLE_POLL_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

# The band a retry's jitter is drawn from, as a fraction of its computed delay.
# Spreads out the retries of many clients that failed in the same instant.
_RETRY_JITTER = (0.75, 1.25)


def _raise_for_status(
    response: httpx.Response,
    message: str,
    error_type: Type[types.AssemblyAIError] = types.TranscriptError,
) -> None:
    """
    Raises `error_type` unless the response is a 200.

    Args:
        `response`: the HTTP response
        `message`: what failed, e.g. `failed to retrieve transcript abc`. The
            server error is appended to it.
        `error_type`: the exception class to raise.
    """

    if response.status_code != httpx.codes.OK:
        text = f"{message}: {_root_api._get_error_message(response)}"

        if issubclass(error_type, types.TranscriptError):
            # The transcript poller honors the server's `Retry-After` when it
            # retries a transient failure.
            raise error_type(
                text,
                response.status_code,
                retry_after=retry_after_seconds(response),
            )

        raise error_type(text, response.status_code)


def retry_after_seconds(response: httpx.Response) -> Optional[float]:
    """
    Reads a `Retry-After` header's delay-seconds form, if present.

    The HTTP-date form is not supported: it is rare on this API, and honoring
    a misread date would wait far longer than intended.
    """

    value = response.headers.get("retry-after")
    if value is None:
        return None

    try:
        seconds = float(value)
    except ValueError:
        return None

    return seconds if seconds >= 0 else None


def is_retryable_poll_error(error: BaseException) -> bool:
    """
    Reports whether a failed poll request is worth retrying.

    Retryable: an httpx transport error (connect, read/write timeout,
    remote protocol error — the request may never have reached the server)
    and a `TranscriptError` whose status is in `RETRYABLE_POLL_STATUS_CODES`.

    Not retryable: `httpx.UnsupportedProtocol` and `httpx.LocalProtocolError`,
    which mean the request itself is invalid (e.g. a base URL without a
    scheme) and would fail the same way on every retry; every other status
    (401/402/403/404 and friends); and any parse failure, which would fail
    the same way again.
    """

    if isinstance(error, (httpx.UnsupportedProtocol, httpx.LocalProtocolError)):
        return False

    if isinstance(error, httpx.TransportError):
        return True

    if isinstance(error, types.TranscriptError):
        return error.status_code in RETRYABLE_POLL_STATUS_CODES

    return False


def poll_retry_delay(
    *,
    settings: types.Settings,
    consecutive_errors: int,
    retry_after: Optional[float] = None,
) -> float:
    """
    How long to wait before re-polling, in seconds.

    The server's `Retry-After` wins when it sent one, and is honored as given
    (bar the backoff cap). Otherwise the delay starts at
    `settings.polling_interval` and is multiplied by
    `poll_retry_backoff_base` per consecutive failure, capped at
    `poll_retry_backoff_cap` and jittered.

    Args:
        `settings`: the client's settings.
        `consecutive_errors`: how many polls have failed in a row, counting
            this one. `1` is the delay before the first retry.
        `retry_after`: the failed response's `Retry-After` delay, if any.
    """

    cap = settings.poll_retry_backoff_cap

    if retry_after is not None:
        return min(retry_after, cap)

    # Clamping as it grows keeps the exponent from overflowing, however many
    # consecutive failures the caller allows.
    delay = settings.polling_interval
    for _ in range(consecutive_errors - 1):
        if delay >= cap:
            break
        delay *= settings.poll_retry_backoff_base

    return min(delay * random.uniform(*_RETRY_JITTER), cap)


def poll_retry_log_message(
    *,
    transcript_id: str,
    consecutive_errors: int,
    max_consecutive_errors: int,
    delay: float,
    error: BaseException,
) -> str:
    "Builds the WARNING line a poller logs before sleeping between retries."

    return (
        f"poll {consecutive_errors} of {max_consecutive_errors} for transcript "
        f"{transcript_id} failed with {_describe_poll_error(error)}; retrying in "
        f"{delay:.2f}s"
    )


def poll_retry_exhausted_error(
    error: BaseException,
    *,
    transcript_id: str,
    retries: int,
) -> types.TranscriptError:
    """
    Rebuilds a failed poll as a `TranscriptError` that names its transcript.

    The job still exists and is still billable, so the message says how to pick
    it back up by id.

    Args:
        `error`: the last failure.
        `transcript_id`: the transcript being polled.
        `retries`: how many retries were allowed, i.e.
            `settings.poll_max_consecutive_errors`.
    """

    retry_after = (
        error.retry_after if isinstance(error, types.TranscriptError) else None
    )

    return types.TranscriptError(
        (
            f"gave up polling transcript {transcript_id} after {retries} "
            f"retries; the last failure was {_describe_poll_error(error)}. The "
            f"transcript keeps processing, so fetch it later by id, e.g. "
            f'get_by_id("{transcript_id}").'
        ),
        getattr(error, "status_code", None),
        transcript_id=transcript_id,
        retry_after=retry_after,
    )


def _describe_poll_error(error: BaseException) -> str:
    "Names a failed poll's error: its own message, or its type when it has none."

    if isinstance(error, types.TranscriptError):
        return str(error)

    return f"{type(error).__name__}: {error}"


def _poll_retry_timeout_message(
    *,
    transcript_id: str,
    poll_timeout: float,
    error: BaseException,
) -> str:
    """
    Builds the message for a poll that ran out of time while retrying.

    Unlike `_poll_timeout_message`, there is no fresh status to report: the
    last poll failed instead of returning one.
    """

    return (
        f"transcript {transcript_id} did not finish within {poll_timeout} seconds; "
        f"its last poll failed with {_describe_poll_error(error)}. It keeps "
        f'processing, so fetch it later by id, e.g. get_by_id("{transcript_id}").'
    )


def is_url(data: str) -> bool:
    """Reports whether `data` is an HTTP audio URL rather than a local path."""

    return urlparse(data).scheme in {"http", "https"}


def _poll_timeout_message(
    *,
    transcript_id: str,
    status: types.TranscriptStatus,
    poll_timeout: float,
) -> str:
    """
    Builds the message for a poll that ran out of time.

    Names the transcript and its last-seen status, so the caller can pick the
    transcript back up by id.
    """

    return (
        f"transcript {transcript_id} did not finish within {poll_timeout} seconds; "
        f"its last status was {types.TranscriptStatus(status).value}. It keeps "
        f'processing, so fetch it later by id, e.g. get_by_id("{transcript_id}").'
    )


def check_config(owner: str, config: Optional[types.TranscriptionConfig]) -> None:
    """
    Raises unless `config` is a `TranscriptionConfig` or `None`.

    The sync API's `SyncTranscriptionConfig` is a different, non-interchangeable
    type, so passing it here is a mistake worth naming.

    Args:
        `owner`: the class to name in the message, e.g. `Transcriber`.
        `config`: the configuration to check.
    """

    if config is not None and not isinstance(config, types.TranscriptionConfig):
        raise TypeError(
            f"{owner} expects TranscriptionConfig, got {type(config).__name__}. "
            "Use aai.TranscriptionConfig."
        )


def config_from_response(
    response: types.TranscriptResponse,
) -> types.TranscriptionConfig:
    """Rebuilds the `TranscriptionConfig` a transcript was created with."""

    return types.TranscriptionConfig(
        **response.dict(
            include=set(types.RawTranscriptionConfig.__fields__),
            exclude_none=True,
        )
    )


class TranscriptFields:
    """
    Exposes the fields of a fetched transcript.

    Subclasses implement `_response()`. Every accessor here reads it and never
    performs I/O.
    """

    def _response(self) -> types.TranscriptResponse:
        """
        Returns the fetched transcript response.

        Raises:
            ValueError: if the transcript has not been fetched yet.
        """

        raise NotImplementedError

    @property
    def json_response(self) -> Optional[dict]:
        "The full JSON response associated with the transcript."

        return self._response().dict()

    @property
    def audio_url(self) -> str:
        "The corresponding audio url"

        return self._response().audio_url

    @property
    def speech_model(self) -> Optional[str]:
        "The speech model used for the transcription"

        return self._response().speech_model

    @property
    def speech_model_used(self) -> Optional[str]:
        "The actual speech model that was used for the transcription"

        return self._response().speech_model_used

    @property
    def text(self) -> Optional[str]:
        "The text transcription of your media file"

        return self._response().text

    @property
    def translated_texts(self) -> Optional[Dict[str, str]]:
        "The translated texts transcription of your media file"

        return self._response().translated_texts

    @property
    def speech_understanding(self) -> Optional[types.SpeechUnderstandingResponse]:
        "The speech understanding results for your media file"

        return self._response().speech_understanding

    @property
    def summary(self) -> Optional[str]:
        "The summarization of the transcript"

        return self._response().summary

    @property
    def chapters(self) -> Optional[List[types.Chapter]]:
        "The list of auto-chapters results"

        return self._response().chapters

    @property
    def content_safety(self) -> Optional[types.ContentSafetyResponse]:
        "The results from the content safety analysis"

        return self._response().content_safety_labels

    @property
    def sentiment_analysis(self) -> Optional[List[types.Sentiment]]:
        "The list of sentiment analysis results"

        return self._response().sentiment_analysis_results

    @property
    def entities(self) -> Optional[List[types.Entity]]:
        "The list of entity detection results"

        return self._response().entities

    @property
    def iab_categories(self) -> Optional[types.IABResponse]:
        "The results from the IAB category detection"

        return self._response().iab_categories_result

    @property
    def auto_highlights(self) -> Optional[types.AutohighlightResponse]:
        "The results from the auto-highlights model"

        return self._response().auto_highlights_result

    @property
    def status(self) -> types.TranscriptStatus:
        "The current status of the transcript"

        return self._response().status

    @property
    def error(self) -> Optional[str]:
        "The error message in case the transcription fails"

        return self._response().error

    @property
    def words(self) -> Optional[List[types.Word]]:
        "The list of words in the transcript"

        return self._response().words

    @property
    def utterances(self) -> Optional[List[types.Utterance]]:
        """
        When `dual_channel` or `speaker_labels` is enabled,
        a list of utterances in the transcript.
        """

        return self._response().utterances

    @property
    def unredacted_text(self) -> Optional[str]:
        "The unredacted transcript text, when `redact_pii_return_unredacted` was enabled."

        return self._response().unredacted_text

    @property
    def unredacted_words(self) -> Optional[List[types.Word]]:
        "The unredacted list of words, when `redact_pii_return_unredacted` was enabled."

        return self._response().unredacted_words

    @property
    def unredacted_utterances(self) -> Optional[List[types.Utterance]]:
        "The unredacted list of utterances, when `redact_pii_return_unredacted` was enabled."

        return self._response().unredacted_utterances

    @property
    def confidence(self) -> Optional[float]:
        "The confidence our model has in the transcribed text, between 0 and 1"

        return self._response().confidence

    @property
    def audio_duration(self) -> Optional[int]:
        "The duration of the audio in seconds"

        return self._response().audio_duration

    @property
    def webhook_status_code(self) -> Optional[int]:
        "The status code we received from your server when delivering your webhook"

        return self._response().webhook_status_code

    @property
    def webhook_auth(self) -> Optional[bool]:
        "Whether the webhook was sent with an HTTP authentication header"

        return self._response().webhook_auth

    @property
    def language_code(self) -> Optional[Union[str, types.LanguageCode]]:
        "The language code of the transcript"

        return self._response().language_code

    @property
    def language_codes(self) -> Optional[List[Union[str, types.LanguageCode]]]:
        "The list of language codes for multilingual/code-switching audio"

        return self._response().language_codes


class _BaseTranscript(TranscriptFields):
    """
    Shared base for `Transcript` and `AsyncTranscript`.

    Subclasses provide the fetched response through `_response()` and the id
    through `id`. Everything here is free of I/O, so both concurrency models
    reuse it unchanged.
    """

    @property
    def id(self) -> Optional[str]:
        "The unique identifier of your transcription"

        raise NotImplementedError

    @property
    def config(self) -> types.TranscriptionConfig:
        "Return the corresponding configurations for the given transcript."

        try:
            response = self._response()
        except ValueError as error:
            # Keeps the message the flat `transcriber.py` module raised here.
            raise ValueError(f"Cannot access the configuration. {error}") from None

        return config_from_response(response)

    def _require_id(self, action: str) -> str:
        """
        Returns the transcript id, or raises when the transcript has none.

        Args:
            `action`: what the caller wanted to do, e.g. `get sentences`.
        """

        transcript_id = self.id
        if not transcript_id:
            raise ValueError(f"Cannot {action}. The internal transcript ID is None.")

        return transcript_id


class _BaseTranscriber:
    """
    Shared base for `Transcriber` and `AsyncTranscriber`.

    Subclasses provide `config` and implement the I/O.
    """

    config: types.TranscriptionConfig

    # The class named when a config of the wrong type is rejected. The
    # implementation classes are internal, so they name their public wrapper.
    _config_owner: ClassVar[str] = "Transcriber"

    def _resolve_config(
        self,
        config: Optional[types.TranscriptionConfig],
    ) -> types.TranscriptionConfig:
        """
        Returns the per-call config, or the transcriber's default.

        Raises:
            TypeError: if `config` is not a `TranscriptionConfig`.
        """

        check_config(self._config_owner, config)

        return config if config is not None else self.config
