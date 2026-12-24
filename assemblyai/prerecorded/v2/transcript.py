"""The ``Transcript`` result object for prerecorded transcription."""

from __future__ import annotations

import concurrent.futures
import functools
import logging
import time
from typing import List, Optional

import httpx
from typing_extensions import Self

from ... import client as _client
from ... import types
from . import api
from ._base import (
    TERMINAL_STATUSES,
    _BaseTranscript,
    _poll_retry_timeout_message,
    _poll_timeout_message,
    config_from_response,
    is_retryable_poll_error,
    poll_retry_delay,
    poll_retry_exhausted_error,
    poll_retry_log_message,
)

logger = logging.getLogger(__name__)


class _TranscriptImpl:
    def __init__(
        self,
        *,
        client: _client.Client,
        transcript_id: Optional[str],
    ) -> None:
        self._client = client
        self.transcript_id = transcript_id

        self.transcript: Optional[types.TranscriptResponse] = None
        self._redacted_audio_url: Optional[str] = None

    @property
    def config(self) -> types.TranscriptionConfig:
        "Returns the configuration from the internal Transcript object"
        if self.transcript is None:
            raise ValueError(
                "Cannot access the configuration. The internal Transcript object is None."
            )

        return config_from_response(self.transcript)

    @classmethod
    def from_response(
        cls,
        *,
        client: _client.Client,
        response: types.TranscriptResponse,
    ) -> Self:
        self = cls(
            client=client,
            transcript_id=response.id,
        )
        self.transcript = response

        return self

    def wait_for_completion(self, *, poll_timeout: Optional[float] = None) -> Self:
        """
        polls the given transcript until we have a status other than `processing` or `queued`

        A poll that fails with a transient error — an httpx transport error, or
        a 408/429/500/502/503/504 — is retried up to
        `settings.poll_max_consecutive_errors` times in a row, with an
        exponential, jittered backoff from `settings.polling_interval` (or the
        server's `Retry-After` delay, when it sends one). A successful poll
        resets the count. Any other error is raised at once. When retries run
        out, the error names the transcript id so the job can be picked back up
        with `Transcript.get_by_id`.

        Args:
            `poll_timeout`: How long to poll, in seconds. `None` polls until the
                transcript reaches a terminal status.
        """
        if not self.transcript_id:
            raise ValueError(
                "Cannot wait for completion. The internal transcript ID is None."
            )

        settings = self._client.settings
        max_consecutive_errors = settings.poll_max_consecutive_errors
        consecutive_errors = 0

        start = time.monotonic()

        while True:
            try:
                self.transcript = api.get_transcript(
                    self._client.http_client,
                    self.transcript_id,
                )
            except Exception as error:
                # Only this poll GET is retried: it is idempotent. The POSTs
                # (`create_transcript`, `upload_file`) deliberately are not —
                # retrying one would start a second billable job.
                if not is_retryable_poll_error(error):
                    raise

                if consecutive_errors >= max_consecutive_errors:
                    raise poll_retry_exhausted_error(
                        error,
                        transcript_id=self.transcript_id,
                        retries=max_consecutive_errors,
                    ) from error

                consecutive_errors += 1
                delay = poll_retry_delay(
                    settings=settings,
                    consecutive_errors=consecutive_errors,
                    retry_after=(
                        error.retry_after
                        if isinstance(error, types.TranscriptError)
                        else None
                    ),
                )

                if poll_timeout is not None:
                    remaining = poll_timeout - (time.monotonic() - start)
                    if remaining <= 0:
                        raise types.TranscriptError(
                            _poll_retry_timeout_message(
                                transcript_id=self.transcript_id,
                                poll_timeout=poll_timeout,
                                error=error,
                            ),
                            transcript_id=self.transcript_id,
                        ) from error
                    delay = min(delay, remaining)

                logger.warning(
                    poll_retry_log_message(
                        transcript_id=self.transcript_id,
                        consecutive_errors=consecutive_errors,
                        max_consecutive_errors=max_consecutive_errors,
                        delay=delay,
                        error=error,
                    )
                )

                time.sleep(delay)
                continue

            consecutive_errors = 0

            if self.transcript.status in TERMINAL_STATUSES:
                break

            interval = settings.polling_interval
            if poll_timeout is not None:
                remaining = poll_timeout - (time.monotonic() - start)
                if remaining <= 0:
                    raise types.TranscriptError(
                        _poll_timeout_message(
                            transcript_id=self.transcript_id,
                            status=self.transcript.status,
                            poll_timeout=poll_timeout,
                        ),
                        transcript_id=self.transcript_id,
                    )
                interval = min(interval, remaining)

            time.sleep(interval)

        return self

    def export_subtitles_srt(
        self,
        *,
        chars_per_caption: Optional[int],
    ) -> str:
        if not self.transcript_id:
            raise ValueError(
                "Cannot export subtitles. The internal transcript ID is None."
            )

        return api.export_subtitles_srt(
            client=self._client.http_client,
            transcript_id=self.transcript_id,
            chars_per_caption=chars_per_caption,
        )

    def export_subtitles_vtt(
        self,
        *,
        chars_per_caption: Optional[int],
    ) -> str:
        if not self.transcript_id:
            raise ValueError(
                "Cannot export subtitles. The internal transcript ID is None."
            )

        return api.export_subtitles_vtt(
            client=self._client.http_client,
            transcript_id=self.transcript_id,
            chars_per_caption=chars_per_caption,
        )

    def word_search(
        self,
        *,
        words: List[str],
    ) -> List[types.WordSearchMatch]:
        if not self.transcript_id:
            raise ValueError(
                "Cannot perform word search. The internal transcript ID is None."
            )

        response = api.word_search(
            client=self._client.http_client,
            transcript_id=self.transcript_id,
            words=words,
        )

        return response.matches

    def get_sentences(self) -> List[types.Sentence]:
        if not self.transcript_id:
            raise ValueError(
                "Cannot get sentences. The internal transcript ID is None."
            )

        response = api.get_sentences(
            client=self._client.http_client,
            transcript_id=self.transcript_id,
        )

        return response.sentences

    def get_paragraphs(self) -> List[types.Paragraph]:
        if not self.transcript_id:
            raise ValueError(
                "Cannot get paragraphs. The internal transcript ID is None."
            )

        response = api.get_paragraphs(
            client=self._client.http_client,
            transcript_id=self.transcript_id,
        )

        return response.paragraphs

    def get_redacted_audio_url(self) -> str:
        """
        Retrieve the URL for the PII-redacted audio file, if `redact_pii_audio` was enabled on the `TranscriptionConfig`.
        Subsequent calls will return cached URL rather than requesting it from the API again.

        Returns: The URL of the redacted audio file.
        """
        if self._redacted_audio_url is not None:
            return self._redacted_audio_url

        if not self.config.redact_pii or not self.config.redact_pii_audio:
            raise ValueError(
                "Redacted audio is only available when `redact_pii` and `redact_pii_audio` are set to `True`."
            )

        if not self.transcript_id:
            raise ValueError(
                "Cannot get redacted audio url. The internal transcript ID is None."
            )

        while True:
            try:
                response = api.get_redacted_audio(
                    client=self._client.http_client,
                    transcript_id=self.transcript_id,
                )
            except types.RedactedAudioIncompleteError:
                time.sleep(self._client.settings.polling_interval)
                continue

            self._redacted_audio_url = response.redacted_audio_url

            return self._redacted_audio_url

    def save_redacted_audio(self, filepath: str):
        """
        Retrieve the PII-redacted audio file, if `redact_pii_audio` was enabled on the `TranscriptionConfig`

        Args:
            filepath: The path to save the redacted audio file to.
        """
        with httpx.stream(method="GET", url=self.get_redacted_audio_url()) as response:
            if response.status_code not in (httpx.codes.OK, httpx.codes.NOT_MODIFIED):
                raise types.RedactedAudioUnavailableError(
                    f"Fetching redacted audio failed with status code {response.status_code}",
                    response.status_code,
                )
            with open(filepath, "wb") as f:
                for chunk in response.iter_bytes():
                    f.write(chunk)

    @classmethod
    def delete_by_id(cls, transcript_id: str) -> Transcript:
        client = _client.Client.get_default()
        response = api.delete_transcript(
            client=client.http_client, transcript_id=transcript_id
        )

        return Transcript.from_response(client=client, response=response)


class Transcript(_BaseTranscript):
    """
    Transcript object to perform operations on the actual transcript.
    """

    def __init__(
        self,
        transcript_id: Optional[str],
        client: Optional[_client.Client] = None,
    ) -> None:
        self._client = client or _client.Client.get_default()

        self._impl = _TranscriptImpl(
            client=self._client,
            transcript_id=transcript_id,
        )

    def wait_for_completion(self, *, poll_timeout: Optional[float] = None) -> Self:
        """
        Polls the transcript until its status is `completed` or `error`.

        Transient poll failures (an httpx transport error, or a
        408/429/500/502/503/504) are retried with a bounded, jittered backoff
        that honors the server's `Retry-After`; see
        `settings.poll_max_consecutive_errors`. Permanent errors are raised at
        once. A transcript that outlives the call — because `poll_timeout`
        elapsed or `settings.poll_max_consecutive_errors` retries ran out — is
        named by id in the error, so `Transcript.get_by_id` can pick it back up.

        Args:
            poll_timeout: How long to poll, in seconds. `None` polls until the
                transcript reaches a terminal status.

        Raises:
            TranscriptError: if `poll_timeout` elapses first, or if polling
                keeps failing past `settings.poll_max_consecutive_errors`.
        """
        self._impl.wait_for_completion(poll_timeout=poll_timeout)

        return self

    def wait_for_completion_async(
        self,
        *,
        poll_timeout: Optional[float] = None,
    ) -> concurrent.futures.Future[Self]:
        # Shutting down without waiting still runs the submitted poll; the
        # worker thread then exits instead of staying parked on this transcript.
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(
            functools.partial(self.wait_for_completion, poll_timeout=poll_timeout)
        )
        executor.shutdown(wait=False)

        return future

    @classmethod
    def from_response(
        cls,
        *,
        client: _client.Client,
        response: types.TranscriptResponse,
    ) -> Self:
        _impl = _TranscriptImpl.from_response(client=client, response=response)

        self = cls(
            client=client,
            transcript_id=response.id,
        )

        self._impl = _impl

        return self

    @classmethod
    def get_by_id(cls, transcript_id: str) -> Self:
        """Fetch an existing transcript. Blocks until the transcript is completed.

        Args:
            transcript_id: the id of the transcript to fetch

        Returns:
            The transcript object identified by the given id.
        """
        return cls(transcript_id=transcript_id).wait_for_completion()

    @classmethod
    def get_by_id_async(cls, transcript_id: str) -> concurrent.futures.Future[Self]:
        """Fetch an existing transcript asynchronously.

        Args:
            transcript_id: the id of the transcript to fetch

        Returns:
            A future that will resolve to the transcript object identified by the given id.
        """
        return cls(transcript_id=transcript_id).wait_for_completion_async()

    @classmethod
    def delete_by_id(cls, transcript_id: str) -> Transcript:
        """Delete an existing transcript. Blocks until the transcript is completed.

        Args:
            transcript_id: the id of the transcript to delete

        Returns:
            A transcript object identified by the given id, with relevant fields/attributes cleared.
        """
        return _TranscriptImpl.delete_by_id(transcript_id)

    @classmethod
    def delete_by_id_async(
        cls, transcript_id: str
    ) -> concurrent.futures.Future[Transcript]:
        """Delete an existing transcript asynchronously.

        Args:
            transcript_id: the id of the transcript to delete

        Returns:
            A future that will resolve to a transcript object identified by the given id, with relevant fields/attributes cleared.
        """

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future_transcript = executor.submit(_TranscriptImpl.delete_by_id, transcript_id)
        # Leaving a `with` block would wait for the job, making this call block.
        executor.shutdown(wait=False)
        return future_transcript

    @property
    def id(self) -> Optional[str]:
        "The unique identifier of your transcription"

        return self._impl.transcript_id

    def _response(self) -> types.TranscriptResponse:
        if not self._impl.transcript:
            raise ValueError("The internal Transcript object is None.")

        return self._impl.transcript

    def export_subtitles_srt(
        self,
        chars_per_caption: Optional[int] = None,
    ) -> str:
        """
        You can export your complete transcripts in SRT format,
        to be plugged into a video player for subtitles and closed captions.

        Args:
            chars_per_caption: To control the maximum number of characters per caption

        Returns: A string containing the all subtitles in SRT format.
        """

        return self._impl.export_subtitles_srt(
            chars_per_caption=chars_per_caption,
        )

    def export_subtitles_vtt(
        self,
        chars_per_caption: Optional[int] = None,
    ) -> str:
        """
        You can export your complete transcripts in VTT format,
        to be plugged into a video player for subtitles and closed captions.

        Args:
            chars_per_caption: To control the maximum number of characters per caption

        Returns: A string containing the all subtitles in VTT format.
        """

        return self._impl.export_subtitles_vtt(
            chars_per_caption=chars_per_caption,
        )

    def word_search(
        self,
        words: List[str],
    ) -> List[types.WordSearchMatch]:
        """
        Once a transcript has been completed, you can search through the transcript for a specific set of keywords.
        You can search for individual words, numbers, or phrases containing up to five words or numbers.

        Args:
            words: A list of words, numbers, or phrases (containing up to five words or numbers)

        Returns: A list of matches
        """

        return self._impl.word_search(
            words=words,
        )

    def get_sentences(
        self,
    ) -> List[types.Sentence]:
        """
        Semantically segment your transcript into sentences to create more reader-friendly transcripts.

        Returns: A list of sentence objects.
        """

        return self._impl.get_sentences()

    def get_paragraphs(
        self,
    ) -> List[types.Paragraph]:
        """
        Semantically segment your transcript into paragraphs to create more reader-friendly transcripts.

        Returns: A list of paragraph objects.
        """

        return self._impl.get_paragraphs()

    def get_redacted_audio_url(self) -> str:
        """
        Retrieve the URL for the PII-redacted audio file, if `redact_pii_audio` was enabled on the `TranscriptionConfig`.
        Subsequent calls will return cached URL rather than requesting it from the API again.

        Returns: The URL of the redacted audio file.
        """
        return self._impl.get_redacted_audio_url()

    def save_redacted_audio(self, filepath: str):
        """
        Retrieve the PII-redacted audio file, if `redact_pii_audio` was enabled on the `TranscriptionConfig`

        Args:
            filepath: The path to save the redacted audio file to.
        """
        return self._impl.save_redacted_audio(filepath=filepath)
