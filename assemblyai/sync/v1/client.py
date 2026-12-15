from __future__ import annotations

import concurrent.futures
import os
import queue
import threading
from typing import Any, Callable, Iterator, Optional

import httpx

from ... import client as _client
from ... import types
from ..._multipart import _as_bytes
from . import api
from ._base import (
    AudioChunks,
    AudioInput,
    _Aborted,
    _SyncTranscriberImpl,
    check_config,
)


class LiveSession:
    """
    A live upload that audio is pushed into.

    Returned by `SyncTranscriber.open_live()`. The request starts on one of
    the transcriber's worker threads the moment the session opens; `write()`
    hands it audio, `close()` ends the audio, and `result()` waits for the
    transcript. Built for callback-driven sources — a microphone library, a
    WebRTC track, a telephony media stream — where the audio arrives in a
    callback rather than from an iterator you can hand to `transcribe_live()`.

    Everything `transcribe_live()` says about when it pays off, the 120 s
    audio cap, the server-side silence abort and errors surfacing mid-upload
    applies here unchanged.

    Example:
        ```python
        import sounddevice as sd

        config = aai.SyncTranscriptionConfig(sample_rate=16000, channels=1)

        with aai.SyncTranscriber() as transcriber:
            with transcriber.open_live(config) as session:
                stream = sd.RawInputStream(
                    samplerate=16000, channels=1, dtype="int16",
                    callback=lambda data, *_: session.write(bytes(data)),
                )
                with stream:
                    input("Recording, press Enter to stop... ")
            print(session.result().text)
        ```
    """

    def __init__(
        self,
        start: Callable[
            [Iterator[bytes]], concurrent.futures.Future[types.SyncTranscriptResponse]
        ],
    ) -> None:
        """
        Args:
            start: begins the upload from the given producer and returns the
                future that will hold its outcome. Supplied by the transcriber.
        """
        self._queue: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self._aborted = False
        self._future = start(self._chunks())

    def _chunks(self) -> Iterator[bytes]:
        while True:
            chunk = self._queue.get()
            if chunk is None:
                if self._aborted:
                    raise _Aborted()
                return
            yield chunk

    @property
    def closed(self) -> bool:
        """Whether the audio has ended, by `close()`, `result()` or `abort()`."""

        with self._lock:
            return self._closed

    def write(self, chunk: bytes) -> None:
        """
        Queues a piece of audio for upload.

        Safe to call from any thread, including an audio library's capture
        callback. It can briefly wait for thread synchronization, but it does
        not wait for network upload.

        Args:
            chunk: `bytes`, `bytearray` or `memoryview` of audio, in order.

        Raises:
            TypeError: if `chunk` is not bytes-like.
            RuntimeError: if the session is closed.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "the live session is closed; no more audio can be written"
                )

        chunk = _as_bytes(chunk)

        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "the live session is closed; no more audio can be written"
                )
            self._queue.put(chunk)

    def close(self) -> None:
        """
        Ends the audio. The server transcribes what was sent; `result()`
        returns it. Idempotent. It can briefly wait for thread synchronization,
        but it does not wait for network upload.
        """
        with self._lock:
            if not self._closed:
                self._closed = True
                self._queue.put(None)

    def result(self) -> types.SyncTranscriptResponse:
        """
        Waits for the transcript, ending the audio first if it is still open.

        Raises:
            SyncTranscriptError: if the request failed, including a rejection
                the server sent while the upload was still in flight.
            RuntimeError: if the session was aborted.
        """
        with self._lock:
            if self._aborted:
                raise RuntimeError("the live session was aborted; there is no result")

        self.close()

        try:
            return self._future.result()
        except _Aborted:
            raise RuntimeError(
                "the live session was aborted; there is no result"
            ) from None

    def abort(self) -> None:
        """
        Drops the request without a transcript.

        The connection is closed and nothing the server may still return is
        kept; `result()` raises afterwards. Idempotent, and a no-op once the
        request has completed. Blocks until the worker thread has let go of
        the connection. After `close()` the upload is already complete, so
        aborting then waits out the in-flight response instead.
        """
        with self._lock:
            if self._aborted or self._future.done():
                return

            self._aborted = True
            if not self._closed:
                self._closed = True
                self._queue.put(None)

        try:
            self._future.result()
        except Exception:
            pass

    def __enter__(self) -> "LiveSession":
        return self

    def __exit__(self, exc_type: Any, *_exc: Any) -> None:
        """Ends the audio on a clean exit; aborts if the block raised."""

        if exc_type is not None:
            self.abort()
        else:
            self.close()


class SyncTranscriber:
    """
    Transcribes audio synchronously: audio in, transcript out, one request.

    Unlike `Transcriber` (which submits a job to the async API and polls for
    completion), `SyncTranscriber` posts the audio to the sync API and returns
    the finished `SyncTranscriptResponse` directly. There is no job id or
    status to poll. Accepts a local file path, raw bytes, or a binary file
    object — but not a URL.

    Example:
        ```python
        import assemblyai as aai

        aai.settings.api_key = "your-key"

        result = aai.SyncTranscriber().transcribe("./call.wav")
        print(result.text)
        ```
    """

    def __init__(
        self,
        *,
        client: Optional[_client.Client] = None,
        config: Optional[types.SyncTranscriptionConfig] = None,
        max_workers: Optional[int] = None,
        api_key: Optional[str] = None,
    ) -> None:
        """
        Creates a `SyncTranscriber`.

        Args:
            client: The HTTP client to use. Defaults to the shared default client.
            config: Default transcription options. Per-call `config` overrides it.
            max_workers: Thread pool size for `transcribe_async` and
                `open_live`. An `open_live()` session holds a worker for its
                whole recording. Defaults to the CPU count plus four, capped
                at 32.
            api_key: The API key to authenticate with. Builds a `Client` for this
                transcriber. Given alongside `client`, it takes precedence: the
                transcriber builds its own client from a copy of that client's
                settings with the key replaced, and the given client is left
                untouched.

        Raises:
            TypeError: if `config` is not a `SyncTranscriptionConfig`.
        """
        check_config(type(self).__name__, config)

        self._client = _client._resolve_client(client, api_key)
        self._impl = _SyncTranscriberImpl(
            client=self._client,
            config=config or types.SyncTranscriptionConfig(),
        )

        if not max_workers:
            # An `open_live()` session blocks its worker on network I/O for the
            # whole recording, so size the pool like ThreadPoolExecutor does
            # for I/O-bound work rather than by CPU count alone.
            max_workers = min(32, (os.cpu_count() or 1) + 4)

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
        )

    @property
    def config(self) -> types.SyncTranscriptionConfig:
        """The default configuration of the `SyncTranscriber`."""
        return self._impl.config

    @config.setter
    def config(self, config: types.SyncTranscriptionConfig) -> None:
        check_config(type(self).__name__, config)

        self._impl.config = config

    def transcribe(
        self,
        data: AudioInput,
        config: Optional[types.SyncTranscriptionConfig] = None,
    ) -> types.SyncTranscriptResponse:
        """
        Transcribes audio and returns the finished transcript.

        With `speaker_labels` set on the config, each word in the result
        carries `speaker` and `speaker_confidence`.

        Args:
            data: A local file path, raw audio bytes, or a binary file object.
                Raw PCM also requires `sample_rate` and `channels` on the config.
            config: Options for this call. If `None`, the transcriber's default
                configuration is used.

        Raises:
            TypeError: if `config` is not a `SyncTranscriptionConfig`.
            SyncTranscriptError: if the request fails.

        Example:
            ```python
            config = aai.SyncTranscriptionConfig(speaker_labels=True)
            result = aai.SyncTranscriber().transcribe("./call.wav", config=config)
            for word in result.words:
                print(word.speaker, word.text)
            ```
        """
        check_config(type(self).__name__, config)

        return self._impl.transcribe(data=data, config=config)

    def transcribe_async(
        self,
        data: AudioInput,
        config: Optional[types.SyncTranscriptionConfig] = None,
    ) -> "concurrent.futures.Future[types.SyncTranscriptResponse]":
        """
        Transcribes audio on a worker thread.

        Returns a `concurrent.futures.Future` (not an asyncio coroutine); call
        `.result()` to block for the transcript. Useful for fanning out a
        handful of files concurrently.

        Raises:
            TypeError: if `config` is not a `SyncTranscriptionConfig`.
        """
        check_config(type(self).__name__, config)

        return self._executor.submit(
            self._impl.transcribe,
            data=data,
            config=config,
        )

    def transcribe_live(
        self,
        data: AudioChunks,
        config: Optional[types.SyncTranscriptionConfig] = None,
    ) -> types.SyncTranscriptResponse:
        """
        Transcribes audio uploaded as it is produced.

        Where `transcribe()` needs the whole clip before it can send anything,
        this starts the request immediately and uploads chunks as they arrive,
        so authorization, the upload and every speech segment but the last
        resolve while the caller is still recording. What is left to wait for
        once they stop is the final segment.

        That only pays off when the audio is genuinely still being produced —
        a live microphone, an in-progress call. Streaming a file that is
        already on disk is slower than `transcribe()`, which uploads it in one
        piece; the saving comes from overlapping the recording, not from the
        chunking itself. The saving also needs enough audio to have segments to
        release early: below roughly a minute, only the elided upload counts.

        The caller must keep producing: an upload that goes silent for long
        enough is aborted server-side. Stop by ending the iterator, not by
        pausing it.

        With `speaker_labels` set on the config, diarization needs the whole
        clip, so it starts once the audio ends and the wait after the last
        chunk includes it.

        Args:
            data: An iterable of audio chunks, or a binary file object read as
                it fills. Raw PCM also requires `sample_rate` and `channels` on
                the config. Audio you already hold whole belongs in
                `transcribe()`.
            config: Options for this call. If `None`, the transcriber's default
                configuration is used.

        Raises:
            TypeError: if `config` is not a `SyncTranscriptionConfig`; if
                `data` is a path, a bytes buffer or an async iterable rather
                than a stream; or if a chunk is not bytes (a file opened in
                text mode, say).
            SyncTranscriptError: if the request fails. Auth, rate-limit and
                capacity failures can surface part-way through the upload.
            Exception: anything the producer raises mid-upload propagates
                unchanged. The connection is dropped and no transcript is
                returned.

        Example:
            ```python
            def mic_chunks():
                while recording:
                    yield stream.read(4096)

            result = aai.SyncTranscriber().transcribe_live(mic_chunks())
            ```
        """
        check_config(type(self).__name__, config)

        return self._impl.transcribe_live(data=data, config=config)

    def open_live(
        self,
        config: Optional[types.SyncTranscriptionConfig] = None,
    ) -> LiveSession:
        """
        Opens a live upload that audio is pushed into.

        The push-style counterpart of `transcribe_live()`, for sources that
        deliver audio through a callback rather than an iterator. The request
        starts on a worker thread immediately; call `session.write(chunk)` from
        the callback, then `session.result()` for the transcript once the
        speaker stops. See `LiveSession`.

        Args:
            config: Options for this call. If `None`, the transcriber's default
                configuration is used. Raw PCM requires `sample_rate` and
                `channels`.

        Raises:
            TypeError: if `config` is not a `SyncTranscriptionConfig`.

        Example:
            ```python
            with transcriber.open_live(config) as session:
                start_capture(on_audio=session.write)
                wait_until_done()
            result = session.result()
            ```
        """
        check_config(type(self).__name__, config)

        return LiveSession(
            lambda chunks: self._executor.submit(
                self._impl.transcribe_live, data=chunks, config=config
            )
        )

    def warm(self) -> bool:
        """
        Opens the connection to the sync API ahead of time.

        The sync API is a single request/response, so a `transcribe()` that
        opens its connection on demand pays the full DNS + TCP + TLS handshake
        on the critical path — one network round trip that, for a distant
        client, can rival the transcription itself. Calling `warm()` as soon as
        you know audio is coming — typically while the clip is still being
        recorded — spends that setup concurrently: the next `transcribe()`
        reuses the already-open connection.

        The warmed connection is reused while it stays in the HTTP pool —
        `settings.keepalive_expiry` seconds (httpx's 5s default unless raised).
        Call `warm()` shortly before `transcribe()`, or raise
        `keepalive_expiry` (e.g. to 120, the sync audio cap) so a single call
        covers a whole in-progress recording. `warm()` is idempotent and cheap,
        so calling it again to refresh the connection is fine.

        Routing the same `config.model` as the eventual transcription ensures
        the warmed connection lands on the right backend.

        Returns:
            True once the connection is open (any HTTP response — even a
            non-200 — means the socket is established); False if the
            connection could not be opened (transport error).
        """
        settings = self._client.settings
        url = settings.sync_base_url.rstrip("/") + api.ENDPOINT_WARM
        try:
            self._client.http_client.get(
                url,
                headers={api.MODEL_HEADER: self.config.model},
                timeout=min(settings.sync_http_timeout, 10.0),
            )
        except httpx.HTTPError:
            return False
        return True

    def close(self) -> None:
        """Shuts down the worker-thread pool used by `transcribe_async`."""
        self._executor.shutdown(wait=False)

    def __enter__(self) -> "SyncTranscriber":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
