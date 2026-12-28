"""The transcript pollers retry transient failures, and only transient ones.

A poll that fails with a 503 or a transport error is retried with backoff; a
401/404 is surfaced at once; and `create_transcript`, which is not idempotent,
is never retried.
"""

import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import pytest
from pytest_httpx import HTTPXMock

import assemblyai as aai
from assemblyai.prerecorded.v2 import _base, async_transcript, transcript
from tests.unit import factories

POLL_URL = "{base_url}/v2/transcript/{transcript_id}"
CREATE_URL = "{base_url}/v2/transcript"


class Recorder:
    """Stands in for the `time`/`asyncio` sleep, recording rather than waiting."""

    def __init__(self) -> None:
        self.delays: List[float] = []

    def sleep(self, seconds: float) -> None:
        self.delays.append(seconds)

    async def async_sleep(self, seconds: float) -> None:
        self.delays.append(seconds)


class Clock:
    """A monotonic clock that only advances when something sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    async def async_sleep(self, seconds: float) -> None:
        self.sleep(seconds)


def settings(**overrides) -> aai.Settings:
    """Settings with a poll interval small enough for tests to sleep for real."""

    values = {"api_key": "test", "polling_interval": 0.001}
    values.update(overrides)

    return aai.Settings(**values)


def processing_response(transcript_id: str) -> dict:
    response = factories.generate_dict_factory(
        factories.TranscriptProcessingResponseFactory
    )()
    response["id"] = transcript_id

    return response


def completed_response(transcript_id: str) -> dict:
    response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()
    response["id"] = transcript_id

    return response


def poll_url(transcript_id: str) -> str:
    return POLL_URL.format(base_url=aai.settings.base_url, transcript_id=transcript_id)


def create_url() -> str:
    return CREATE_URL.format(base_url=aai.settings.base_url)


def mock_poll(
    httpx_mock: HTTPXMock,
    transcript_id: str,
    *,
    json: Optional[dict] = None,
    status_code: int = 200,
    text: Optional[str] = None,
    headers: Optional[dict] = None,
) -> None:
    kwargs: Dict[str, Any] = {}
    if json is not None:
        kwargs["json"] = json
    if text is not None:
        kwargs["text"] = text

    httpx_mock.add_response(
        url=poll_url(transcript_id),
        method="GET",
        status_code=status_code,
        headers=headers,
        **kwargs,
    )


def sync_transcript(settings: aai.Settings, transcript_id: str) -> aai.Transcript:
    response = aai.types.TranscriptResponse(**processing_response(transcript_id))

    return aai.Transcript.from_response(
        client=aai.Client(settings=settings),
        response=response,
    )


# == sync ==


def test_sync_retries_a_503_and_returns_the_transcript(httpx_mock: HTTPXMock):
    # Given a poll that fails once with a 503, then reports progress
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    mock_poll(httpx_mock, "retry-id", json=processing_response("retry-id"))
    mock_poll(httpx_mock, "retry-id", json=completed_response("retry-id"))

    # When waiting on the transcript
    result = sync_transcript(settings(), "retry-id")
    result.wait_for_completion()

    # Then the retry carried the poll through to completion
    assert result.status == aai.TranscriptStatus.completed
    assert len(httpx_mock.get_requests()) == 3


def test_sync_retries_a_read_timeout(httpx_mock: HTTPXMock):
    # Given a poll that times out once
    httpx_mock.add_exception(httpx.ReadTimeout("timed out"))
    mock_poll(httpx_mock, "retry-id", json=completed_response("retry-id"))

    # When waiting on the transcript
    result = sync_transcript(settings(), "retry-id")
    result.wait_for_completion()

    # Then the timeout was retried
    assert result.status == aai.TranscriptStatus.completed
    assert len(httpx_mock.get_requests()) == 2


def test_sync_honors_retry_after(httpx_mock: HTTPXMock, monkeypatch):
    # Given a 429 that names its retry delay
    mock_poll(
        httpx_mock,
        "retry-id",
        status_code=429,
        text="rate limited",
        headers={"Retry-After": "7"},
    )
    mock_poll(httpx_mock, "retry-id", json=completed_response("retry-id"))
    recorder = Recorder()
    monkeypatch.setattr(
        transcript,
        "time",
        SimpleNamespace(monotonic=time.monotonic, sleep=recorder.sleep),
    )

    # When waiting on the transcript
    sync_transcript(settings(), "retry-id").wait_for_completion()

    # Then it waited exactly as long as the server asked, not the poll interval
    assert recorder.delays == [7.0]


def test_sync_raises_with_the_transcript_id_after_n_plus_one_failures(
    httpx_mock: HTTPXMock,
):
    # Given a server that fails every poll, and room for only 2 retries
    for _ in range(3):
        mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")

    # When waiting on the transcript
    with pytest.raises(aai.TranscriptError) as exc_info:
        sync_transcript(
            settings(poll_max_consecutive_errors=2), "retry-id"
        ).wait_for_completion()

    # Then it gives up after 2 retries (3 GETs) naming the transcript
    error = exc_info.value
    assert error.status_code == 503
    assert error.transcript_id == "retry-id"
    assert "retry-id" in str(error)
    assert "fetch it later by id" in str(error)
    assert len(httpx_mock.get_requests()) == 3


def test_sync_resets_the_error_count_after_a_successful_poll(httpx_mock: HTTPXMock):
    # Given failures separated by successful polls, with room for only 1 retry
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    mock_poll(httpx_mock, "retry-id", json=processing_response("retry-id"))
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    mock_poll(httpx_mock, "retry-id", json=processing_response("retry-id"))
    mock_poll(httpx_mock, "retry-id", json=completed_response("retry-id"))

    # When waiting on the transcript
    result = sync_transcript(settings(poll_max_consecutive_errors=1), "retry-id")
    result.wait_for_completion()

    # Then each failure got its own retry, because the success in between reset
    # the count; a counter that never reset would have raised on the second 503
    assert result.status == aai.TranscriptStatus.completed
    assert len(httpx_mock.get_requests()) == 5


@pytest.mark.parametrize("status_code", [401, 404])
def test_sync_does_not_retry_a_permanent_error(
    httpx_mock: HTTPXMock,
    status_code: int,
):
    # Given a poll that fails permanently
    mock_poll(httpx_mock, "retry-id", status_code=status_code, text="nope")

    # When waiting on the transcript
    with pytest.raises(aai.TranscriptError) as exc_info:
        sync_transcript(settings(), "retry-id").wait_for_completion()

    # Then the error surfaced at once, unchanged (no retry, no transcript id)
    assert exc_info.value.status_code == status_code
    assert exc_info.value.transcript_id is None
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
def test_sync_poll_timeout_still_bounds_a_retry_loop(
    httpx_mock: HTTPXMock,
    monkeypatch,
):
    # Given a server that fails every poll
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    clock = Clock()
    monkeypatch.setattr(transcript, "time", clock)

    # When waiting with a short poll timeout
    with pytest.raises(aai.TranscriptError, match="did not finish"):
        sync_transcript(settings(polling_interval=2.0), "retry-id").wait_for_completion(
            poll_timeout=0.1
        )

    # Then the backoff sleep was clamped to the remaining budget, and the poll
    # stopped at the deadline rather than after a full backoff
    assert clock.now == pytest.approx(0.1)
    assert len(httpx_mock.get_requests()) == 2


def test_sync_max_consecutive_errors_zero_aborts_on_the_first_failure(
    httpx_mock: HTTPXMock,
):
    # Given retries are turned off and the poll fails
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")

    # When waiting on the transcript
    with pytest.raises(aai.TranscriptError) as exc_info:
        sync_transcript(
            settings(poll_max_consecutive_errors=0), "retry-id"
        ).wait_for_completion()

    # Then it aborts on the first failure, as it did before retries existed
    assert exc_info.value.status_code == 503
    assert len(httpx_mock.get_requests()) == 1


def test_sync_create_transcript_failure_is_not_retried(httpx_mock: HTTPXMock):
    # Given a submit that fails with a 503
    httpx_mock.add_response(
        url=create_url(),
        method="POST",
        status_code=503,
        text="unavailable",
    )

    # When transcribing
    with pytest.raises(aai.TranscriptError):
        aai.Transcriber(api_key="test").transcribe("https://example.org/audio.wav")

    # Then it did not retry: a second POST would start a second billable job
    requests = httpx_mock.get_requests()
    assert len(requests) == 1
    assert requests[0].method == "POST"


# == async ==


@pytest.mark.asyncio
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
async def test_async_retries_a_503_and_returns_the_transcript(httpx_mock: HTTPXMock):
    # Given a poll that fails once with a 503, then reports progress
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    mock_poll(httpx_mock, "retry-id", json=processing_response("retry-id"))
    mock_poll(httpx_mock, "retry-id", json=completed_response("retry-id"))

    # When waiting on the transcript
    async with aai.AsyncClient(settings=settings()) as client:
        result = aai.AsyncTranscript.from_response(
            client=client,
            response=aai.types.TranscriptResponse(**processing_response("retry-id")),
        )
        await result.wait_for_completion()

    # Then the retry carried the poll through to completion
    assert result.status == aai.TranscriptStatus.completed
    assert len(httpx_mock.get_requests()) == 3


@pytest.mark.asyncio
async def test_async_retries_a_read_timeout(httpx_mock: HTTPXMock):
    # Given a poll that times out once
    httpx_mock.add_exception(httpx.ReadTimeout("timed out"))
    mock_poll(httpx_mock, "retry-id", json=completed_response("retry-id"))

    # When waiting on the transcript
    async with aai.AsyncClient(settings=settings()) as client:
        result = aai.AsyncTranscript.from_response(
            client=client,
            response=aai.types.TranscriptResponse(**processing_response("retry-id")),
        )
        await result.wait_for_completion()

    # Then the timeout was retried
    assert result.status == aai.TranscriptStatus.completed
    assert len(httpx_mock.get_requests()) == 2


@pytest.mark.asyncio
async def test_async_honors_retry_after(httpx_mock: HTTPXMock, monkeypatch):
    # Given a 429 that names its retry delay
    mock_poll(
        httpx_mock,
        "retry-id",
        status_code=429,
        text="rate limited",
        headers={"Retry-After": "7"},
    )
    mock_poll(httpx_mock, "retry-id", json=completed_response("retry-id"))
    recorder = Recorder()
    monkeypatch.setattr(
        async_transcript,
        "asyncio",
        SimpleNamespace(sleep=recorder.async_sleep),
    )

    # When waiting on the transcript
    async with aai.AsyncClient(settings=settings()) as client:
        result = aai.AsyncTranscript.from_response(
            client=client,
            response=aai.types.TranscriptResponse(**processing_response("retry-id")),
        )
        await result.wait_for_completion()

    # Then it waited exactly as long as the server asked
    assert recorder.delays == [7.0]
    assert result.status == aai.TranscriptStatus.completed


@pytest.mark.asyncio
async def test_async_raises_with_the_transcript_id_after_n_plus_one_failures(
    httpx_mock: HTTPXMock,
):
    # Given a server that fails every poll, and room for only 2 retries
    for _ in range(3):
        mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")

    # When waiting on the transcript
    async with aai.AsyncClient(
        settings=settings(poll_max_consecutive_errors=2)
    ) as client:
        result = aai.AsyncTranscript.from_response(
            client=client,
            response=aai.types.TranscriptResponse(**processing_response("retry-id")),
        )
        with pytest.raises(aai.TranscriptError) as exc_info:
            await result.wait_for_completion()

    # Then it gives up after 2 retries (3 GETs) naming the transcript
    error = exc_info.value
    assert error.status_code == 503
    assert error.transcript_id == "retry-id"
    assert "retry-id" in str(error)
    assert "fetch it later by id" in str(error)
    assert len(httpx_mock.get_requests()) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("max_consecutive_errors", [5, 0])
async def test_async_a_concurrent_result_wins_over_a_failing_poll(
    httpx_mock: HTTPXMock,
    monkeypatch,
    max_consecutive_errors: int,
):
    # Given another waiter has already fetched a terminal result — it holds
    # this same object — and the poll this waiter is making now fails
    # transiently. (The mock answers instantly, so the other waiter is
    # simulated by having finished before this one polls.)
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    recorder = Recorder()
    monkeypatch.setattr(
        async_transcript,
        "asyncio",
        SimpleNamespace(sleep=recorder.async_sleep),
    )
    finished_elsewhere = aai.types.TranscriptResponse(
        **completed_response("retry-id")
    )
    finished_elsewhere.text = "finished by the other waiter"

    async with aai.AsyncClient(
        settings=settings(poll_max_consecutive_errors=max_consecutive_errors)
    ) as client:
        result = aai.AsyncTranscript.from_response(
            client=client,
            response=aai.types.TranscriptResponse(**processing_response("retry-id")),
        )
        result._transcript = finished_elsewhere

        # When waiting on it
        returned = await result.wait_for_completion()

    # Then the finished result is returned as-is: not retried (one GET, no
    # sleep) and, with retries off, not reported as an exhausted failure either
    assert returned is result
    assert returned.status == aai.TranscriptStatus.completed
    assert returned.text == "finished by the other waiter"
    assert recorder.delays == []
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
async def test_async_resets_the_error_count_after_a_successful_poll(
    httpx_mock: HTTPXMock,
):
    # Given failures separated by successful polls, with room for only 1 retry
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    mock_poll(httpx_mock, "retry-id", json=processing_response("retry-id"))
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    mock_poll(httpx_mock, "retry-id", json=processing_response("retry-id"))
    mock_poll(httpx_mock, "retry-id", json=completed_response("retry-id"))

    # When waiting on the transcript
    async with aai.AsyncClient(
        settings=settings(poll_max_consecutive_errors=1)
    ) as client:
        result = aai.AsyncTranscript.from_response(
            client=client,
            response=aai.types.TranscriptResponse(**processing_response("retry-id")),
        )
        await result.wait_for_completion()

    # Then each failure got its own retry, because the success in between reset
    # the count
    assert result.status == aai.TranscriptStatus.completed
    assert len(httpx_mock.get_requests()) == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 404])
async def test_async_does_not_retry_a_permanent_error(
    httpx_mock: HTTPXMock,
    status_code: int,
):
    # Given a poll that fails permanently
    mock_poll(httpx_mock, "retry-id", status_code=status_code, text="nope")

    # When waiting on the transcript
    async with aai.AsyncClient(settings=settings()) as client:
        result = aai.AsyncTranscript.from_response(
            client=client,
            response=aai.types.TranscriptResponse(**processing_response("retry-id")),
        )
        with pytest.raises(aai.TranscriptError) as exc_info:
            await result.wait_for_completion()

    # Then the error surfaced at once, unchanged
    assert exc_info.value.status_code == status_code
    assert exc_info.value.transcript_id is None
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
async def test_async_poll_timeout_still_bounds_a_retry_loop(
    httpx_mock: HTTPXMock,
    monkeypatch,
):
    # Given a server that fails every poll
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    clock = Clock()
    monkeypatch.setattr(async_transcript, "time", clock)
    monkeypatch.setattr(
        async_transcript,
        "asyncio",
        SimpleNamespace(sleep=clock.async_sleep),
    )

    # When waiting with a short poll timeout
    async with aai.AsyncClient(settings=settings(polling_interval=2.0)) as client:
        result = aai.AsyncTranscript.from_response(
            client=client,
            response=aai.types.TranscriptResponse(**processing_response("retry-id")),
        )
        with pytest.raises(aai.TranscriptError, match="did not finish"):
            await result.wait_for_completion(poll_timeout=0.1)

    # Then the backoff sleep was clamped to the remaining budget
    assert clock.now == pytest.approx(0.1)
    assert len(httpx_mock.get_requests()) == 2


@pytest.mark.asyncio
async def test_async_max_consecutive_errors_zero_aborts_on_the_first_failure(
    httpx_mock: HTTPXMock,
):
    # Given retries are turned off and the poll fails
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")

    # When waiting on the transcript
    async with aai.AsyncClient(
        settings=settings(poll_max_consecutive_errors=0)
    ) as client:
        result = aai.AsyncTranscript.from_response(
            client=client,
            response=aai.types.TranscriptResponse(**processing_response("retry-id")),
        )
        with pytest.raises(aai.TranscriptError) as exc_info:
            await result.wait_for_completion()

    # Then it aborts on the first failure
    assert exc_info.value.status_code == 503
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
async def test_async_create_transcript_failure_is_not_retried(httpx_mock: HTTPXMock):
    # Given a submit that fails with a 503
    httpx_mock.add_response(
        url=create_url(),
        method="POST",
        status_code=503,
        text="unavailable",
    )

    # When transcribing
    async with aai.AsyncTranscriber(api_key="test") as transcriber:
        with pytest.raises(aai.TranscriptError):
            await transcriber.transcribe("https://example.org/audio.wav")

    # Then it did not retry: a second POST would start a second billable job
    requests = httpx_mock.get_requests()
    assert len(requests) == 1
    assert requests[0].method == "POST"


def test_poll_retry_settings_defaults():
    settings = aai.Settings(api_key="test")

    assert settings.poll_max_consecutive_errors == 5
    assert settings.poll_retry_backoff_base == 2.0
    assert settings.poll_retry_backoff_cap == 60.0


def test_poll_retry_delay_grows_from_the_poll_interval_to_the_cap(monkeypatch):
    # Given jitter is pinned to 1.0, leaving the computed delay bare
    monkeypatch.setattr(_base.random, "uniform", lambda low, high: 1.0)
    settings = aai.Settings(
        api_key="test",
        polling_interval=2.0,
        poll_retry_backoff_base=2.0,
        poll_retry_backoff_cap=30.0,
    )

    # Then the delay starts at the poll interval and doubles per failure...
    assert _base.poll_retry_delay(settings=settings, consecutive_errors=1) == 2.0
    assert _base.poll_retry_delay(settings=settings, consecutive_errors=2) == 4.0
    assert _base.poll_retry_delay(settings=settings, consecutive_errors=3) == 8.0

    # ...and stops at the cap, however many failures pile up
    assert _base.poll_retry_delay(settings=settings, consecutive_errors=50) == 30.0


def test_poll_retry_delay_honors_retry_after_up_to_the_cap():
    settings = aai.Settings(api_key="test", poll_retry_backoff_cap=30.0)

    assert (
        _base.poll_retry_delay(settings=settings, consecutive_errors=1, retry_after=7.0)
        == 7.0
    )
    assert (
        _base.poll_retry_delay(
            settings=settings, consecutive_errors=1, retry_after=3600.0
        )
        == 30.0
    )


def test_sync_logs_each_retry_at_warning(
    httpx_mock: HTTPXMock,
    caplog,
):
    # Given a poll that fails once and then completes
    mock_poll(httpx_mock, "retry-id", status_code=503, text="unavailable")
    mock_poll(httpx_mock, "retry-id", json=completed_response("retry-id"))

    # When waiting on the transcript
    with caplog.at_level("WARNING", logger="assemblyai.prerecorded.v2.transcript"):
        sync_transcript(settings(), "retry-id").wait_for_completion()

    # Then the retry was logged
    assert "retry-id" in caplog.text
    assert "retrying in" in caplog.text


def test_sync_reraises_a_transport_error_it_cannot_retry_past(httpx_mock: HTTPXMock):
    # Given a server that times out on every poll, and room for 1 retry
    httpx_mock.add_exception(httpx.ConnectError("unreachable"))
    httpx_mock.add_exception(httpx.ConnectError("unreachable"))

    # When waiting on the transcript
    with pytest.raises(aai.TranscriptError) as exc_info:
        sync_transcript(
            settings(poll_max_consecutive_errors=1), "retry-id"
        ).wait_for_completion()

    # Then the transport error became a TranscriptError naming the transcript,
    # with the original as its cause
    assert exc_info.value.transcript_id == "retry-id"
    assert exc_info.value.status_code is None
    assert isinstance(exc_info.value.__cause__, httpx.ConnectError)
    assert len(httpx_mock.get_requests()) == 2


@pytest.mark.parametrize(
    "error",
    [
        # e.g. a base URL configured without a scheme
        httpx.UnsupportedProtocol(
            "Request URL is missing an 'http://' or 'https://' protocol."
        ),
        httpx.LocalProtocolError("invalid request"),
    ],
)
def test_protocol_errors_from_an_invalid_request_are_not_retryable(error):
    # Given protocol errors that mean the request itself is invalid
    # When classifying them for a poll retry
    # Then they are not retryable: a retry would fail the same way again
    assert _base.is_retryable_poll_error(error) is False


@pytest.mark.parametrize(
    "error",
    [
        httpx.RemoteProtocolError("server cut the connection"),
        httpx.ConnectError("connection refused"),
        httpx.ReadTimeout("timed out"),
    ],
)
def test_transient_transport_errors_are_retryable(error):
    # Given transport errors where the request may never have arrived
    # When classifying them for a poll retry
    # Then they are retryable
    assert _base.is_retryable_poll_error(error) is True


def _refused_group_client() -> aai.Client:
    return aai.Client(settings=settings(poll_max_consecutive_errors=0))


def test_sync_group_surfaces_a_transport_error_from_polling(httpx_mock: HTTPXMock):
    # Given a server that refuses every poll, and no retries allowed
    httpx_mock.add_exception(httpx.ConnectError("refused"))
    httpx_mock.add_exception(httpx.ConnectError("refused"))

    group = aai.TranscriptGroup(
        transcript_ids=["a", "b"], client=_refused_group_client()
    )

    # When waiting on the group without asking for failures
    # Then the transport failure surfaces instead of silently emptying the group
    with pytest.raises(aai.TranscriptError) as exc_info:
        group.wait_for_completion()

    assert isinstance(exc_info.value.__cause__, httpx.ConnectError)


def test_sync_group_collects_a_transport_error_when_returning_failures(
    httpx_mock: HTTPXMock,
):
    # Given a server that refuses every poll, and no retries allowed
    httpx_mock.add_exception(httpx.ConnectError("refused"))
    httpx_mock.add_exception(httpx.ConnectError("refused"))

    group = aai.TranscriptGroup(
        transcript_ids=["a", "b"], client=_refused_group_client()
    )

    # When waiting on the group and asking for failures
    _, failures = group.wait_for_completion(return_failures=True)

    # Then both failures are returned, each with its transport error as cause
    assert len(failures) == 2
    assert all(isinstance(f.__cause__, httpx.ConnectError) for f in failures)
    assert group.transcripts == []
