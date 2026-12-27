"""When a transcript is polled, and that no delay exceeds the remaining timeout."""

from types import SimpleNamespace

import httpx
import pytest
from pytest_httpx import HTTPXMock

import assemblyai as aai
from assemblyai.prerecorded.v2 import _base, async_transcript, transcript
from tests.unit import factories


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    async def async_sleep(self, seconds):
        self.sleep(seconds)


def response_and_settings():
    response = factories.generate_dict_factory(
        factories.TranscriptProcessingResponseFactory
    )()
    settings = aai.Settings(api_key="test", polling_interval=2.0)
    return aai.types.TranscriptResponse(**response), settings


@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
def test_poll_sleep_respects_remaining_timeout(httpx_mock: HTTPXMock, monkeypatch):
    response, settings = response_and_settings()
    httpx_mock.add_response(
        url=f"{settings.base_url}/v2/transcript/{response.id}", json=response.dict()
    )
    clock = Clock()
    monkeypatch.setattr(transcript, "time", clock)
    result = aai.Transcript.from_response(
        client=aai.Client(settings=settings), response=response
    )

    with pytest.raises(aai.TranscriptError, match="did not finish"):
        result.wait_for_completion(poll_timeout=0.1)

    assert clock.now == pytest.approx(0.1)


@pytest.mark.asyncio
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
async def test_async_poll_sleep_respects_remaining_timeout(
    httpx_mock: HTTPXMock, monkeypatch
):
    response, settings = response_and_settings()
    httpx_mock.add_response(
        url=f"{settings.base_url}/v2/transcript/{response.id}", json=response.dict()
    )
    clock = Clock()
    monkeypatch.setattr(async_transcript, "time", clock)
    monkeypatch.setattr(
        async_transcript, "asyncio", SimpleNamespace(sleep=clock.async_sleep)
    )
    async with aai.AsyncClient(settings=settings) as client:
        result = aai.AsyncTranscript.from_response(client=client, response=response)
        with pytest.raises(aai.TranscriptError, match="did not finish"):
            await result.wait_for_completion(poll_timeout=0.1)

    assert clock.now == pytest.approx(0.1)


# The settings of a client, and when it polls a transcript that is ready after
# seven seconds.
POLL_TIMES = [
    pytest.param({}, [0, 2, 3, 6, 9], id="default"),
    pytest.param({"polling_interval": 3.0}, [0, 3, 6, 9], id="set-to-the-default"),
    pytest.param({"polling_interval": 5.0}, [0, 5, 10], id="set-longer"),
    pytest.param({"polling_interval": 1.5}, [0, 1.5, 3, 4.5, 6, 7.5], id="set-shorter"),
]


# How long the answer to a poll takes, and when a transcript that is ready after
# seven seconds is polled by default. Without the poll at 2 the rest is the same.
SLOW_POLL_TIMES = [
    pytest.param(0.1, [0, 2, 3.1, 6.2, 9.3], id="usual"),
    pytest.param(0.6, [0, 2, 3.6, 7.2], id="slow"),
    pytest.param(1.2, [0, 2, 4.2, 8.4], id="slower-than-the-added-poll-is-early"),
    pytest.param(2.5, [0, 5.5, 11], id="slower-than-the-added-poll"),
]


def record_polls(
    httpx_mock: HTTPXMock, clock, response, ready_at: float, takes: float = 0.0
) -> list:
    """
    Answers `completed` from `ready_at` on, `takes` seconds after the request.
    Returns the times of the polls.
    """

    times = []

    def answer(request: httpx.Request) -> httpx.Response:
        times.append(clock.now)
        status = "completed" if clock.now >= ready_at else "processing"
        clock.now += takes
        return httpx.Response(200, json={**response.dict(), "status": status})

    httpx_mock.add_callback(answer)

    return times


@pytest.mark.parametrize("settings, expected", POLL_TIMES)
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
def test_poll_times(httpx_mock: HTTPXMock, monkeypatch, settings, expected):
    response, _ = response_and_settings()
    clock = Clock()
    monkeypatch.setattr(transcript, "time", clock)
    times = record_polls(httpx_mock, clock, response, ready_at=7.0)
    client = aai.Client(settings=aai.Settings(api_key="test", **settings))

    result = aai.Transcript.from_response(client=client, response=response)
    result.wait_for_completion()

    assert result.status == aai.TranscriptStatus.completed
    assert times == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("settings, expected", POLL_TIMES)
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
async def test_async_poll_times(httpx_mock: HTTPXMock, monkeypatch, settings, expected):
    response, _ = response_and_settings()
    clock = Clock()
    monkeypatch.setattr(async_transcript, "time", clock)
    monkeypatch.setattr(
        async_transcript, "asyncio", SimpleNamespace(sleep=clock.async_sleep)
    )
    times = record_polls(httpx_mock, clock, response, ready_at=7.0)

    async with aai.AsyncClient(
        settings=aai.Settings(api_key="test", **settings)
    ) as client:
        result = aai.AsyncTranscript.from_response(client=client, response=response)
        await result.wait_for_completion()

    assert result.status == aai.TranscriptStatus.completed
    assert times == pytest.approx(expected)


@pytest.mark.parametrize("takes, expected", SLOW_POLL_TIMES)
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
def test_poll_times_with_slow_answers(httpx_mock, monkeypatch, takes, expected):
    response, _ = response_and_settings()
    clock = Clock()
    monkeypatch.setattr(transcript, "time", clock)
    times = record_polls(httpx_mock, clock, response, ready_at=7.0, takes=takes)
    client = aai.Client(settings=aai.Settings(api_key="test"))

    aai.Transcript.from_response(client=client, response=response).wait_for_completion()

    assert times == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("takes, expected", SLOW_POLL_TIMES)
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
async def test_async_poll_times_with_slow_answers(
    httpx_mock, monkeypatch, takes, expected
):
    response, _ = response_and_settings()
    clock = Clock()
    monkeypatch.setattr(async_transcript, "time", clock)
    monkeypatch.setattr(
        async_transcript, "asyncio", SimpleNamespace(sleep=clock.async_sleep)
    )
    times = record_polls(httpx_mock, clock, response, ready_at=7.0, takes=takes)

    async with aai.AsyncClient(settings=aai.Settings(api_key="test")) as client:
        result = aai.AsyncTranscript.from_response(client=client, response=response)
        await result.wait_for_completion()

    assert times == pytest.approx(expected)


def test_poll_delay_of_an_interval_from_the_environment(monkeypatch):
    monkeypatch.setenv("ASSEMBLYAI_POLLING_INTERVAL", "3")
    settings = aai.Settings(api_key="test")

    assert _base._poll_delay(settings, elapsed=0.0, first_poll=0.0) == 3.0
