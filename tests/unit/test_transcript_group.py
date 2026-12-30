import re
import threading
import time
import uuid

import httpx
import pytest
from pytest_httpx import HTTPXMock

import assemblyai as aai
from assemblyai.api import ENDPOINT_TRANSCRIPT
from tests.unit import factories


def _mock_completed_transcripts(
    httpx_mock: HTTPXMock,
    transcript_ids,
    delays,
):
    """
    Answers each transcript id from its own completed response, after
    `delays[index]` seconds.

    Responses are keyed on the id in the request URL rather than on arrival
    order, so concurrent pollers cannot swap transcripts.
    """

    responses = {}
    for transcript_id in transcript_ids:
        response = factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )()
        response["id"] = transcript_id
        responses[transcript_id] = response

    def retrieve_transcript(request: httpx.Request) -> httpx.Response:
        transcript_id = request.url.path.rsplit("/", 1)[-1]
        time.sleep(delays[transcript_ids.index(transcript_id)])

        return httpx.Response(httpx.codes.OK, json=responses[transcript_id])

    transcript_url = f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}"
    httpx_mock.add_callback(
        retrieve_transcript,
        url=re.compile(rf"{re.escape(transcript_url)}/.+"),
        method="GET",
    )


def test_transcript_group_accepts_transcript_ids():
    """
    Tests whether a TranscriptGroup accepts transcript IDs.
    """
    transcript_ids = [str(uuid.uuid4()), str(uuid.uuid4())]

    transcript_group = aai.TranscriptGroup(transcript_ids=transcript_ids)

    assert [transcript.id for transcript in transcript_group] == transcript_ids


def test_transcript_group_check_status():
    """
    Tests the TranscriptGroup's status
    """

    # create a mock response of a completed transcript
    mock_completed_transcript = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    mock_queued_transcript = factories.generate_dict_factory(
        factories.TranscriptQueuedResponseFactory
    )()

    mock_processing_transcript = factories.generate_dict_factory(
        factories.TranscriptProcessingResponseFactory
    )()

    mock_error_transcript = factories.generate_dict_factory(
        factories.TranscriptErrorResponseFactory
    )()

    transcript_completed = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_completed_transcript),
    )

    transcript_queued = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_queued_transcript),
    )

    transcript_processing = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_processing_transcript),
    )

    transcript_error = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_error_transcript),
    )

    transcript_group = aai.TranscriptGroup()

    transcript_group.add_transcript(transcript_completed)
    assert transcript_group.status == aai.TranscriptStatus.completed

    transcript_group.add_transcript(transcript_queued)
    assert transcript_group.status == aai.TranscriptStatus.queued

    transcript_group.add_transcript(transcript_processing)
    assert transcript_group.status == aai.TranscriptStatus.queued

    transcript_group.add_transcript(transcript_error)
    assert transcript_group.status == aai.TranscriptStatus.error


def test_wait_for_completion_polls_on_a_bounded_pool_and_leaves_no_threads(
    httpx_mock: HTTPXMock,
):
    # Given a group of many transcripts, each completed on its first poll
    transcript_ids = [str(uuid.uuid4()) for _ in range(40)]
    threads_before = set(threading.enumerate())
    peak_new_threads = 0
    lock = threading.Lock()

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal peak_new_threads
        new_threads = set(threading.enumerate()) - threads_before
        with lock:
            peak_new_threads = max(peak_new_threads, len(new_threads))
        time.sleep(0.005)

        response = factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )()
        response["id"] = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(httpx.codes.OK, json=response)

    for transcript_id in transcript_ids:
        httpx_mock.add_callback(
            respond,
            url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
            method="GET",
        )

    # When polling the whole group
    transcript_group = aai.TranscriptGroup.get_by_ids(transcript_ids)

    # Then every transcript completes
    assert transcript_group.status == aai.TranscriptStatus.completed
    assert sorted(t.id for t in transcript_group) == sorted(transcript_ids)
    # And no more than 8 polling threads were ever alive
    assert 0 < peak_new_threads <= 8
    # And none of them outlive the call
    assert [
        t for t in threading.enumerate() if t not in threads_before and t.is_alive()
    ] == []


@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
def test_get_by_ids_preserves_input_order(httpx_mock: HTTPXMock):
    transcript_ids = [f"transcript-{index}" for index in range(12)]
    # The first id is the slowest, so the server answers in reverse order.
    delays = [
        (len(transcript_ids) - index) * 0.003 for index in range(len(transcript_ids))
    ]

    _mock_completed_transcripts(httpx_mock, transcript_ids, delays)

    transcript_group = aai.TranscriptGroup.get_by_ids(transcript_ids)

    assert [transcript.id for transcript in transcript_group] == transcript_ids


@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
def test_wait_for_completion_preserves_input_order(httpx_mock: HTTPXMock):
    transcript_ids = [f"transcript-{index}" for index in range(12)]
    delays = [
        (len(transcript_ids) - index) * 0.003 for index in range(len(transcript_ids))
    ]

    _mock_completed_transcripts(httpx_mock, transcript_ids, delays)

    transcript_group = aai.TranscriptGroup(transcript_ids=transcript_ids)
    transcript_group.wait_for_completion()

    assert [transcript.id for transcript in transcript_group] == transcript_ids


def test_get_by_ids(httpx_mock: HTTPXMock):
    transcript_ids = ["123", "456"]
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()
    for transcript_id in transcript_ids:
        httpx_mock.add_response(
            url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
            status_code=httpx.codes.OK,
            method="GET",
            json=mock_transcript_response,
        )

    transcript_group = aai.TranscriptGroup.get_by_ids(transcript_ids)

    assert isinstance(transcript_group, aai.TranscriptGroup)
    assert transcript_group.status == aai.TranscriptStatus.completed
    for transcript in transcript_group:
        assert transcript.id in transcript_ids
        transcript_ids.remove(transcript.id)

        assert transcript.error is None
    assert len(transcript_ids) == 0


def test_get_by_id_async(httpx_mock: HTTPXMock):
    transcript_ids = ["123", "456"]
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()
    for transcript_id in transcript_ids:
        httpx_mock.add_response(
            url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
            status_code=httpx.codes.OK,
            method="GET",
            json=mock_transcript_response,
        )

    transcript_group_future = aai.TranscriptGroup.get_by_ids_async(transcript_ids)
    transcript_group = transcript_group_future.result()

    assert isinstance(transcript_group, aai.TranscriptGroup)
    assert transcript_group.status == aai.TranscriptStatus.completed
    for transcript in transcript_group:
        assert transcript.id in transcript_ids
        transcript_ids.remove(transcript.id)

        assert transcript.error is None
    assert len(transcript_ids) == 0
