import threading
from typing import Any, Dict, List
from urllib.parse import urlencode

import httpx
import pytest
from faker import Faker
from pytest_httpx import HTTPXMock

import assemblyai as aai
from assemblyai.api import ENDPOINT_TRANSCRIPT
from tests.unit import factories

aai.settings.api_key = "test"


def test_export_subtitles_succeeds(httpx_mock: HTTPXMock, faker: Faker):
    """
    Tests whether exporting subtitles succeed.
    """

    # create a mock response of a completed transcript
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    expected_subtitles_srt = faker.text()
    expected_subtitles_vtt = faker.text()

    transcript = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_transcript_response),
    )

    # mock the specific endpoints
    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/srt",
        status_code=httpx.codes.OK,
        method="GET",
        text=expected_subtitles_srt,
    )

    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/vtt",
        status_code=httpx.codes.OK,
        method="GET",
        text=expected_subtitles_vtt,
    )

    srt_subtitles = transcript.export_subtitles_srt()
    vtt_subtitles = transcript.export_subtitles_vtt()

    assert srt_subtitles == expected_subtitles_srt
    assert vtt_subtitles == expected_subtitles_vtt

    # check whether we mocked everything
    assert len(httpx_mock.get_requests()) == 2


def test_export_subtitles_fails(httpx_mock: HTTPXMock):
    """
    Tests whether exporting subtitles fails.
    """

    # create a mock response of a completed transcript
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    transcript = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_transcript_response),
    )

    # mock the specific endpoints
    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/srt",
        status_code=httpx.codes.INTERNAL_SERVER_ERROR,
        method="GET",
        json={"error": "something went wrong"},
    )

    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/vtt",
        status_code=httpx.codes.INTERNAL_SERVER_ERROR,
        method="GET",
        json={"error": "something went wrong"},
    )

    with pytest.raises(aai.TranscriptError, match="something went wrong"):
        transcript.export_subtitles_srt()

    with pytest.raises(aai.TranscriptError, match="something went wrong"):
        transcript.export_subtitles_vtt()

    # check whether we mocked everything
    assert len(httpx_mock.get_requests()) == 2


def test_word_search_succeeds(httpx_mock: HTTPXMock):
    """
    Tests whether word search succeeds.
    """

    # create a mock response of a completed transcript
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    transcript = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_transcript_response),
    )

    # create a mock response for the word search
    mock_word_search_response = factories.generate_dict_factory(
        factories.WordSearchMatchResponseFactory
    )()

    search_words = {
        "words": ",".join(["test", "me"]),
    }
    # mock the specific endpoints
    url = httpx.URL(
        f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/word-search?{urlencode(search_words)}",
    )

    httpx_mock.add_response(
        url=url,
        status_code=httpx.codes.OK,
        method="GET",
        json=mock_word_search_response,
    )

    # mimic the SDK call
    matches = transcript.word_search(words=["test", "me"])

    # check integrity of the response

    for idx, word_search in enumerate(matches):
        assert isinstance(word_search, aai.WordSearchMatch)
        assert word_search.count == mock_word_search_response["matches"][idx]["count"]
        assert (
            word_search.timestamps
            == mock_word_search_response["matches"][idx]["timestamps"]
        )
        assert word_search.text == mock_word_search_response["matches"][idx]["text"]
        assert (
            word_search.indexes == mock_word_search_response["matches"][idx]["indexes"]
        )

    # check whether we mocked everything
    assert len(httpx_mock.get_requests()) == 1


def test_word_search_fails(httpx_mock: HTTPXMock):
    """
    Tests whether word search fails.
    """

    # create a mock response of a completed transcript
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    transcript = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_transcript_response),
    )

    # mock the specific endpoints
    url = httpx.URL(
        f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/word-search?words=test",
    )

    httpx_mock.add_response(
        url=url,
        status_code=httpx.codes.INTERNAL_SERVER_ERROR,
        method="GET",
        json={"error": "something went wrong"},
    )

    with pytest.raises(aai.TranscriptError, match="something went wrong"):
        transcript.word_search(words=["test"])

    # check whether we mocked everything
    assert len(httpx_mock.get_requests()) == 1


def test_get_sentences_and_paragraphs_succeeds(httpx_mock: HTTPXMock):
    """
    Tests whether getting sentences and paragraphs succeeds.
    """

    # create a mock response of a completed transcript
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    # create a mock response for the sentences
    mock_sentences_response = factories.generate_dict_factory(
        factories.SentencesResponseFactory
    )()

    # create a mock response for the paragraphs
    mock_paragraphs_response = factories.generate_dict_factory(
        factories.ParagraphsResponseFactory
    )()

    transcript = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_transcript_response),
    )

    # mock the specific endpoints
    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/sentences",
        status_code=httpx.codes.OK,
        method="GET",
        json=mock_sentences_response,
    )

    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/paragraphs",
        status_code=httpx.codes.OK,
        method="GET",
        json=mock_paragraphs_response,
    )

    # mimic the SDK call
    sentences = transcript.get_sentences()
    paragraphs = transcript.get_paragraphs()

    # check integrity of the response
    def compare_words(lhs: List[aai.Word], rhs: List[Dict[str, Any]]) -> bool:
        """
        Compares the list of Word objects with the list of dicts.

        Args:
            lhs: The list of Word objects.
            rhs: The list of dicts.

        Returns:
            True if the lists are equal, False otherwise.
        """
        for idx, word in enumerate(lhs):
            if word.text != rhs[idx]["text"]:
                return False
            if word.start != rhs[idx]["start"]:
                return False
            if word.end != rhs[idx]["end"]:
                return False
        return True

    for idx, sentence in enumerate(sentences):
        assert isinstance(sentence, aai.Sentence)
        assert compare_words(
            sentence.words, mock_sentences_response["sentences"][idx]["words"]
        )

    for idx, paragraph in enumerate(paragraphs):
        assert isinstance(paragraph, aai.Paragraph)
        assert compare_words(
            paragraph.words, mock_paragraphs_response["paragraphs"][idx]["words"]
        )

    # check whether we mocked everything
    assert len(httpx_mock.get_requests()) == 2


def test_sentences_and_paragraphs_parse_speech_model_used():
    """
    Tests that speech_model_used is parsed on the sentences and paragraphs responses.
    """
    mock_sentences_response = factories.generate_dict_factory(
        factories.SentencesResponseFactory
    )()
    mock_paragraphs_response = factories.generate_dict_factory(
        factories.ParagraphsResponseFactory
    )()

    sentences_response = aai.types.SentencesResponse(**mock_sentences_response)
    paragraphs_response = aai.types.ParagraphsResponse(**mock_paragraphs_response)

    assert sentences_response.speech_model_used == "universal-2"
    assert paragraphs_response.speech_model_used == "universal-2"


def test_get_sentences_and_paragraphs_fails(httpx_mock: HTTPXMock):
    """
    Tests whether getting sentences and paragraphs fails.
    """

    # create a mock response of a completed transcript
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    transcript = aai.Transcript.from_response(
        client=aai.Client.get_default(),
        response=aai.types.TranscriptResponse(**mock_transcript_response),
    )

    # mock the specific endpoints
    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/sentences",
        status_code=httpx.codes.INTERNAL_SERVER_ERROR,
        method="GET",
        json={"error": "something went wrong"},
    )

    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/paragraphs",
        status_code=httpx.codes.INTERNAL_SERVER_ERROR,
        method="GET",
        json={"error": "something went wrong"},
    )

    # mimic the SDK call
    with pytest.raises(aai.TranscriptError, match="something went wrong"):
        transcript.get_sentences()
    with pytest.raises(aai.TranscriptError, match="something went wrong"):
        transcript.get_paragraphs()

    # check whether we mocked everything
    assert len(httpx_mock.get_requests()) == 2


def test_transcript_built_from_an_id_needs_no_fetch(httpx_mock: HTTPXMock):
    """
    Tests that a `Transcript` built from only its id can export subtitles,
    search words, and get sentences and paragraphs, like `AsyncTranscript`.
    """

    transcript = aai.Transcript("t1")
    base_url = f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/t1"

    httpx_mock.add_response(url=f"{base_url}/srt", method="GET", text="srt")
    httpx_mock.add_response(url=f"{base_url}/vtt", method="GET", text="vtt")
    httpx_mock.add_response(
        url=f"{base_url}/word-search?words=hello",
        method="GET",
        json=factories.generate_dict_factory(
            factories.WordSearchMatchResponseFactory
        )(),
    )
    httpx_mock.add_response(
        url=f"{base_url}/sentences",
        method="GET",
        json=factories.generate_dict_factory(factories.SentencesResponseFactory)(),
    )
    httpx_mock.add_response(
        url=f"{base_url}/paragraphs",
        method="GET",
        json=factories.generate_dict_factory(factories.ParagraphsResponseFactory)(),
    )

    assert transcript.export_subtitles_srt() == "srt"
    assert transcript.export_subtitles_vtt() == "vtt"
    assert transcript.word_search(["hello"])
    assert transcript.get_sentences()
    assert transcript.get_paragraphs()

    assert [request.url.path for request in httpx_mock.get_requests()] == [
        "/v2/transcript/t1/srt",
        "/v2/transcript/t1/vtt",
        "/v2/transcript/t1/word-search",
        "/v2/transcript/t1/sentences",
        "/v2/transcript/t1/paragraphs",
    ]


def test_get_by_id_completed(httpx_mock: HTTPXMock):
    """
    Tests that a completed transcript can be retrieved by its ID.
    """
    transcript_id = "123"

    factory_class = factories.TranscriptCompletedResponseFactory

    mock_transcript_response = factories.generate_dict_factory(factory_class)()

    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
        status_code=httpx.codes.OK,
        method="GET",
        json=mock_transcript_response,
    )

    transcript = aai.Transcript.get_by_id(transcript_id)

    assert isinstance(transcript, aai.Transcript)
    assert transcript.status == aai.TranscriptStatus.completed
    assert transcript.id == transcript_id
    assert transcript.error is None


def test_get_by_id_error(httpx_mock: HTTPXMock):
    """
    Tests that an error transcript can be retrieved by its ID.
    """
    transcript_id = "123"

    factory_class = factories.TranscriptErrorResponseFactory

    mock_transcript_response = factories.generate_dict_factory(factory_class)()

    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
        status_code=httpx.codes.OK,
        method="GET",
        json=mock_transcript_response,
    )

    transcript = aai.Transcript.get_by_id(transcript_id)

    assert isinstance(transcript, aai.Transcript)
    assert transcript.status == aai.TranscriptStatus.error
    assert transcript.id == transcript_id

    assert len(httpx_mock.get_requests()) == 1


def test_get_by_id_fails(httpx_mock: HTTPXMock):
    """
    Tests that a failed transcript lookup raises an exception.
    """
    test_id = 1234

    # json response upon failure
    response_json = {"error": "Transcript lookup error, transcript id not found"}

    # mock the specific endpoints
    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{test_id}",
        status_code=httpx.codes.BAD_REQUEST,
        method="GET",
        json=response_json,
    )

    # Check that an error is properly raised when no such transcript exists
    with pytest.raises(aai.TranscriptError) as excinfo:
        aai.Transcript.get_by_id(test_id)

    # check whether the TranscriptError contains the specified error message
    assert response_json["error"] in str(excinfo.value)
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.parametrize(
    "method, http_method, factory_class",
    [
        ("get_by_id", "GET", factories.TranscriptCompletedResponseFactory),
        ("get_by_id_async", "GET", factories.TranscriptCompletedResponseFactory),
        ("delete_by_id", "DELETE", factories.TranscriptDeletedResponseFactory),
        ("delete_by_id_async", "DELETE", factories.TranscriptDeletedResponseFactory),
    ],
)
def test_by_id_classmethods_send_with_the_given_client(
    httpx_mock: HTTPXMock, method, http_method, factory_class
):
    mock_transcript_response = factories.generate_dict_factory(factory_class)()
    transcript_id = mock_transcript_response["id"]
    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
        status_code=httpx.codes.OK,
        method=http_method,
        json=mock_transcript_response,
    )
    client = aai.Client(api_key="tenant-key")

    result = getattr(aai.Transcript, method)(transcript_id, client=client)
    transcript = result.result() if method.endswith("_async") else result

    assert transcript.id == transcript_id
    assert [r.headers["authorization"] for r in httpx_mock.get_requests()] == [
        "tenant-key"
    ]


def test_get_by_id_async(httpx_mock: HTTPXMock):
    transcript_id = "123"
    factory_class = factories.TranscriptCompletedResponseFactory

    mock_transcript_response = factories.generate_dict_factory(factory_class)()

    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
        status_code=httpx.codes.OK,
        method="GET",
        json=mock_transcript_response,
    )

    transcript_future = aai.Transcript.get_by_id_async(transcript_id)
    transcript = transcript_future.result()

    assert isinstance(transcript, aai.Transcript)
    assert transcript.status == aai.TranscriptStatus.completed
    assert transcript.id == transcript_id
    assert transcript.error is None


def test_wait_for_completion_async_leaves_no_thread_running(httpx_mock: HTTPXMock):
    transcript_id = "123"
    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
        status_code=httpx.codes.OK,
        method="GET",
        json=factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )(),
    )
    threads_before = set(threading.enumerate())

    transcript = aai.Transcript.get_by_id_async(transcript_id).result()

    assert transcript.status == aai.TranscriptStatus.completed
    new_threads = set(threading.enumerate()) - threads_before
    for thread in new_threads:
        thread.join(timeout=1)
    assert [t for t in new_threads if t.is_alive()] == []


def test_delete_by_id(httpx_mock: HTTPXMock):
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptDeletedResponseFactory
    )()
    transcript_id = mock_transcript_response["id"]
    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
        status_code=httpx.codes.OK,
        method="DELETE",
        json=mock_transcript_response,
    )

    transcript = aai.Transcript.delete_by_id(transcript_id)

    assert isinstance(transcript, aai.Transcript)
    assert transcript.status == aai.TranscriptStatus.completed
    assert transcript.id == transcript_id
    assert transcript.error is None
    assert transcript.text == mock_transcript_response["text"]
    assert transcript.audio_url == mock_transcript_response["audio_url"]


def test_delete_by_id_async(httpx_mock: HTTPXMock):
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptDeletedResponseFactory
    )()
    transcript_id = mock_transcript_response["id"]

    httpx_mock.add_response(
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
        status_code=httpx.codes.OK,
        method="DELETE",
        json=mock_transcript_response,
    )

    transcript_future = aai.Transcript.delete_by_id_async(transcript_id)
    transcript = transcript_future.result()

    assert isinstance(transcript, aai.Transcript)
    assert transcript.status == aai.TranscriptStatus.completed
    assert transcript.id == transcript_id
    assert transcript.error is None
    assert transcript.text == mock_transcript_response["text"]
    assert transcript.audio_url == mock_transcript_response["audio_url"]


def test_delete_by_id_async_does_not_block_the_caller(httpx_mock: HTTPXMock):
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptDeletedResponseFactory
    )()
    transcript_id = mock_transcript_response["id"]
    release = threading.Event()

    def slow_delete(request: httpx.Request) -> httpx.Response:
        release.wait(timeout=5)
        return httpx.Response(httpx.codes.OK, json=mock_transcript_response)

    httpx_mock.add_callback(
        slow_delete,
        url=f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript_id}",
        method="DELETE",
    )

    transcript_future = aai.Transcript.delete_by_id_async(transcript_id)
    returned_while_pending = not transcript_future.done()
    release.set()

    assert returned_while_pending
    assert transcript_future.result(timeout=5).id == transcript_id


def test_language_codes_field():
    """Test language_codes field deserialization"""
    mock_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()
    mock_response["language_codes"] = ["en", "es"]

    response = aai.types.TranscriptResponse(**mock_response)
    assert response.language_codes == ["en", "es"]


def test_speech_model_used_field_deserialization():
    """
    Tests that the speech_model_used field can be properly deserialized.
    """
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    # Add speech_model_used to the mock response
    mock_transcript_response["speech_model_used"] = "best"

    transcript_response = aai.types.TranscriptResponse(**mock_transcript_response)

    assert transcript_response.speech_model_used == "best"


def test_speech_model_used_field_missing():
    """
    Tests that the speech_model_used field being missing does not break deserialization.
    This is important because the field has not yet been added to the API for all users.
    """
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    # Explicitly ensure speech_model_used is not in the response
    if "speech_model_used" in mock_transcript_response:
        del mock_transcript_response["speech_model_used"]

    # This should not raise an exception
    transcript_response = aai.types.TranscriptResponse(**mock_transcript_response)

    # The field should be None when not present
    assert transcript_response.speech_model_used is None


def test_metadata_warnings_present():
    """
    Tests that metadata.warnings is properly deserialized when present.
    """
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()
    mock_transcript_response["metadata"] = {
        "domain_used": None,
        "warnings": [
            {
                "message": "Skipped medical-v1 correction because the language is not supported"
            },
        ],
    }

    transcript_response = aai.types.TranscriptResponse(**mock_transcript_response)

    assert transcript_response.metadata is not None
    assert transcript_response.metadata.warnings is not None
    assert len(transcript_response.metadata.warnings) == 1
    assert (
        transcript_response.metadata.warnings[0].message
        == "Skipped medical-v1 correction because the language is not supported"
    )
    assert transcript_response.metadata.domain_used is None


def test_metadata_warnings_key_missing():
    """
    Tests that metadata without a warnings key deserializes correctly.
    """
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()
    mock_transcript_response["metadata"] = {
        "domain_used": None,
    }

    transcript_response = aai.types.TranscriptResponse(**mock_transcript_response)

    assert transcript_response.metadata is not None
    assert transcript_response.metadata.warnings is None
    assert transcript_response.metadata.domain_used is None


def test_metadata_not_present():
    """
    Tests that a response without metadata at all deserializes correctly.
    """
    mock_transcript_response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()

    if "metadata" in mock_transcript_response:
        del mock_transcript_response["metadata"]

    transcript_response = aai.types.TranscriptResponse(**mock_transcript_response)

    assert transcript_response.metadata is None
