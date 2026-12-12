import gc
import weakref

import httpx
import pytest
from pytest_httpx import HTTPXMock
from pytest_mock import MockerFixture

import tests.unit.unit_test_utils as unit_test_utils
import assemblyai as aai
from assemblyai.api import ENDPOINT_TRANSCRIPT
from tests.unit import factories

aai.settings.api_key = "test"


class TranscriptWithPIIRedactionResponseFactory(
    factories.TranscriptCompletedResponseFactory
):
    redact_pii = True
    redact_pii_audio = True
    redact_pii_policies = [
        aai.types.PIIRedactionPolicy.date,
    ]


def test_redact_pii_disabled_by_default(httpx_mock: HTTPXMock):
    """
    Tests that excluding `redact_pii` from the `TranscriptionConfig` will
    result in the default behavior of it being excluded from the request body
    """
    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )(),
        config=aai.TranscriptionConfig(),
    )
    assert request_body.get("redact_pii") is None
    assert request_body.get("redact_pii_audio") is None
    assert request_body.get("redact_pii_policies") is None
    assert request_body.get("redact_pii_sub") is None


def test_redact_pii_enabled(httpx_mock: HTTPXMock):
    """
    Tests that enabling `redact_pii`, along with the required `redact_pii_policies`
    parameter will result in the request body containing those fields
    """
    policies = [
        aai.types.PIIRedactionPolicy.date,
        aai.types.PIIRedactionPolicy.phone_number,
    ]

    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_policies=policies,
        ),
    )

    assert request_body.get("redact_pii") is True
    assert request_body.get("redact_pii_policies") == policies


def test_redact_pii_enabled_with_optional_params(httpx_mock: HTTPXMock):
    """
    Tests that enabling `redact_pii`, along with the other optional parameters
    relevant to PII redaction, will result in the request body containing
    those fields
    """
    policies = [
        aai.types.PIIRedactionPolicy.date,
        aai.types.PIIRedactionPolicy.phone_number,
    ]
    sub_type = aai.types.PIISubstitutionPolicy.entity_name

    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_audio=True,
            redact_pii_policies=policies,
            redact_pii_sub=sub_type,
        ),
    )

    assert request_body.get("redact_pii") is True
    assert request_body.get("redact_pii_audio") is True
    assert request_body.get("redact_pii_policies") == policies
    assert request_body.get("redact_pii_sub") == sub_type


def test_redact_pii_audio_options(httpx_mock: HTTPXMock):
    """
    Tests that `redact_pii_audio_options` is included in the request body
    when provided alongside `redact_pii_audio`.
    """
    policies = [
        aai.types.PIIRedactionPolicy.person_name,
    ]
    audio_options = aai.RedactPiiAudioOptions(
        override_audio_redaction_method=aai.PIIRedactedAudioMethod.silence,
    )

    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_audio=True,
            redact_pii_audio_options=audio_options,
            redact_pii_policies=policies,
        ),
    )

    assert request_body.get("redact_pii") is True
    assert request_body.get("redact_pii_audio") is True
    assert request_body.get("redact_pii_audio_options") == {
        "override_audio_redaction_method": "silence",
    }


def test_redact_pii_audio_options_excluded_when_disabled(httpx_mock: HTTPXMock):
    """
    Tests that `redact_pii_audio_options` is excluded from the request body
    when `redact_pii` is not enabled.
    """
    audio_options = aai.RedactPiiAudioOptions(
        override_audio_redaction_method=aai.PIIRedactedAudioMethod.silence,
    )

    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=False,
            redact_pii_audio=True,
            redact_pii_audio_options=audio_options,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
        ),
    )

    assert request_body.get("redact_pii_audio_options") is None


@pytest.mark.parametrize(
    "audio_options",
    [
        aai.RedactPiiAudioOptions(return_redacted_no_speech_audio=True),
        {"return_redacted_no_speech_audio": True},
    ],
    ids=["model", "dict"],
)
def test_redact_pii_audio_options_return_redacted_no_speech_audio(
    httpx_mock: HTTPXMock, audio_options
):
    """
    Tests that `return_redacted_no_speech_audio` reaches the request body,
    whether the options are given as a `RedactPiiAudioOptions` or as a dict.
    """
    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_audio=True,
            redact_pii_audio_options=audio_options,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.person_name],
        ),
    )

    assert request_body.get("redact_pii_audio") is True
    assert request_body.get("redact_pii_audio_options") == {
        "return_redacted_no_speech_audio": True,
    }


def test_redact_pii_fails_without_policies(httpx_mock: HTTPXMock):
    """
    Tests that enabling `redact_pii` without specifying any policies
    will result in an exception being raised before the API call is made
    """
    with pytest.raises(ValueError) as error:
        unit_test_utils.submit_mock_transcription_request(
            httpx_mock,
            mock_response={},
            config=aai.TranscriptionConfig(
                redact_pii=True,
                # No policies!
            ),
        )

    assert "policy" in str(error)

    # Check that the error was raised before any requests were made
    assert len(httpx_mock.get_requests()) == 0


def test_redact_pii_params_excluded_when_disabled(httpx_mock: HTTPXMock):
    """
    Tests that additional PII redaction parameters are excluded from the submission
    request body if `redact_pii` itself is not enabled.
    """
    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=False,
            redact_pii_audio=True,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
            redact_pii_sub=aai.types.PIISubstitutionPolicy.entity_name,
        ),
    )

    assert request_body.get("redact_pii") is None
    assert request_body.get("redact_pii_audio") is None
    assert request_body.get("redact_pii_audio_options") is None
    assert request_body.get("redact_pii_policies") is None
    assert request_body.get("redact_pii_sub") is None


def test_redact_pii_return_unredacted_default_absent(httpx_mock: HTTPXMock):
    """
    Tests that `redact_pii_return_unredacted` is absent from the request body
    when not explicitly set, even when `redact_pii` is enabled.
    """
    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
        ),
    )

    assert request_body.get("redact_pii_return_unredacted") is None


def test_redact_pii_return_unredacted_in_request(httpx_mock: HTTPXMock):
    """
    Tests that setting `return_unredacted=True` on `set_redact_pii` puts
    `redact_pii_return_unredacted=True` in the submission request body.
    """
    config = aai.TranscriptionConfig().set_redact_pii(
        policies=[aai.types.PIIRedactionPolicy.date],
        return_unredacted=True,
    )

    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=config,
    )

    assert request_body.get("redact_pii") is True
    assert request_body.get("redact_pii_return_unredacted") is True


def test_redact_pii_return_unredacted_cleared_on_disable():
    """
    Tests that calling `set_redact_pii(enable=False)` after enabling with
    `return_unredacted=True` clears the flag from the raw config.
    """
    config = aai.TranscriptionConfig().set_redact_pii(
        policies=[aai.types.PIIRedactionPolicy.date],
        return_unredacted=True,
    )
    assert config.redact_pii_return_unredacted is True

    config.set_redact_pii(enable=False)
    assert config.redact_pii_return_unredacted is None


_STATIC_ENTITIES = {"INTERNAL_TOOL": ["Bearclaw", "Cubclaw"]}


def test_redact_static_entities_default_absent(httpx_mock: HTTPXMock):
    """
    Tests that `redact_static_entities` is absent from the request body when
    not set, even when `redact_pii` is enabled.
    """
    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
        ),
    )

    assert "redact_static_entities" not in request_body


def test_redact_static_entities_in_request_from_constructor(httpx_mock: HTTPXMock):
    """
    Tests that `redact_static_entities` given to `TranscriptionConfig` reaches
    the request body.
    """
    config = aai.TranscriptionConfig(
        redact_pii=True,
        redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
        redact_static_entities=_STATIC_ENTITIES,
    )

    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=config,
    )

    assert config.redact_static_entities == _STATIC_ENTITIES
    assert request_body.get("redact_pii") is True
    assert request_body.get("redact_static_entities") == _STATIC_ENTITIES


def test_redact_static_entities_in_request_from_set_redact_pii(httpx_mock: HTTPXMock):
    """
    Tests that `static_entities` on `set_redact_pii` puts
    `redact_static_entities` in the request body.
    """
    config = aai.TranscriptionConfig().set_redact_pii(
        policies=[aai.types.PIIRedactionPolicy.date],
        static_entities=_STATIC_ENTITIES,
    )

    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=config,
    )

    assert request_body.get("redact_static_entities") == _STATIC_ENTITIES


def test_redact_static_entities_cleared_on_disable():
    """
    Tests that `set_redact_pii(enable=False)` clears the static entities, which
    the API rejects without `redact_pii`.
    """
    config = aai.TranscriptionConfig().set_redact_pii(
        policies=[aai.types.PIIRedactionPolicy.date],
        static_entities=_STATIC_ENTITIES,
    )
    assert config.redact_static_entities == _STATIC_ENTITIES

    config.set_redact_pii(enable=False)
    assert config.redact_static_entities is None


def test_redact_static_entities_ignored_without_redact_pii():
    """
    Tests that `redact_static_entities` without `redact_pii` is not sent,
    as for the other redaction options.
    """
    config = aai.TranscriptionConfig(redact_static_entities=_STATIC_ENTITIES)

    assert config.redact_static_entities is None
    assert "redact_static_entities" not in config.raw.dict(exclude_none=True)


def test_unredacted_response_fields_surface_on_transcript(httpx_mock: HTTPXMock):
    """
    Tests that `unredacted_text`, `unredacted_words`, and `unredacted_utterances`
    in the API response are accessible via the `Transcript` wrapper.
    """
    base_response = factories.generate_dict_factory(
        TranscriptWithPIIRedactionResponseFactory
    )()
    unredacted_words = [{"text": "hello", "start": 0, "end": 500, "confidence": 0.99}]
    unredacted_utterances = [
        {
            "text": "hello world",
            "start": 0,
            "end": 1000,
            "confidence": 0.99,
            "speaker": "A",
            "words": [
                {"text": "hello", "start": 0, "end": 500, "confidence": 0.99},
                {"text": "world", "start": 500, "end": 1000, "confidence": 0.99},
            ],
        }
    ]
    mock_response = {
        **base_response,
        "redact_pii_return_unredacted": True,
        "unredacted_text": "hello world",
        "unredacted_words": unredacted_words,
        "unredacted_utterances": unredacted_utterances,
    }

    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=mock_response,
        config=aai.TranscriptionConfig().set_redact_pii(
            policies=[aai.types.PIIRedactionPolicy.date],
            return_unredacted=True,
        ),
    )

    assert transcript.unredacted_text == "hello world"
    assert transcript.unredacted_words is not None
    assert len(transcript.unredacted_words) == 1
    assert transcript.unredacted_words[0].text == "hello"
    assert transcript.unredacted_utterances is not None
    assert len(transcript.unredacted_utterances) == 1
    assert transcript.unredacted_utterances[0].text == "hello world"


def __get_redacted_audio_api_url(transcript: aai.Transcript) -> str:
    return (
        f"{aai.settings.base_url}{ENDPOINT_TRANSCRIPT}/{transcript.id}/redacted-audio"
    )


REDACTED_AUDIO_URL = "https://example.org/redacted-audio.wav"


def __mock_successful_pii_audio_responses(
    httpx_mock: HTTPXMock, transcript: aai.Transcript
):
    # Mock pending redacted audio response on first call
    httpx_mock.add_response(
        url=__get_redacted_audio_api_url(transcript),
        status_code=202,
        method="GET",
        json={},
    )

    # Mock completed redacted audio response on second call
    httpx_mock.add_response(
        url=__get_redacted_audio_api_url(transcript),
        status_code=httpx.codes.OK,
        method="GET",
        json={
            "redacted_audio_url": REDACTED_AUDIO_URL,
            "status": "redacted_audio_ready",
        },
    )


def __mock_failed_pii_audio_responses(
    httpx_mock: HTTPXMock, transcript: aai.Transcript
):
    httpx_mock.add_response(
        url=__get_redacted_audio_api_url(transcript),
        status_code=400,
        method="GET",
        json={},
    )


def test_get_pii_redacted_audio_url(httpx_mock: HTTPXMock):
    """
    Tests that the PII-redacted audio URL can be retrieved from the API
    with a successful response
    """
    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
            redact_pii_audio=True,
        ),
    )

    __mock_successful_pii_audio_responses(httpx_mock, transcript)
    redacted_audio_url = transcript.get_redacted_audio_url()

    # Ensure we made a third and fourth network request to get the redacted audio information
    assert len(httpx_mock.get_requests()) == 4

    assert redacted_audio_url == REDACTED_AUDIO_URL


def __transcript_with_redacted_audio_ready(
    httpx_mock: HTTPXMock, client: aai.Client
) -> aai.Transcript:
    transcript = aai.Transcript.from_response(
        client=client,
        response=aai.types.TranscriptResponse(
            **factories.generate_dict_factory(
                TranscriptWithPIIRedactionResponseFactory
            )()
        ),
    )
    httpx_mock.add_response(
        url=__get_redacted_audio_api_url(transcript),
        status_code=httpx.codes.OK,
        method="GET",
        json={
            "redacted_audio_url": REDACTED_AUDIO_URL,
            "status": "redacted_audio_ready",
        },
    )

    return transcript


def test_get_pii_redacted_audio_url_is_requested_once_per_transcript(
    httpx_mock: HTTPXMock,
):
    transcript = __transcript_with_redacted_audio_ready(
        httpx_mock, aai.Client.get_default()
    )

    assert transcript.get_redacted_audio_url() == REDACTED_AUDIO_URL
    assert transcript.get_redacted_audio_url() == REDACTED_AUDIO_URL

    assert len(httpx_mock.get_requests()) == 1


def test_get_pii_redacted_audio_url_does_not_keep_the_transcript_alive(
    httpx_mock: HTTPXMock,
):
    # Given a transcript on its own client that has fetched its redacted audio URL
    client = aai.Client(api_key="tenant-key")
    transcript = __transcript_with_redacted_audio_ready(httpx_mock, client)
    assert transcript.get_redacted_audio_url() == REDACTED_AUDIO_URL

    impl_ref = weakref.ref(transcript._impl)
    client_ref = weakref.ref(client)

    # When the caller drops it
    del transcript, client
    gc.collect()

    # Then the transcript's internals and its client are freed
    assert impl_ref() is None
    assert client_ref() is None


def test_get_pii_redacted_audio_url_fails_if_redact_pii_not_enabled_for_transcript(
    httpx_mock: HTTPXMock,
):
    """
    Tests that an error is thrown before any requests are made if
    `redact_pii` was not enabled for the transcript and
    `get_redacted_audio_url` is called
    """
    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )(),  # standard response
        config=aai.TranscriptionConfig(),  # blank config
    )

    with pytest.raises(ValueError) as error:
        transcript.get_redacted_audio_url()

    assert "redact_pii" in str(error)

    # Ensure we never made the additional requests to get the redacted audio information
    assert len(httpx_mock.get_requests()) == 2


def test_get_pii_redacted_audio_url_fails_if_redact_pii_audio_not_enabled_for_transcript(
    httpx_mock: HTTPXMock,
):
    """
    Tests that an error is thrown before any requests are made if
    `redact_pii_audio` was not enabled for the transcript and
    `get_redacted_audio_url` is called
    """
    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response={
            **factories.generate_dict_factory(
                TranscriptWithPIIRedactionResponseFactory
            )(),
            "redact_pii_audio": False,
        },
        config=aai.TranscriptionConfig(
            redact_pii=True, redact_pii_policies=[aai.types.PIIRedactionPolicy.date]
        ),
    )

    with pytest.raises(ValueError) as error:
        transcript.get_redacted_audio_url()

    assert "redact_pii_audio" in str(error)

    # Ensure we never made the additional requests to get the redacted audio information
    assert len(httpx_mock.get_requests()) == 2


def test_get_pii_redacted_audio_url_fails_if_bad_response(httpx_mock: HTTPXMock):
    """
    Tests that `get_redacted_audio_url` raises a `RedactedAudioUnavailableError` if
    the request to fetch the redacted audio URL returns a `400` status code, indicating
    that the redacted audio has expired
    """
    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
            redact_pii_audio=True,
        ),
    )

    __mock_failed_pii_audio_responses(httpx_mock, transcript)
    with pytest.raises(aai.types.RedactedAudioExpiredError):
        transcript.get_redacted_audio_url()


def test_save_pii_redacted_audio(httpx_mock: HTTPXMock, mocker: MockerFixture):
    """
    Tests that calling `save_redacted_audio` will download the redacted audio file
    to the caller's file system
    """

    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
            redact_pii_audio=True,
        ),
    )

    # Mock response that returns the redacted-audio URL
    __mock_successful_pii_audio_responses(httpx_mock, transcript)

    # Mock the redacted-audio URL response
    mock_audio_file_bytes = b"pretend this is a WAV file"
    httpx_mock.add_response(
        url=REDACTED_AUDIO_URL,
        status_code=httpx.codes.OK,
        method="GET",
        content=mock_audio_file_bytes,
    )

    # Set up mocks for writing to disk
    mock_file = mocker.mock_open()
    mocker.patch("builtins.open", mock_file)

    # Download the file
    downloaded_filepath = "redacted_audio.wav"
    transcript.save_redacted_audio(downloaded_filepath)

    # Ensure correct filepath was written to
    mock_file.assert_called_once_with(downloaded_filepath, "wb")

    # Ensure correct file content was written
    write_calls = mock_file().write.call_args_list
    full_written_bytes = b"".join(call.args[0] for call in write_calls)
    assert full_written_bytes == mock_audio_file_bytes


def test_save_pii_redacted_audio_fails_if_redact_pii_not_enabled_for_transcript(
    httpx_mock: HTTPXMock,
):
    """
    Tests that an error is thrown before any requests are made if
    `redact_pii` was not enabled for the transcript and
    `save_redacted_audio` is called
    """
    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )(),  # standard response
        config=aai.TranscriptionConfig(),  # blank config
    )

    with pytest.raises(ValueError) as error:
        transcript.save_redacted_audio("redacted_audio.wav")

    assert "redact_pii" in str(error)

    # Ensure we never made the additional requests to get the redacted audio information
    assert len(httpx_mock.get_requests()) == 2


def test_save_pii_redacted_audio_fails_if_redact_pii_audio_not_enabled_for_transcript(
    httpx_mock: HTTPXMock,
):
    """
    Tests that an error is thrown before any requests are made if
    `redact_pii_audio` was not enabled for the transcript and
    `get_redacted_audio_url` is called
    """
    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response={
            **factories.generate_dict_factory(
                TranscriptWithPIIRedactionResponseFactory
            )(),
            "redact_pii_audio": False,
        },
        config=aai.TranscriptionConfig(
            redact_pii=True, redact_pii_policies=[aai.types.PIIRedactionPolicy.date]
        ),
    )

    with pytest.raises(ValueError) as error:
        transcript.save_redacted_audio("redacted_audio.wav")

    assert "redact_pii_audio" in str(error)

    # Ensure we never made the additional requests to get the redacted audio information
    assert len(httpx_mock.get_requests()) == 2


def test_save_pii_redacted_audio_fails_if_bad_response(httpx_mock: HTTPXMock):
    """
    Tests that `save_redacted_audio` raises a `RedactedAudioUnavailableError` if
    the request to fetch the redacted audio URL returns a `400` status code,
    indicating that the redacted audio has expired
    """
    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
            redact_pii_audio=True,
        ),
    )

    __mock_failed_pii_audio_responses(httpx_mock, transcript)
    with pytest.raises(aai.types.RedactedAudioExpiredError):
        transcript.save_redacted_audio("redacted_audio.wav")


def test_save_pii_redacted_audio_fails_if_bad_audio_url_response(httpx_mock: HTTPXMock):
    """
    Tests that `save_redacted_audio` raises a `RedactedAudioUnavailableError` if
    the request to fetch the redacted audio **file** returns a non-200 status code
    """
    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            TranscriptWithPIIRedactionResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            redact_pii=True,
            redact_pii_policies=[aai.types.PIIRedactionPolicy.date],
            redact_pii_audio=True,
        ),
    )

    __mock_successful_pii_audio_responses(httpx_mock, transcript)
    httpx_mock.add_response(
        url=REDACTED_AUDIO_URL,
        status_code=httpx.codes.NOT_FOUND,
        method="GET",
    )
    with pytest.raises(aai.types.RedactedAudioUnavailableError):
        transcript.save_redacted_audio("redacted_audio.wav")
