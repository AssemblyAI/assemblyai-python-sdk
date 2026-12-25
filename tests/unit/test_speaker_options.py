import pytest
from pytest_httpx import HTTPXMock

import assemblyai as aai
import tests.unit.unit_test_utils as unit_test_utils
from tests.unit import factories

aai.settings.api_key = "test"


def test_speaker_options_creation():
    """Test that SpeakerOptions can be created with valid parameters."""
    speaker_options = aai.SpeakerOptions(
        min_speakers_expected=2, max_speakers_expected=5
    )
    assert speaker_options.min_speakers_expected == 2
    assert speaker_options.max_speakers_expected == 5


def test_speaker_options_validation():
    """Test that SpeakerOptions validates max >= min."""
    with pytest.raises(
        ValueError,
        match="max_speakers_expected must be greater than or equal to min_speakers_expected",
    ):
        aai.SpeakerOptions(min_speakers_expected=5, max_speakers_expected=2)


def test_speaker_options_min_only():
    """Test that SpeakerOptions can be created with only min_speakers_expected."""
    speaker_options = aai.SpeakerOptions(min_speakers_expected=3)
    assert speaker_options.min_speakers_expected == 3
    assert speaker_options.max_speakers_expected is None


def test_speaker_options_max_only():
    """Test that SpeakerOptions can be created with only max_speakers_expected."""
    speaker_options = aai.SpeakerOptions(max_speakers_expected=5)
    assert speaker_options.min_speakers_expected is None
    assert speaker_options.max_speakers_expected == 5


def test_transcription_config_with_speaker_options():
    """Test that TranscriptionConfig accepts speaker_options parameter."""
    speaker_options = aai.SpeakerOptions(
        min_speakers_expected=2, max_speakers_expected=4
    )

    config = aai.TranscriptionConfig(
        speaker_labels=True, speaker_options=speaker_options
    )

    assert config.speaker_labels is True
    assert config.speaker_options == speaker_options
    assert config.speaker_options.min_speakers_expected == 2
    assert config.speaker_options.max_speakers_expected == 4


def test_set_speaker_diarization_with_speaker_options():
    """Test setting speaker diarization with speaker_options."""
    speaker_options = aai.SpeakerOptions(
        min_speakers_expected=1, max_speakers_expected=3
    )

    config = aai.TranscriptionConfig()
    config.set_speaker_diarization(
        enable=True, speakers_expected=2, speaker_options=speaker_options
    )

    assert config.speaker_labels is True
    assert config.speakers_expected == 2
    assert config.speaker_options == speaker_options


def test_set_speaker_diarization_disable_clears_speaker_options():
    """Test that disabling speaker diarization clears speaker_options."""
    speaker_options = aai.SpeakerOptions(min_speakers_expected=2)

    config = aai.TranscriptionConfig()
    config.set_speaker_diarization(enable=True, speaker_options=speaker_options)

    # Verify it was set
    assert config.speaker_options == speaker_options

    # Now disable
    config.set_speaker_diarization(enable=False)

    assert config.speaker_labels is None
    assert config.speakers_expected is None
    assert config.speaker_options is None


@pytest.mark.parametrize(
    "first, second, expected",
    [
        (
            {"speakers_expected": 2},
            {"speaker_options": aai.SpeakerOptions(min_speakers_expected=3)},
            {"speaker_options": {"min_speakers_expected": 3}},
        ),
        (
            {"speaker_options": aai.SpeakerOptions(min_speakers_expected=3)},
            {"speakers_expected": 2},
            {"speakers_expected": 2},
        ),
        ({"speakers_expected": 2}, {}, {}),
        ({"speaker_options": {"min_speakers_expected": 3}}, {}, {}),
    ],
    ids=["count-to-range", "range-to-count", "count-to-plain", "range-to-plain"],
)
def test_set_speaker_diarization_again_replaces_the_previous_options(
    first, second, expected
):
    """Test that enabling diarization again drops the options of the previous call."""
    config = aai.TranscriptionConfig().set_speaker_diarization(**first)

    config.set_speaker_diarization(**second)

    assert config.raw.dict(exclude_none=True) == {"speaker_labels": True, **expected}


def test_set_speaker_diarization_with_invalid_options_keeps_the_previous_ones():
    """Test that a rejected call does not clear the options that were set before."""
    config = aai.TranscriptionConfig().set_speaker_diarization(speakers_expected=2)

    with pytest.raises(ValueError):
        config.set_speaker_diarization(
            speaker_options={"min_speakers_expected": 5, "max_speakers_expected": 2}
        )

    assert config.raw.dict(exclude_none=True) == {
        "speaker_labels": True,
        "speakers_expected": 2,
    }


@pytest.mark.parametrize("speaker_labels", [None, True])
def test_constructor_keeps_the_speaker_settings_of_a_raw_config(speaker_labels):
    """Test that `speaker_labels` alone does not clear the raw config's speaker count."""
    config = aai.TranscriptionConfig(
        raw_transcription_config=aai.RawTranscriptionConfig(
            speaker_labels=True, speakers_expected=2
        ),
        speaker_labels=speaker_labels,
    )

    assert config.speaker_labels is True
    assert config.speakers_expected == 2


def test_speaker_options_in_raw_config():
    """Test that speaker_options is properly set in the raw config."""
    speaker_options = aai.SpeakerOptions(
        min_speakers_expected=2, max_speakers_expected=5
    )

    config = aai.TranscriptionConfig(speaker_options=speaker_options)

    assert config.raw.speaker_options == speaker_options


def test_speaker_options_with_two_stage_clustering():
    """Test that SpeakerOptions can be created with use_two_stage_clustering parameter."""
    speaker_options = aai.SpeakerOptions(
        min_speakers_expected=2,
        max_speakers_expected=5,
        use_two_stage_clustering=False,
    )
    assert speaker_options.min_speakers_expected == 2
    assert speaker_options.max_speakers_expected == 5
    assert speaker_options.use_two_stage_clustering is False


def test_speaker_options_two_stage_clustering_true():
    """Test that use_two_stage_clustering can be set to True."""
    speaker_options = aai.SpeakerOptions(use_two_stage_clustering=True)
    assert speaker_options.use_two_stage_clustering is True


def test_transcription_config_with_two_stage_clustering():
    """Test that TranscriptionConfig accepts speaker_options with use_two_stage_clustering."""
    speaker_options = aai.SpeakerOptions(
        min_speakers_expected=2, max_speakers_expected=4, use_two_stage_clustering=False
    )

    config = aai.TranscriptionConfig(
        speaker_labels=True, speaker_options=speaker_options
    )

    assert config.speaker_labels is True
    assert config.speaker_options == speaker_options
    assert config.speaker_options.use_two_stage_clustering is False


def test_speaker_options_short_file_diarization_method():
    """Test that SpeakerOptions can be created with short_file_diarization_method."""
    speaker_options = aai.SpeakerOptions(short_file_diarization_method="deliberate")
    assert speaker_options.short_file_diarization_method == "deliberate"


def test_speaker_options_short_file_diarization_all_methods():
    """Test all valid values for short_file_diarization_method."""
    methods = ["deliberate", "balanced", "conservative", "aggressive"]
    for method in methods:
        speaker_options = aai.SpeakerOptions(short_file_diarization_method=method)
        assert speaker_options.short_file_diarization_method == method


def test_speaker_options_with_diarization_methods():
    """Test that SpeakerOptions can be created with both diarization methods."""
    speaker_options = aai.SpeakerOptions(
        short_file_diarization_method="balanced",
        long_file_diarization_method="experimental",
    )
    assert speaker_options.short_file_diarization_method == "balanced"
    assert speaker_options.long_file_diarization_method == "experimental"


def test_speaker_options_long_file_diarization_method():
    """Test that SpeakerOptions can be created with long_file_diarization_method."""
    speaker_options = aai.SpeakerOptions(long_file_diarization_method="experimental")
    assert speaker_options.long_file_diarization_method == "experimental"


def test_speaker_options_long_file_diarization_all_methods():
    """Test all valid values for long_file_diarization_method."""
    methods = ["standard", "experimental"]
    for method in methods:
        speaker_options = aai.SpeakerOptions(long_file_diarization_method=method)
        assert speaker_options.long_file_diarization_method == method


def test_transcription_config_with_long_file_experimental_diarization():
    """Test the issue scenario: TranscriptionConfig with experimental diarization."""
    speaker_options = aai.SpeakerOptions(long_file_diarization_method="experimental")

    config = aai.TranscriptionConfig(
        speaker_labels=True,
        speaker_options=speaker_options,
    )

    assert config.speaker_labels is True
    assert config.speaker_options == speaker_options
    assert config.speaker_options.long_file_diarization_method == "experimental"
    assert config.raw.speaker_options.long_file_diarization_method == "experimental"


def test_transcription_config_with_all_speaker_options():
    """Test TranscriptionConfig with all speaker options fields."""
    speaker_options = aai.SpeakerOptions(
        min_speakers_expected=2,
        max_speakers_expected=5,
        use_two_stage_clustering=False,
        short_file_diarization_method="conservative",
        long_file_diarization_method="experimental",
    )

    config = aai.TranscriptionConfig(
        speaker_labels=True,
        speaker_options=speaker_options,
    )

    assert config.speaker_options.min_speakers_expected == 2
    assert config.speaker_options.max_speakers_expected == 5
    assert config.speaker_options.use_two_stage_clustering is False
    assert config.speaker_options.short_file_diarization_method == "conservative"
    assert config.speaker_options.long_file_diarization_method == "experimental"


def test_speaker_options_include_speaker_confidence():
    """Test that SpeakerOptions accepts include_speaker_confidence."""
    assert aai.SpeakerOptions().include_speaker_confidence is None

    speaker_options = aai.SpeakerOptions(include_speaker_confidence=True)
    assert speaker_options.include_speaker_confidence is True


@pytest.mark.parametrize(
    "speaker_options",
    [
        aai.SpeakerOptions(include_speaker_confidence=True),
        {"include_speaker_confidence": True},
    ],
    ids=["model", "dict"],
)
def test_include_speaker_confidence_in_request(httpx_mock: HTTPXMock, speaker_options):
    """
    Tests that `include_speaker_confidence` reaches the request body, whether
    the options are given as a `SpeakerOptions` or as a dict.
    """
    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            speaker_labels=True,
            speaker_options=speaker_options,
        ),
    )

    assert request_body.get("speaker_labels") is True
    assert request_body.get("speaker_options") == {"include_speaker_confidence": True}


def test_speaker_confidence_surfaces_on_words_and_utterances(httpx_mock: HTTPXMock):
    """
    Tests that the `speaker_confidence` the API returns per word and per
    utterance is readable on the transcript, and is `None` where it is absent.
    """
    word = {"text": "hello", "start": 0, "end": 500, "confidence": 0.99, "speaker": "A"}
    mock_response = {
        **factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )(),
        "words": [{**word, "speaker_confidence": 0.97}, word],
        "utterances": [
            {
                **word,
                "speaker_confidence": 0.91,
                "words": [{**word, "speaker_confidence": 0.97}],
            }
        ],
    }

    _, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=mock_response,
        config=aai.TranscriptionConfig(
            speaker_labels=True,
            speaker_options=aai.SpeakerOptions(include_speaker_confidence=True),
        ),
    )

    assert transcript.words[0].speaker_confidence == 0.97
    assert transcript.words[1].speaker_confidence is None
    assert transcript.utterances[0].speaker_confidence == 0.91
    assert transcript.utterances[0].words[0].speaker_confidence == 0.97
    assert transcript.json_response["words"][0]["speaker_confidence"] == 0.97
