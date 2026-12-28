from pytest_httpx import HTTPXMock

import assemblyai as aai
import tests.unit.unit_test_utils as unit_test_utils
from tests.unit import factories

aai.settings.api_key = "test"


def test_transcript_language_detection_results(httpx_mock: HTTPXMock):
    response = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()
    response.update(
        language_detection=True,
        confidence=0.96,
        language_confidence=0.88,
        language_detection_results={
            "code_switching_languages": [
                {"language_code": "en", "confidence": 0.83},
                {"language_code": "hi", "confidence": 0.67},
            ]
        },
    )
    config = aai.TranscriptionConfig(
        language_detection=True,
        language_detection_options=aai.LanguageDetectionOptions(code_switching=True),
    )
    request, transcript = unit_test_utils.submit_mock_transcription_request(
        httpx_mock, mock_response=response, config=config
    )

    assert request["language_detection"] is True
    assert request["language_detection_options"]["code_switching"] is True
    languages = transcript.language_detection_results.code_switching_languages
    assert [(lang.language_code, lang.confidence) for lang in languages] == [
        ("en", 0.83),
        ("hi", 0.67),
    ]
    assert transcript.language_confidence == 0.88
    assert transcript.confidence == 0.96


def test_language_detection_options_creation():
    """Test that LanguageDetectionOptions can be created with valid parameters."""
    options = aai.LanguageDetectionOptions(
        expected_languages=["en", "es", "fr"], fallback_language="en"
    )
    assert options.expected_languages == ["en", "es", "fr"]
    assert options.fallback_language == "en"


def test_language_detection_options_expected_languages_only():
    """Test that LanguageDetectionOptions can be created with only expected_languages."""
    options = aai.LanguageDetectionOptions(expected_languages=["en", "de"])
    assert options.expected_languages == ["en", "de"]
    assert options.fallback_language is None


def test_language_detection_options_fallback_language_only():
    """Test that LanguageDetectionOptions can be created with only fallback_language."""
    options = aai.LanguageDetectionOptions(fallback_language="es")
    assert options.expected_languages is None
    assert options.fallback_language == "es"


def test_language_detection_options_empty():
    """Test that LanguageDetectionOptions can be created with no parameters."""
    options = aai.LanguageDetectionOptions()
    assert options.expected_languages is None
    assert options.fallback_language is None


def test_transcription_config_with_language_detection_options():
    """Test that TranscriptionConfig accepts language_detection_options parameter."""
    options = aai.LanguageDetectionOptions(
        expected_languages=["en", "fr"], fallback_language="en"
    )

    config = aai.TranscriptionConfig(
        language_detection=True, language_detection_options=options
    )

    assert config.language_detection is True
    assert config.language_detection_options == options
    assert config.language_detection_options.expected_languages == ["en", "fr"]
    assert config.language_detection_options.fallback_language == "en"


def test_language_detection_options_property_getter():
    """Test the language_detection_options property getter."""
    options = aai.LanguageDetectionOptions(
        expected_languages=["ja", "ko"], fallback_language="ja"
    )

    config = aai.TranscriptionConfig()
    config.language_detection_options = options

    assert config.language_detection_options == options
    assert config.language_detection_options.expected_languages == ["ja", "ko"]
    assert config.language_detection_options.fallback_language == "ja"


def test_language_detection_options_property_setter():
    """Test the language_detection_options property setter."""
    config = aai.TranscriptionConfig()

    options = aai.LanguageDetectionOptions(
        expected_languages=["zh", "zh_cn"], fallback_language="zh"
    )
    config.language_detection_options = options

    assert config.language_detection_options == options


def test_language_detection_options_property_setter_none():
    """Test setting language_detection_options to None."""
    options = aai.LanguageDetectionOptions(fallback_language="en")
    config = aai.TranscriptionConfig(language_detection_options=options)

    # Verify it was set
    assert config.language_detection_options == options

    # Now set to None
    config.language_detection_options = None
    assert config.language_detection_options is None


def test_language_detection_options_in_raw_config():
    """Test that language_detection_options is properly set in the raw config."""
    options = aai.LanguageDetectionOptions(
        expected_languages=["en", "es"], fallback_language="en"
    )

    config = aai.TranscriptionConfig(language_detection_options=options)

    assert config.raw.language_detection_options == options


def test_set_language_detection():
    """Test the set_language_detection method."""
    config = aai.TranscriptionConfig().set_language_detection(
        confidence_threshold=0.8,
        expected_languages=["en", "fr"],
        fallback_language="en",
    )

    assert config.language_detection is True
    assert config.language_confidence_threshold == 0.8
    assert config.language_detection_options.expected_languages == ["en", "fr"]
    assert config.language_detection_options.fallback_language == "en"


def test_set_language_detection_disable():
    """Test disabling language detection clears all related options."""
    config = aai.TranscriptionConfig().set_language_detection(
        expected_languages=["en", "es"], fallback_language="en"
    )

    # Verify it was set
    assert config.language_detection is True
    assert config.language_detection_options is not None

    # Now disable
    config.set_language_detection(enable=False)

    assert config.language_detection is None
    assert config.language_confidence_threshold is None
    assert config.language_detection_options is None


def test_language_detection_options_with_on_low_language_confidence():
    """Test that LanguageDetectionOptions accepts on_low_language_confidence parameter."""
    options = aai.LanguageDetectionOptions(
        expected_languages=["en", "es"],
        fallback_language="en",
        on_low_language_confidence="fallback",
    )
    assert options.expected_languages == ["en", "es"]
    assert options.fallback_language == "en"
    assert options.on_low_language_confidence == "fallback"


def test_language_detection_options_on_low_confidence_only():
    """Test that LanguageDetectionOptions can be created with only on_low_language_confidence."""
    options = aai.LanguageDetectionOptions(on_low_language_confidence="error")
    assert options.expected_languages is None
    assert options.fallback_language is None
    assert options.on_low_language_confidence == "error"


def test_set_language_detection_with_on_low_confidence():
    """Test the set_language_detection method with on_low_language_confidence."""
    config = aai.TranscriptionConfig().set_language_detection(
        confidence_threshold=0.8,
        expected_languages=["en", "fr"],
        fallback_language="en",
        on_low_language_confidence="fallback",
    )

    assert config.language_detection is True
    assert config.language_confidence_threshold == 0.8
    assert config.language_detection_options.expected_languages == ["en", "fr"]
    assert config.language_detection_options.fallback_language == "en"
    assert config.language_detection_options.on_low_language_confidence == "fallback"


def test_set_language_detection_on_low_confidence_only():
    """Test set_language_detection with only on_low_language_confidence parameter."""
    config = aai.TranscriptionConfig().set_language_detection(
        on_low_language_confidence="error"
    )

    assert config.language_detection is True
    assert config.language_detection_options is not None
    assert config.language_detection_options.on_low_language_confidence == "error"


def test_transcription_config_with_on_low_confidence_in_options():
    """Test that TranscriptionConfig properly handles on_low_language_confidence in options."""
    options = aai.LanguageDetectionOptions(
        fallback_language="en", on_low_language_confidence="fallback"
    )

    config = aai.TranscriptionConfig(
        language_detection=True,
        language_confidence_threshold=0.9,
        language_detection_options=options,
    )

    assert config.language_detection is True
    assert config.language_confidence_threshold == 0.9
    assert config.language_detection_options.fallback_language == "en"
    assert config.language_detection_options.on_low_language_confidence == "fallback"


def test_language_detection_options_localization():
    """Test that localization is accepted and serialized into the raw request body."""
    options = aai.LanguageDetectionOptions(localization=["en_au"])

    config = aai.TranscriptionConfig(
        language_detection=True, language_detection_options=options
    )

    assert config.language_detection_options.localization == ["en_au"]
    assert config.raw.dict(exclude_none=True)["language_detection_options"][
        "localization"
    ] == ["en_au"]


def test_set_language_detection_localization_only():
    """Test set_language_detection with only the localization parameter."""
    config = aai.TranscriptionConfig().set_language_detection(localization=["en_uk"])

    assert config.language_detection is True
    assert config.language_detection_options is not None
    assert config.language_detection_options.localization == ["en_uk"]
    assert config.language_detection_options.expected_languages is None
    assert config.language_detection_options.fallback_language is None
    assert config.language_detection_options.on_low_language_confidence is None


def test_set_language_detection_localization_with_other_options():
    """Test set_language_detection with localization alongside the other options."""
    config = aai.TranscriptionConfig().set_language_detection(
        expected_languages=["en"],
        fallback_language="en",
        localization=["en_au"],
    )

    assert config.language_detection is True
    assert config.language_detection_options.expected_languages == ["en"]
    assert config.language_detection_options.fallback_language == "en"
    assert config.language_detection_options.localization == ["en_au"]


def test_localization_default_none():
    """Test that localization defaults to None and is omitted from the request body."""
    options = aai.LanguageDetectionOptions()

    assert options.localization is None
    assert "localization" not in options.dict(exclude_none=True)


def test_language_detection_options_with_on_no_speech_detected():
    """Test that LanguageDetectionOptions accepts on_no_speech_detected."""
    assert aai.LanguageDetectionOptions().on_no_speech_detected is None

    options = aai.LanguageDetectionOptions(
        fallback_language="en",
        on_no_speech_detected="fallback",
    )

    assert options.fallback_language == "en"
    assert options.on_no_speech_detected == "fallback"


def test_set_language_detection_with_on_no_speech_detected():
    """Test the set_language_detection method with on_no_speech_detected."""
    config = aai.TranscriptionConfig().set_language_detection(
        fallback_language="en",
        on_no_speech_detected="fallback",
    )

    assert config.language_detection is True
    assert config.language_detection_options.fallback_language == "en"
    assert config.language_detection_options.on_no_speech_detected == "fallback"


def test_set_language_detection_on_no_speech_detected_only():
    """Test set_language_detection with only the on_no_speech_detected parameter."""
    config = aai.TranscriptionConfig().set_language_detection(
        on_no_speech_detected="error"
    )

    assert config.language_detection is True
    assert config.language_detection_options is not None
    assert config.language_detection_options.on_no_speech_detected == "error"


def test_on_no_speech_detected_in_request(httpx_mock: HTTPXMock):
    """
    Tests that `on_no_speech_detected` reaches the request body, so audio with
    no speech completes with the fallback language as the caller asked.
    """
    request_body, _ = unit_test_utils.submit_mock_transcription_request(
        httpx_mock,
        mock_response=factories.generate_dict_factory(
            factories.TranscriptCompletedResponseFactory
        )(),
        config=aai.TranscriptionConfig(
            language_detection=True,
            language_detection_options={
                "fallback_language": "en",
                "on_no_speech_detected": "fallback",
            },
        ),
    )

    assert request_body.get("language_detection") is True
    assert request_body.get("language_detection_options") == {
        "fallback_language": "en",
        "on_no_speech_detected": "fallback",
    }
