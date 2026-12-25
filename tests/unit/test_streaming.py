import json
import logging
import threading
import time
from types import SimpleNamespace
from typing import Optional
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from pytest_httpx import HTTPXMock
from pytest_mock import MockFixture
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.frames import Close

from assemblyai.streaming.v3 import (
    BeginEvent,
    Encoding,
    NoiseSuppressionModel,
    SpeakerRevisionEvent,
    SpeechModel,
    SpeechStartedEvent,
    StreamingClient,
    StreamingClientOptions,
    StreamingDomain,
    StreamingEvents,
    StreamingMode,
    StreamingParameters,
    StreamingPiiPolicy,
    StreamingPiiSubstitution,
    StreamingSessionParameters,
    TurnEvent,
    Word,
)
from assemblyai.streaming.v3._base import _build_uri, _dump_model_json
from assemblyai.streaming.v3.models import (
    ErrorEvent,
    HeartbeatEvent,
    KeepAlive,
    LLMGatewayConfig,
    SilenceEvent,
    TerminateSession,
    TerminationEvent,
    UpdateConfiguration,
)


def _disable_rw_threads(mocker: MockFixture):
    """
    Disable the read and write threads for the WebSocket.
    """

    mocker.patch("threading.Thread.start", return_value=None)


def test_client_connect(mocker: MockFixture):
    actual_url = None
    actual_additional_headers = None
    actual_open_timeout = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url, actual_additional_headers, actual_open_timeout
        actual_url = url
        actual_additional_headers = additional_headers
        actual_open_timeout = open_timeout

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
    )
    client.connect(params)

    expected_headers = {
        "sample_rate": params.sample_rate,
        "speech_model": str(params.speech_model),
    }

    assert actual_url == f"wss://api.example.com/v3/ws?{urlencode(expected_headers)}"
    assert actual_additional_headers["Authorization"] == "test"
    assert actual_additional_headers["AssemblyAI-Version"] == "2025-05-12"
    assert "AssemblyAI/1.0" in actual_additional_headers["User-Agent"]

    assert actual_open_timeout == 1.0


def test_client_connect_with_token(mocker: MockFixture):
    actual_url = None
    actual_additional_headers = None
    actual_open_timeout = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url, actual_additional_headers, actual_open_timeout
        actual_url = url
        actual_additional_headers = additional_headers
        actual_open_timeout = open_timeout

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(token="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
    )
    client.connect(params)

    expected_headers = {
        "sample_rate": params.sample_rate,
        "speech_model": str(params.speech_model),
    }

    assert actual_url == f"wss://api.example.com/v3/ws?{urlencode(expected_headers)}"
    assert actual_additional_headers["Authorization"] == "test"
    assert actual_additional_headers["AssemblyAI-Version"] == "2025-05-12"
    assert "AssemblyAI/1.0" in actual_additional_headers["User-Agent"]

    assert actual_open_timeout == 1.0


def test_client_connect_all_parameters(mocker: MockFixture):
    actual_url = None
    actual_additional_headers = None
    actual_open_timeout = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url, actual_additional_headers, actual_open_timeout
        actual_url = url
        actual_additional_headers = additional_headers
        actual_open_timeout = open_timeout

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        end_of_turn_confidence_threshold=0.5,
        min_end_of_turn_silence_when_confident=2000,
        max_turn_silence=3000,
    )

    client.connect(params)

    expected_headers = {
        "end_of_turn_confidence_threshold": params.end_of_turn_confidence_threshold,
        "max_turn_silence": params.max_turn_silence,
        "sample_rate": params.sample_rate,
        "speech_model": str(params.speech_model),
        "min_turn_silence": params.min_end_of_turn_silence_when_confident,
    }

    assert actual_url == f"wss://api.example.com/v3/ws?{urlencode(expected_headers)}"

    assert actual_additional_headers["Authorization"] == "test"
    assert actual_additional_headers["AssemblyAI-Version"] == "2025-05-12"
    assert "AssemblyAI/1.0" in actual_additional_headers["User-Agent"]

    assert actual_open_timeout == 1.0


def test_client_connect_with_redact_pii(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        include_partial_turns=False,
        redact_pii=True,
        redact_pii_policies=[
            StreamingPiiPolicy.email_address,
            StreamingPiiPolicy.phone_number,
        ],
        redact_pii_sub=StreamingPiiSubstitution.entity_name,
    )
    client.connect(params)

    assert "include_partial_turns=False" in actual_url
    assert "redact_pii=True" in actual_url
    assert "redact_pii_sub=entity_name" in actual_url
    assert "redact_pii_policies=" in actual_url
    assert "email_address" in actual_url
    assert "phone_number" in actual_url


def test_client_connect_with_granular_location_pii_policies(mocker: MockFixture):
    # Given: client + granular location PII policies
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        redact_pii=True,
        redact_pii_policies=[
            StreamingPiiPolicy.location_address,
            StreamingPiiPolicy.location_address_street,
            StreamingPiiPolicy.location_city,
            StreamingPiiPolicy.location_coordinate,
            StreamingPiiPolicy.location_country,
            StreamingPiiPolicy.location_state,
            StreamingPiiPolicy.location_zip,
        ],
    )
    client.connect(params)

    assert "redact_pii=True" in actual_url
    assert "location_address" in actual_url
    assert "location_address_street" in actual_url
    assert "location_city" in actual_url
    assert "location_coordinate" in actual_url
    assert "location_country" in actual_url
    assert "location_state" in actual_url
    assert "location_zip" in actual_url


def test_streaming_pii_policy_matches_entity_type():
    from assemblyai.types import EntityType

    assert set(e.value for e in EntityType) == set(p.value for p in StreamingPiiPolicy)


def test_client_connect_with_extended_pii_policies(mocker: MockFixture):
    # Given: client + extended entity PII policies
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        redact_pii=True,
        redact_pii_policies=[
            StreamingPiiPolicy.corporate_action,
            StreamingPiiPolicy.day,
            StreamingPiiPolicy.effect,
            StreamingPiiPolicy.financial_metric,
            StreamingPiiPolicy.medical_code,
            StreamingPiiPolicy.month,
            StreamingPiiPolicy.organization_id,
            StreamingPiiPolicy.product,
            StreamingPiiPolicy.project,
            StreamingPiiPolicy.trend,
            StreamingPiiPolicy.year,
        ],
    )
    client.connect(params)

    assert "redact_pii=True" in actual_url
    assert "corporate_action" in actual_url
    assert "day" in actual_url
    assert "effect" in actual_url
    assert "financial_metric" in actual_url
    assert "medical_code" in actual_url
    assert "month" in actual_url
    assert "organization_id" in actual_url
    assert "product" in actual_url
    assert "project" in actual_url
    assert "trend" in actual_url
    assert "year" in actual_url


def test_client_connect_with_voice_focus(mocker: MockFixture):
    # Given: client + voice_focus parameters
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        voice_focus=NoiseSuppressionModel.near_field,
        voice_focus_threshold=0.5,
    )

    # When: connect
    client.connect(params)

    # Then: new wire keys are sent; old keys never appear
    assert "voice_focus=near-field" in actual_url
    assert "voice_focus_threshold=0.5" in actual_url
    assert "noise_suppression_model" not in actual_url
    assert "noise_suppression_threshold" not in actual_url


def test_client_connect_with_mode(mocker: MockFixture):
    # Given: client + mode parameter
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.u3_rt_pro,
        mode=StreamingMode.max_accuracy,
    )

    # When: connect
    client.connect(params)

    # Then: the mode wire param is present with its underscore value
    assert "mode=max_accuracy" in actual_url


def test_client_connect_with_manual_mode(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.assemblyai_stt_3_7_realtime_agent,
        mode=StreamingMode.manual,
    )

    client.connect(params)

    assert "mode=manual" in actual_url


def test_client_connect_with_language_code(mocker: MockFixture):
    # Given: client + language_code parameter
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.u3_rt_pro,
        language_code="es",
    )

    # When: connect
    client.connect(params)

    # Then: the language_code wire param is forwarded
    assert "language_code=es" in actual_url


def test_client_connect_with_language_codes(mocker: MockFixture):
    # Given: client + language_codes parameter
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_3_5_pro,
        language_codes=["en", "es"],
    )

    # When: connect
    client.connect(params)

    # Then: the language_codes wire param is forwarded as a JSON-encoded list
    assert "language_codes=%5B%22en%22%2C+%22es%22%5D" in actual_url


def test_client_connect_with_language_code_logs_deprecation_warning(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    # Given: client + the deprecated language_code parameter
    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        pass

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_3_5_pro,
        language_code="es",
    )

    # When: connect
    with caplog.at_level(logging.WARNING):
        client.connect(params)

    # Then: a deprecation warning points callers to language_codes
    assert any(
        "language_code" in r.message
        and "deprecated" in r.message
        and "language_codes" in r.message
        for r in caplog.records
    )


@pytest.mark.parametrize("encoding", [Encoding.opus, Encoding.ogg_opus])
def test_client_connect_with_opus_encodings(mocker: MockFixture, encoding: Encoding):
    # Given: client + one of the new Opus encodings
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_3_5_pro,
        encoding=encoding,
    )

    # When: connect
    client.connect(params)

    # Then: the encoding wire param is forwarded
    assert f"encoding={encoding.value}" in actual_url


@pytest.mark.parametrize("encoding", [Encoding.opus, Encoding.ogg_opus])
def test_client_connect_opus_without_sample_rate(
    mocker: MockFixture, encoding: Encoding
):
    # Given: client + an Opus encoding and no sample_rate (the Opus stream is
    # self-describing, so the parameter may be omitted)
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        speech_model=SpeechModel.universal_3_5_pro,
        encoding=encoding,
    )

    # When: connect
    client.connect(params)

    # Then: the encoding is forwarded and sample_rate is absent from the URL
    assert f"encoding={encoding.value}" in actual_url
    assert "sample_rate" not in actual_url


@pytest.mark.parametrize("encoding", [None, Encoding.pcm_s16le, Encoding.pcm_mulaw])
def test_sample_rate_required_for_non_opus_encodings(encoding: Optional[Encoding]):
    # Given/When: constructing parameters without sample_rate for a PCM (or
    # unset) encoding
    # Then: validation rejects it
    with pytest.raises(ValueError, match="sample_rate is required"):
        StreamingParameters(
            speech_model=SpeechModel.universal_3_5_pro,
            encoding=encoding,
        )


def test_noise_suppression_deprecated_alias_migrates_to_voice_focus(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    # Given: a client passing the legacy noise_suppression_* fields
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        noise_suppression_model=NoiseSuppressionModel.far_field,
        noise_suppression_threshold=0.7,
    )

    # When: connect
    with caplog.at_level(logging.WARNING):
        client.connect(params)

    # Then: legacy values migrate to voice_focus_* on the wire and a deprecation
    # warning is logged for each migrated field
    assert "voice_focus=far-field" in actual_url
    assert "voice_focus_threshold=0.7" in actual_url
    assert "noise_suppression_model" not in actual_url
    assert "noise_suppression_threshold" not in actual_url
    assert any(
        "noise_suppression_model" in r.message and "deprecated" in r.message
        for r in caplog.records
    )
    assert any(
        "noise_suppression_threshold" in r.message and "deprecated" in r.message
        for r in caplog.records
    )


def test_voice_focus_conflict_prefers_new_name(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    # Given: both legacy and new fields are set
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        voice_focus=NoiseSuppressionModel.near_field,
        voice_focus_threshold=0.4,
        noise_suppression_model=NoiseSuppressionModel.far_field,
        noise_suppression_threshold=0.9,
    )

    # When: connect
    with caplog.at_level(logging.WARNING):
        client.connect(params)

    # Then: voice_focus wins; conflict warning logged for each field
    assert "voice_focus=near-field" in actual_url
    assert "voice_focus_threshold=0.4" in actual_url
    assert "noise_suppression_model" not in actual_url
    assert "noise_suppression_threshold" not in actual_url
    assert any(
        "Both `noise_suppression_model` and `voice_focus` are set" in r.message
        for r in caplog.records
    )
    assert any(
        "Both `noise_suppression_threshold` and `voice_focus_threshold` are set"
        in r.message
        for r in caplog.records
    )


def test_api_host_accepts_ws_scheme(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="ws://127.0.0.1:8080")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
    )
    client.connect(params)

    assert actual_url.startswith("ws://127.0.0.1:8080/v3/ws?")
    assert "wss://ws://" not in actual_url


def test_api_host_defaults_to_wss_when_scheme_missing(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
    )
    client.connect(params)

    assert actual_url.startswith("wss://api.example.com/v3/ws?")


@pytest.mark.parametrize(
    "api_host, expected_url",
    [
        ("api.example.com", "https://api.example.com/v3/token?expires_in_seconds=60"),
        (
            "wss://api.example.com",
            "https://api.example.com/v3/token?expires_in_seconds=60",
        ),
        ("ws://127.0.0.1:8080", "http://127.0.0.1:8080/v3/token?expires_in_seconds=60"),
    ],
)
def test_create_temporary_token_derives_http_scheme_from_api_host(
    httpx_mock: HTTPXMock, api_host: str, expected_url: str
):
    httpx_mock.add_response(json={"token": "tmp-tok"})
    client = StreamingClient(StreamingClientOptions(api_key="test", api_host=api_host))

    assert client.create_temporary_token(expires_in_seconds=60) == "tmp-tok"
    assert str(httpx_mock.get_request().url) == expected_url


def test_deprecated_min_turn_silence_is_normalized(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        min_end_of_turn_silence_when_confident=200,
    )
    client.connect(params)

    assert "min_turn_silence=200" in actual_url
    assert "min_end_of_turn_silence_when_confident" not in actual_url


def test_min_turn_silence_conflict_prefers_new_name(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        min_end_of_turn_silence_when_confident=200,
        min_turn_silence=500,
    )
    client.connect(params)

    assert "min_turn_silence=500" in actual_url
    assert "min_turn_silence=200" not in actual_url
    assert "min_end_of_turn_silence_when_confident" not in actual_url


def test_client_send_audio(mocker: MockFixture):
    actual_url = None
    actual_additional_headers = None
    actual_open_timeout = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url, actual_additional_headers, actual_open_timeout
        actual_url = url
        actual_additional_headers = additional_headers
        actual_open_timeout = open_timeout

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
    )
    client.connect(params)
    client.stream(b"test audio data")

    assert client._write_queue.qsize() == 1
    assert isinstance(client._write_queue.get(timeout=1), bytes)


def test_client_keep_alive_enqueues_keep_alive_message(mocker: MockFixture):
    # Given: a connected client with read/write threads disabled
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=None,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.connect(
        StreamingParameters(
            sample_rate=16000,
            speech_model=SpeechModel.universal_streaming_english,
        )
    )

    # When: keep_alive is called
    client.keep_alive()

    # Then: a KeepAlive message is enqueued for the write thread
    assert client._write_queue.qsize() == 1
    message = client._write_queue.get(timeout=1)
    assert isinstance(message, KeepAlive)
    assert message.type == "KeepAlive"


def test_client_connect_with_webhook(mocker: MockFixture):
    actual_url = None
    actual_additional_headers = None
    actual_open_timeout = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url, actual_additional_headers, actual_open_timeout
        actual_url = url
        actual_additional_headers = additional_headers
        actual_open_timeout = open_timeout

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        webhook_url="https://example.com/webhook",
        webhook_auth_header_name="X-Webhook-Secret",
        webhook_auth_header_value="my-secret",
    )

    client.connect(params)

    expected_params = {
        "sample_rate": params.sample_rate,
        "speech_model": str(params.speech_model),
        "webhook_url": params.webhook_url,
        "webhook_auth_header_name": params.webhook_auth_header_name,
        "webhook_auth_header_value": params.webhook_auth_header_value,
    }

    assert actual_url == f"wss://api.example.com/v3/ws?{urlencode(expected_params)}"
    assert actual_additional_headers["Authorization"] == "test"
    assert actual_open_timeout == 1.0


def test_client_connect_with_u3_pro_and_prompt(mocker: MockFixture):
    actual_url = None
    actual_additional_headers = None
    actual_open_timeout = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url, actual_additional_headers, actual_open_timeout
        actual_url = url
        actual_additional_headers = additional_headers
        actual_open_timeout = open_timeout

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=8000,
        speech_model=SpeechModel.u3_pro,
        min_end_of_turn_silence_when_confident=200,
        prompt="Transcribe this audio with beautiful punctuation and formatting.",
        agent_context="What is your account number?",
        keyterms_prompt=["yes", "no", "okay"],
    )

    client.connect(params)

    # The expected URL should contain all the parameters
    assert "sample_rate=8000" in actual_url
    assert "speech_model=u3-pro" in actual_url
    assert "min_turn_silence=200" in actual_url
    assert "min_end_of_turn_silence_when_confident" not in actual_url
    assert "prompt=Transcribe" in actual_url
    assert "agent_context=What" in actual_url
    assert "keyterms_prompt=" in actual_url  # keyterms_prompt is JSON-encoded

    assert actual_additional_headers["Authorization"] == "test"
    assert actual_additional_headers["AssemblyAI-Version"] == "2025-05-12"
    assert "AssemblyAI/1.0" in actual_additional_headers["User-Agent"]

    assert actual_open_timeout == 1.0


def test_client_connect_with_speaker_labels(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        speaker_labels=True,
        max_speakers=3,
    )

    client.connect(params)

    assert "speaker_labels=True" in actual_url
    assert "max_speakers=3" in actual_url


def test_client_connect_with_speaker_labels_revision_interval(mocker: MockFixture):
    # Given: speaker_labels plus a mid-stream revision cadence
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    # When: connecting
    client.connect(
        StreamingParameters(
            sample_rate=16000,
            speech_model=SpeechModel.universal_streaming_english,
            speaker_labels=True,
            speaker_labels_revision_interval_ms=120_000,
        )
    )

    # Then: the GA (un-prefixed) query param carries the value verbatim
    assert "speaker_labels=True" in actual_url
    assert "speaker_labels_revision_interval_ms=120000" in actual_url
    assert "_speaker_labels_revision_interval_ms" not in actual_url


def test_build_uri_keeps_explicit_zero_revision_interval():
    # Given: the interval explicitly set to 0 (end-of-stream revision only)
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        speaker_labels=True,
        speaker_labels_revision_interval_ms=0,
    )

    # When: the connection URI is built
    uri = _build_uri("api.example.com", params)

    # Then: 0 is sent, not dropped like an unset value
    assert "speaker_labels_revision_interval_ms=0" in uri


def test_build_uri_omits_unset_revision_interval():
    # Given: speaker_labels without a revision interval
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        speaker_labels=True,
    )

    # When: the connection URI is built
    uri = _build_uri("api.example.com", params)

    # Then: the param is absent so the server default applies
    assert "speaker_labels_revision_interval_ms" not in uri


def test_build_uri_with_resumable():
    # Given: a speaker_labels session whose speaker state should be kept
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        speaker_labels=True,
        resumable=True,
    )

    # When: the connection URI is built
    uri = _build_uri("api.example.com", params)

    # Then: resumable is sent and resume_id is not
    assert "resumable=True" in uri
    assert "resume_id" not in uri


def test_build_uri_with_resume_id():
    # Given: a session resuming an earlier one
    session_id = "4f1c2b8e-6a3d-4e7f-9b0a-1c2d3e4f5a6b"
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        speaker_labels=True,
        resume_id=session_id,
    )

    # When: the connection URI is built
    uri = _build_uri("api.example.com", params)

    # Then: the id is sent verbatim
    assert f"resume_id={session_id}" in uri
    assert "resumable" not in uri


def test_build_uri_omits_unset_resume_params():
    # Given: speaker_labels without resumable or resume_id
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        speaker_labels=True,
    )

    # When: the connection URI is built
    uri = _build_uri("api.example.com", params)

    # Then: neither param is sent
    assert "resumable" not in uri
    assert "resume_id" not in uri


def test_negative_revision_interval_is_rejected():
    # Given/When: a negative cadence, which the server also rejects at connect
    # Then: the SDK refuses it before a connection is attempted
    with pytest.raises(ValueError, match="speaker_labels_revision_interval_ms"):
        StreamingParameters(
            sample_rate=16000,
            speech_model=SpeechModel.universal_streaming_english,
            speaker_labels=True,
            speaker_labels_revision_interval_ms=-1,
        )


def test_large_revision_interval_is_not_clamped_client_side():
    # Given: a cadence above the server's 300_000 default, which the server
    # honors rather than clamps
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        speaker_labels=True,
        speaker_labels_revision_interval_ms=600_000,
    )

    # When/Then: the SDK forwards it unchanged
    assert "speaker_labels_revision_interval_ms=600000" in _build_uri(
        "api.example.com", params
    )


def test_client_connect_with_continuous_partials(mocker: MockFixture):
    # Given: client + continuous_partials=True (U3-Pro steady-partials mode)
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.u3_rt_pro,
        continuous_partials=True,
    )

    # When: connect
    client.connect(params)

    # Then: parameter reaches the URL
    assert "continuous_partials=True" in actual_url


def test_client_connect_with_interruption_delay(mocker: MockFixture):
    # Given: client + interruption_delay=500 (U3-Pro early-partial override)
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.u3_rt_pro,
        interruption_delay=500,
    )

    # When: connect
    client.connect(params)

    # Then: parameter reaches the URL
    assert "interruption_delay=500" in actual_url


def test_client_connect_with_turn_left_pad_ms(mocker: MockFixture):
    # Given: client + turn_left_pad_ms=1024 (U3-Pro left-pad window override)
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.u3_rt_pro,
        turn_left_pad_ms=1024,
    )

    # When: connect
    client.connect(params)

    # Then: parameter reaches the URL
    assert "turn_left_pad_ms=1024" in actual_url


def test_customer_support_audio_capture_warns_when_enabled(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    # Given: client + customer_support_audio_capture=True
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        customer_support_audio_capture=True,
    )

    # When: connect
    with caplog.at_level(logging.WARNING):
        client.connect(params)

    # Then: parameter reaches the URL and a warning is logged
    assert "customer_support_audio_capture=True" in actual_url
    assert any(
        "session audio" in r.message and "support" in r.message for r in caplog.records
    )


def test_customer_support_audio_capture_no_warning_when_disabled(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    # Given: client without customer_support_audio_capture
    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        pass

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
    )

    # When: connect
    with caplog.at_level(logging.WARNING):
        client.connect(params)

    # Then: no support-audio warning is logged
    assert not any(
        "session audio" in r.message and "support" in r.message for r in caplog.records
    )


def test_client_connect_with_whisper_rt(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.whisper_rt,
    )

    client.connect(params)

    assert "speech_model=whisper-rt" in actual_url


def test_client_connect_with_universal_3_5_pro(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_3_5_pro,
    )

    client.connect(params)

    assert "speech_model=universal-3-5-pro" in actual_url


def test_client_connect_with_universal_3_6(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_3_6,
    )

    client.connect(params)

    assert "speech_model=universal-3-6" in actual_url


def test_client_connect_with_universal_3_6_pro(mocker: MockFixture):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_3_6_pro,
    )

    client.connect(params)

    assert "speech_model=universal-3-6-pro" in actual_url


@pytest.mark.parametrize(
    "speech_model",
    [
        SpeechModel.assemblyai_stt_3_7_realtime,
        SpeechModel.assemblyai_stt_3_7_realtime_agent,
    ],
)
def test_client_connect_with_assemblyai_stt_3_7_realtime(
    mocker: MockFixture, speech_model: SpeechModel
):
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )

    _disable_rw_threads(mocker)

    options = StreamingClientOptions(api_key="test", api_host="api.example.com")
    client = StreamingClient(options)

    params = StreamingParameters(sample_rate=16000, speech_model=speech_model)

    client.connect(params)

    assert f"speech_model={speech_model.value}&" in actual_url + "&"


def test_turn_event_with_speaker_label():
    data = {
        "type": "Turn",
        "turn_order": 1,
        "turn_is_formatted": True,
        "end_of_turn": False,
        "transcript": "Hello world",
        "end_of_turn_confidence": 0.85,
        "words": [],
        "speaker_label": "B",
    }
    event = TurnEvent.parse_obj(data)
    assert event.speaker_label == "B"


def test_turn_event_without_speaker_label():
    data = {
        "type": "Turn",
        "turn_order": 1,
        "turn_is_formatted": True,
        "end_of_turn": False,
        "transcript": "Hello world",
        "end_of_turn_confidence": 0.85,
        "words": [],
    }
    event = TurnEvent.parse_obj(data)
    assert event.speaker_label is None


def test_word_with_speaker_field():
    # Given: a Word payload that includes a per-word speaker label
    data = {
        "start": 100,
        "end": 250,
        "confidence": 0.92,
        "text": "hello",
        "word_is_final": True,
        "speaker": "A",
    }

    # When: parsed
    word = Word.parse_obj(data)

    # Then: the speaker label is preserved
    assert word.speaker == "A"


def test_word_without_speaker_field_defaults_to_none():
    # Given: a Word payload that omits the speaker label
    data = {
        "start": 100,
        "end": 250,
        "confidence": 0.92,
        "text": "hello",
        "word_is_final": True,
    }

    # When: parsed
    word = Word.parse_obj(data)

    # Then: speaker is optional → None
    assert word.speaker is None


def test_turn_event_with_word_speakers():
    # Given: a TurnEvent with two words carrying distinct per-word speaker labels
    data = {
        "type": "Turn",
        "turn_order": 1,
        "turn_is_formatted": True,
        "end_of_turn": True,
        "transcript": "Hello world",
        "end_of_turn_confidence": 0.85,
        "words": [
            {
                "start": 0,
                "end": 100,
                "confidence": 0.9,
                "text": "Hello",
                "word_is_final": True,
                "speaker": "A",
            },
            {
                "start": 110,
                "end": 200,
                "confidence": 0.9,
                "text": "world",
                "word_is_final": True,
                "speaker": "B",
            },
        ],
        "speaker_label": "A",
    }

    # When: parsed
    event = TurnEvent.parse_obj(data)

    # Then: each word's speaker is preserved
    assert [w.speaker for w in event.words] == ["A", "B"]


def test_speaker_revision_event_parses():
    # Given: a SpeakerRevision payload as emitted by the server — one message
    # per recluster resolve carrying a list of revised turns. Revision words
    # use the same Word schema as Turn (start/end/confidence/text/word_is_final/speaker).
    data = {
        "type": "SpeakerRevision",
        "revisions": [
            {
                "turn_order": 3,
                "speaker_label": "B",
                "words": [
                    {
                        "start": 1000,
                        "end": 1200,
                        "confidence": 0.9,
                        "text": "hello",
                        "word_is_final": True,
                        "speaker": "B",
                    },
                    {
                        "start": 1210,
                        "end": 1400,
                        "confidence": 0.88,
                        "text": "world",
                        "word_is_final": True,
                        "speaker": "A",
                    },
                ],
            },
            {
                "turn_order": 7,
                "speaker_label": "A",
                "words": [],
            },
        ],
    }

    # When: parsed
    event = SpeakerRevisionEvent.parse_obj(data)

    # Then: each revision carries the corrected per-word and turn-level speakers
    assert event.type == "SpeakerRevision"
    assert [r.turn_order for r in event.revisions] == [3, 7]
    assert event.revisions[0].speaker_label == "B"
    assert [w.speaker for w in event.revisions[0].words] == ["B", "A"]
    assert event.revisions[1].speaker_label == "A"
    assert event.revisions[1].words == []


def test_speaker_revision_event_dispatched_to_handler(mocker: MockFixture):
    # Given: a SpeakerRevision frame on the wire and a handler registered
    revision_json = json.dumps(
        {
            "type": "SpeakerRevision",
            "revisions": [
                {
                    "turn_order": 5,
                    "speaker_label": "A",
                    "words": [
                        {
                            "start": 500,
                            "end": 700,
                            "confidence": 0.95,
                            "text": "yes",
                            "word_is_final": True,
                            "speaker": "A",
                        },
                    ],
                },
            ],
        }
    )
    fake_ws = _FakeWebSocket(recv_script=[revision_json])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    received = []
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.SpeakerRevision, lambda _c, event: received.append(event))

    # When: the client reads the frame
    client.connect(_default_params())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not received:
        time.sleep(0.02)
    client.disconnect(terminate=False)

    # Then: the handler is invoked with a parsed SpeakerRevisionEvent
    assert len(received) == 1
    assert isinstance(received[0], SpeakerRevisionEvent)
    assert len(received[0].revisions) == 1
    assert received[0].revisions[0].turn_order == 5
    assert received[0].revisions[0].speaker_label == "A"
    assert [w.speaker for w in received[0].revisions[0].words] == ["A"]


def test_speech_model_optional():
    """Test that omitting speech_model is valid and excluded from the wire URI."""
    # Given: streaming parameters with no speech_model
    params = StreamingParameters(sample_rate=16000)

    # When: the params are constructed and serialized to a connection URI
    uri = _build_uri("wss://example.com/v3/ws", params)

    # Then: speech_model defaults to None and is not sent to the server
    assert params.speech_model is None
    assert "speech_model" not in uri


def test_speech_started_event():
    """Test SpeechStarted event parsing (u3-rt-pro only)"""
    data = {
        "type": "SpeechStarted",
        "timestamp": 1280,
    }
    event = SpeechStartedEvent.parse_obj(data)
    assert event.type == "SpeechStarted"
    assert event.timestamp == 1280


def test_begin_event_parses_configuration():
    # Given: a Begin message with the server's configuration object
    data = {
        "type": "Begin",
        "id": "abc",
        "expires_at": 1781207829,
        "configuration": {
            "model": "u3-rt-pro",
            "mode": "balanced",
            "api_version": "2025-05-12",
        },
    }

    # When: parsing the event model
    event = BeginEvent(**data)

    # Then: configuration fields are exposed instead of silently dropped
    assert event.configuration is not None
    assert event.configuration.model == "u3-rt-pro"
    assert event.configuration.mode == "balanced"
    assert event.configuration.api_version == "2025-05-12"


def test_begin_event_without_configuration():
    # Given: a Begin message without configuration (older server)
    event = BeginEvent(id="abc", expires_at=1781207829)

    # Then: configuration defaults to None
    assert event.configuration is None


@pytest.mark.parametrize("resumed", [True, False])
def test_begin_event_parses_resumed(resumed: bool):
    # Given: a Begin message for a session opened with resume_id
    event = BeginEvent(id="abc", expires_at=1781207829, resumed=resumed)

    # Then: resumed is exposed
    assert event.resumed is resumed


def test_begin_event_without_resumed():
    # Given: a Begin message for a session opened without resume_id
    event = BeginEvent(id="abc", expires_at=1781207829)

    # Then: resumed defaults to None
    assert event.resumed is None


def test_begin_event_tolerates_unknown_mode_and_null_fields():
    # Given: a Begin message with a mode value the SDK doesn't know yet and a
    # null mode variant (non-u3-pro models send mode: null)
    event = BeginEvent(
        id="abc",
        expires_at=1781207829,
        configuration={
            "model": "u9-rt",
            "mode": "warpspeed",
            "api_version": "2099-01-01",
        },
    )
    event_null = BeginEvent(
        id="abc",
        expires_at=1781207829,
        configuration={
            "model": "universal-streaming-english",
            "mode": None,
            "api_version": "2025-05-12",
        },
    )

    # Then: neither fails validation (a new server mode must not drop BeginEvent)
    assert event.configuration.mode == "warpspeed"
    assert event_null.configuration.mode is None


class _FakeWebSocket:
    """Programmable sync websocket stand-in for driving StreamingClient in tests."""

    def __init__(self, recv_script, send_raises=None, send_blocks_until=None):
        self._recv_script = list(recv_script)
        self._send_raises = send_raises
        # Optional Event the test can use to hold send() until a barrier point
        # (e.g. "release send only after the read thread has reached
        # _report_server_error"), making the read+write race deterministic.
        self._send_blocks_until = send_blocks_until
        self._recv_lock = threading.Lock()
        self.close_call_count = 0
        self.send_call_count = 0
        self.sent = []

    def recv(self, timeout=None):
        with self._recv_lock:
            if not self._recv_script:
                raise TimeoutError()
            item = self._recv_script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def send(self, data):
        self.send_call_count += 1
        if self._send_blocks_until is not None:
            self._send_blocks_until.wait(timeout=2.0)
        if self._send_raises is not None:
            raise self._send_raises
        self.sent.append(data)

    def close(self):
        self.close_call_count += 1


def _connect_and_wait(client, params, seed_chunks=None, timeout=2.0):
    # Prime the write queue BEFORE connect so the write thread's first get()
    # returns immediately. If we primed after connect, client.stream() can
    # short-circuit on _stop_event (set by a fast-firing close path) and the
    # write thread parks in get(timeout=1) for a full second, never reaching
    # send() — which means the read+write race the tests target never happens.
    if seed_chunks is not None:
        for chunk in seed_chunks:
            client._write_queue.put(chunk)
    client.connect(params)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        read_done = (
            not client._read_thread.is_alive()
            if client._read_thread.ident is not None
            else True
        )
        write_done = (
            not client._write_thread.is_alive()
            if client._write_thread.ident is not None
            else True
        )
        if read_done and write_done and client._stop_event.is_set():
            return
        time.sleep(0.02)


def _default_params():
    return StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
    )


def test_error_event_then_close_fires_only_once(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    # Given: server Error then close + a barrier that holds send() until the
    # read thread enters _report_server_error, guaranteeing a real read+write
    # race on the close (not just an artifact of recv_script ordering).
    caplog.set_level(logging.ERROR)
    error_json = json.dumps(
        {"type": "Error", "error": "Invalid API key", "error_code": 4001}
    )
    close_exc = ConnectionClosed(rcvd=Close(4001, "Not Authorized"), sent=None)
    send_gate = threading.Event()
    fake_ws = _FakeWebSocket(
        recv_script=[error_json, close_exc],
        send_raises=close_exc,
        send_blocks_until=send_gate,
    )
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    real_report_server_error = StreamingClient._report_server_error

    def report_server_error_then_release(self, error):
        send_gate.set()
        return real_report_server_error(self, error)

    mocker.patch.object(
        StreamingClient, "_report_server_error", report_server_error_then_release
    )
    received = []
    received_lock = threading.Lock()

    def on_error(self_, err):
        with received_lock:
            received.append(err)

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, on_error)

    # When: connect with a primed write queue so the write thread reaches send()
    # and parks on the barrier; the read thread races when it releases the gate.
    _connect_and_wait(
        client,
        _default_params(),
        seed_chunks=[b"\x00" * 320] * 50,
    )

    # Then: exactly one on_error with the rich server-error content. The
    # local websocket has been closed (by _report_server_error). Whether the
    # trailing close-frame race produces an additional "Connection closed"
    # log depends on scheduling, but dedup ensures no second on_error fires.
    assert (
        len(received) == 1
    ), f"expected exactly 1 error, got {len(received)}: {received}"
    assert str(received[0]) == "Invalid API key"
    assert received[0].code == 4001
    assert fake_ws.close_call_count >= 1
    assert fake_ws.send_call_count >= 1, "write thread never reached send()"
    assert not client._read_thread.is_alive()
    assert not client._write_thread.is_alive()
    error_logs = [
        rec
        for rec in caplog.records
        if "Streaming error" in rec.message and "4001" in rec.message
    ]
    assert (
        len(error_logs) == 1
    ), f"expected exactly 1 Streaming-error log, got {len(error_logs)}"
    assert error_logs[0].levelno == logging.ERROR

    client.disconnect(terminate=True)


def test_handler_exception_does_not_block_shutdown(mocker: MockFixture):
    # Given: a websocket that raises ConnectionClosed and an on_error handler that throws
    close_exc = ConnectionClosed(rcvd=Close(1011, "server error"), sent=None)
    fake_ws = _FakeWebSocket(recv_script=[close_exc], send_raises=close_exc)
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )

    def bad_handler(self_, err):
        raise RuntimeError("boom")

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, bad_handler)

    # When: the client connects and the handler raises during error dispatch
    _connect_and_wait(client, _default_params())

    # Then: cleanup still completes — websocket closed, both worker threads exited
    assert fake_ws.close_call_count >= 1
    assert not client._read_thread.is_alive()
    assert not client._write_thread.is_alive()

    client.disconnect(terminate=True)


@pytest.mark.parametrize(
    "code, reason, expected_message, expected_reason",
    [
        (
            3006,
            "Invalid parameter: keyterms_prompt exceeds 100 terms",
            "Input validation error: Invalid parameter: keyterms_prompt exceeds 100 terms",
            "Invalid parameter: keyterms_prompt exceeds 100 terms",
        ),
        (3006, "", "Input validation error", None),
        (1008, "Invalid API key", "Invalid API key", "Invalid API key"),
    ],
)
def test_close_error_keeps_the_server_close_reason(
    mocker: MockFixture, code, reason, expected_message, expected_reason
):
    close_exc = ConnectionClosed(rcvd=Close(code, reason), sent=None)
    fake_ws = _FakeWebSocket(recv_script=[close_exc], send_raises=close_exc)
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    received = []

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, lambda _client, err: received.append(err))
    _connect_and_wait(client, _default_params())

    assert len(received) == 1
    assert str(received[0]) == expected_message
    assert received[0].code == code
    assert received[0].reason == expected_reason

    client.disconnect()


def test_invalid_status_401_during_connect(mocker: MockFixture):
    # Given: websocket_connect raises InvalidStatus carrying an HTTP 401 response
    response = SimpleNamespace(status_code=401)
    invalid_status = InvalidStatus(response=response)
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        side_effect=invalid_status,
    )
    start_spy = mocker.spy(threading.Thread, "start")
    received = []

    def on_error(self_, err):
        received.append(err)

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, on_error)

    # When: connect() is called and the handshake is rejected
    client.connect(_default_params())

    # Then: a single error with code=401 is dispatched, and neither worker thread is started
    assert len(received) == 1
    assert received[0].code == 401
    assert not client._read_thread.is_alive()
    assert not client._write_thread.is_alive()
    for call in start_spy.call_args_list:
        assert call.args[0] not in (client._read_thread, client._write_thread)

    client.disconnect()


def test_clean_close_emits_no_error_or_log(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    # Given: a code-1000 ConnectionClosed delivered to the read thread (exercises
    # the `streaming_error is None` short-circuit in _report_connection_closed).
    caplog.set_level(logging.DEBUG)
    clean_close = ConnectionClosed(rcvd=Close(1000, "session ended"), sent=None)
    fake_ws = _FakeWebSocket(recv_script=[clean_close], send_raises=clean_close)
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    received = []

    def on_error(self_, err):
        received.append(err)

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, on_error)

    # When: the client connects and the read thread processes the clean close
    _connect_and_wait(client, _default_params())

    # Then: no on_error fires; no WARNING/ERROR-level log mentions the close.
    # The close path took the `streaming_error is None` short-circuit.
    assert received == [], f"unexpected on_error calls: {received}"
    fatal_logs = [rec for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert fatal_logs == [], (
        f"clean close should not emit WARNING/ERROR logs, got: "
        f"{[(r.levelname, r.message) for r in fatal_logs]}"
    )

    client.disconnect()


def test_report_connection_closed_suppresses_dispatch_when_server_error_flag_set(
    mocker: MockFixture,
):
    # Given: a client with _server_error_reported pre-set (simulating "read
    # thread already dispatched the rich server error").
    fake_ws = _FakeWebSocket(recv_script=[])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    received = []
    client.on(StreamingEvents.Error, lambda c, e: received.append(e))
    client._websocket = fake_ws
    client._server_error_reported = True

    # When: _report_connection_closed runs for the trailing close
    close_exc = ConnectionClosed(
        rcvd=Close(4001, "See Error message for details"), sent=None
    )
    client._report_connection_closed(close_exc)

    # Then: no on_error dispatch (close was logged but the duplicate suppressed)
    assert (
        received == []
    ), f"close path dispatched despite server error already reported: {received}"


def test_disconnect_terminate_sends_terminate_after_stop_set(mocker: MockFixture):
    # Given: a client with a TerminateSession queued AND _stop_event already set,
    # simulating the race where disconnect(terminate=True) puts then sets stop
    # before the write loop's next get().
    fake_ws = _FakeWebSocket(recv_script=[])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client._websocket = fake_ws
    client._write_queue.put(TerminateSession())
    client._stop_event.set()

    # When: the write loop runs (in the test thread)
    client._write_message()

    # Then: TerminateSession was sent despite stop being set; loop exited cleanly.
    assert (
        fake_ws.send_call_count == 1
    ), f"expected exactly 1 send (the TerminateSession), got {fake_ws.send_call_count}"
    assert len(fake_ws.sent) == 1
    assert '"Terminate"' in fake_ws.sent[0]


def test_write_thread_close_is_drained_by_read_thread(mocker: MockFixture):
    # Given: recv() always times out (read thread never sees its own close)
    # but send() raises ConnectionClosed, forcing the _pending_close_error
    # drain path to be the only way the user can be notified.
    close_exc = ConnectionClosed(rcvd=Close(1011, "boom"), sent=None)
    fake_ws = _FakeWebSocket(recv_script=[], send_raises=close_exc)
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    received = []
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, lambda c, e: received.append(e))

    # When: connect with seeded audio so the write thread reaches send()
    _connect_and_wait(
        client,
        _default_params(),
        seed_chunks=[b"\x00" * 320] * 5,
    )

    # Then: the read thread drained the pending close and dispatched once.
    assert fake_ws.send_call_count >= 1, "write thread never reached send()"
    assert (
        len(received) == 1
    ), f"expected exactly 1 error from drained pending close, got: {received}"
    assert received[0].code == 1011

    client.disconnect()


def _turn_json(order: int, text: str) -> str:
    return json.dumps(
        {
            "type": "Turn",
            "turn_order": order,
            "turn_is_formatted": True,
            "end_of_turn": True,
            "transcript": text,
            "end_of_turn_confidence": 0.9,
            "words": [],
        }
    )


def test_final_turn_and_error_frame_survive_a_write_side_close(mocker: MockFixture):
    # Given: the server sends Turn 0, Turn 1, an Error frame and its close, and
    # the write thread sees the close while the Turn 0 handler is still running
    close_exc = ConnectionClosed(
        rcvd=Close(1011, "See Error message for details"), sent=None
    )
    error_json = json.dumps(
        {
            "type": "Error",
            "error_code": 1011,
            "error": "Transcription worker lost; please reconnect",
        }
    )
    fake_ws = _FakeWebSocket(
        recv_script=[
            _turn_json(0, "first turn"),
            _turn_json(1, "second turn"),
            error_json,
            close_exc,
        ],
        send_raises=close_exc,
    )
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    events = []
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    def on_turn(_client, turn):
        events.append(f"Turn {turn.turn_order}")
        if turn.turn_order == 0:
            client._write_thread.join(timeout=2.0)

    client.on(StreamingEvents.Turn, on_turn)
    client.on(
        StreamingEvents.Error, lambda _client, e: events.append(f"Error {e.code}: {e}")
    )

    # When: the client connects with audio queued for the write thread
    _connect_and_wait(client, _default_params(), seed_chunks=[bytes(320)])

    # Then: the final Turn is delivered and on_error carries the Error frame's
    # message rather than the close reason
    assert not client._write_thread.is_alive()
    assert events == [
        "Turn 0",
        "Turn 1",
        "Error 1011: Transcription worker lost; please reconnect",
    ]

    client.disconnect()


def test_server_error_without_trailing_close_exits_read_loop(mocker: MockFixture):
    # Given: server sends an Error frame and then nothing (no close). Without
    # _report_server_error setting _stop_event, the read loop would call
    # recv(timeout=1) forever after dispatching the error.
    error_json = json.dumps(
        {"type": "Error", "error": "Server boom", "error_code": 5001}
    )
    fake_ws = _FakeWebSocket(recv_script=[error_json])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    received = []
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, lambda c, e: received.append(e))

    # When: connect and let the read thread dispatch the Error
    _connect_and_wait(client, _default_params())

    # Then: error was dispatched once and the read thread exited despite the
    # absence of a trailing close frame.
    assert len(received) == 1
    assert received[0].code == 5001
    assert client._stop_event.is_set()
    assert not client._read_thread.is_alive()
    assert not client._write_thread.is_alive()

    client.disconnect(terminate=True)


def test_disconnect_terminate_waits_for_termination_event(mocker: MockFixture):
    # Given: a server that delivers the final TerminationEvent only after the
    # client's Terminate frame arrives (as in production, where Termination
    # lands ~0.5-1.3s after Terminate).
    termination_json = json.dumps(
        {
            "type": "Termination",
            "audio_duration_seconds": 12,
            "session_duration_seconds": 13,
        }
    )

    class _TerminateAwareWS(_FakeWebSocket):
        def recv(self, timeout=None):
            if not any(isinstance(s, str) and '"Terminate"' in s for s in self.sent):
                raise TimeoutError()
            return super().recv(timeout)

    fake_ws = _TerminateAwareWS(recv_script=[termination_json])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    received = []
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Termination, lambda c, e: received.append(e))
    client.connect(_default_params())

    # When: disconnecting gracefully
    client.disconnect(terminate=True)

    # Then: the TerminationEvent was dispatched before disconnect returned,
    # and both worker threads exited.
    assert len(received) == 1
    assert received[0].audio_duration_seconds == 12
    assert not client._read_thread.is_alive()
    assert not client._write_thread.is_alive()


def test_disconnect_terminate_times_out_when_no_termination(mocker: MockFixture):
    # Given: a server that never sends a TerminationEvent and a short
    # terminate_timeout.
    fake_ws = _FakeWebSocket(recv_script=[])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    client = StreamingClient(
        StreamingClientOptions(
            api_key="test", api_host="api.example.com", terminate_timeout=0.3
        )
    )
    client.connect(_default_params())

    # When: disconnecting gracefully
    start = time.monotonic()
    client.disconnect(terminate=True)
    elapsed = time.monotonic() - start

    # Then: disconnect honored the bounded wait instead of hanging, still sent
    # the Terminate frame, and tore down both threads.
    assert 0.3 <= elapsed < 2.0
    assert any(isinstance(s, str) and '"Terminate"' in s for s in fake_ws.sent)
    assert not client._read_thread.is_alive()
    assert not client._write_thread.is_alive()


def test_disconnect_terminate_enqueues_when_stop_already_set(mocker: MockFixture):
    # Given: a client whose _stop_event is already set (e.g. after a server
    # error invoked _report_server_error). Threads were never started, so the
    # only observable side-effect of disconnect(terminate=True) is the queue.
    fake_ws = _FakeWebSocket(recv_script=[])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client._websocket = fake_ws
    client._stop_event.set()

    # When: disconnect(terminate=True) runs after stop is already set
    client.disconnect(terminate=True)

    # Then: TerminateSession was enqueued unconditionally; the disconnect-side
    # guard no longer silently swallows the terminate intent.
    assert client._write_queue.qsize() == 1
    msg = client._write_queue.get_nowait()
    assert isinstance(msg, TerminateSession)


def test_message_handler_exception_does_not_kill_read_thread(mocker: MockFixture):
    # Given: a Turn handler that raises, followed by a Termination event. If
    # the exception escapes _handle_message, the read thread dies before
    # processing the Termination event.
    turn_json = json.dumps(
        {
            "type": "Turn",
            "turn_order": 1,
            "turn_is_formatted": True,
            "end_of_turn": True,
            "transcript": "hi",
            "end_of_turn_confidence": 0.9,
            "words": [],
        }
    )
    termination_json = json.dumps(
        {
            "type": "Termination",
            "audio_duration_seconds": 1,
            "session_duration_seconds": 1,
        }
    )
    fake_ws = _FakeWebSocket(recv_script=[turn_json, termination_json])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    turns = []
    terminations = []

    def bad_turn_handler(self_, msg):
        turns.append(msg)
        raise RuntimeError("boom")

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Turn, bad_turn_handler)
    client.on(StreamingEvents.Termination, lambda c, e: terminations.append(e))

    # When: connect; the read thread processes the Turn (handler raises) then
    # the Termination (which sets _stop_event and exits the loop)
    _connect_and_wait(client, _default_params())

    # Then: read thread survived the raising handler and processed Termination.
    assert len(turns) == 1
    assert len(terminations) == 1
    assert client._stop_event.is_set()
    assert not client._read_thread.is_alive()

    client.disconnect()


def test_warning_handler_exception_does_not_kill_read_thread(mocker: MockFixture):
    # Given: a Warning handler that raises, followed by a clean close.
    warning_json = json.dumps(
        {"type": "Warning", "warning": "session ending soon", "warning_code": 1234}
    )
    clean_close = ConnectionClosed(rcvd=Close(1000, "session ended"), sent=None)
    fake_ws = _FakeWebSocket(recv_script=[warning_json, clean_close])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    warnings_received = []
    errors_received = []

    def bad_warning_handler(self_, w):
        warnings_received.append(w)
        raise RuntimeError("boom")

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Warning, bad_warning_handler)
    client.on(StreamingEvents.Error, lambda c, e: errors_received.append(e))

    # When: connect; the read thread processes the warning (handler raises)
    # then the clean close
    _connect_and_wait(client, _default_params())

    # Then: warning was delivered, read thread survived, clean close completed
    # without dispatching an error.
    assert len(warnings_received) == 1
    assert errors_received == []
    assert client._stop_event.is_set()
    assert not client._read_thread.is_alive()

    client.disconnect()


_VALID_TURN = {
    "type": "Turn",
    "turn_order": 2,
    "turn_is_formatted": True,
    "end_of_turn": True,
    "transcript": "after",
    "end_of_turn_confidence": 0.9,
    "words": [],
}
_TERMINATION = {
    "type": "Termination",
    "audio_duration_seconds": 1,
    "session_duration_seconds": 1,
}
_BASE_LOGGER = "assemblyai.streaming.v3._base"

# Frames the client cannot read. Each one used to raise out of the read loop.
_UNREADABLE_FRAMES = {
    # A Turn the model rejects: null where a number is required.
    "turn-null-field": json.dumps(
        {**_VALID_TURN, "turn_order": 1, "end_of_turn_confidence": None}
    ),
    # A Begin without its required fields.
    "begin-missing-fields": json.dumps({"type": "Begin"}),
    # Valid JSON that is not an object.
    "json-array": "[]",
    "json-string": '"text"',
    "json-number": "42",
    "json-null": "null",
    # A binary frame that is not UTF-8.
    "binary-not-utf8": b"\x80\x81",
    # JSON nested deeper than the decoder allows (RecursionError).
    "json-nested-too-deep": "[" * 100_000 + "0" + "]" * 100_000,
}


@pytest.mark.parametrize(
    "frame", _UNREADABLE_FRAMES.values(), ids=_UNREADABLE_FRAMES.keys()
)
def test_read_event_skips_unreadable_frame(caplog: pytest.LogCaptureFixture, frame):
    # When: the shared reader gets a frame it cannot read
    with caplog.at_level(logging.WARNING, logger=_BASE_LOGGER):
        message = StreamingClient._read_event(frame)

    # Then: it returns nothing to dispatch and logs one warning, without raising
    assert message is None
    assert [record.levelno for record in caplog.records] == [logging.WARNING]


def test_read_event_skips_message_when_parser_raises_another_error(
    mocker: MockFixture, caplog: pytest.LogCaptureFixture
):
    # Given: a parser failure that is not a ValidationError. pydantic v1 lets
    # some conversion errors through, e.g. OverflowError for a float field.
    mocker.patch.object(
        StreamingClient,
        "_parse_message",
        side_effect=OverflowError("int too large to convert to float"),
    )

    # When
    with caplog.at_level(logging.WARNING, logger=_BASE_LOGGER):
        message = StreamingClient._read_event(json.dumps(_VALID_TURN))

    # Then: the message is skipped with a warning that names the error
    assert message is None
    assert "OverflowError" in caplog.text


def test_read_event_warning_leaves_out_message_contents(
    caplog: pytest.LogCaptureFixture,
):
    # Given: a Turn with fields missing. pydantic v2 puts the rejected input,
    # here the transcript, in the text of its ValidationError.
    frame = json.dumps({"type": "Turn", "transcript": "PRIVATE-TRANSCRIPT-TEXT"})

    # When
    with caplog.at_level(logging.WARNING, logger=_BASE_LOGGER):
        message = StreamingClient._read_event(frame)

    # Then: the warning names the message type and the fields, not the contents
    assert message is None
    assert "Failed to parse Turn message" in caplog.text
    assert "turn_order" in caplog.text
    assert "PRIVATE-TRANSCRIPT-TEXT" not in caplog.text


@pytest.mark.parametrize(
    "payload, expected_error, expected_code",
    [
        # The auxiliary code is unreadable; the message itself is kept.
        (
            {"type": "Error", "error": "quota exceeded", "error_code": "unknown"},
            "quota exceeded",
            None,
        ),
        # The message is unreadable; the code is kept.
        (
            {"type": "Error", "error": {"detail": "x"}, "error_code": 4002},
            "The server reported an error the client could not read",
            4002,
        ),
        # Nothing readable but the type.
        (
            {"type": "Error"},
            "The server reported an error the client could not read",
            None,
        ),
        # The untyped error envelope.
        (
            {"error": ["x"]},
            "The server reported an error the client could not read",
            None,
        ),
    ],
    ids=["bad-code", "bad-message", "type-only", "untyped-envelope"],
)
def test_read_event_keeps_error_message_that_fails_to_parse(
    payload, expected_error, expected_code
):
    # When: an Error message fails validation
    message = StreamingClient._read_event(json.dumps(payload))

    # Then: it still comes back as an ErrorEvent, so the session ends with it
    assert isinstance(message, ErrorEvent)
    assert message.error == expected_error
    assert message.error_code == expected_code


def test_read_event_keeps_termination_message_that_fails_to_parse():
    # When: a Termination message fails validation on one of its durations
    message = StreamingClient._read_event(
        json.dumps(
            {
                "type": "Termination",
                "audio_duration_seconds": "invalid",
                "session_duration_seconds": 13,
            }
        )
    )

    # Then: it still comes back as a TerminationEvent, with the duration that
    # could be read and without the one that could not
    assert isinstance(message, TerminationEvent)
    assert message.audio_duration_seconds is None
    assert message.session_duration_seconds == 13


@pytest.mark.parametrize(
    "frame",
    [
        _UNREADABLE_FRAMES["turn-null-field"],
        _UNREADABLE_FRAMES["json-array"],
        _UNREADABLE_FRAMES["binary-not-utf8"],
    ],
    ids=["turn-null-field", "json-array", "binary-not-utf8"],
)
def test_unreadable_message_does_not_kill_read_thread(mocker: MockFixture, frame):
    # Given: one message the client cannot read, followed by a valid Turn and
    # a Termination event. If the failure escapes the read loop, the read
    # thread dies before the later messages and nothing reports it.
    fake_ws = _FakeWebSocket(
        recv_script=[frame, json.dumps(_VALID_TURN), json.dumps(_TERMINATION)]
    )
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    turns = []
    terminations = []
    errors = []

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Turn, lambda c, e: turns.append(e.transcript))
    client.on(StreamingEvents.Termination, lambda c, e: terminations.append(e))
    client.on(StreamingEvents.Error, lambda c, e: errors.append(e))

    # When: connect; the read thread meets the unreadable message first
    _connect_and_wait(client, _default_params())

    # Then: the read thread skipped it and delivered the Turn and the
    # Termination that followed.
    assert turns == ["after"]
    assert len(terminations) == 1
    assert errors == []
    assert client._stop_event.is_set()
    assert not client._read_thread.is_alive()

    client.disconnect()


def test_error_message_that_fails_to_parse_still_ends_session(mocker: MockFixture):
    # Given: an Error message with an unreadable code, and a server that does
    # not close the socket after it. Skipping the message would leave the
    # session open with the failure unreported.
    fake_ws = _FakeWebSocket(
        recv_script=[
            json.dumps(
                {"type": "Error", "error": "quota exceeded", "error_code": "unknown"}
            )
        ]
    )
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    errors = []

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Error, lambda c, e: errors.append(e))

    # When
    _connect_and_wait(client, _default_params())

    # Then: the error reached the handler and the session was torn down
    assert [(str(e), e.code) for e in errors] == [("quota exceeded", None)]
    assert client._stop_event.is_set()
    assert not client._read_thread.is_alive()
    assert fake_ws.close_call_count >= 1

    client.disconnect()


def test_client_connect_uses_configured_timeout(mocker: MockFixture):
    # Given: a client configured with a custom connect_timeout.
    actual_open_timeout = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_open_timeout
        actual_open_timeout = open_timeout

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)

    client = StreamingClient(
        StreamingClientOptions(
            api_key="test", api_host="api.example.com", connect_timeout=5.0
        )
    )

    # When: connect() opens the handshake.
    client.connect(_default_params())

    # Then: the configured timeout is forwarded to the websocket handshake.
    assert actual_open_timeout == 5.0


def test_client_connect_retries_transient_failure_then_succeeds(mocker: MockFixture):
    # Given: the handshake fails twice transiently, then succeeds (default 2
    # retries → 3 attempts).
    fake_ws = object()  # rw threads disabled, so the websocket is never driven
    connect_mock = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        side_effect=[TimeoutError(), TimeoutError(), fake_ws],
    )
    _disable_rw_threads(mocker)
    errors = []
    client = StreamingClient(
        StreamingClientOptions(
            api_key="test", api_host="api.example.com", connection_retry_delay=0
        )
    )
    client.on(StreamingEvents.Error, lambda s, e: errors.append(e))

    # When: connect() retries through the transient failures.
    client.connect(_default_params())

    # Then: it makes three attempts, binds the websocket, and reports no error.
    assert connect_mock.call_count == 3
    assert client._websocket is fake_ws
    assert errors == []


def test_client_connect_exhausts_retries_then_reports_error(mocker: MockFixture):
    # Given: the handshake fails transiently on every attempt.
    connect_mock = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        side_effect=TimeoutError(),
    )
    _disable_rw_threads(mocker)
    errors = []
    client = StreamingClient(
        StreamingClientOptions(
            api_key="test",
            api_host="api.example.com",
            max_connection_retries=2,
            connection_retry_delay=0,
        )
    )
    client.on(StreamingEvents.Error, lambda s, e: errors.append(e))

    # When: connect() exhausts all attempts.
    client.connect(_default_params())

    # Then: it makes 1 + max_connection_retries attempts and dispatches one error.
    assert connect_mock.call_count == 3
    assert len(errors) == 1


def test_client_connect_does_not_retry_invalid_status(mocker: MockFixture):
    # Given: the server rejects the handshake at the HTTP layer (401).
    response = SimpleNamespace(status_code=401)
    connect_mock = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        side_effect=InvalidStatus(response=response),
    )
    _disable_rw_threads(mocker)
    errors = []
    client = StreamingClient(
        StreamingClientOptions(
            api_key="test",
            api_host="api.example.com",
            max_connection_retries=5,
            connection_retry_delay=0,
        )
    )
    client.on(StreamingEvents.Error, lambda s, e: errors.append(e))

    # When: connect() is called.
    client.connect(_default_params())

    # Then: the HTTP rejection is not retried — a single attempt, single error.
    assert connect_mock.call_count == 1
    assert len(errors) == 1
    assert errors[0].code == 401


def test_client_connect_retries_disabled(mocker: MockFixture):
    # Given: retries disabled (max_connection_retries=0).
    connect_mock = mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        side_effect=TimeoutError(),
    )
    _disable_rw_threads(mocker)
    errors = []
    client = StreamingClient(
        StreamingClientOptions(
            api_key="test", api_host="api.example.com", max_connection_retries=0
        )
    )
    client.on(StreamingEvents.Error, lambda s, e: errors.append(e))

    # When: connect() fails transiently.
    client.connect(_default_params())

    # Then: exactly one attempt is made and the error is reported.
    assert connect_mock.call_count == 1
    assert len(errors) == 1


def test_encoding_aac_enum():
    # Given/Then: the AAC encoding is a first-class Encoding member whose wire
    # value round-trips through the string constructor and __str__.
    assert Encoding("aac") is Encoding.aac
    assert str(Encoding.aac) == "aac"


def test_client_connect_aac_without_sample_rate(mocker: MockFixture):
    # Given: client + AAC encoding and no sample_rate (the ADTS stream is
    # self-describing, so the parameter may be omitted). Constructing the
    # params must not raise, mirroring the Opus no-sample_rate case.
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        speech_model=SpeechModel.universal_3_5_pro,
        encoding=Encoding.aac,
    )

    # When: connect
    client.connect(params)

    # Then: the encoding is forwarded and sample_rate is absent from the URL
    assert "encoding=aac" in actual_url
    assert "sample_rate" not in actual_url


def test_sample_rate_still_required_for_pcm_s16le():
    # Given/When/Then: adding AAC to the self-describing allow-list must not
    # relax the requirement for PCM encodings — pcm_s16le with no sample_rate
    # still fails validation.
    with pytest.raises(ValueError, match="sample_rate is required"):
        StreamingParameters(
            speech_model=SpeechModel.universal_3_5_pro,
            encoding=Encoding.pcm_s16le,
        )


def test_client_connect_with_session_heartbeat(mocker: MockFixture):
    # Given: client + session_heartbeat=True
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        session_heartbeat=True,
    )

    # When: connect
    client.connect(params)

    # Then: the session_heartbeat wire param is forwarded
    assert "session_heartbeat=True" in actual_url


def test_session_heartbeat_defaults_to_none():
    # Given: params/update-config with no session_heartbeat set
    params = StreamingParameters(sample_rate=16000)
    update = UpdateConfiguration()

    # Then: the field defaults to None on both StreamingSessionParameters
    # subclasses and is omitted from the connection querystring when unset.
    assert params.session_heartbeat is None
    assert update.session_heartbeat is None
    uri = _build_uri("wss://example.com/v3/ws", params)
    assert "session_heartbeat" not in uri


def test_heartbeat_event_parses_from_wire_message():
    # Given: a raw Heartbeat wire message
    data = {
        "type": "Heartbeat",
        "total_audio_received_ms": 45000,
        "total_duration_ms": 45205,
        "realtime_factor": 0.9964,
        "max_speech_probability": 0.999954,
    }

    # When: routed through the shared inbound-message dispatch
    event = StreamingClient._parse_message(data)

    # Then: a fully-populated HeartbeatEvent is returned
    assert isinstance(event, HeartbeatEvent)
    assert event.type == "Heartbeat"
    assert event.total_audio_received_ms == 45000
    assert event.total_duration_ms == 45205
    assert event.realtime_factor == 0.9964
    assert event.max_speech_probability == 0.999954


def test_heartbeat_max_speech_probability_defaults_to_zero():
    # Given: a Heartbeat payload without max_speech_probability
    data = {
        "type": "Heartbeat",
        "total_audio_received_ms": 1000,
        "total_duration_ms": 1000,
        "realtime_factor": 1.0,
    }

    # When: parsed
    event = HeartbeatEvent.parse_obj(data)

    # Then: max_speech_probability defaults to 0.0
    assert event.max_speech_probability == 0.0


def test_heartbeat_realtime_factor_is_unclamped():
    # Given: a Heartbeat payload with realtime_factor above 1.0
    data = {
        "type": "Heartbeat",
        "total_audio_received_ms": 1000,
        "total_duration_ms": 1500,
        "realtime_factor": 1.5,
    }

    # When: parsed
    event = HeartbeatEvent.parse_obj(data)

    # Then: the value passes through unclamped
    assert event.realtime_factor == 1.5


def test_heartbeat_event_dispatched_to_handler(mocker: MockFixture):
    # Given: a Heartbeat frame on the wire and a handler registered
    heartbeat_json = json.dumps(
        {
            "type": "Heartbeat",
            "total_audio_received_ms": 45000,
            "total_duration_ms": 45205,
            "realtime_factor": 0.9964,
            "max_speech_probability": 0.999954,
        }
    )
    fake_ws = _FakeWebSocket(recv_script=[heartbeat_json])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    received = []
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Heartbeat, lambda _c, event: received.append(event))

    # When: the client reads the frame
    client.connect(_default_params())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not received:
        time.sleep(0.02)
    client.disconnect(terminate=False)

    # Then: the handler is invoked with a parsed HeartbeatEvent
    assert len(received) == 1
    assert isinstance(received[0], HeartbeatEvent)
    assert received[0].total_audio_received_ms == 45000
    assert received[0].total_duration_ms == 45205
    assert received[0].realtime_factor == 0.9964
    assert received[0].max_speech_probability == 0.999954


def test_client_connect_with_acknowledge_silence(mocker: MockFixture):
    # Given: client + acknowledge_silence=True
    actual_url = None

    def mocked_websocket_connect(
        url: str, additional_headers: dict, open_timeout: float
    ):
        nonlocal actual_url
        actual_url = url

    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        new=mocked_websocket_connect,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_streaming_english,
        acknowledge_silence=True,
    )

    # When: connect
    client.connect(params)

    # Then: the acknowledge_silence wire param is forwarded
    assert "acknowledge_silence=True" in actual_url


def test_acknowledge_silence_defaults_to_none():
    # Given: params/update-config with no acknowledge_silence set
    params = StreamingParameters(sample_rate=16000)
    update = UpdateConfiguration()

    # Then: the field defaults to None on both StreamingSessionParameters
    # subclasses and is omitted from the connection querystring when unset.
    assert params.acknowledge_silence is None
    assert update.acknowledge_silence is None
    uri = _build_uri("wss://example.com/v3/ws", params)
    assert "acknowledge_silence" not in uri


def test_silence_event_parses_from_wire_message():
    # Given: a raw Silence wire message
    data = {
        "type": "Silence",
        "start_ms": 12000,
        "end_ms": 13000,
    }

    # When: routed through the shared inbound-message dispatch
    event = StreamingClient._parse_message(data)

    # Then: a fully-populated SilenceEvent is returned
    assert isinstance(event, SilenceEvent)
    assert event.type == "Silence"
    assert event.start_ms == 12000
    assert event.end_ms == 13000


def test_silence_event_dispatched_to_handler(mocker: MockFixture):
    # Given: a Silence frame on the wire and a handler registered
    silence_json = json.dumps(
        {
            "type": "Silence",
            "start_ms": 12000,
            "end_ms": 13000,
        }
    )
    fake_ws = _FakeWebSocket(recv_script=[silence_json])
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=fake_ws,
    )
    received = []
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.on(StreamingEvents.Silence, lambda _c, event: received.append(event))

    # When: the client reads the frame
    client.connect(_default_params())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not received:
        time.sleep(0.02)
    client.disconnect(terminate=False)

    # Then: the handler is invoked with a parsed SilenceEvent
    assert len(received) == 1
    assert isinstance(received[0], SilenceEvent)
    assert received[0].start_ms == 12000
    assert received[0].end_ms == 13000


# ---------------------------------------------------------------------------
# Boundary validation tests for RealTimeTranscriberOptions
# ---------------------------------------------------------------------------


def test_connect_timeout_rejects_non_positive():
    """Negative or zero connect_timeout must raise a validation error."""
    with pytest.raises(Exception):  # pydantic ValidationError (v1 or v2)
        StreamingClientOptions(api_key="test", connect_timeout=-1.0)
    with pytest.raises(Exception):
        StreamingClientOptions(api_key="test", connect_timeout=0)


def test_max_connection_retries_rejects_negative():
    """Negative max_connection_retries must raise a validation error."""
    with pytest.raises(Exception):
        StreamingClientOptions(api_key="test", max_connection_retries=-1)


def test_connection_retry_delay_rejects_negative():
    """Negative connection_retry_delay must raise a validation error."""
    with pytest.raises(Exception):
        StreamingClientOptions(api_key="test", connection_retry_delay=-0.5)


def test_terminate_timeout_rejects_negative():
    """Negative terminate_timeout must raise a validation error."""
    with pytest.raises(Exception):
        StreamingClientOptions(api_key="test", terminate_timeout=-5.0)


def test_options_zero_values_are_accepted():
    """Zero values must be accepted for non-negative option fields (retries, delays, timeouts)."""
    opts = StreamingClientOptions(
        api_key="test",
        connect_timeout=0.1,
        max_connection_retries=0,
        connection_retry_delay=0,
        terminate_timeout=0,
    )
    assert opts.connect_timeout == 0.1
    assert opts.max_connection_retries == 0
    assert opts.connection_retry_delay == 0
    assert opts.terminate_timeout == 0


@pytest.mark.parametrize("wrap", [bytearray, memoryview])
def test_client_stream_accepts_bytes_like_buffer(mocker: MockFixture, wrap):
    _disable_rw_threads(mocker)
    mocker.patch("assemblyai.streaming.v3.client.websocket_connect")

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.connect(StreamingParameters(sample_rate=16000))
    client.stream(wrap(b"\x01\x02\x03"))

    queued = client._write_queue.get(timeout=1)
    assert type(queued) is bytes  # noqa: E721
    assert queued == b"\x01\x02\x03"
    assert client._write_queue.empty()


@pytest.mark.parametrize("wrap", [bytearray, memoryview])
def test_client_stream_accepts_iterable_of_bytes_like_chunks(mocker: MockFixture, wrap):
    _disable_rw_threads(mocker)
    mocker.patch("assemblyai.streaming.v3.client.websocket_connect")

    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.connect(StreamingParameters(sample_rate=16000))
    client.stream(iter([wrap(b"ab"), wrap(b"cd")]))

    queued = [client._write_queue.get(timeout=1) for _ in range(2)]
    assert queued == [b"ab", b"cd"]
    assert all(type(chunk) is bytes for chunk in queued)  # noqa: E721


@pytest.mark.parametrize(
    "domain, expected",
    [
        (StreamingDomain.medical, "medical-v1"),
        (StreamingDomain.veterinary, "veterinary-v1"),
        ("veterinary-v1", "veterinary-v1"),
    ],
)
def test_build_uri_sends_domain(domain, expected):
    # Given: a streaming session with a domain set (enum member or raw string)
    params = StreamingParameters(
        sample_rate=16000,
        speech_model=SpeechModel.universal_3_5_pro,
        domain=domain,
    )

    # When: the connection URI is built
    uri = _build_uri("api.example.com", params)

    # Then: the canonical domain value is sent
    assert f"domain={expected}" in uri


def test_unknown_domain_is_rejected():
    with pytest.raises(ValueError):
        StreamingParameters(
            sample_rate=16000,
            speech_model=SpeechModel.universal_3_5_pro,
            domain="vet",
        )


def _connected_client_without_io(mocker: MockFixture) -> StreamingClient:
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=None,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )
    client.connect(
        StreamingParameters(
            sample_rate=16000,
            speech_model=SpeechModel.universal_3_5_pro,
        )
    )
    return client


def _enqueued_update_payload(client: StreamingClient) -> dict:
    assert client._write_queue.qsize() == 1
    message = client._write_queue.get(timeout=1)
    assert isinstance(message, UpdateConfiguration)
    return json.loads(_dump_model_json(message))


def test_set_params_sends_mode_in_update_configuration(mocker: MockFixture):
    # Given: a connected client
    client = _connected_client_without_io(mocker)

    # When: set_params switches to manual mode with a new silence cap
    client.set_params(
        StreamingSessionParameters(
            mode=StreamingMode.manual,
            max_turn_silence=1500,
        )
    )

    # Then: the UpdateConfiguration frame carries both fields
    assert _enqueued_update_payload(client) == {
        "type": "UpdateConfiguration",
        "mode": "manual",
        "max_turn_silence": 1500,
    }


def test_set_params_accepts_mode_as_string(mocker: MockFixture):
    # Given: a connected client
    client = _connected_client_without_io(mocker)

    # When: mode is passed as its wire string
    client.set_params(StreamingSessionParameters(mode="max_accuracy"))

    # Then: it is serialized unchanged
    assert _enqueued_update_payload(client)["mode"] == "max_accuracy"


def test_set_params_sends_continuous_partials(mocker: MockFixture):
    # Given: a connected client
    client = _connected_client_without_io(mocker)

    # When: continuous_partials is toggled mid-session
    client.set_params(StreamingSessionParameters(continuous_partials=False))

    # Then: the frame carries the explicit False
    assert _enqueued_update_payload(client) == {
        "type": "UpdateConfiguration",
        "continuous_partials": False,
    }


def test_set_params_without_mode_sends_only_set_fields(mocker: MockFixture):
    # Given: a connected client
    client = _connected_client_without_io(mocker)

    # When: set_params is called with pre-existing fields only
    client.set_params(
        StreamingSessionParameters(
            end_of_turn_confidence_threshold=0.5,
            min_turn_silence=200,
            keyterms_prompt=["AssemblyAI"],
        )
    )

    # Then: exactly those fields are sent, with no mode key
    assert _enqueued_update_payload(client) == {
        "type": "UpdateConfiguration",
        "end_of_turn_confidence_threshold": 0.5,
        "min_turn_silence": 200,
        "keyterms_prompt": ["AssemblyAI"],
    }


def test_session_parameters_reject_unknown_field():
    # When/Then: a misspelled field raises instead of being dropped
    with pytest.raises(ValueError, match="max_turn_silense"):
        StreamingSessionParameters(max_turn_silense=1500)


def test_session_parameters_reject_unknown_mode():
    # When/Then: a mode value the API does not define raises
    with pytest.raises(ValueError):
        StreamingSessionParameters(mode="warpspeed")


def test_streaming_parameters_warn_on_unknown_field(caplog):
    # When: connect parameters include a misspelled field
    with caplog.at_level(logging.WARNING, logger="assemblyai.streaming.v3.models"):
        params = StreamingParameters(sample_rate=16000, sampel_rate=8000)

    # Then: it does not raise, warns once naming the key, and is not sent
    warnings = [
        r.getMessage() for r in caplog.records if "sampel_rate" in r.getMessage()
    ]
    assert warnings == [
        "Ignoring unknown streaming connection parameter `sampel_rate`; "
        "it is not sent to the server."
    ]
    assert "sampel_rate" not in _build_uri("api.example.com", params)


def test_streaming_parameters_known_fields_do_not_warn(caplog):
    # When: connect parameters use only known fields
    with caplog.at_level(logging.WARNING, logger="assemblyai.streaming.v3.models"):
        StreamingParameters(sample_rate=16000, format_turns=True)

    # Then: nothing is logged
    assert caplog.records == []


def _llm_gateway_on_the_wire(llm_gateway):
    params = StreamingParameters(sample_rate=16000, llm_gateway=llm_gateway)
    query = parse_qs(urlsplit(_build_uri("api.example.com", params)).query)
    return json.loads(query["llm_gateway"][0])


_LLM_GATEWAY_BASE = {
    "model": "claude-sonnet-4-6",
    "messages": [{"role": "user", "content": "Book it: {{turn}}"}],
    "max_tokens": 400,
}


def test_llm_gateway_config_sends_only_set_fields():
    assert _llm_gateway_on_the_wire(_LLM_GATEWAY_BASE) == _LLM_GATEWAY_BASE


@pytest.mark.parametrize(
    "as_config",
    [dict, lambda config: LLMGatewayConfig(**config)],
    ids=["dict", "model"],
)
def test_llm_gateway_config_sends_tool_fields(as_config):
    # Given: every llm_gateway field the streaming API reference lists. The tool
    # schema holds a null, which must survive the dump.
    config = {
        **_LLM_GATEWAY_BASE,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "book",
                    "parameters": {
                        "type": "object",
                        "properties": {"date": {"type": "string", "default": None}},
                    },
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "book"}},
        "post_processing_steps": [{"type": "json-repair"}],
    }

    # When/Then: the connection URI carries it unchanged
    assert _llm_gateway_on_the_wire(as_config(config)) == config


def test_llm_gateway_config_sends_fields_the_sdk_does_not_model():
    # Given: chat completions fields without an attribute of their own
    config = {
        **_LLM_GATEWAY_BASE,
        "messages": [{"role": "user", "content": "{{turn}}", "name": "caller"}],
        "temperature": 0,
        "response_format": {"type": "json_schema", "json_schema": {"name": "x"}},
    }

    # When/Then: they are sent, not dropped
    assert _llm_gateway_on_the_wire(config) == config


def test_set_params_sends_max_turn_duration(mocker: MockFixture):
    # Given: a connected client
    client = _connected_client_without_io(mocker)

    # When: max_turn_duration is updated mid-session
    client.set_params(StreamingSessionParameters(max_turn_duration=30000))

    # Then: the frame carries it unchanged
    assert _enqueued_update_payload(client) == {
        "type": "UpdateConfiguration",
        "max_turn_duration": 30000,
    }


def test_build_uri_includes_max_turn_duration():
    # When: max_turn_duration is set at connect
    uri = _build_uri(
        "api.example.com",
        StreamingParameters(sample_rate=16000, max_turn_duration=30000),
    )

    # Then: it is a query parameter
    assert "max_turn_duration=30000" in uri


@pytest.mark.parametrize("field", ["format_turns", "filter_profanity"])
def test_set_params_warns_on_connect_only_field_and_still_sends_it(
    mocker: MockFixture, caplog, field: str
):
    # Given: a connected client
    client = _connected_client_without_io(mocker)

    # When: set_params carries a field the server applies only at connect
    with caplog.at_level(logging.WARNING, logger="assemblyai.streaming.v3._base"):
        client.set_params(StreamingSessionParameters(**{field: True}))

    # Then: a warning names the field and the frame still carries it
    assert [r.getMessage() for r in caplog.records] == [
        f"`{field}` only takes effect at connect; the server ignores it "
        "in a mid-session UpdateConfiguration."
    ]
    assert _enqueued_update_payload(client) == {
        "type": "UpdateConfiguration",
        field: True,
    }


def test_connect_only_fields_do_not_warn_at_connect(mocker: MockFixture, caplog):
    # Given: a client whose websocket connect is stubbed
    mocker.patch(
        "assemblyai.streaming.v3.client.websocket_connect",
        return_value=None,
    )
    _disable_rw_threads(mocker)
    client = StreamingClient(
        StreamingClientOptions(api_key="test", api_host="api.example.com")
    )

    # When: format_turns and filter_profanity are set at connect
    with caplog.at_level(logging.WARNING):
        client.connect(
            StreamingParameters(
                sample_rate=16000,
                speech_model=SpeechModel.universal_3_5_pro,
                format_turns=True,
                filter_profanity=True,
            )
        )

    # Then: nothing is logged
    assert caplog.records == []


def test_set_params_without_connect_only_fields_does_not_warn(
    mocker: MockFixture, caplog
):
    # Given: a connected client
    client = _connected_client_without_io(mocker)

    # When: set_params carries only mid-session fields
    with caplog.at_level(logging.WARNING):
        client.set_params(StreamingSessionParameters(mode="manual"))

    # Then: nothing is logged
    assert caplog.records == []


def test_update_configuration_sends_keyword_fields(mocker: MockFixture):
    # Given: a connected client
    client = _connected_client_without_io(mocker)

    # When: update_configuration is called with keyword arguments
    client.update_configuration(mode="manual", max_turn_silence=1500)

    # Then: the same frame as set_params is enqueued
    assert _enqueued_update_payload(client) == {
        "type": "UpdateConfiguration",
        "mode": "manual",
        "max_turn_silence": 1500,
    }


def test_update_configuration_unknown_field_raises_and_sends_nothing(
    mocker: MockFixture,
):
    # Given: a connected client
    client = _connected_client_without_io(mocker)

    # When/Then: an unknown keyword raises
    with pytest.raises(ValueError, match="max_turn_silense"):
        client.update_configuration(max_turn_silense=1500)

    # Then: nothing is enqueued
    assert client._write_queue.qsize() == 0
