import json

import httpx
import pytest
from pytest_httpx import HTTPXMock, IteratorStream

import assemblyai as aai
from assemblyai.llm_gateway.v1 import models

aai.settings.api_key = "test"

MODELS_URL = f"{aai.settings.llm_gateway_base_url}/v1/models"
COMPLETIONS_URL = f"{aai.settings.llm_gateway_base_url}/v1/chat/completions"
UNDERSTANDING_URL = f"{aai.settings.llm_gateway_base_url}/v1/understanding"
UNDERSTANDING_VALIDATE_URL = (
    f"{aai.settings.llm_gateway_base_url}/v1/understanding/validate"
)
DECISIONS_URL = f"{aai.settings.llm_gateway_base_url}/v1/decisions"

_OK_RESPONSE = {
    "data": [
        {
            "id": "claude-sonnet-5",
            "name": "Claude Sonnet 5",
            "description": "Anthropic's Claude Sonnet 5",
            "default_parameters": {
                "temperature": 1.0,
                "top_p": 0.9,
                "frequency_penalty": 0,
            },
            "supported_parameters": ["temperature", "top_p", "tools"],
            "top_provider": {
                "is_moderated": False,
                "context_length": 200000,
                "max_completion_tokens": 8192,
            },
            "context_length": 200000,
            "pricing": {
                "us": {"completions": 15.0, "prompt": 3.0},
                "eu": {"completions": 16.5, "prompt": 3.3},
                "global": {"completions": 15.0, "prompt": 3.0},
                "regional_increase_percent": 10.0,
            },
            "creator": "anthropic",
            "retirement_date": 0,
            "available_regions": ["us", "eu"],
            "providers": [{"id": "anthropic", "name": "Anthropic"}],
            "default_provider": {"id": "anthropic", "name": "Anthropic"},
        },
        {
            "id": "gpt-4o",
            "name": "GPT-4o",
            "description": "OpenAI's GPT-4o",
            "default_parameters": {
                "temperature": None,
                "top_p": None,
                "frequency_penalty": None,
            },
            "supported_parameters": ["temperature"],
            "top_provider": {
                "is_moderated": True,
                "context_length": 128000,
                "max_completion_tokens": 4096,
            },
            "context_length": 128000,
            "pricing": {
                "global": {"completions": 10.0, "prompt": 2.5},
            },
            "creator": "openai",
            "retirement_date": 0,
            "available_regions": ["global"],
            "providers": [{"id": "openai", "name": "Open AI"}],
            "default_provider": {"id": "openai", "name": "Open AI"},
        },
    ]
}


def _mock_ok(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=MODELS_URL,
        method="GET",
        status_code=httpx.codes.OK,
        json=_OK_RESPONSE,
    )


def test_list_models_parses_response(httpx_mock: HTTPXMock):
    # Given a mocked models endpoint
    _mock_ok(httpx_mock)

    # When listing models
    result = aai.LLMGateway().models.list()

    # Then the response is parsed into an LLMGatewayModelList
    assert isinstance(result, aai.LLMGatewayModelList)
    assert len(result.data) == 2
    first = result.data[0]
    assert first.id == "claude-sonnet-5"
    assert first.default_parameters.temperature == 1.0
    assert first.pricing.us.completions == 15.0
    assert first.pricing.eu.prompt == 3.3
    assert first.pricing.global_.completions == 15.0
    assert first.pricing.regional_increase_percent == 10.0


def test_list_models_handles_minimal_payload(httpx_mock: HTTPXMock):
    # Given a mocked endpoint with all optional fields omitted
    _mock_ok(httpx_mock)

    # When listing models
    result = aai.LLMGateway().models.list()

    # Then omitted optional fields default to None
    second = result.data[1]
    assert second.pricing.us is None
    assert second.pricing.eu is None
    assert second.pricing.regional_increase_percent is None
    assert second.default_parameters.temperature is None


def test_models_requires_explicit_list_call(httpx_mock: HTTPXMock):
    # Given a mocked models endpoint
    _mock_ok(httpx_mock)

    # When calling .list() explicitly (gateway.models itself is not iterable)
    result = aai.LLMGateway().models.list()

    # Then it returns the response envelope, matching openai-python's client.models.list()
    assert isinstance(result, aai.LLMGatewayModelList)
    ids = [m.id for m in result.data]
    assert ids == ["claude-sonnet-5", "gpt-4o"]
    assert not hasattr(aai.LLMGateway().models, "__iter__")


def test_gateway_uses_llm_gateway_base_url(httpx_mock: HTTPXMock):
    # Given a mocked models endpoint
    _mock_ok(httpx_mock)

    # When listing models
    aai.LLMGateway().models.list()

    # Then the request targets llm_gateway_base_url, not the generic base_url
    request = httpx_mock.get_requests()[0]
    assert str(request.url) == MODELS_URL
    assert aai.settings.llm_gateway_base_url != aai.settings.base_url


def test_list_models_raises_llm_gateway_error_on_500(httpx_mock: HTTPXMock):
    # Given a mocked 500 response with the real business-error envelope
    # ({"message", "code", "request_id", "metadata": {"errors": [...]}})
    httpx_mock.add_response(
        url=MODELS_URL,
        method="GET",
        status_code=httpx.codes.INTERNAL_SERVER_ERROR,
        json={
            "message": "something went wrong",
            "code": 500,
            "request_id": "req-abc-123",
        },
    )

    # When listing models
    with pytest.raises(aai.LLMGatewayError) as exc_info:
        aai.LLMGateway().models.list()

    # Then the error carries the server's status code, message, and request id
    error = exc_info.value
    assert error.status_code == httpx.codes.INTERNAL_SERVER_ERROR
    assert error.request_id == "req-abc-123"
    assert error.errors is None
    assert "something went wrong" in str(error)


def test_error_carries_metadata_errors_list(httpx_mock: HTTPXMock):
    # Given a mocked 400 response with metadata.errors populated
    httpx_mock.add_response(
        url=MODELS_URL,
        method="GET",
        status_code=httpx.codes.BAD_REQUEST,
        json={
            "message": "invalid request body",
            "code": 400,
            "request_id": "req-abc-124",
            "metadata": {"errors": ["target_languages is empty"]},
        },
    )

    # When listing models
    with pytest.raises(aai.LLMGatewayError) as exc_info:
        aai.LLMGateway().models.list()

    # Then .errors carries the validation messages
    assert exc_info.value.errors == ["target_languages is empty"]


def test_error_text_names_the_reasons(httpx_mock: HTTPXMock):
    # Given a refusal whose reasons are in the envelope's error list only
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.BAD_REQUEST,
        json={
            "message": "invalid request body",
            "code": 400,
            "request_id": "req-1",
            "metadata": {"errors": ["model a does not support stream", "b is empty"]},
        },
    )

    # When the request fails
    with pytest.raises(aai.LLMGatewayError) as exc_info:
        aai.LLMGateway().chat.completions.create(model="a", messages=[])

    # Then its text, which is what a log shows, names them
    assert str(exc_info.value) == (
        "invalid request body: model a does not support stream; b is empty"
    )
    assert exc_info.value.errors == ["model a does not support stream", "b is empty"]


def test_error_handles_legacy_auth_error_envelope(httpx_mock: HTTPXMock):
    # Given a mocked 401 response using the legacy auth-middleware envelope
    # ({"error", "status", "request_id"} — raised before any route handler runs)
    httpx_mock.add_response(
        url=MODELS_URL,
        method="GET",
        status_code=httpx.codes.UNAUTHORIZED,
        json={
            "error": "Authentication error, API token missing/invalid",
            "status": "error",
            "request_id": "req-abc-125",
        },
    )

    # When listing models
    with pytest.raises(aai.LLMGatewayError) as exc_info:
        aai.LLMGateway().models.list()

    # Then the legacy shape still resolves to a normal LLMGatewayError
    error = exc_info.value
    assert error.status_code == httpx.codes.UNAUTHORIZED
    assert error.request_id == "req-abc-125"
    assert "Authentication error" in str(error)


def test_list_models_raises_on_malformed_error_body(httpx_mock: HTTPXMock):
    # Given a mocked 500 response with a non-JSON body
    httpx_mock.add_response(
        url=MODELS_URL,
        method="GET",
        status_code=httpx.codes.INTERNAL_SERVER_ERROR,
        content=b"upstream timeout",
    )

    # When listing models
    with pytest.raises(aai.LLMGatewayError) as exc_info:
        aai.LLMGateway().models.list()

    # Then a fallback message is still raised
    error = exc_info.value
    assert error.status_code == httpx.codes.INTERNAL_SERVER_ERROR
    assert "upstream timeout" in str(error)


_COMPLETION_RESPONSE = {
    "request_id": "req-completion-1",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Hello there."},
        }
    ],
    "usage": {
        "input_tokens": 10,
        "prompt_tokens": 10,
        "output_tokens": 5,
        "completion_tokens": 5,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
        "completion_tokens_details": {
            "reasoning_tokens": 0,
            "audio_tokens": 0,
            "accepted_prediction_tokens": 0,
            "rejected_prediction_tokens": 0,
        },
    },
    "http_status_code": 200,
    "response_time": 123456789,
    "llm_status_code": 200,
}


def test_chat_completions_create_parses_response(httpx_mock: HTTPXMock):
    # Given a mocked non-streaming completions endpoint
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_COMPLETION_RESPONSE,
    )

    # When creating a completion
    result = aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
    )

    # Then the response is parsed into an LLMGatewayChatCompletion
    assert isinstance(result, aai.LLMGatewayChatCompletion)
    assert result.request_id == "req-completion-1"
    assert result.choices[0].message.content == "Hello there."
    assert result.usage.total_tokens == 15
    assert result.response_time == 123456789


def test_chat_completions_create_sends_extension_kwargs(httpx_mock: HTTPXMock):
    # Given a mocked completions endpoint
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_COMPLETION_RESPONSE,
    )

    # When creating a completion with AssemblyAI extension kwargs
    aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
        fallbacks=[
            {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
        ],
        zero_data_retention=True,
        transcript_id="transcript-123",
    )

    # Then the extension fields land in the posted JSON body untouched
    body = httpx_mock.get_requests()[0].read()
    import json as _json

    payload = _json.loads(body)
    assert payload["zero_data_retention"] is True
    assert payload["transcript_id"] == "transcript-123"
    assert payload["fallbacks"][0]["model"] == "gpt-4o"
    assert payload["stream"] is False


def test_chat_completions_stream_yields_chunks(httpx_mock: HTTPXMock):
    # Given a mocked streaming completions endpoint (OpenAI-shaped SSE)
    chunk1 = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "claude-sonnet-5",
        "service_tier": None,
        "system_fingerprint": None,
        "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}],
        "usage": None,
        "obfuscation": "",
    }
    chunk2 = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "claude-sonnet-5",
        "service_tier": None,
        "system_fingerprint": None,
        "choices": [
            {"index": 0, "delta": {"content": " there."}, "finish_reason": "stop"}
        ],
        "usage": None,
        "obfuscation": "",
    }
    import json as _json

    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        stream=IteratorStream(
            [
                f"data: {_json.dumps(chunk1)}\n\n".encode(),
                f"data: {_json.dumps(chunk2)}\n\n".encode(),
                b"data: [DONE]\n\n",
            ]
        ),
        headers={"content-type": "text/event-stream"},
    )

    # When creating a streaming completion
    chunks = list(
        aai.LLMGateway().chat.completions.create(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
    )

    # Then it yields parsed chunks and stops at [DONE]
    assert len(chunks) == 2
    assert all(isinstance(c, aai.LLMGatewayCompletionChunk) for c in chunks)
    assert chunks[0].choices[0].delta.content == "Hello"
    assert chunks[1].choices[0].finish_reason == "stop"


def test_chat_completions_stream_raises_on_setup_error(httpx_mock: HTTPXMock):
    # Given a mocked 500 response before any streaming bytes are sent
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.INTERNAL_SERVER_ERROR,
        json={"message": "something went wrong", "code": 500, "request_id": "req-x"},
    )

    # When creating a streaming completion and consuming the iterator
    with pytest.raises(aai.LLMGatewayError):
        list(
            aai.LLMGateway().chat.completions.create(
                model="claude-sonnet-5",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )


def _hello_event() -> bytes:
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "claude-sonnet-5",
        "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


def _cut_after(*pieces: bytes):
    """A response body that delivers `pieces`, then loses its connection."""
    yield from pieces
    raise httpx.RemoteProtocolError(
        "peer closed connection without sending complete message body"
    )


def test_chat_completions_stream_raises_llm_gateway_error_when_cut(
    httpx_mock: HTTPXMock,
):
    # Given a stream whose connection drops after the first chunk
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        stream=IteratorStream(_cut_after(_hello_event())),
        headers={"content-type": "text/event-stream"},
    )
    stream = aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
    )

    # When consuming it
    received = []
    with pytest.raises(aai.LLMGatewayError) as exc:
        for chunk in stream:
            received.append(chunk.choices[0].delta.content)

    # Then the chunks before the cut arrive, and the cut raises the SDK's
    # error rather than a raw httpx one, keeping the transport error as cause
    assert received == ["Hello"]
    assert "cut" in str(exc.value)
    assert exc.value.status_code == 200
    assert isinstance(exc.value.__cause__, httpx.RemoteProtocolError)


def test_chat_completions_stream_is_read_to_its_end(httpx_mock: HTTPXMock):
    # Given a stream whose body ends in a packet of its own, after `[DONE]`
    ended = []

    def body():
        yield _hello_event()
        yield b"data: [DONE]\n\n"
        ended.append(True)

    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        stream=IteratorStream(body()),
        headers={"content-type": "text/event-stream"},
    )

    # When consuming it
    stream = aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
    )
    received = [chunk.choices[0].delta.content for chunk in stream]

    # Then the body is read to its end, without which httpx would close the
    # connection instead of keeping it for the next request
    assert received == ["Hello"]
    assert ended == [True]


def test_chat_completions_stream_ignores_a_cut_after_done(httpx_mock: HTTPXMock):
    # Given a stream whose connection drops after `[DONE]`
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        stream=IteratorStream(_cut_after(_hello_event(), b"data: [DONE]\n\n")),
        headers={"content-type": "text/event-stream"},
    )

    # When consuming it
    stream = aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
    )
    received = [chunk.choices[0].delta.content for chunk in stream]

    # Then the answer is complete, and nothing is raised
    assert received == ["Hello"]


# The settings of a client, and the read timeouts of its buffered requests and
# of its streams.
TIMEOUTS = [
    pytest.param({}, 600.0, 30.0, id="default"),
    pytest.param({"llm_gateway_http_timeout": 5.0}, 5.0, 5.0, id="set"),
    pytest.param(
        {"llm_gateway_http_timeout": 30.0}, 30.0, 30.0, id="set-to-the-default"
    ),
]


@pytest.mark.parametrize("settings, buffered, streamed", TIMEOUTS)
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
def test_read_timeouts(httpx_mock: HTTPXMock, settings, buffered, streamed):
    # Given a client with these settings
    httpx_mock.add_response(status_code=httpx.codes.BAD_REQUEST, json={})
    gateway = aai.LLMGateway(
        client=aai.Client(settings=aai.Settings(api_key="test", **settings))
    )
    messages = [{"role": "user", "content": "Hi"}]

    # When it sends each kind of request
    for request in (
        lambda: gateway.chat.completions.create(model="gpt-5.5", messages=messages),
        lambda: gateway.understanding.create(transcript_id="t1", request={}),
        lambda: gateway.decisions.create(model="gpt-6-luna", input="", questions=[]),
        lambda: list(
            gateway.chat.completions.create(
                model="gpt-5.5", messages=messages, stream=True
            )
        ),
    ):
        with pytest.raises(aai.LLMGatewayError):
            request()

    # Then a buffered one waits for the whole answer, and a stream for a chunk
    timeouts = [r.extensions["timeout"] for r in httpx_mock.get_requests()]
    assert [t["read"] for t in timeouts] == [buffered, buffered, buffered, streamed]
    assert {t["connect"] for t in timeouts} == {streamed}


_UNDERSTANDING_RESPONSE = {
    "speech_understanding": {
        "request": {"speaker_identification": {"speaker_type": "name"}},
        "response": {
            "speaker_identification": {
                "status": "success",
                "mapping": {"A": "John Doe"},
            }
        },
    },
    "utterances": [{"speaker": "John Doe", "text": "Hello"}],
    "request_id": "req-understanding-1",
}


def test_understanding_create_parses_response(httpx_mock: HTTPXMock):
    # Given a mocked understanding endpoint
    httpx_mock.add_response(
        url=UNDERSTANDING_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_UNDERSTANDING_RESPONSE,
    )

    # When running speaker identification against an existing transcript
    result = aai.LLMGateway().understanding.create(
        transcript_id="transcript-123",
        request={"speaker_identification": {"speaker_type": "name"}},
    )

    # Then the response is parsed into an LLMGatewayUnderstandingResponse
    assert isinstance(result, aai.LLMGatewayUnderstandingResponse)
    assert result.request_id == "req-understanding-1"
    assert result.utterances[0]["speaker"] == "John Doe"
    assert result.speech_understanding["response"]["speaker_identification"][
        "mapping"
    ] == {"A": "John Doe"}


def test_understanding_create_sends_transcript_id_and_request(httpx_mock: HTTPXMock):
    # Given a mocked understanding endpoint
    httpx_mock.add_response(
        url=UNDERSTANDING_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_UNDERSTANDING_RESPONSE,
    )

    # When calling create()
    aai.LLMGateway().understanding.create(
        transcript_id="transcript-123",
        request={"speaker_identification": {"speaker_type": "name", "effort": "low"}},
    )

    # Then the posted body carries transcript_id and the nested feature request
    import json as _json

    payload = _json.loads(httpx_mock.get_requests()[0].read())
    assert payload["transcript_id"] == "transcript-123"
    assert (
        payload["speech_understanding"]["request"]["speaker_identification"]["effort"]
        == "low"
    )


def test_understanding_validate_returns_none_on_success(httpx_mock: HTTPXMock):
    # Given a mocked validate endpoint returning an empty 200
    httpx_mock.add_response(
        url=UNDERSTANDING_VALIDATE_URL,
        method="POST",
        status_code=httpx.codes.OK,
    )

    # When validating a request
    result = aai.LLMGateway().understanding.validate(
        request={"speaker_identification": {"speaker_type": "role"}}
    )

    # Then it returns None
    assert result is None


def test_understanding_validate_raises_with_errors_list(httpx_mock: HTTPXMock):
    # Given a mocked validate endpoint returning a 400 with validation messages
    httpx_mock.add_response(
        url=UNDERSTANDING_VALIDATE_URL,
        method="POST",
        status_code=httpx.codes.BAD_REQUEST,
        json={
            "message": "invalid request body",
            "code": 400,
            "request_id": "req-validate-1",
            "metadata": {"errors": ["target_languages is empty"]},
        },
    )

    # When validating an invalid request
    with pytest.raises(aai.LLMGatewayError) as exc_info:
        aai.LLMGateway().understanding.validate(request={"translation": {}})

    # Then .errors carries the validation messages
    assert exc_info.value.errors == ["target_languages is empty"]


def test_create_fallbacks_sent_as_given(httpx_mock: HTTPXMock):
    # Given a mocked completions endpoint
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_COMPLETION_RESPONSE,
    )

    # When creating a completion with the API-expected fallbacks shape
    aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
        fallbacks=[
            {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
        ],
    )

    # Then it is forwarded into the request body untouched
    import json as _json

    payload = _json.loads(httpx_mock.get_requests()[0].read())
    assert payload["fallbacks"] == [
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
    ]


def test_create_without_fallbacks_omits_field(httpx_mock: HTTPXMock):
    # Given a mocked completions endpoint
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_COMPLETION_RESPONSE,
    )

    # When creating a completion without fallbacks
    aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
    )

    # Then the field is omitted entirely, not sent as null
    import json as _json

    payload = _json.loads(httpx_mock.get_requests()[0].read())
    assert "fallbacks" not in payload


# The gateway is written in Go, where a nil slice/map marshals as `null` rather
# than `[]`/`{}`. An explicit null bypasses a pydantic field default, so each
# collection on the response path has to tolerate it.


def test_list_models_tolerates_null_data(httpx_mock: HTTPXMock):
    # Given a models response whose `data` slice came back null
    httpx_mock.add_response(
        url=MODELS_URL,
        method="GET",
        status_code=httpx.codes.OK,
        json={"data": None},
    )

    # When listing models
    result = aai.LLMGateway().models.list()

    # Then it parses to an empty list rather than raising
    assert result.data == []


def test_list_models_tolerates_null_model_collections(httpx_mock: HTTPXMock):
    # Given a model entry whose list fields all came back null
    httpx_mock.add_response(
        url=MODELS_URL,
        method="GET",
        status_code=httpx.codes.OK,
        json={
            "data": [
                {
                    "id": "claude-sonnet-5",
                    "name": "Claude Sonnet 5",
                    "description": "",
                    "default_parameters": {},
                    "supported_parameters": None,
                    "top_provider": {
                        "is_moderated": False,
                        "context_length": 200000,
                        "max_completion_tokens": 8192,
                    },
                    "context_length": 200000,
                    "pricing": {"global": {"completions": 15.0, "prompt": 3.0}},
                    "creator": "anthropic",
                    "retirement_date": 0,
                    "available_regions": None,
                    "providers": None,
                    "default_provider": {"id": "bedrock", "name": "AWS Bedrock"},
                }
            ]
        },
    )

    # When listing models
    model = aai.LLMGateway().models.list().data[0]

    # Then every null collection defaults to empty
    assert model.supported_parameters == []
    assert model.available_regions == []
    assert model.providers == []


def test_chat_completions_tolerates_null_choices(httpx_mock: HTTPXMock):
    # Given a completion whose `choices` slice came back null
    response = dict(_COMPLETION_RESPONSE, choices=None)
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=response,
    )

    # When creating a completion
    result = aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
    )

    # Then it parses to an empty list rather than raising
    assert result.choices == []


def test_chat_completions_tolerates_usage_without_token_details(
    httpx_mock: HTTPXMock,
):
    # Given a completion whose usage omits the OpenAI-shaped detail objects
    response = dict(
        _COMPLETION_RESPONSE,
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=response,
    )

    # When creating a completion
    result = aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
    )

    # Then the totals still parse and the detail objects are None
    assert result.usage.total_tokens == 15
    assert result.usage.prompt_tokens_details is None
    assert result.usage.completion_tokens_details is None


def test_understanding_tolerates_null_speech_understanding(httpx_mock: HTTPXMock):
    # Given an understanding response whose `speech_understanding` map came back null
    httpx_mock.add_response(
        url=UNDERSTANDING_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json={"speech_understanding": None, "request_id": "req-1"},
    )

    # When running understanding
    result = aai.LLMGateway().understanding.create(
        transcript_id="transcript-1",
        request={"translation": {"target_languages": ["es"]}},
    )

    # Then it parses to an empty dict rather than raising
    assert result.speech_understanding == {}


def test_chat_completions_preserves_unknown_server_fields(httpx_mock: HTTPXMock):
    # Given a completion carrying a field this SDK version doesn't model
    response = dict(_COMPLETION_RESPONSE, brand_new_field={"nested": 1})
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=response,
    )

    # When creating a completion
    result = aai.LLMGateway().chat.completions.create(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "Hi"}],
    )

    # Then the unknown field is still reachable, not dropped
    assert result.brand_new_field == {"nested": 1}


def test_stream_chunk_exposes_tool_call_delta(httpx_mock: HTTPXMock):
    # Given a Claude-shaped streaming chunk carrying a fragmented tool call
    # (see the gateway's pkg/models/claude/stream.go Delta/OpenAIToolCalls)
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "claude-haiku-4-5-20251001",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"ci',
                            },
                        }
                    ],
                },
                "finish_reason": None,
            }
        ],
    }
    import json as _json

    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        stream=IteratorStream(
            [f"data: {_json.dumps(chunk)}\n\n".encode(), b"data: [DONE]\n\n"]
        ),
        headers={"content-type": "text/event-stream"},
    )

    # When consuming the stream
    chunks = list(
        aai.LLMGateway().chat.completions.create(
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            stream=True,
        )
    )

    # Then the delta's role and tool-call fragment are typed and reachable
    delta = chunks[0].choices[0].delta
    assert delta.role == "assistant"
    assert delta.content is None
    tool_call = delta.tool_calls[0]
    assert isinstance(tool_call, models.LLMGatewayChunkToolCall)
    assert tool_call.index == 0
    assert tool_call.id == "call_1"
    assert tool_call.function.name == "get_weather"
    # arguments stream in fragments; the SDK doesn't reassemble them
    assert tool_call.function.arguments == '{"ci'


_DECISION_QUESTIONS = [
    {
        "type": "predicate",
        "name": "escalated",
        "instructions": "Was the call escalated?",
    },
    {
        "type": "choice",
        "name": "sentiment",
        "instructions": "Overall caller sentiment",
        "choices": [
            {"value": "positive", "description": "Caller was satisfied"},
            {"value": "negative", "description": "Caller was unhappy"},
        ],
    },
    {
        "type": "score",
        "name": "politeness",
        "instructions": "How polite was the agent?",
        "levels": [
            {"label": "rude", "description": "Agent was rude"},
            {"label": "polite", "description": "Agent was polite"},
        ],
    },
]

_DECISION_RESPONSE = {
    "request_id": "req-decision-1",
    "model": "gpt-6-luna",
    "answers": [
        {"type": "predicate", "name": "escalated", "probability": 0.12},
        {
            "type": "choice",
            "name": "sentiment",
            "choice": "positive",
            "confidence": 0.9,
            "probabilities": [
                {"value": "positive", "probability": 0.9},
                {"value": "negative", "probability": 0.1},
            ],
        },
        {
            "type": "score",
            "name": "politeness",
            "score": 0.8,
            "probabilities": [
                {"value": 0, "label": "rude", "probability": 0.2},
                {"value": 1, "label": "polite", "probability": 0.8},
            ],
        },
    ],
    "usage": {
        "input_tokens": 120,
        "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 0},
        "output_tokens": 3,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 123,
    },
}


def test_decisions_create_parses_response(httpx_mock: HTTPXMock):
    # Given a mocked decisions endpoint
    httpx_mock.add_response(
        url=DECISIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_DECISION_RESPONSE,
    )

    # When asking predicate, choice, and score questions
    result = aai.LLMGateway().decisions.create(
        model="gpt-6-luna",
        input="Agent: Hello! Caller: Thanks, that fixed it.",
        questions=_DECISION_QUESTIONS,
    )

    # Then the response is parsed into an LLMGatewayDecisionResponse
    assert isinstance(result, aai.LLMGatewayDecisionResponse)
    assert result.request_id == "req-decision-1"
    assert result.model == "gpt-6-luna"
    predicate, choice, score = result.answers
    assert isinstance(predicate, aai.LLMGatewayDecisionAnswer)
    assert predicate.probability == 0.12
    assert choice.choice == "positive"
    assert choice.confidence == 0.9
    assert score.score == 0.8
    assert result.usage.input_tokens_details.cached_tokens == 100
    assert result.usage.total_tokens == 123


def test_decisions_probability_value_keeps_wire_type(httpx_mock: HTTPXMock):
    # Given a response with string choice values and integer level indexes
    httpx_mock.add_response(
        url=DECISIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_DECISION_RESPONSE,
    )

    # When creating a decision
    result = aai.LLMGateway().decisions.create(
        model="gpt-6-luna", input="...", questions=_DECISION_QUESTIONS
    )

    # Then each probability value keeps the type it was sent with
    assert result.answers[1].probabilities[0].value == "positive"
    assert result.answers[2].probabilities[1].value == 1
    assert isinstance(result.answers[2].probabilities[1].value, int)
    assert result.answers[2].probabilities[1].label == "polite"


def test_decisions_create_sends_body_and_extension_kwargs(httpx_mock: HTTPXMock):
    # Given a mocked decisions endpoint
    httpx_mock.add_response(
        url=DECISIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_DECISION_RESPONSE,
    )

    # When passing named options and a field the SDK doesn't name
    aai.LLMGateway().decisions.create(
        model="gpt-6-luna",
        input=[{"role": "user", "content": "..."}],
        questions=_DECISION_QUESTIONS,
        prompt_cache_key="call-123",
        fallbacks=[{"model": "gpt-5.4"}],
        brand_new_param=True,
    )

    # Then every field reaches the wire unrenamed
    import json as _json

    payload = _json.loads(httpx_mock.get_requests()[0].read())
    assert payload == {
        "model": "gpt-6-luna",
        "input": [{"role": "user", "content": "..."}],
        "questions": _DECISION_QUESTIONS,
        "prompt_cache_key": "call-123",
        "fallbacks": [{"model": "gpt-5.4"}],
        "brand_new_param": True,
    }


def test_decisions_create_omits_unset_named_options(httpx_mock: HTTPXMock):
    # Given a mocked decisions endpoint
    httpx_mock.add_response(
        url=DECISIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_DECISION_RESPONSE,
    )

    # When passing only the required fields
    aai.LLMGateway().decisions.create(
        model="gpt-6-luna", input="...", questions=_DECISION_QUESTIONS
    )

    # Then no optional field is sent as null
    import json as _json

    payload = _json.loads(httpx_mock.get_requests()[0].read())
    assert set(payload) == {"model", "input", "questions"}


def test_decisions_tolerates_null_answers(httpx_mock: HTTPXMock):
    # Given a response whose answers slice was nil on the Go side
    httpx_mock.add_response(
        url=DECISIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=dict(_DECISION_RESPONSE, answers=None),
    )

    # When creating a decision
    result = aai.LLMGateway().decisions.create(
        model="gpt-6-luna", input="...", questions=_DECISION_QUESTIONS
    )

    # Then answers parses as an empty list
    assert result.answers == []


def test_decisions_preserves_unknown_server_fields(httpx_mock: HTTPXMock):
    # Given a decision response carrying fields this SDK version doesn't model
    response = dict(_DECISION_RESPONSE, brand_new_field={"nested": 1})
    response["answers"] = [dict(_DECISION_RESPONSE["answers"][0], rationale="...")]
    httpx_mock.add_response(
        url=DECISIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=response,
    )

    # When creating a decision
    result = aai.LLMGateway().decisions.create(
        model="gpt-6-luna", input="...", questions=_DECISION_QUESTIONS
    )

    # Then the unknown fields are still reachable, not dropped
    assert result.brand_new_field == {"nested": 1}
    assert result.answers[0].rationale == "..."


def test_decisions_create_raises_with_errors_list(httpx_mock: HTTPXMock):
    # Given a mocked decisions endpoint returning a 400 with validation messages
    httpx_mock.add_response(
        url=DECISIONS_URL,
        method="POST",
        status_code=httpx.codes.BAD_REQUEST,
        json={
            "message": "invalid request body",
            "code": 400,
            "request_id": "req-decision-2",
            "metadata": {"errors": ["questions[0].name: is required"]},
        },
    )

    # When sending an invalid request
    with pytest.raises(aai.LLMGatewayError) as exc_info:
        aai.LLMGateway().decisions.create(
            model="gpt-6-luna",
            input="...",
            questions=[{"type": "predicate", "name": "", "instructions": "?"}],
        )

    # Then the error carries the status, request id, and validation messages
    assert exc_info.value.status_code == 400
    assert exc_info.value.request_id == "req-decision-2"
    assert exc_info.value.errors == ["questions[0].name: is required"]
