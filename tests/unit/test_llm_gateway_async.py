import json

import httpx
import pytest
from pytest_httpx import HTTPXMock, IteratorStream

import assemblyai as aai

pytestmark = pytest.mark.asyncio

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
                "global": {"completions": 15.0, "prompt": 3.0},
            },
            "creator": "anthropic",
            "retirement_date": 0,
            "available_regions": ["us", "eu"],
            "providers": [{"id": "anthropic", "name": "Anthropic"}],
            "default_provider": {"id": "anthropic", "name": "Anthropic"},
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


async def test_list_models_parses_response(httpx_mock: HTTPXMock):
    # Given a mocked models endpoint
    _mock_ok(httpx_mock)

    # When listing models
    async with aai.AsyncLLMGateway() as gateway:
        result = await gateway.models.list()

    # Then the response is parsed into an LLMGatewayModelList
    assert isinstance(result, aai.LLMGatewayModelList)
    assert result.data[0].id == "claude-sonnet-5"
    assert result.data[0].pricing.global_.completions == 15.0


async def test_models_requires_explicit_list_call(httpx_mock: HTTPXMock):
    # Given a mocked models endpoint
    _mock_ok(httpx_mock)

    # When calling .list() explicitly (gateway.models itself is not iterable)
    async with aai.AsyncLLMGateway() as gateway:
        result = await gateway.models.list()

    # Then it returns the response envelope, matching openai-python's client.models.list()
    assert isinstance(result, aai.LLMGatewayModelList)
    assert [m.id for m in result.data] == ["claude-sonnet-5"]
    assert not hasattr(gateway.models, "__aiter__")


async def test_list_models_raises_llm_gateway_error_on_500(httpx_mock: HTTPXMock):
    # Given a mocked 500 response with the real business-error envelope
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
    async with aai.AsyncLLMGateway() as gateway:
        with pytest.raises(aai.LLMGatewayError) as exc_info:
            await gateway.models.list()

    # Then the error carries the server's status code, message, and request id
    error = exc_info.value
    assert error.status_code == httpx.codes.INTERNAL_SERVER_ERROR
    assert error.request_id == "req-abc-123"
    assert "something went wrong" in str(error)


async def test_error_handles_legacy_auth_error_envelope(httpx_mock: HTTPXMock):
    # Given a mocked 401 response using the legacy auth-middleware envelope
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
    async with aai.AsyncLLMGateway() as gateway:
        with pytest.raises(aai.LLMGatewayError) as exc_info:
            await gateway.models.list()

    # Then the legacy shape still resolves to a normal LLMGatewayError
    error = exc_info.value
    assert error.status_code == httpx.codes.UNAUTHORIZED
    assert error.request_id == "req-abc-125"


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
}


async def test_chat_completions_create_parses_response(httpx_mock: HTTPXMock):
    # Given a mocked non-streaming completions endpoint
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_COMPLETION_RESPONSE,
    )

    # When creating a completion
    async with aai.AsyncLLMGateway() as gateway:
        result = await gateway.chat.completions.create(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "Hi"}],
        )

    # Then the response is parsed into an LLMGatewayChatCompletion
    assert isinstance(result, aai.LLMGatewayChatCompletion)
    assert result.choices[0].message.content == "Hello there."


async def test_chat_completions_stream_yields_chunks(httpx_mock: HTTPXMock):
    # Given a mocked streaming completions endpoint (OpenAI-shaped SSE)
    chunk = {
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
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        stream=IteratorStream(
            [f"data: {json.dumps(chunk)}\n\n".encode(), b"data: [DONE]\n\n"]
        ),
        headers={"content-type": "text/event-stream"},
    )

    # When creating a streaming completion
    async with aai.AsyncLLMGateway() as gateway:
        stream = await gateway.chat.completions.create(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        chunks = [c async for c in stream]

    # Then it yields parsed chunks
    assert len(chunks) == 1
    assert chunks[0].choices[0].delta.content == "Hello"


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


async def test_chat_completions_stream_raises_llm_gateway_error_when_cut(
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

    # When consuming it
    received = []
    async with aai.AsyncLLMGateway() as gateway:
        stream = await gateway.chat.completions.create(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        with pytest.raises(aai.LLMGatewayError) as exc:
            async for chunk in stream:
                received.append(chunk.choices[0].delta.content)

    # Then the chunks before the cut arrive, and the cut raises the SDK's
    # error rather than a raw httpx one, keeping the transport error as cause
    assert received == ["Hello"]
    assert "cut" in str(exc.value)
    assert exc.value.status_code == 200
    assert isinstance(exc.value.__cause__, httpx.RemoteProtocolError)


async def test_chat_completions_stream_is_read_to_its_end(httpx_mock: HTTPXMock):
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
    async with aai.AsyncLLMGateway() as gateway:
        stream = await gateway.chat.completions.create(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        received = [chunk.choices[0].delta.content async for chunk in stream]

    # Then the body is read to its end, without which httpx would close the
    # connection instead of keeping it for the next request
    assert received == ["Hello"]
    assert ended == [True]


async def test_chat_completions_stream_ignores_a_cut_after_done(httpx_mock: HTTPXMock):
    # Given a stream whose connection drops after `[DONE]`
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        stream=IteratorStream(_cut_after(_hello_event(), b"data: [DONE]\n\n")),
        headers={"content-type": "text/event-stream"},
    )

    # When consuming it
    async with aai.AsyncLLMGateway() as gateway:
        stream = await gateway.chat.completions.create(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        received = [chunk.choices[0].delta.content async for chunk in stream]

    # Then the answer is complete, and nothing is raised
    assert received == ["Hello"]


@pytest.mark.parametrize(
    "settings, buffered, streamed",
    [({}, 600.0, 30.0), ({"llm_gateway_http_timeout": 5.0}, 5.0, 5.0)],
)
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
async def test_read_timeouts(httpx_mock: HTTPXMock, settings, buffered, streamed):
    # Given a client with these settings
    httpx_mock.add_response(status_code=httpx.codes.BAD_REQUEST, json={})
    messages = [{"role": "user", "content": "Hi"}]

    # When it sends each kind of request
    async with aai.AsyncClient(
        settings=aai.Settings(api_key="test", **settings)
    ) as client:
        gateway = aai.AsyncLLMGateway(client=client)
        for request in (
            gateway.chat.completions.create(model="gpt-5.5", messages=messages),
            gateway.understanding.create(transcript_id="t1", request={}),
            gateway.decisions.create(model="gpt-6-luna", input="", questions=[]),
        ):
            with pytest.raises(aai.LLMGatewayError):
                await request
        stream = await gateway.chat.completions.create(
            model="gpt-5.5", messages=messages, stream=True
        )
        with pytest.raises(aai.LLMGatewayError):
            [chunk async for chunk in stream]

    # Then a buffered one waits for the whole answer, and a stream for a chunk
    timeouts = [r.extensions["timeout"] for r in httpx_mock.get_requests()]
    assert [t["read"] for t in timeouts] == [buffered, buffered, buffered, streamed]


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


async def test_understanding_create_parses_response(httpx_mock: HTTPXMock):
    # Given a mocked understanding endpoint
    httpx_mock.add_response(
        url=UNDERSTANDING_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_UNDERSTANDING_RESPONSE,
    )

    # When running speaker identification against an existing transcript
    async with aai.AsyncLLMGateway() as gateway:
        result = await gateway.understanding.create(
            transcript_id="transcript-123",
            request={"speaker_identification": {"speaker_type": "name"}},
        )

    # Then the response is parsed into an LLMGatewayUnderstandingResponse
    assert isinstance(result, aai.LLMGatewayUnderstandingResponse)
    assert result.utterances[0]["speaker"] == "John Doe"


async def test_understanding_validate_returns_none_on_success(httpx_mock: HTTPXMock):
    # Given a mocked validate endpoint returning an empty 200
    httpx_mock.add_response(
        url=UNDERSTANDING_VALIDATE_URL,
        method="POST",
        status_code=httpx.codes.OK,
    )

    # When validating a request
    async with aai.AsyncLLMGateway() as gateway:
        result = await gateway.understanding.validate(
            request={"speaker_identification": {"speaker_type": "role"}}
        )

    # Then it returns None
    assert result is None


async def test_create_fallbacks_sent_as_given(httpx_mock: HTTPXMock):
    # Given a mocked completions endpoint
    httpx_mock.add_response(
        url=COMPLETIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_COMPLETION_RESPONSE,
    )

    # When creating a completion with the API-expected fallbacks shape
    async with aai.AsyncLLMGateway() as gateway:
        await gateway.chat.completions.create(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "Hi"}],
            fallbacks=[
                {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
            ],
        )

    # Then it is forwarded into the request body untouched
    payload = json.loads(httpx_mock.get_requests()[0].read())
    assert payload["fallbacks"] == [
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
    ]


async def test_aclose_closes_owned_client_only():
    # Given a gateway with its own client, and one sharing a caller-owned client
    async with aai.AsyncLLMGateway() as owned:
        pass
    assert owned.client.http_client.is_closed

    async with aai.AsyncClient(settings=aai.settings) as shared_client:
        async with aai.AsyncLLMGateway(client=shared_client) as gateway:
            pass
        # Then a caller-supplied client is left open for the caller to close
        assert not shared_client.http_client.is_closed


_DECISION_QUESTIONS = [
    {
        "type": "predicate",
        "name": "escalated",
        "instructions": "Was the call escalated?",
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


async def test_decisions_create_parses_response(httpx_mock: HTTPXMock):
    # Given a mocked decisions endpoint
    httpx_mock.add_response(
        url=DECISIONS_URL,
        method="POST",
        status_code=httpx.codes.OK,
        json=_DECISION_RESPONSE,
    )

    # When asking predicate and score questions
    async with aai.AsyncLLMGateway() as gateway:
        result = await gateway.decisions.create(
            model="gpt-6-luna",
            input="Agent: Hello! Caller: Thanks, that fixed it.",
            questions=_DECISION_QUESTIONS,
            model_region="global",
        )

    # Then the response is parsed and the request body carries every field
    assert isinstance(result, aai.LLMGatewayDecisionResponse)
    assert result.answers[0].probability == 0.12
    assert result.answers[1].probabilities[1].value == 1
    assert result.usage.total_tokens == 123
    payload = json.loads(httpx_mock.get_requests()[0].read())
    assert payload == {
        "model": "gpt-6-luna",
        "input": "Agent: Hello! Caller: Thanks, that fixed it.",
        "questions": _DECISION_QUESTIONS,
        "model_region": "global",
    }


async def test_decisions_create_raises_with_errors_list(httpx_mock: HTTPXMock):
    # Given a mocked decisions endpoint returning a 400 with validation messages
    httpx_mock.add_response(
        url=DECISIONS_URL,
        method="POST",
        status_code=httpx.codes.BAD_REQUEST,
        json={
            "message": "invalid request body",
            "code": 400,
            "request_id": "req-decision-2",
            "metadata": {
                "errors": ['model: "gpt-4o" is not supported on /v1/decisions']
            },
        },
    )

    # When sending a request for a model that doesn't serve decisions
    async with aai.AsyncLLMGateway() as gateway:
        with pytest.raises(aai.LLMGatewayError) as exc_info:
            await gateway.decisions.create(
                model="gpt-4o", input="...", questions=_DECISION_QUESTIONS
            )

    # Then the error carries the status and validation messages
    assert exc_info.value.status_code == 400
    assert exc_info.value.errors == [
        'model: "gpt-4o" is not supported on /v1/decisions'
    ]
