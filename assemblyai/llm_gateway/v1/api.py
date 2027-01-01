import json
from typing import Any, Dict, Iterator, List, Optional, Union

import httpx

from ... import types
from . import models

ENDPOINT_MODELS = "/v1/models"
ENDPOINT_CHAT_COMPLETIONS = "/v1/chat/completions"
ENDPOINT_UNDERSTANDING = "/v1/understanding"
ENDPOINT_UNDERSTANDING_VALIDATE = "/v1/understanding/validate"
ENDPOINT_DECISIONS = "/v1/decisions"


def _error_from_response(response: httpx.Response) -> types.LLMGatewayError:
    """
    Builds an `LLMGatewayError` from a non-200 response.

    The service uses two envelopes: business errors
    (`{"message", "code", "request_id", "metadata": {"errors": [...]}}`, from
    route handlers) and 401s raised by auth middleware before a request
    reaches a handler (`{"error", "status", "request_id"}`). Both are
    detected here. A missing or unparsable body falls back to the raw
    response text or a generic message.
    """
    request_id: Optional[str] = None
    message: Optional[str] = None
    errors: Optional[List[str]] = None

    try:
        body = response.json()
        if isinstance(body, dict):
            request_id = body.get("request_id")
            if "message" in body:
                message = body.get("message")
                metadata = body.get("metadata")
                if isinstance(metadata, dict) and isinstance(
                    metadata.get("errors"), list
                ):
                    errors = metadata["errors"]
            elif "error" in body:
                message = body.get("error")
    except Exception:
        message = response.text or None

    if not message:
        message = f"LLM Gateway request failed with status {response.status_code}"
    if errors:
        # The message of a refused request is only "invalid request body". The
        # reasons are part of the text, which is what a log or traceback shows.
        message = f"{message}: {'; '.join(str(error) for error in errors)}"

    return types.LLMGatewayError(
        message,
        status_code=response.status_code,
        request_id=request_id,
        errors=errors,
    )


def _cut_error(error: Exception) -> types.LLMGatewayError:
    """The error for a stream whose body is cut mid-way: retry the request."""

    return types.LLMGatewayError(
        f"The stream was cut before it completed ({type(error).__name__}). "
        "Retry the request.",
        status_code=200,
    )


def _iter_stream_lines(response: httpx.Response) -> Iterator[str]:
    """Yields the body's lines, raising `LLMGatewayError` if it is cut."""

    try:
        yield from response.iter_lines()
    except httpx.TransportError as error:
        raise _cut_error(error) from error


def _read_to_end(lines: Iterator[str]) -> None:
    """
    Reads what is left of a stream after its `[DONE]`.

    httpx keeps a connection for the next request only if the response was read
    to its end, and the end can arrive in a packet of its own. The answer is
    complete by then, so a cut here is not an error.
    """

    try:
        for _ in lines:
            pass
    except types.LLMGatewayError:
        pass


def list_models(
    client: httpx.Client,
    *,
    base_url: str,
    timeout: float,
) -> models.LLMGatewayModelList:
    """
    Lists the models available through the LLM Gateway.

    Args:
        client: the HTTP client (carries the `authorization` header, though
            this endpoint does not require one).
        base_url: the LLM Gateway base URL, e.g. `https://llmgw.us.assemblyai.com`.
        timeout: per-request timeout in seconds.

    Raises: `LLMGatewayError` on any non-200 response.
    """
    response = client.get(
        base_url.rstrip("/") + ENDPOINT_MODELS,
        timeout=timeout,
    )

    if response.status_code != httpx.codes.OK:
        raise _error_from_response(response)

    return models.LLMGatewayModelList.parse_obj(response.json())


def create_completion(
    client: httpx.Client,
    *,
    base_url: str,
    timeout: Union[float, httpx.Timeout],
    body: Dict[str, Any],
) -> models.LLMGatewayChatCompletion:
    """
    Posts a non-streaming chat completion request.

    Raises: `LLMGatewayError` on any non-200 response.
    """

    response = client.post(
        base_url.rstrip("/") + ENDPOINT_CHAT_COMPLETIONS,
        json=body,
        timeout=timeout,
    )

    if response.status_code != httpx.codes.OK:
        raise _error_from_response(response)

    return models.LLMGatewayChatCompletion.parse_obj(response.json())


def stream_completion(
    client: httpx.Client,
    *,
    base_url: str,
    timeout: float,
    body: Dict[str, Any],
) -> Iterator[models.LLMGatewayCompletionChunk]:
    """
    Posts a streaming chat completion request and yields parsed chunks.

    Chunk parsing is verified against OpenAI-routed models only (`data: {...}`
    SSE lines terminated by `data: [DONE]`); other providers' streaming
    framing was not verified and may not parse into `LLMGatewayCompletionChunk`.

    Raises: `LLMGatewayError` if the request fails before any bytes stream,
        or if the body is cut mid-stream (a dropped connection, a protocol
        error or a read timeout).
    """
    with client.stream(
        "POST",
        base_url.rstrip("/") + ENDPOINT_CHAT_COMPLETIONS,
        json=body,
        timeout=timeout,
    ) as response:
        if response.status_code != httpx.codes.OK:
            response.read()
            raise _error_from_response(response)

        lines = _iter_stream_lines(response)
        for line in lines:
            if not line.startswith("data: "):
                continue
            payload = line[len("data: ") :].strip()
            if payload == "[DONE]":
                _read_to_end(lines)
                break
            yield models.LLMGatewayCompletionChunk.parse_obj(json.loads(payload))


def create_understanding(
    client: httpx.Client,
    *,
    base_url: str,
    timeout: Union[float, httpx.Timeout],
    body: Dict[str, Any],
) -> models.LLMGatewayUnderstandingResponse:
    """
    Runs speech understanding features against an existing transcript.

    Raises: `LLMGatewayError` on any non-200 response.
    """
    response = client.post(
        base_url.rstrip("/") + ENDPOINT_UNDERSTANDING,
        json=body,
        timeout=timeout,
    )

    if response.status_code != httpx.codes.OK:
        raise _error_from_response(response)

    return models.LLMGatewayUnderstandingResponse.parse_obj(response.json())


def validate_understanding(
    client: httpx.Client,
    *,
    base_url: str,
    timeout: float,
    body: Dict[str, Any],
) -> None:
    """
    Validates a speech understanding request without running it.

    Raises: `LLMGatewayError` (with `.errors` populated) if the request is invalid.
    """
    response = client.post(
        base_url.rstrip("/") + ENDPOINT_UNDERSTANDING_VALIDATE,
        json=body,
        timeout=timeout,
    )

    if response.status_code != httpx.codes.OK:
        raise _error_from_response(response)


def create_decision(
    client: httpx.Client,
    *,
    base_url: str,
    timeout: Union[float, httpx.Timeout],
    body: Dict[str, Any],
) -> models.LLMGatewayDecisionResponse:
    """
    Answers a set of decision questions about an input.

    Raises: `LLMGatewayError` on any non-200 response.
    """
    response = client.post(
        base_url.rstrip("/") + ENDPOINT_DECISIONS,
        json=body,
        timeout=timeout,
    )

    if response.status_code != httpx.codes.OK:
        raise _error_from_response(response)

    return models.LLMGatewayDecisionResponse.parse_obj(response.json())
