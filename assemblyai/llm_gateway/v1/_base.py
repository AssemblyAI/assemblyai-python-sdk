"""Logic shared by `client.py` and `async_client.py`.

Holds the request body shapes, so a wire-contract change lands in one place.
Everything here is I/O-free — the sync and async clients supply the HTTP
calls themselves.
"""

from typing import Any, Dict, List, Optional, Union

import httpx

from .params import LLMGatewayDecisionQuestionParam, LLMGatewayMessageParam

# How many seconds a request that is not streamed waits for its answer when
# `settings.llm_gateway_http_timeout` is not set.
_BUFFERED_READ_TIMEOUT = 600.0


class _BaseResource:
    """
    Shared base for the gateway's resource classes.

    Subclasses hold a gateway (sync or async) and implement the I/O.
    """

    def __init__(self, gateway: Any) -> None:
        self._gateway = gateway

    @property
    def _http_options(self) -> Dict[str, Any]:
        """The `base_url`/`timeout` keyword arguments every `api` call takes."""
        settings = self._gateway.client.settings

        return {
            "base_url": settings.llm_gateway_base_url,
            "timeout": settings.llm_gateway_http_timeout,
        }

    @property
    def _buffered_http_options(self) -> Dict[str, Any]:
        """
        The `_http_options` of a request whose answer is not streamed.

        Such an answer arrives when the model has written all of it, and until
        then the one read of the response has nothing to receive. The default
        timeout suits a connect or the next chunk of a stream and is too short
        for that.
        """
        settings = self._gateway.client.settings
        options = self._http_options

        if not settings._is_set("llm_gateway_http_timeout"):
            options["timeout"] = httpx.Timeout(
                settings.llm_gateway_http_timeout, read=_BUFFERED_READ_TIMEOUT
            )

        return options


def completion_body(
    *,
    model: str,
    messages: List[LLMGatewayMessageParam],
    stream: bool,
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Builds the request body of `POST /v1/chat/completions`."""
    return {
        "model": model,
        "messages": messages,
        "stream": stream,
        **extra,
    }


def understanding_body(
    *,
    transcript_id: str,
    request: Dict[str, Any],
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Builds the request body of `POST /v1/understanding`."""
    return {
        "transcript_id": transcript_id,
        "speech_understanding": {"request": request},
        **extra,
    }


def validate_body(
    *,
    request: Dict[str, Any],
    transcript_id: Optional[str],
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Builds the request body of `POST /v1/understanding/validate`."""
    body: Dict[str, Any] = {"speech_understanding": {"request": request}, **extra}
    if transcript_id is not None:
        body["transcript_id"] = transcript_id

    return body


def decision_body(
    *,
    model: str,
    input: Union[str, List[Dict[str, Any]]],
    questions: List[LLMGatewayDecisionQuestionParam],
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Builds the request body of `POST /v1/decisions`."""
    return {
        "model": model,
        "input": input,
        "questions": questions,
        **extra,
    }
