from __future__ import annotations

from types import TracebackType
from typing import (
    Any,
    AsyncIterator,
    Dict,
    List,
    Literal,
    Optional,
    Type,
    Union,
    overload,
)

from typing_extensions import Self

from ... import async_client as _async_client
from . import _base, async_api, models
from .params import LLMGatewayDecisionQuestionParam, LLMGatewayMessageParam


class AsyncModelsResource(_base._BaseResource):
    """The `models` resource of `AsyncLLMGateway`."""

    async def list(self) -> models.LLMGatewayModelList:
        """
        Lists the models available through the LLM Gateway.

        Raises: `LLMGatewayError` if the request fails.
        """
        return await async_api.list_models(
            self._gateway.client.http_client,
            **self._http_options,
        )


class AsyncCompletionsResource(_base._BaseResource):
    """The `chat.completions` resource of `AsyncLLMGateway`."""

    # Named keyword annotations below are for IDE/mypy discoverability only. They add no
    # runtime validation: unnamed fields still flow through **kwargs untouched, and the
    # gateway remains the sole source of truth for what a request accepts.
    @overload
    async def create(
        self,
        *,
        model: str,
        messages: List[LLMGatewayMessageParam],
        stream: Literal[False] = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        fallbacks: Optional[List[Dict[str, Any]]] = None,
        fallback_config: Optional[Dict[str, Any]] = None,
        zero_data_retention: Optional[bool] = None,
        transcript_id: Optional[str] = None,
        reasoning: Optional[Dict[str, Any]] = None,
        model_region: Optional[str] = None,
        fail_fast: Optional[bool] = None,
        max_timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> models.LLMGatewayChatCompletion: ...

    @overload
    async def create(
        self,
        *,
        model: str,
        messages: List[LLMGatewayMessageParam],
        stream: Literal[True],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        fallbacks: Optional[List[Dict[str, Any]]] = None,
        fallback_config: Optional[Dict[str, Any]] = None,
        zero_data_retention: Optional[bool] = None,
        transcript_id: Optional[str] = None,
        reasoning: Optional[Dict[str, Any]] = None,
        model_region: Optional[str] = None,
        fail_fast: Optional[bool] = None,
        max_timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> AsyncIterator[models.LLMGatewayCompletionChunk]: ...

    @overload
    async def create(
        self,
        *,
        model: str,
        messages: List[LLMGatewayMessageParam],
        stream: bool,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        fallbacks: Optional[List[Dict[str, Any]]] = None,
        fallback_config: Optional[Dict[str, Any]] = None,
        zero_data_retention: Optional[bool] = None,
        transcript_id: Optional[str] = None,
        reasoning: Optional[Dict[str, Any]] = None,
        model_region: Optional[str] = None,
        fail_fast: Optional[bool] = None,
        max_timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Union[
        models.LLMGatewayChatCompletion, AsyncIterator[models.LLMGatewayCompletionChunk]
    ]: ...

    async def create(
        self,
        *,
        model: str,
        messages: List[LLMGatewayMessageParam],
        stream: bool = False,
        **kwargs: Any,
    ) -> Union[
        models.LLMGatewayChatCompletion, AsyncIterator[models.LLMGatewayCompletionChunk]
    ]:
        """
        Creates a chat completion.

        `messages` are plain dicts (see `LLMGatewayMessageParam`), e.g.
        `[{"role": "user", "content": "..."}]`. Extra keyword arguments —
        `max_tokens`, `temperature`, `tools`, `fallbacks`, `fallback_config`,
        `zero_data_retention`, `transcript_id`, `reasoning`, and any other
        field the API accepts — are forwarded directly into the request body.
        `fallbacks` is a list of dicts, each with the API's expected shape,
        e.g. `[{"model": "gpt-4o", "messages": [...]}]`.

        With `stream=True`, resolves to an async iterator of
        `LLMGatewayCompletionChunk` instead of a single
        `LLMGatewayChatCompletion`. Chunk parsing is verified for
        OpenAI-routed models only. A model that doesn't support streaming
        answers with a single non-streamed response instead; the iterator
        then raises `LLMGatewayError`.

        Raises: `LLMGatewayError` if the request fails. A stream sends its
            request when iteration starts, so for a stream the iteration
            raises it: before the first chunk if the request is refused, or
            after the chunks already received if the body is cut mid-stream
            (retry the request then).
        """
        body = _base.completion_body(
            model=model, messages=messages, stream=stream, extra=kwargs
        )

        if stream:
            return async_api.stream_completion(
                self._gateway.client.http_client,
                body=body,
                **self._http_options,
            )

        return await async_api.create_completion(
            self._gateway.client.http_client,
            body=body,
            **self._http_options,
        )


class AsyncChatResource:
    """The `chat` resource of `AsyncLLMGateway`."""

    def __init__(self, gateway: "AsyncLLMGateway") -> None:
        self.completions = AsyncCompletionsResource(gateway)


class AsyncUnderstandingResource(_base._BaseResource):
    """The `understanding` resource of `AsyncLLMGateway`."""

    async def create(
        self,
        *,
        transcript_id: str,
        request: Dict[str, Any],
        **kwargs: Any,
    ) -> models.LLMGatewayUnderstandingResponse:
        """
        Runs speech understanding features against an existing transcript.

        `request` is the `speech_understanding.request` feature config, e.g.
        `{"speaker_identification": {"speaker_type": "name"}}` — a plain
        dict, since the server itself has no fixed schema for it.

        Raises: `LLMGatewayError` if the request fails.
        """
        return await async_api.create_understanding(
            self._gateway.client.http_client,
            body=_base.understanding_body(
                transcript_id=transcript_id, request=request, extra=kwargs
            ),
            **self._http_options,
        )

    async def validate(
        self,
        *,
        request: Dict[str, Any],
        transcript_id: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """
        Validates a speech understanding request without running it.

        Returns `None` if the request is valid. Note this still requires
        the same authorization/balance as a real `create()` call — it is
        not a free dry run.

        Raises: `LLMGatewayError` (with `.errors` populated with the
            validation messages) if the request is invalid.
        """
        await async_api.validate_understanding(
            self._gateway.client.http_client,
            body=_base.validate_body(
                request=request, transcript_id=transcript_id, extra=kwargs
            ),
            **self._http_options,
        )


class AsyncDecisionsResource(_base._BaseResource):
    """The `decisions` resource of `AsyncLLMGateway`."""

    # Named keyword annotations below are for IDE/mypy discoverability only. They add no
    # runtime validation: unnamed fields still flow through **kwargs untouched, and the
    # gateway remains the sole source of truth for what a request accepts.
    async def create(
        self,
        *,
        model: str,
        input: Union[str, List[Dict[str, Any]]],
        questions: List[LLMGatewayDecisionQuestionParam],
        prompt_cache_key: Optional[str] = None,
        prompt_cache_options: Optional[Dict[str, Any]] = None,
        provider: Optional[str] = None,
        fallbacks: Optional[List[Dict[str, Any]]] = None,
        fallback_config: Optional[Dict[str, Any]] = None,
        model_region: Optional[str] = None,
        **kwargs: Any,
    ) -> models.LLMGatewayDecisionResponse:
        """
        Answers a set of predicate, choice, or score questions about an input.

        `input` is a string or a list of input item dicts. `questions` are
        plain dicts (see `LLMGatewayDecisionQuestionParam`), e.g.
        `[{"type": "choice", "name": "sentiment", "instructions": "...",
        "choices": [{"value": "positive", "description": "..."}, ...]}]`.
        Each answer in the response carries its question's `name`. Extra
        keyword arguments are forwarded directly into the request body.

        Raises: `LLMGatewayError` if the request fails.
        """
        named = {
            "prompt_cache_key": prompt_cache_key,
            "prompt_cache_options": prompt_cache_options,
            "provider": provider,
            "fallbacks": fallbacks,
            "fallback_config": fallback_config,
            "model_region": model_region,
        }
        extra = {k: v for k, v in named.items() if v is not None}
        extra.update(kwargs)

        return await async_api.create_decision(
            self._gateway.client.http_client,
            body=_base.decision_body(
                model=model, input=input, questions=questions, extra=extra
            ),
            **self._http_options,
        )


class AsyncLLMGateway:
    """
    The asyncio counterpart of `LLMGateway`.

    The gateway owns an HTTP connection pool. Close it with `aclose()`, or
    use the gateway as an async context manager.

    Example:
        ```python
        import asyncio
        import assemblyai as aai

        aai.settings.api_key = "your-key"

        async def main():
            async with aai.AsyncLLMGateway() as gateway:
                models = await gateway.models.list()
                for model in models.data:
                    print(model.id)

                completion = await gateway.chat.completions.create(
                    model="claude-sonnet-5",
                    messages=[{"role": "user", "content": "Summarize this call."}],
                )
                print(completion.choices[0].message.content)

        asyncio.run(main())
        ```
    """

    def __init__(
        self,
        *,
        client: Optional[_async_client.AsyncClient] = None,
        api_key: Optional[str] = None,
    ) -> None:
        """
        Creates an `AsyncLLMGateway`.

        Args:
            client: The `AsyncClient` to use. If `None`, the gateway creates
                one from the global `settings` and closes it on `aclose()`.
                Pass a client to share one pool between gateways.
            api_key: The API key to authenticate with. The gateway builds its
                own `AsyncClient` from it and closes that client on
                `aclose()`. Given alongside `client`, it takes precedence: the
                gateway builds and owns a client made from a copy of that
                client's settings with the key replaced, and the given client
                is left untouched and stays the caller's to close.
        """
        self._owns_client = client is None or api_key is not None
        self._client = _async_client._resolve_client(client, api_key)
        self.models = AsyncModelsResource(self)
        self.chat = AsyncChatResource(self)
        self.understanding = AsyncUnderstandingResource(self)
        self.decisions = AsyncDecisionsResource(self)

    @property
    def client(self) -> _async_client.AsyncClient:
        """The `AsyncClient` this gateway sends requests with."""

        return self._client

    async def aclose(self) -> None:
        """
        Closes the HTTP connection pool.

        Leaves a client that was passed in alone. Its creator closes it.
        """
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        await self.aclose()
