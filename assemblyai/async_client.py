from types import TracebackType
from typing import Optional, Type

import httpx
from typing_extensions import Self

from . import types
from .client import (
    _CLOSED_CLIENT_ERROR,
    _HTTP_POOL_HOLDERS,
    _MISSING_API_KEY_ERROR,
    _TTS_POOL_HOLDERS,
    _build_headers,
    _build_limits,
    _build_tts_limits,
    _shared_tts_ssl_context,
)


class AsyncClient:
    """
    The asyncio counterpart of `Client`. Holds an `httpx.AsyncClient`.

    `AsyncClient` has no process-wide default instance. An `httpx.AsyncClient`
    pool belongs to the event loop that first used it, so a global pool fails on
    a second event loop. `AsyncTranscriber` creates one client per instance.
    Pass an `AsyncClient` to share one pool between transcribers.

    Close the pool with `async with` or `aclose()`.

    Example:
        ```python
        import assemblyai as aai

        async with aai.AsyncClient(settings=aai.settings) as client:
            transcriber = aai.AsyncTranscriber(client=client)
            transcript = await transcriber.transcribe("./audio.mp3")
        ```
    """

    def __init__(
        self,
        *,
        settings: Optional[types.Settings] = None,
        api_key: Optional[str] = None,
        api_key_required: bool = True,
    ) -> None:
        """
        Creates the asyncio AssemblyAI client.

        Args:
            settings: The settings to use for the client. If `None` is given, the global
                settings are used. The client holds a copy, so the given settings object
                is never modified.
            api_key: The API key to authenticate with. Overrides the key on `settings`.
            api_key_required: If an API key is required (either as environment variable or the global settings).
                Can be set to `False` if a different authentication method is used, e.g., a temporary token.
        """
        from . import settings as default_settings

        self._settings = (settings if settings is not None else default_settings).copy()

        if api_key is not None:
            self._settings.api_key = api_key

        if api_key_required and not self._settings.api_key:
            raise ValueError(_MISSING_API_KEY_ERROR)

        self._last_response: Optional[httpx.Response] = None

        async def _store_response(response: httpx.Response) -> None:
            self._last_response = response

        self._event_hooks = {"response": [_store_response]}
        self._http_client: Optional[httpx.AsyncClient] = self._build_http_client()

        # Built when an `AsyncTextToSpeech` takes this client, or on first
        # use, so a client that never speaks pays nothing for it.
        self._tts_http_client: Optional[httpx.AsyncClient] = None
        self._closed = False

    @property
    def last_response(self) -> Optional[httpx.Response]:
        """
        Get the last HTTP response, corresponding to the last request sent from this client.

        Returns:
            The last HTTP response.
        """
        return self._last_response

    @property
    def settings(self) -> types.Settings:
        """
        Get the current settings.

        Returns:
            The current settings.
        """

        return self._settings

    @property
    def http_client(self) -> httpx.AsyncClient:
        """
        Get the current HTTP client.

        Returns:
            The current HTTP client.
        """

        client = self._http_client
        if client is None:
            client = self._http_client = self._build_http_client()

        return client

    def _build_http_client(self) -> httpx.AsyncClient:
        """
        Builds the main pool: in `__init__`, and on first use in a forked
        child, which drops the pool it inherited.
        """

        client = httpx.AsyncClient(
            base_url=self._settings.base_url,
            headers=_build_headers(self._settings),
            timeout=self._settings.http_timeout,
            limits=_build_limits(self._settings),
            event_hooks=self._event_hooks,
        )
        _HTTP_POOL_HOLDERS.add(self)

        return client

    def _forget_http_client(self) -> None:
        """Drops the main pool unclosed, unless it is closed; see `client._forget_http_pools_in_child`."""

        client = self._http_client
        if client is not None and not client.is_closed:
            self._http_client = None

    @property
    def tts_http_client(self) -> httpx.AsyncClient:
        """
        The HTTP client of the Text-to-Speech API, built when an
        `AsyncTextToSpeech` takes this client or on first use.

        A connection pool of its own, whose idle connections stay 120
        seconds by default (see `settings.tts_keepalive_expiry`); see
        `Client.tts_http_client`. `aclose()` closes it with `http_client`.

        Raises:
            RuntimeError: if the client was closed before the pool was ever
                built.
        """

        client = self._ensure_tts_http_client()
        if client is None:
            raise RuntimeError(_CLOSED_CLIENT_ERROR)

        return client

    def _ensure_tts_http_client(self) -> Optional[httpx.AsyncClient]:
        """
        Returns the Text-to-Speech pool, building it if it is not built yet,
        or `None` if the client was closed before the pool was ever built.

        `AsyncTextToSpeech` calls it when it is constructed, so its first
        request does not wait for the build.
        """

        client = self._tts_http_client
        if client is None and not self._closed:
            client = self._tts_http_client = httpx.AsyncClient(
                base_url=self._settings.tts_base_url,
                headers=_build_headers(self._settings),
                timeout=self._settings.tts_http_timeout,
                limits=_build_tts_limits(self._settings),
                event_hooks=self._event_hooks,
                verify=_shared_tts_ssl_context(),
            )
            _TTS_POOL_HOLDERS.add(self)

        return client

    def _forget_tts_http_client(self) -> None:
        """Drops the Text-to-Speech pool unclosed; see `client._forget_tts_pools_in_child`."""

        self._tts_http_client = None

    async def aclose(self) -> None:
        """Closes the underlying HTTP connection pools."""

        self._closed = True
        try:
            await self.http_client.aclose()
        finally:
            if self._tts_http_client is not None:
                await self._tts_http_client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        await self.aclose()


def _resolve_client(
    client: Optional[AsyncClient],
    api_key: Optional[str],
) -> AsyncClient:
    """
    Returns the client a transcriber sends its requests with.

    `api_key` takes precedence. A client's credentials are baked into its
    connection pool when it is built, so a key given alongside a `client`
    derives a new client from a copy of that client's settings rather than
    changing anything on it. The given client is left untouched and unused.

    A client built here is owned by the transcriber, which closes it. Only the
    caller's `client`, passed without an `api_key`, stays the caller's to close.

    Args:
        client: An explicit `AsyncClient`, or `None`.
        api_key: An API key, or `None`.
    """

    if client is not None:
        if api_key is not None:
            # `AsyncClient.__init__` copies the settings it is given.
            return AsyncClient(settings=client.settings, api_key=api_key)

        return client

    from . import settings as default_settings

    return AsyncClient(settings=default_settings, api_key=api_key)
