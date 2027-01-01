import gc
import os
import warnings
import weakref
from typing import Any, Dict, List, Type

import httpx
import pytest

import assemblyai as aai
from assemblyai import client as client_module
from tests.unit.tts_http_server import serving

_JSON_HEADERS = {"content-type": "application/json"}


def test_reset_client_on_settings_change():
    """
    Test that the settings are reset when the global settings have changed.
    """
    aai.settings.api_key = "before"
    transcriber = aai.Transcriber()

    assert transcriber._client.settings.api_key == "before"

    # Reset it to "test" again. All other tests are also working with this value
    aai.settings.api_key = "test"
    transcriber = aai.Transcriber()

    assert transcriber._client.settings.api_key == "test"


def test_reset_client_when_a_setting_is_set_to_its_default(monkeypatch):
    # Given: the default client, built while a setting was left alone
    monkeypatch.setattr(aai, "settings", aai.Settings(api_key="test"))
    monkeypatch.setattr(aai.Client, "_default", None)
    client = aai.Client.get_default()
    assert aai.Client.get_default() is client

    # When: the setting is set to the value it has
    aai.settings.llm_gateway_http_timeout = 30.0

    # Then: the default client is built again, and knows that it was set
    assert not client.settings._is_set("llm_gateway_http_timeout")
    assert aai.Client.get_default().settings._is_set("llm_gateway_http_timeout")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_does_not_share_the_parents_connections():
    with serving(b"{}", _JSON_HEADERS) as server:
        settings = aai.Settings(api_key="test", base_url=server.url)
        client = aai.Client(settings=settings)
        try:
            # Given: a parent whose pool holds an idle connection, as a
            # warm-up before the fork leaves it
            client.http_client.post("/v2/transcript", json={})
            parent_pool = client.http_client
            assert server.connections == 1

            # When: a forked child makes a request
            with warnings.catch_warnings():
                # Python 3.12 warns about forking a process that has threads.
                warnings.simplefilter("ignore", DeprecationWarning)
                pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    dropped = client._http_client is None
                    response = client.http_client.post("/v2/transcript", json={})
                    fresh = client.http_client is not parent_pool
                    recorded = client.last_response is response
                    ok = response.status_code == 200
                    code = 0 if dropped and fresh and recorded and ok else 2
                finally:
                    os._exit(code)
            _, status = os.waitpid(pid, 0)

            # Then: the child used a pool and a connection of its own
            assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            assert server.connections == 2
            # and the parent's connection is intact and still reused
            assert client.http_client is parent_pool
            client.http_client.post("/v2/transcript", json={})
            assert server.connections == 2
        finally:
            client.close()


def test_a_forked_child_drops_the_inherited_pool_without_closing_it(
    monkeypatch: pytest.MonkeyPatch,
):
    # Closing a pool takes its lock, which another thread of the parent may
    # have held at the fork, so a child that closes it can wait forever.
    closed: List[str] = []
    close = httpx.Client.close

    def recording_close(self: httpx.Client) -> None:
        closed.append(repr(self))
        close(self)

    with serving(b"{}", _JSON_HEADERS) as server:
        settings = aai.Settings(api_key="test", base_url=server.url)
        client = aai.Client(settings=settings)
        try:
            # Given: a pool that has sent a request and holds an idle
            # connection, as a warm-up before the fork leaves it
            client.http_client.post("/v2/transcript", json={})
            inherited = weakref.ref(client.http_client)
            monkeypatch.setattr(httpx.Client, "close", recording_close)

            # When: the fork handler runs in the child, and the pool it
            # dropped is collected
            with warnings.catch_warnings():
                # The collected pool's sockets warn that nothing closed them.
                warnings.simplefilter("ignore", ResourceWarning)
                client_module._forget_http_pools_in_child()
                gc.collect()

            # Then: nothing closed the pool, and it is gone
            assert closed == []
            assert inherited() is None
        finally:
            monkeypatch.undo()
            client.close()


@pytest.mark.parametrize(
    "client_class, pool_class",
    [(aai.Client, httpx.Client), (aai.AsyncClient, httpx.AsyncClient)],
)
def test_a_forked_child_builds_its_pool_as_the_client_built_the_inherited_one(
    monkeypatch: pytest.MonkeyPatch, client_class: Type[Any], pool_class: Type[Any]
):
    built: List[Dict[str, Any]] = []
    init = pool_class.__init__

    def recording_init(self: Any, **kwargs: Any) -> None:
        built.append(kwargs)
        init(self, **kwargs)

    monkeypatch.setattr(pool_class, "__init__", recording_init)

    # Given: a client whose pool a forked child inherited
    settings = aai.Settings(api_key="test", http_timeout=12.5, keepalive_expiry=30.0)
    client = client_class(settings=settings)
    inherited = client.http_client

    # When: the fork handler runs in the child
    client_module._forget_http_pools_in_child()

    # Then: the child's next request builds a pool of its own, with the same
    # base URL, headers, timeout, limits and event hooks
    assert client._http_client is None
    assert client.http_client is not inherited
    assert client.http_client is client.http_client
    assert len(built) == 2
    assert built[1] == built[0]


@pytest.mark.parametrize("closed_before_the_fork", [True, False])
def test_a_closed_client_refuses_requests_in_a_forked_child(
    closed_before_the_fork: bool,
):
    client = aai.Client(api_key="test")
    if closed_before_the_fork:
        client.close()

    client_module._forget_http_pools_in_child()
    if not closed_before_the_fork:
        client.close()

    with pytest.raises(RuntimeError, match="client has been closed"):
        client.http_client.get("/v2/transcript")


@pytest.mark.asyncio
async def test_a_forked_child_drops_the_inherited_async_pool_without_a_warning():
    # Given: an open pool, as one that has sent a request before the fork is
    client = aai.AsyncClient(api_key="test")
    pool = client.http_client
    await pool.__aenter__()
    inherited = weakref.ref(pool)
    del pool
    gc.collect()  # leaves only the pool to collect below

    # When: the fork handler runs in the child, and the pool it dropped is
    # collected
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", ResourceWarning)
        client_module._forget_http_pools_in_child()
        gc.collect()

    # Then: the pool is gone, with no warning about an unclosed client
    assert inherited() is None
    assert [str(warning.message) for warning in caught] == []
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("closed_before_the_fork", [True, False])
async def test_a_closed_async_client_refuses_requests_in_a_forked_child(
    closed_before_the_fork: bool,
):
    client = aai.AsyncClient(api_key="test")
    if closed_before_the_fork:
        await client.aclose()

    client_module._forget_http_pools_in_child()
    if not closed_before_the_fork:
        await client.aclose()

    with pytest.raises(RuntimeError, match="client has been closed"):
        await client.http_client.get("/v2/transcript")
