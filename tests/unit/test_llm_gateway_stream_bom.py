"""Leading UTF-8 BOM must not discard chat streaming's first tool call."""

import json
from codecs import BOM_UTF8

import pytest
from pytest_httpx import HTTPXMock, IteratorStream

import assemblyai as aai

BOM_FRAGMENTS = [
    pytest.param([], id="no-bom"),
    pytest.param([BOM_UTF8], id="bom"),
    pytest.param([BOM_UTF8[:1], BOM_UTF8[1:2], BOM_UTF8[2:]], id="split-bom"),
]


def _mock_tool_call_stream(httpx_mock: HTTPXMock, prefix):
    base = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
    }
    first = {
        **base,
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
                            "function": {"name": "search", "arguments": ""},
                        }
                    ],
                },
            }
        ],
    }
    second = {
        **base,
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": '{"query":"A\ufeffB"}'}}
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    # Include an actual U+FEFF in the arguments, not a JSON escape, to check
    # that ignoring the stream's initial BOM does not alter textual output.
    frames = [
        f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode()
        for chunk in [first, second]
    ]
    httpx_mock.add_response(
        url=f"{aai.settings.llm_gateway_base_url}/v1/chat/completions",
        method="POST",
        stream=IteratorStream([*prefix, *frames, b"data: [DONE]\n\n"]),
        headers={"content-type": "text/event-stream; charset=utf-8"},
    )


def _assert_complete_tool_call(chunks):
    assert len(chunks) == 2
    start = chunks[0].choices[0].delta.tool_calls[0]
    continuation = chunks[1].choices[0].delta.tool_calls[0]
    assert start.index == continuation.index == 0
    assert start.id == "call_1"
    assert start.function.name == "search"
    assert json.loads(start.function.arguments + continuation.function.arguments) == {
        "query": "A\ufeffB"
    }


@pytest.mark.parametrize("prefix", BOM_FRAGMENTS)
def test_stream_preserves_first_tool_call(httpx_mock: HTTPXMock, prefix):
    _mock_tool_call_stream(httpx_mock, prefix)
    chunks = list(
        aai.LLMGateway(api_key="test").chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Search for a string."}],
            stream=True,
        )
    )
    _assert_complete_tool_call(chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", BOM_FRAGMENTS)
async def test_async_stream_preserves_first_tool_call(httpx_mock: HTTPXMock, prefix):
    _mock_tool_call_stream(httpx_mock, prefix)
    async with aai.AsyncLLMGateway(api_key="test") as gateway:
        stream = await gateway.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Search for a string."}],
            stream=True,
        )
        chunks = [chunk async for chunk in stream]
    _assert_complete_tool_call(chunks)
