"""Finished recordings use /v1/transcribe even when they fit the live limit."""

import asyncio
import email
import io
import json
import threading

import httpx
import pytest

import assemblyai as aai
from assemblyai.dictation.v1 import _recording

pytestmark = pytest.mark.asyncio

_RESPONSE = {
    "text": "um send the note",
    "llm_response": "Send the note.",
    "confidence": 0.96,
    "audio_duration_ms": 135000,
    "session_id": "recording-1",
}


@pytest.fixture
def requests_seen(monkeypatch):
    # Consume the multipart stream while the file is open, including on httpx
    # versions where pytest-httpx records a request without reading its body.
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=_RESPONSE)

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport.handle_request)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", transport.handle_async_request
    )
    return requests


def _parts(request):
    header = b"Content-Type: " + request.headers["content-type"].encode()
    message = email.message_from_bytes(header + b"\r\n\r\n" + request.content)
    config, audio = message.get_payload()
    assert config.get_param("name", header="content-disposition") == "config"
    assert config.get_content_type() == "application/json"
    assert audio.get_param("name", header="content-disposition") == "audio"
    return json.loads(config.get_payload(decode=True)), audio


@pytest.fixture(params=["sync", "async"])
def transcribe(request):
    async def send(data, config=None, *, default=None, **kwargs):
        options = dict(api_key="dictation-key", config=default)
        if request.param == "sync":
            with aai.DictationTranscriber(**options) as client:
                return client.transcribe(data, config, **kwargs)
        async with aai.AsyncDictationTranscriber(**options) as client:
            return await client.transcribe(data, config, **kwargs)

    return send


@pytest.mark.parametrize(
    "extension,content_type",
    [
        ("wav", "audio/wav"),
        ("mp3", "audio/mpeg"),
        ("aac", "audio/aac"),
        ("M4A", "audio/mp4"),
        ("mp4", "audio/mp4"),
        ("ogg", "audio/ogg"),
        ("opus", "audio/ogg"),
        ("flac", "audio/flac"),
        ("webm", "audio/webm"),
    ],
)
async def test_finished_file(
    transcribe, requests_seen, tmp_path, extension, content_type
):
    path = tmp_path / f"memo.{extension}"
    data = bytes(range(256)) * 600
    path.write_bytes(data)
    default = aai.DictationConfig(language_codes=["en"])

    result = await transcribe(path, default=default)

    (request,) = requests_seen
    assert request.method == "POST"
    assert str(request.url) == f"{aai.settings.dictation_base_url}/v1/transcribe"
    assert request.headers["authorization"] == "dictation-key"
    assert request.extensions["timeout"]["read"] == aai.settings.dictation_http_timeout
    assert int(request.headers["content-length"]) == len(request.content)
    assert "transfer-encoding" not in request.headers
    config, audio = _parts(request)
    assert config == {"language_codes": ["en"]}
    assert audio.get_filename() == path.name
    assert audio.get_content_type() == content_type
    assert audio.get_payload(decode=True) == data
    assert isinstance(result, aai.DictationResponse)
    assert result.text == _RESPONSE["text"]
    assert result.final_text == _RESPONSE["llm_response"]


async def test_browser_upload_with_filename(transcribe, requests_seen):
    data = bytearray(b"\x1aE\xdf\xa3\x00\xff")
    # Per-call options must replace the live PCM defaults so the WebM
    # filename selects the decoder.
    await transcribe(
        data,
        aai.DictationConfig(llm_instruction="Write a list."),
        default=aai.DictationConfig(sample_rate=16000, channels=1),
        filename="uploads/clip.webm",
    )

    (request,) = requests_seen
    config, audio = _parts(request)
    assert config == {"llm_instruction": "Write a list."}
    assert audio.get_filename() == "clip.webm"
    assert audio.get_content_type() == "audio/webm"
    assert audio.get_payload(decode=True) == data


async def test_file_reads_are_bounded_and_start_at_cursor(transcribe, requests_seen):
    class Recording(io.BytesIO):
        name = "notes/voice.mp3"

        def read(self, size=-1):
            assert 0 < size <= 1024 * 1024
            # A short read is not necessarily EOF.
            return super().read(min(size, 8192))

    data = b"ID3" + bytes(range(256)) * 1024
    source = Recording(b"discard" + data)
    source.seek(len(b"discard"))
    await transcribe(source)

    assert not source.closed
    (request,) = requests_seen
    assert int(request.headers["content-length"]) == len(request.content)
    config, audio = _parts(request)
    assert config == {}
    assert audio.get_filename() == "voice.mp3"
    assert audio.get_content_type() == "audio/mpeg"
    assert audio.get_payload(decode=True) == data


async def test_non_seekable_file_is_read_once(transcribe, requests_seen):
    class Upload(io.BytesIO):
        def seekable(self):
            return False

        def seek(self, *args):
            raise io.UnsupportedOperation("seek")

    data = b"fLaC" + b"\x00" * 90000
    source = Upload(data)
    await transcribe(source, filename="track.flac")
    (request,) = requests_seen
    assert "content-length" not in request.headers
    _, audio = _parts(request)
    assert audio.get_payload(decode=True) == data
    assert not source.closed


async def test_async_reads_off_event_loop(requests_seen):
    loop_thread = threading.get_ident()

    class Recording(io.BytesIO):
        def read(self, size=-1):
            assert threading.get_ident() != loop_thread
            return super().read(size)

    async with aai.AsyncDictationTranscriber(api_key="test") as client:
        await client.transcribe(Recording(b"RIFF"))
    _, audio = _parts(requests_seen[0])
    assert audio.get_filename() == "audio.wav"
    assert audio.get_content_type() == "audio/wav"


async def test_pcm_uses_config(transcribe, requests_seen):
    await transcribe(b"\x00\x01", aai.DictationConfig(sample_rate=16000, channels=1))
    config, audio = _parts(requests_seen[0])
    assert config == {"sample_rate": 16000, "channels": 1}
    assert audio.get_content_type() == "audio/pcm"
    assert audio.get_filename() == "audio.pcm"


async def test_invalid_inputs_do_not_send_audio(transcribe, requests_seen):
    with pytest.raises(ValueError, match="URL"):
        await transcribe("https://example.org/voice.m4a")
    with pytest.raises(TypeError, match="DictationConfig"):
        await transcribe(b"RIFF", aai.TranscriptionConfig())
    with pytest.raises(ValueError, match="sample_rate and channels"):
        await transcribe(b"\x00", filename="voice.raw")
    with pytest.raises(TypeError, match="binary"):
        await transcribe(io.StringIO("text"))
    with pytest.raises(TypeError, match="transcribe_live"):
        await transcribe(iter([b"one", b"two"]))
    assert requests_seen == []


async def test_service_error_is_not_retried(transcribe, httpx_mock):
    httpx_mock.add_response(
        url=f"{aai.settings.dictation_base_url}/v1/transcribe",
        method="POST",
        status_code=503,
        json={"error": "Busy", "error_code": "capacity_exceeded"},
        headers={"Retry-After": "3"},
    )
    source = io.BytesIO(b"RIFF")
    with pytest.raises(aai.DictationError, match="Busy") as error:
        await transcribe(source)
    assert error.value.status_code == 503
    assert error.value.error_code == "capacity_exceeded"
    assert error.value.retry_after == 3
    assert not source.closed
    assert len(httpx_mock.get_requests()) == 1


async def test_path_is_closed_on_transport_error(transcribe, monkeypatch, httpx_mock):
    source = io.BytesIO(b"RIFF")
    monkeypatch.setattr(_recording, "open", lambda *args: source, raising=False)
    httpx_mock.add_exception(httpx.ReadTimeout("timed out"))

    with pytest.raises(httpx.ReadTimeout):
        await transcribe("memo.wav")
    assert source.closed


async def test_async_cancellation_closes_path(monkeypatch):
    source = io.BytesIO(b"RIFF")
    monkeypatch.setattr(_recording, "open", lambda *args: source, raising=False)
    started = asyncio.Event()

    async def wait_for_response(request):
        started.set()
        await asyncio.Event().wait()

    transport = httpx.MockTransport(wait_for_response)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", transport.handle_async_request
    )
    async with aai.AsyncDictationTranscriber(api_key="test") as client:
        task = asyncio.create_task(client.transcribe("memo.wav"))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert source.closed
