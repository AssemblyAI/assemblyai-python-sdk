<img src="https://github.com/AssemblyAI/assemblyai-python-sdk/blob/master/assemblyai.png?raw=true" width="500"/>

---

[![CI Passing](https://github.com/AssemblyAI/assemblyai-python-sdk/actions/workflows/test.yml/badge.svg)](https://github.com/AssemblyAI/assemblyai-python-sdk/actions/workflows/test.yml)
[![GitHub License](https://img.shields.io/github/license/AssemblyAI/assemblyai-python-sdk)](https://github.com/AssemblyAI/assemblyai-python-sdk/blob/master/LICENSE)
[![PyPI version](https://badge.fury.io/py/assemblyai.svg)](https://badge.fury.io/py/assemblyai)
[![PyPI Python Versions](https://img.shields.io/pypi/pyversions/assemblyai)](https://pypi.python.org/pypi/assemblyai/)
![PyPI - Wheel](https://img.shields.io/pypi/wheel/assemblyai)
[![AssemblyAI Twitter](https://img.shields.io/twitter/follow/AssemblyAI?label=%40AssemblyAI&style=social)](https://twitter.com/AssemblyAI)
[![AssemblyAI YouTube](https://img.shields.io/youtube/channel/subscribers/UCtatfZMf-8EkIwASXM4ts0A)](https://www.youtube.com/@AssemblyAI)
[![Discord](https://img.shields.io/discord/875120158014853141?logo=discord&label=Discord&link=https%3A%2F%2Fdiscord.com%2Fchannels%2F875120158014853141&style=social)
](https://assemblyai.com/discord)

# AssemblyAI's Python SDK

> _Build with AI models that can transcribe and understand audio_

With a single API call, get access to AI models built on the latest AI breakthroughs to transcribe and understand audio and speech data securely at large scale.

## Using with AI coding agents

If you're integrating this SDK with Claude Code, Cursor, Copilot, or another AI coding assistant, give your agent current API context so it doesn't generate code against outdated model names or parameters.

The most effective option is project instructions. Add this to your `CLAUDE.md`, `.cursorrules`, `AGENTS.md`, or equivalent agent instructions file:

> Always fetch https://assemblyai.com/docs/llms.txt before writing AssemblyAI code. The API has changed, do not rely on memorized parameter names.

For on-demand documentation lookups during a session, connect the AssemblyAI docs MCP server:

```
claude mcp add assemblyai-docs --transport http https://www.assemblyai.com/docs/mcp
```

For deep SDK context, install the [AssemblyAI skill](https://github.com/AssemblyAI/assemblyai-skill). It works with Claude Code, Cursor, Codex and other agents:

```
npx skills add AssemblyAI/assemblyai-skill
```

Want your agent to transcribe or summarize audio for you, instead of writing code? Connect the [AssemblyAI MCP server](https://www.assemblyai.com/docs/mcp-server), which runs tasks on your AssemblyAI account:

```
claude mcp add --transport http assemblyai https://mcp.assemblyai.com/mcp
```

See [Coding agent prompts](https://www.assemblyai.com/docs/coding-agent-prompts) for Cursor setup, MCP tool details, and tips for best results.

# Overview

- [AssemblyAI's Python SDK](#assemblyais-python-sdk)
- [Overview](#overview)
- [Documentation](#documentation)
- [Migrating to 1.0](MIGRATION.md)
- [Quick Start](#quick-start)
  - [Installation](#installation)
  - [Examples](#examples)
    - [Choosing a transcriber](#choosing-a-transcriber)
    - [**Core Examples**](#core-examples)
    - [**Asyncio Examples**](#asyncio-examples)
    - [**Speech Understanding Examples**](#speech-understanding-examples)
    - [**LLM Gateway Examples**](#llm-gateway-examples)
    - [**Streaming Examples**](#streaming-examples)
    - [**Change the default settings**](#change-the-default-settings)
  - [Playground](#playground)
- [Advanced](#advanced)
  - [How the SDK handles Default Configurations](#how-the-sdk-handles-default-configurations)
    - [Defining Defaults](#defining-defaults)
    - [Overriding Defaults](#overriding-defaults)
  - [Synchronous vs Asynchronous](#synchronous-vs-asynchronous)
  - [Asyncio](#asyncio)
  - [Error Handling](#error-handling)
  - [Polling Intervals](#polling-intervals)
  - [Retrieving Existing Transcripts](#retrieving-existing-transcripts)
    - [Retrieving a Single Transcript](#retrieving-a-single-transcript)
    - [Retrieving Multiple Transcripts as a Group](#retrieving-multiple-transcripts-as-a-group)
    - [Retrieving Transcripts Asynchronously](#retrieving-transcripts-asynchronously)

# Documentation

Visit our [AssemblyAI API Documentation](https://www.assemblyai.com/docs) to get an overview of our models!

Browse the public classes and methods in the [Python SDK API reference](https://assemblyai.github.io/assemblyai-python-sdk/).

# Quick Start

## Installation

```bash
pip install -U assemblyai
```

Upgrading from 0.x? See the [**1.0 migration guide**](MIGRATION.md) for the breaking changes (LeMUR and the audio-capture extras were removed) and the recommended patterns going forward.

## Examples

Before starting, you need to set the API key. If you don't have one yet, [**sign up for one**](https://www.assemblyai.com/dashboard/signup)!

```python
import assemblyai as aai

# set the API key
aai.settings.api_key = f"{ASSEMBLYAI_API_KEY}"
```

---

### Choosing a transcriber

| Class | Use it for |
| --- | --- |
| `assemblyai.prerecorded.v2.Transcriber` | Long-form audio, URLs, and the audio-intelligence features (speaker labels, chapters, sentiment, …), over the polled job API |
| `assemblyai.prerecorded.v2.AsyncTranscriber` | The same, from asyncio code |
| `assemblyai.sync.v1.SyncTranscriber` | Short clips (≤120s, ≤40MB) where you want the transcript back in one request, at the lowest latency — from a file you already have (`transcribe()`) or uploaded while it is still being recorded (`open_live()`, `transcribe_live()`) |
| `assemblyai.sync.v1.AsyncSyncTranscriber` | The same, from asyncio code |
| `assemblyai.dictation.v1.DictationTranscriber` | Voice notes with an optional LLM rewrite. Send a finished recording with `transcribe()` or upload while recording with `open_live()` or `transcribe_live()` |
| `assemblyai.dictation.v1.AsyncDictationTranscriber` | The same, from asyncio code |
| `assemblyai.streaming.v3.RealTimeTranscriber` | Live audio (microphone, telephony, voice agents), transcribed as it arrives over a websocket session |
| `assemblyai.streaming.v3.AsyncRealTimeTranscriber` | The same, from asyncio code |

The versioned path is the preferred import for new code. The prerecorded, sync and dictation classes are also available as top-level shortcuts (`aai.Transcriber`, `aai.SyncTranscriber`, `aai.DictationTranscriber`, …) — see [Migrating to 1.0](MIGRATION.md) for the details.

---

### **Core Examples**

<details>
  <summary>Transcribe a local audio file</summary>

```python
import assemblyai as aai

aai.settings.base_url = "https://api.assemblyai.com"
aai.settings.api_key = "YOUR_API_KEY"

audio_file = "./example.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
    speaker_labels=True,
)

transcript = aai.Transcriber().transcribe(audio_file, config=config)

if transcript.status == aai.TranscriptStatus.error:
    raise RuntimeError(f"Transcription failed: {transcript.error}")
print(f"\nFull Transcript:\n\n{transcript.text}")
```

</details>

<details>
  <summary>Transcribe an URL</summary>

```python
import assemblyai as aai

aai.settings.base_url = "https://api.assemblyai.com"
aai.settings.api_key = "YOUR_API_KEY"

audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
    speaker_labels=True,
)

transcript = aai.Transcriber().transcribe(audio_file, config=config)

if transcript.status == aai.TranscriptStatus.error:
    raise RuntimeError(f"Transcription failed: {transcript.error}")
print(f"\nFull Transcript:\n\n{transcript.text}")
```

</details>

<details>
  <summary>Transcribe binary data</summary>

```python
import assemblyai as aai

aai.settings.base_url = "https://api.assemblyai.com"
aai.settings.api_key = "YOUR_API_KEY"

transcriber = aai.Transcriber()

# Binary data is supported directly:
transcript = transcriber.transcribe(data)

# Or: Upload data separately:
upload_url = transcriber.upload_file(data)
transcript = transcriber.transcribe(upload_url)
```

</details>

<details>
  <summary>Export subtitles of an audio file</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
  speech_models=["universal-3-5-pro", "universal-2"],
  language_detection=True
)

transcript = aai.Transcriber(config=config).transcribe(audio_file)

if transcript.status == "error":
  raise RuntimeError(f"Transcription failed: {transcript.error}")

srt = transcript.export_subtitles_srt(
  # Optional: Customize the maximum number of characters per caption
  chars_per_caption=32
  )

with open(f"transcript_{transcript.id}.srt", "w") as srt_file:
  srt_file.write(srt)

# vtt = transcript.export_subtitles_vtt()

# with open(f"transcript_{transcript_id}.vtt", "w") as vtt_file:
#   vtt_file.write(vtt)
```

</details>

<details>
  <summary>List all sentences and paragraphs</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
  speech_models=["universal-3-5-pro", "universal-2"],
  language_detection=True
)

transcript = aai.Transcriber(config=config).transcribe(audio_file)

if transcript.status == "error":
  raise RuntimeError(f"Transcription failed: {transcript.error}")

sentences = transcript.get_sentences()
for sentence in sentences:
  print(sentence.text)
  print()

paragraphs = transcript.get_paragraphs()
for paragraph in paragraphs:
  print(paragraph.text)
  print()
```

</details>

<details>
  <summary>Search for words in a transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
  speech_models=["universal-3-5-pro", "universal-2"],
  language_detection=True
)

transcript = aai.Transcriber(config=config).transcribe(audio_file)

if transcript.status == "error":
  raise RuntimeError(f"Transcription failed: {transcript.error}")

# Set the words you want to search for
words = ["foo", "bar", "foo bar", "42"]

matches = transcript.word_search(words)

for match in matches:
  print(f"Found '{match.text}' {match.count} times in the transcript")
```

</details>

<details>
  <summary>Add custom spellings on a transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
  speech_models=["universal-3-5-pro", "universal-2"],
  language_detection=True
)
config.set_custom_spelling(
  {
    "Gettleman": ["gettleman"],
    "SQL": ["Sequel"],
  }
)

transcript = aai.Transcriber(config=config).transcribe(audio_file)

if transcript.status == "error":
  raise RuntimeError(f"Transcription failed: {transcript.error}")

print(transcript.text)
```

</details>

<details>
  <summary>Upload a file</summary>

```python
import assemblyai as aai

transcriber = aai.Transcriber()
upload_url = transcriber.upload_file(data)
```

</details>

<details>
  <summary>Delete a transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
  speech_models=["universal-3-5-pro", "universal-2"],
  language_detection=True
)

transcript = aai.Transcriber(config=config).transcribe(audio_file)

if transcript.status == "error":
  raise RuntimeError(f"Transcription failed: {transcript.error}")

print(transcript.text)

transcript.delete_by_id(transcript.id)

transcript = aai.Transcript.get_by_id(transcript.id)
print(transcript.text)
```

</details>

<details>
  <summary>List transcripts</summary>

This returns a page of transcripts you created.

```python
import assemblyai as aai

transcriber = aai.Transcriber()

page = transcriber.list_transcripts()
print(page.page_details)  # Page details
print(page.transcripts)  # List of transcripts
```

You can apply filter parameters:

```python
params = aai.ListTranscriptParameters(
    limit=3,
    status=aai.TranscriptStatus.completed,
)
page = transcriber.list_transcripts(params)
```

You can also paginate over all pages by using the helper property `before_id_of_prev_url`.

The `prev_url` always points to a page with older transcripts. If you extract the `before_id`
of the `prev_url` query parameters, you can paginate over all pages from newest to oldest.

```python
transcriber = aai.Transcriber()

params = aai.ListTranscriptParameters()

page = transcriber.list_transcripts(params)
while page.page_details.before_id_of_prev_url is not None:
    params.before_id = page.page_details.before_id_of_prev_url
    page = transcriber.list_transcripts(params)
```

</details>

---

### **Sync STT Transcription Examples**

`aai.SyncTranscriber` posts a whole audio file and returns the finished transcript in one round trip — no job id, no polling, no status to check. Use it for short clips where you want the answer inline; use `aai.Transcriber` for long-form audio, URLs, or the rich audio-intelligence features (speaker labels, chapters, sentiment, …) the sync API doesn't expose.

<details>
  <summary>Transcribe a local file synchronously</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

result = aai.SyncTranscriber().transcribe("./call.wav")

print(result.text)
for word in result.words:
    print(word.text, word.confidence)
```

The input can be a local file path, raw `bytes`, or a binary file object — but not a URL. Pass a path/bytes, or use `aai.Transcriber` for URL ingestion.

Every entry point here opens the same connection: the audio is uploaded as a
stream, and the service transcribes each speech segment as it lands. A clip
you already have is simply a stream whose bytes are all ready at once, so
`transcribe()` is the ergonomic shape rather than a different request. Audio
must be WAV or raw PCM.

</details>

<details>
  <summary>Configure the transcription</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

config = aai.SyncTranscriptionConfig(
    prompt="Transcribe verbatim. Preserve disfluencies.",  # max 6000 chars
    keyterms_prompt=["AssemblyAI", "Universal", "U3-Pro"], # max 100 terms / 8000 chars
    conversation_context=[
        # prior turns from the same conversation, oldest first
        "I'd like to book a flight to Denver.",
        "Sure, what date were you thinking?",
    ],
)

result = aai.SyncTranscriber().transcribe("./call.wav", config=config)
print(result.text)
```

Raw S16LE PCM audio needs `sample_rate` and `channels`; WAV reads them from its header.

```python
config = aai.SyncTranscriptionConfig(sample_rate=16000, channels=1)
result = aai.SyncTranscriber().transcribe(raw_pcm_bytes, config=config)
```

</details>

<details>
  <summary>Set the transcription language</summary>

`language_codes` steers the model toward one or more languages — a single-element list for monolingual audio, or several codes for multilingual audio. It is mutually exclusive with `prompt`; pass one or the other, not both.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

config = aai.SyncTranscriptionConfig(language_codes=["es"])  # or ["en", "es"] for multilingual
result = aai.SyncTranscriber().transcribe("./call.wav", config=config)
print(result.text)
```

</details>

<details>
  <summary>Get word timestamps</summary>

Word timestamps are opt-in. By default each word carries `text` and `confidence` only — `start`/`end` are `None`. Set `timestamps=True` to compute accurate per-word timings at a small latency cost.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

config = aai.SyncTranscriptionConfig(timestamps=True)
result = aai.SyncTranscriber().transcribe("./call.wav", config=config)

for word in result.words:
    print(word.text, word.start, word.end)  # milliseconds
```

</details>

<details>
  <summary>Pre-warm the connection</summary>

The sync API is a single request/response, so a `transcribe()` that connects on demand pays the full DNS + TCP + TLS handshake on the critical path. Call `warm()` as soon as you know audio is coming — for example while it is still being recorded — so the next `transcribe()` reuses the open connection.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

with aai.SyncTranscriber() as transcriber:
    transcriber.warm()                      # fire as recording starts
    audio = record_until_done()
    result = transcriber.transcribe(audio)  # reuses the hot connection
    print(result.text)
```

</details>

<details>
  <summary>Transcribe live audio as it is recorded (`open_live()`)</summary>

`transcribe()` needs the whole clip before it can send anything. A live session starts the request immediately and uploads audio as you produce it, so the upload and all but the last speech segment are done by the time the speaker stops. What remains is one final segment: on a paced 7 s clip that cut the wait after the last byte roughly in half.

Most audio sources hand you chunks in a callback. `open_live()` is built for that: `write()` from the callback, `close()` when the speaker stops, and `result()` for the transcript, which is the same `SyncTranscriptResponse` that `transcribe()` returns. The request runs on one of the transcriber's worker threads, so `write()` never blocks and is safe from any thread.

```python
import assemblyai as aai
import sounddevice as sd  # pip install sounddevice

aai.settings.api_key = "<YOUR_API_KEY>"

RATE = 16000
config = aai.SyncTranscriptionConfig(sample_rate=RATE, channels=1)  # raw PCM needs both

with aai.SyncTranscriber() as transcriber:
    with transcriber.open_live(config) as session:
        microphone = sd.RawInputStream(
            samplerate=RATE, channels=1, dtype="int16",
            callback=lambda data, *_: session.write(bytes(data)),
        )
        with microphone:
            input("Recording, press Enter to stop... ")
    # leaving the block ends the audio; the final segment is all that is left
    print(session.result().text)
```

Leaving the `with` block calls `close()`. If the block raises, the session is aborted instead and `result()` raises. Call `abort()` yourself to drop a recording you no longer want transcribed.

This is **not** the streaming API. A live session returns one finished transcript when the audio ends; use `aai.RealTimeTranscriber` when you need words back while the speaker is still talking.

Use it only when the audio is genuinely still being produced. Streaming a file that is already on disk is slower than `transcribe()`, which sends it in one piece. Short clips gain less: below about a minute the saving is the elided upload only. The same 120 s cap applies, and the server aborts an upload that goes silent for long, so keep writing until you are done rather than pausing.

Errors that would normally arrive at the end (bad key, rate limit, capacity) can surface part-way through the upload; `result()` raises them as `SyncTranscriptError`. A bad key is reported at the first segment boundary, roughly 30 s in. `warm()` opens the connection early but does not validate the key.

</details>

<details>
  <summary>Transcribe live audio from an iterator or file object (`transcribe_live()`)</summary>

When the audio already comes as something you can iterate, or as a file object that fills over time, hand it to `transcribe_live()` directly. It takes an iterable of `bytes` chunks or a binary file object, blocks until the audio ends, and returns the transcript. `open_live()` is this method with a queue in front of it.

```python
import subprocess
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"
config = aai.SyncTranscriptionConfig(sample_rate=16000, channels=1)

# A file object that fills over time, e.g. the stdout of a recorder (sox):
recorder = subprocess.Popen(
    ["rec", "-q", "-t", "raw", "-r", "16000", "-c", "1", "-b", "16", "-e", "signed", "-"],
    stdout=subprocess.PIPE,
)
result = aai.SyncTranscriber().transcribe_live(recorder.stdout, config=config)

# Or any generator of chunks:
def from_call(call):
    while call.active:
        yield call.read_frame()

result = aai.SyncTranscriber().transcribe_live(from_call(call), config=config)

# Audio you already hold whole belongs in transcribe(), which is faster for it:
result = aai.SyncTranscriber().transcribe("./call.wav")
```

End the iterator to finish. Anything the producer raises propagates unchanged and drops the upload.

</details>

<details>
  <summary>Transcribe live audio from asyncio</summary>

`AsyncSyncTranscriber.open_live()` returns an `AsyncLiveSession`: `write()` and `close()` are plain functions so a callback can call them, and `result()` and `abort()` are coroutines. The request runs as a task on the event loop. `write()` must be called on the loop's thread; from an audio library's capture thread, schedule it with `loop.call_soon_threadsafe(session.write, chunk)`.

```python
import asyncio
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"
config = aai.SyncTranscriptionConfig(sample_rate=16000, channels=1)


async def handle(websocket):
    """Transcribes the PCM frames a browser sends over one websocket."""
    async with aai.AsyncSyncTranscriber() as transcriber:
        async with transcriber.open_live(config) as session:
            async for frame in websocket:
                session.write(frame)
        result = await session.result()
        await websocket.send(result.text)
```

`AsyncSyncTranscriber.transcribe_live()` is the pull-style twin: it takes an async iterable of chunks as well as a file object or plain iterable. A file object is read in a worker thread, so a blocking `read()` is fine; a plain iterable is consumed inline and must not block the loop.

```python
async def frames(websocket):
    async for frame in websocket:
        yield frame

result = await transcriber.transcribe_live(frames(websocket), config=config)
```

</details>

<details>
  <summary>Use it from asyncio (`AsyncSyncTranscriber`)</summary>

`aai.AsyncSyncTranscriber` is the asyncio counterpart of `aai.SyncTranscriber` — same input types, config, result, and errors, with `transcribe()`, `transcribe_live()` and `warm()` as coroutines and `open_live()` returning an `AsyncLiveSession`. Use it in asyncio code (FastAPI, aiohttp, voice agents), where the threaded `transcribe()` would block the event loop and `transcribe_async()`'s `concurrent.futures.Future` is not awaitable.

```python
import asyncio
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

async def main():
    async with aai.AsyncSyncTranscriber() as transcriber:
        asyncio.create_task(transcriber.warm())   # optional: fire as recording starts
        audio = await record_until_done()
        result = await transcriber.transcribe(audio)
        print(result.text)

asyncio.run(main())
```

The transcriber owns an HTTP connection pool: use `async with`, or call `await transcriber.aclose()`. To share one pool between transcribers, pass an `aai.AsyncClient`, which stays yours to close. Concurrency is plain asyncio — `await asyncio.gather(transcriber.transcribe(a), transcriber.transcribe(b))`.

</details>

<details>
  <summary>Handle errors</summary>

Failures raise `aai.SyncTranscriptError` with the HTTP `status_code`, a machine-readable `error_code` (`bad_audio`, `audio_too_short`, `audio_too_large`, `capacity_exceeded`, …), and `retry_after` (seconds) on 429/503 responses.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

try:
    result = aai.SyncTranscriber().transcribe("./call.wav")
    print(result.text)
except aai.SyncTranscriptError as error:
    print(error.status_code, error.error_code, error.retry_after)
```

</details>

---

### **Dictation Examples**

`aai.DictationTranscriber` turns a voice note into text in a single request. Choose the method based on when the audio is available.

- **Finished recording** — `transcribe()` accepts up to 20 minutes and 256 MB, including compressed audio. The service starts transcribing once the upload finishes.
- **Live dictation** — `open_live()` and `transcribe_live()` upload as you speak and accept up to 120 seconds of WAV or raw 16-bit PCM.

Both return a `DictationResponse`. Read `text` for the original transcript, `llm_response` for the optional rewrite, or `final_text` for the rewrite with the original transcript as a fallback.

<details>
  <summary>Transcribe a finished recording (`transcribe()`)</summary>

Use a local path, bytes or a binary file object. The file extension selects the audio format. Supported formats are WAV, raw S16LE PCM, AAC, MP3, M4A, Ogg/Opus, FLAC and WebM.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"
config = aai.DictationConfig(llm_instruction="Turn this note into a task list.")

with aai.DictationTranscriber() as transcriber:
    result = transcriber.transcribe("voice-memo.m4a", config)
    print(result.final_text)
```

For compressed bytes from a browser or an unnamed upload, supply a `filename` with the correct extension. The client uses the name to set the audio part's Content-Type. Unnamed bytes default to WAV. For raw PCM, set both `sample_rate` and `channels` on the config.

If the transcriber's default config sets `sample_rate` and `channels` for live PCM, those settings override the file extension. Pass a config without PCM settings for a compressed recording, for example `transcriber.transcribe("memo.m4a", config=aai.DictationConfig())`.

```python
async def transcribe_upload(webm_bytes: bytes) -> str:
    async with aai.AsyncDictationTranscriber() as transcriber:
        result = await transcriber.transcribe(webm_bytes, filename="note.webm")
        return result.final_text
```

The SDK reads files in chunks starting at the current position. You keep ownership of any file object you pass in. The async client reads files in a worker thread.

With FastAPI's `UploadFile`, pass the underlying binary file and the original filename to the async client with `await transcriber.transcribe(upload.file, filename=upload.filename)`.

</details>

<details>
  <summary>Dictate from a microphone (`open_live()`)</summary>

Most audio sources deliver chunks in a callback. `open_live()` is built for that: the request starts the moment the session opens, `write()` from the callback (safe from any thread, never blocks), leave the `with` block when the speaker stops, and `result()` returns the transcript.

```python
import assemblyai as aai
import sounddevice as sd  # pip install sounddevice

aai.settings.api_key = "<YOUR_API_KEY>"

RATE = 16000
config = aai.DictationConfig(sample_rate=RATE, channels=1)  # raw PCM needs both

with aai.DictationTranscriber() as transcriber:
    with transcriber.open_live(config) as session:
        microphone = sd.RawInputStream(
            samplerate=RATE, channels=1, dtype="int16",
            callback=lambda data, *_: session.write(bytes(data)),
        )
        with microphone:
            input("Dictating, press Enter to stop... ")
    # leaving the block ends the audio; the final segment is all that is left
    print(session.result().final_text)
```

Leaving the `with` block calls `close()`. If the block raises, the session is aborted instead and `result()` raises. Call `abort()` yourself to drop a dictation you no longer want transcribed.

This is **not** the streaming API. A session returns one finished transcript when the audio ends; use `aai.RealTimeTranscriber` when you need words back while the speaker is still talking.

The server aborts an upload that goes silent for long, so keep writing until the speaker is done rather than pausing. Errors that would normally arrive at the end (bad key, rate limit, capacity, audio too large) can surface part-way through the upload; `result()` raises them as `DictationError`.

</details>

<details>
  <summary>Dictate from an iterator, file object, bytes or path (`transcribe_live()`)</summary>

When the audio already comes as something you can iterate, or as a file object that fills over time, hand it to `transcribe_live()` directly. It blocks until the audio ends and returns the transcript. `open_live()` is this method with a queue in front of it.

Passing bytes or a local path to `transcribe_live()` still sends a single chunk to the live endpoint. For compressed audio or a recording longer than 120 seconds, use `transcribe()`.

```python
import subprocess
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"
config = aai.DictationConfig(sample_rate=16000, channels=1)

# A file object that fills over time, e.g. the stdout of a recorder (sox):
recorder = subprocess.Popen(
    ["rec", "-q", "-t", "raw", "-r", "16000", "-c", "1", "-b", "16", "-e", "signed", "-"],
    stdout=subprocess.PIPE,
)
result = aai.DictationTranscriber().transcribe_live(recorder.stdout, config=config)

# Or any generator of chunks:
def from_call(call):
    while call.active:
        yield call.read_frame()

result = aai.DictationTranscriber().transcribe_live(from_call(call), config=config)

# Or a recording you already have (WAV carries its own rate and channels):
result = aai.DictationTranscriber().transcribe_live("./note.wav")
print(result.final_text)
```

End the iterator to finish. Anything the producer raises propagates unchanged and drops the upload. URLs are not accepted; use `aai.Transcriber` for URL ingestion.

</details>

<details>
  <summary>Rewrite the transcript with an LLM instruction</summary>

Set `llm_instruction` to have the service run a follow-up pass over the transcript. The rewrite comes back in `llm_response`; the raw transcript stays in `text`. If the pass fails, `llm_error` says why and `final_text` falls back to `text`, so reading `final_text` is safe either way.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

config = aai.DictationConfig(llm_instruction="Format this as a SOAP note.")

result = aai.DictationTranscriber().transcribe_live("./visit.wav", config=config)

print(result.final_text)      # the SOAP note
print(result.text)            # what was actually said
if result.llm_error:
    print("LLM pass failed:", result.llm_error)
```

The instruction has no length cap of its own; the service limits only the size of the whole config, and a config it rejects raises `DictationError`.

`rewrite_mode` picks the model tier that runs the rewrite. `fast` is the default; `smart` follows detailed formatting instructions more reliably, at higher latency:

```python
config = aai.DictationConfig(
    llm_instruction="Lowercase unless a name, no final punctuation.",
    rewrite_mode=aai.DictationRewriteMode.smart,
)
```

</details>

<details>
  <summary>Send your own LLM request</summary>

Set `llm` instead of `llm_instruction` to send an LLM Gateway chat completions request of your own for the rewrite. Write `messages` or `prompt` yourself and put `{{turn}}` where the transcript goes. The model's output comes back in `llm_response`, like any other rewrite:

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

config = aai.DictationConfig(
    llm={
        "model": "gemma-4-31b",
        "messages": [
            {"role": "system", "content": "Rewrite the dictated note as a short, formal email."},
            {"role": "user", "content": "{{turn}}"},
        ],
        "max_tokens": 1024,
    }
)

result = aai.DictationTranscriber().transcribe_live("./note.wav", config=config)
print(result.final_text)
```

To keep the prompt off the device, save it in your account and send only its name in `aai_prompt`. Dictation passes the transcript as `{{ text }}`, and `prompt_replacements` fills your own tags:

```python
config = aai.DictationConfig(
    llm={"aai_prompt": "dictation-email", "prompt_replacements": {"signoff": "Best, Sam"}}
)
```

`llm` takes a dict or an `aai.DictationLLMRequest`, and rejects fields Dictation does not accept, such as `tools` or `stream`. The config is rejected before anything is sent when you set both `llm` and `llm_instruction`, set `max_tokens` or `max_completion_tokens` above 8192, or add any field or `rewrite_mode` to a saved prompt (only `prompt_replacements` may go with `aai_prompt`, and it can't set `text` or `transcript`).

</details>

<details>
  <summary>Configure the dictation</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

config = aai.DictationConfig(
    language_codes=["en", "es"],                 # one code, or several for multilingual audio
    stt_prompt="A doctor dictating a visit note.", # what the audio is about; ≤6000 chars
    keyterms_prompt=["AssemblyAI", "Universal"], # bias the decoder; ≤100 terms / 8000 chars
    llm_instruction="Fix punctuation only.",     # optional LLM pass
    rewrite_mode="smart",                        # rewrite model tier: "fast" (default) or "smart"
)

result = aai.DictationTranscriber().transcribe_live("./note.wav", config=config)
```

`stt_prompt` describes the situation the audio was recorded in and steers the decoder as it writes the transcript; `llm_instruction` (or your own `llm` request, never both) reshapes that transcript afterwards. `sample_rate` and `channels` are required only for raw PCM; WAV carries them in its own header. A config passed to `transcribe()`, `transcribe_live()` or `open_live()` overrides the transcriber's default config for that call. `DictationConfig` rejects unknown fields, so a typo or a sync-only option surfaces as a validation error instead of a setting that quietly does nothing.

</details>

<details>
  <summary>Pre-warm the connection</summary>

A request that connects on demand pays the full DNS + TCP + TLS handshake before the first audio byte can leave. Call `warm()` as soon as you know audio is coming — when the user reaches for the record button — so the request that follows reuses the open connection.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

with aai.DictationTranscriber() as transcriber:
    transcriber.warm()                       # fire when the user is about to speak
    with transcriber.open_live(config) as session:
        record_into(session.write)
    print(session.result().final_text)
```

</details>

<details>
  <summary>Use it from asyncio (`AsyncDictationTranscriber`)</summary>

`aai.AsyncDictationTranscriber` is the asyncio counterpart — same audio sources, config, result and errors, with `transcribe()`, `transcribe_live()` and `warm()` as coroutines. `open_live()` returns an `AsyncDictationLiveSession`: `write()` and `close()` are plain functions so a callback can call them, and `result()` and `abort()` are coroutines. The request runs as a task on the event loop. `write()` must be called on the loop's thread; from an audio library's capture thread, schedule it with `loop.call_soon_threadsafe(session.write, chunk)`.

```python
import asyncio
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"
config = aai.DictationConfig(sample_rate=16000, channels=1)


async def handle(websocket):
    """Transcribes the PCM frames a browser sends over one websocket."""
    async with aai.AsyncDictationTranscriber() as transcriber:
        async with transcriber.open_live(config) as session:
            async for frame in websocket:
                session.write(frame)
        result = await session.result()
        await websocket.send(result.final_text)
```

`transcribe_live()` also takes an async iterable of chunks, as well as a file object, plain iterable, bytes or path. A file object or path is read in a worker thread, so a blocking `read()` is fine; a plain iterable is consumed inline and must not block the loop.

```python
async def frames(websocket):
    async for frame in websocket:
        yield frame

result = await transcriber.transcribe_live(frames(websocket), config=config)
```

The transcriber owns an HTTP connection pool: use `async with`, or call `await transcriber.aclose()`. To share one pool between transcribers, pass an `aai.AsyncClient`, which stays yours to close.

</details>

<details>
  <summary>Handle errors</summary>

Failures raise `aai.DictationError` with the HTTP `status_code`, a machine-readable `error_code` (`bad_audio`, `audio_too_large`, `capacity_exceeded`, `inference_timeout`, …), and `retry_after` (seconds) on 429/503 responses. It is a separate class from `aai.SyncTranscriptError`.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

try:
    result = aai.DictationTranscriber().transcribe_live("./note.wav")
    print(result.final_text)
except aai.DictationError as error:
    print(error.status_code, error.error_code, error.retry_after)
```

</details>

---

### **Text-to-Speech Examples**

`aai.TextToSpeech` speaks one text per HTTP request on the Text-to-Speech API. `synthesize()` returns the complete audio; `stream()` returns it as the API generates it, so playback can start long before the sentence ends. A text is 1 to 5,000 characters. Options go in a `TTSConfig`: the `voice_id` (a voice of the AssemblyAI voice library by its slug, such as `aai-montgomery`, `aai-jane`, `aai-alba`, `aai-anna`, `aai-charles`, `aai-eve`, `aai-george`, `aai-jean`, `aai-mary`, `aai-michael`, `aai-paul`, `aai-vera` and thousands more; or a voice cloned by your account, by its UUID or slug), the `model_id` (`assemblyai-tts-1-1`, the default, for 25 languages, or `assemblyai-tts-1` for six; best left out), the `language` by its English name (`english`, `spanish`, `german`, `french`, `italian` and `portuguese` on both models; `japanese`, `vietnamese`, `chinese`, `swedish`, `dutch`, `russian`, `danish`, `hindi`, `arabic`, `norwegian`, `romanian`, `finnish`, `korean`, `urdu`, `catalan`, `hebrew`, `turkish`, `cantonese` and `afrikaans` on `assemblyai-tts-1-1`), the `sample_rate` (8000, 16000, 22050, 24000 by default, 44100, 48000), the `encoding` (`pcm_s16le` by default, `pcm_mulaw`/`pcm_alaw` for telephony, `mp3`) and the `container` (`raw` or `wav`). A per-call `TTSConfig` replaces the client's default config whole. Without a `voice_id`, a request speaks with the default voice of its language (English when `language` is left out), such as `aai-antonioluis` in Spanish, `aai-magdalena` in German, `aai-giada` in Italian, `aai-nelson` in Portuguese and `aai-donatien` in French. The defaults may change: name a voice with `voice_id` to keep the same one. Voices are created and managed in the AssemblyAI dashboard.

Requests go to `aai.settings.tts_base_url`, `https://tts.us.assemblyai.com` by default; set it to `https://tts.eu.assemblyai.com` to keep them in the EU data zone. They share a connection pool of their own that keeps an idle connection for 120 seconds by default, so a request that follows the previous one within that time, such as a voice agent's next sentence, reuses its connection instead of opening a new one. If you set `aai.settings.keepalive_expiry` shorter than that, this pool uses it too; `aai.settings.tts_keepalive_expiry` sets this pool's idle time on its own. A client you pass as `client=` stays yours to close: `client.close()` closes both of its pools.

<details>
  <summary>Synthesize a WAV file</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

tts = aai.TextToSpeech()

response = tts.synthesize(
    "Hello from AssemblyAI.",
    aai.TTSConfig(voice_id="aai-montgomery", container=aai.TTSContainer.wav),
)
# A config given per call replaces the client's default config whole.

with open("hello.wav", "wb") as out:
    out.write(response.audio)

print(response.model, response.voice_id, response.audio_duration_ms, "ms")
```

`synthesize()` waits for the whole audio (`aai.settings.tts_synthesize_http_timeout`, 610 s by default, just over the API's 600-second limit on a request), so an API refusal is always a `TTSError`, never a cut response, and the WAV header carries real sizes. Network failures raise httpx exceptions, as everywhere in the SDK. Python's `wave` module reads PCM WAV only; a mu-law or A-law WAV needs another reader, or use `container="raw"` for telephony codecs. The response headers are on the result: `request_id`, `region`, `model`, `voice_id`, `language`, `encoding`, `sample_rate`, `container`, `bit_rate`, `billed_characters` and `audio_duration_ms`.

</details>

<details>
  <summary>Speak another language with assemblyai-tts-1-1</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

tts = aai.TextToSpeech()

response = tts.synthesize(
    "こんにちは、AssemblyAIです。",
    aai.TTSConfig(voice_id="aai-jane", language="japanese"),
)

print(response.model, response.language)  # assemblyai-tts-1-1 japanese
```

`assemblyai-tts-1-1` speaks 25 languages and is the default model in every one of them, so leave `model_id` out unless you need a particular model. `assemblyai-tts-1` speaks `english`, `spanish`, `german`, `french`, `italian` and `portuguese`: set `model_id="assemblyai-tts-1"` to keep one of them on that model. A library voice of the nineteen newer languages works only on `assemblyai-tts-1-1`. The voice library in the AssemblyAI dashboard lists the voices of each language.

</details>

<details>
  <summary>Stream audio as it is generated</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

tts = aai.TextToSpeech(config=aai.TTSConfig(voice_id="aai-alba"))

with tts.stream("Streaming straight to the speakers.") as speech:
    print("speaking with", speech.info.model, "at", speech.info.sample_rate, "Hz")
    for chunk in speech:
        play(chunk)  # raw 24 kHz 16-bit mono PCM
```

`stream()` itself sends nothing: entering the `with` block (or the first read) sends the request and returns once the API has sent the first audio, usually well under a second. Chunk sizes vary and are not aligned to samples or frames: for 16-bit PCM carry an odd trailing byte over to the next chunk, and re-frame into fixed-size frames (20 ms of 8 kHz mu-law is 160 bytes) if your sink needs them. Breaking out of the loop early (a barge-in) drops that connection, so the next request pays a new TLS handshake, about 100 ms more to its first audio. The API commits to `200` with the first audio, so a failure after that cuts the body instead of changing the status: the loop then raises a `TTSError` with `retryable=True`, and the whole request should be retried.

</details>

<details>
  <summary>Telephony audio and a cloned voice</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

telephony = aai.TTSConfig(
    voice_id="01a0da61-138c-77c7-ab98-421431ed74e8",  # a voice cloned in the dashboard
    encoding=aai.TTSEncoding.pcm_mulaw,
    sample_rate=8000,
)

with aai.TextToSpeech(config=telephony).stream("Your appointment is confirmed.") as speech:
    for chunk in speech:
        send_to_call(chunk)
```

</details>

<details>
  <summary>Handle errors and retries</summary>

```python
import time
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"  # or the ASSEMBLYAI_API_KEY environment variable

tts = aai.TextToSpeech()

try:
    response = tts.synthesize("Hello.", aai.TTSConfig(voice_id="aai-nobody"))
except aai.TTSError as e:
    print(e.status_code, e.error_code, e.param, e.request_id)  # 422 voice_not_found voice_id ...
    if e.retryable:
        time.sleep(e.retry_after or 1)
```

`error_code` is the API's stable code (`invalid_parameter`, `invalid_request` for a voice the model does not speak, `voice_not_found`, `biometric_terms_not_accepted` (403: accept the biometric data terms in the dashboard, then retry), `rate_limited`, `at_capacity`, `auth_unavailable` (503, retryable), ...); branch on it rather than on the message. `body` holds the whole error envelope for the fields some codes add. `retryable` and `retry_after` (seconds) say whether and when to send the same request again.

</details>

<details>
  <summary>Asyncio</summary>

```python
import asyncio
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"


async def main():
    async with aai.AsyncTextToSpeech() as tts:
        response = await tts.synthesize("Hello from AssemblyAI.")
        print(len(response.audio), "bytes")

        async with tts.stream("And streamed.") as speech:
            async for chunk in speech:
                await play(chunk)  # your own coroutine


asyncio.run(main())
```

`AsyncTextToSpeech` owns an HTTP pool: use `async with` or `await aclose()`, or pass an `aai.AsyncClient` to share one.

</details>

<details>
  <summary>Stream text in and audio out over a WebSocket session (voice agents)</summary>

`aai.TTSSession` keeps one connection open and speaks text as it is written, so an LLM's reply can be voiced sentence by sentence with no per-request handshake. `speak()` sends one text and yields its audio; `generate()` / `flush()` do the same in two steps, so tokens can be sent as they arrive; `cancel()` is the barge-in. Leaving the `with` block ends the session cleanly and `session.termination` holds the summary (`None` if the session failed instead).

A session streams raw `pcm_s16le` (the default), `pcm_mulaw` or `pcm_alaw` at the config's `sample_rate`; `mp3`, a `wav` container and `bit_rate` are HTTP-only and are refused. Chunk sizes vary and are not aligned to frames, so re-frame for a fixed-size sink (20 ms of 8 kHz mu-law is 160 bytes). `word_timestamps=True` and `inactivity_timeout=<seconds>` are arguments of the session, not of `TTSConfig`; word timestamps are off unless asked for. A session that fails raises `TTSError` wherever the app meets it first: the `audio()` iteration, the next send, or, for an app that pushes audio to a handler and never reads, the end of the `with` block.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

with aai.TTSSession(config=aai.TTSConfig(voice_id="aai-montgomery")) as session:
    for sentence in llm_reply_sentences():
        for chunk in session.speak(sentence):  # raw 24 kHz 16-bit mono PCM
            play(chunk)

print("spoken:", session.termination)  # the session's summary
```

Streaming the text in as it is generated, with a barge-in:

```python
with aai.TTSSession(config=aai.TTSConfig(voice_id="aai-montgomery")) as session:
    for token in llm_tokens():
        session.generate(token)  # joined exactly as sent: include the spaces
    request = session.flush()  # the request's flush_id; audio may start before this

    for chunk in session.audio(request):
        if user_started_talking():
            session.cancel()  # ends this iteration at once; the server drops the rest
            break
        play(chunk)
```

Audio starts before `flush()` once whole sentences have arrived. To play it while the text is still being sent, read `session.audio()` with no id from another thread (or task): it follows the request being written, and ends at that request's `FlushDone`. Requests can be pipelined: call `flush()` again before reading the previous request's audio, then read each `audio(flush_id)` in order. Every `flush()` and every `cancel()` takes the next `flush_id`, so ids skip one after a cancel.

Limits: a `Generate` frame takes at most 2,000 characters by default (`session.begin.configuration["limits"]["max_generate_text_length"]` has the limit in force; split longer text across calls), and the API accepts text at about 100 characters per second after an initial 1,500, holding at most 8,000 unspoken characters; sending far ahead of the speech ends the session with `input_rate_exceeded`, so pace text to the audio. The session ends after an hour, or after `inactivity_timeout` seconds (5 to 120, default 120) with no frame either way; send `keep_alive()` between sparse requests. Audio the SDK has already received does not hold the session open: the API counts idle time from the last frame it sent or received, so playing buffered audio, or waiting for the user, counts as idle. Send `keep_alive()` at least once per idle window during both. `session.begin` holds the `Begin` frame with the session id and the server's configuration and limits.

Register handlers for the other frames with `session.on(event, handler)`, where `handler(event)` runs on the session's reader thread: `TTSEvents.Begin`, `TTSEvents.FlushDone`, `TTSEvents.WordTimestamps`, `TTSEvents.Cancelled`, `TTSEvents.Termination` and `TTSEvents.Error` (each delivers the matching `TTS...Event`, or the `TTSError`). Registering a `TTSEvents.Audio` handler switches audio from the pull iterators to the handler; `speak()` and `audio()` then raise. A handler may send (`generate()`, `flush()`, `cancel()`, `keep_alive()`, `close()`) but must not wait on the session: the reader that runs the handler is what `speak()`, `audio()` and `terminate()` wait for, so they raise `RuntimeError` there. Hand the work to another thread (or task) instead. Word timings (`word_timestamps=True`) arrive as one `TTSWordTimestampsEvent` per request after its `FlushDone`, usually after its `audio()` iteration has ended; their `start`/`end` count from the start of the session's audio, so subtract the event's `audio_start_ms` for a time within the request. They are best effort: `session.begin.word_timestamps` is `False` when the service cannot supply them for the session, and a request can complete without one.

```python
def on_words(event: aai.TTSWordTimestampsEvent) -> None:
    for word in event.words:
        print(event.flush_id, word.word, word.start - event.audio_start_ms)

with aai.TTSSession(word_timestamps=True) as session:
    session.on(aai.TTSEvents.WordTimestamps, on_words)
    for chunk in session.speak("Hello there, friend."):
        play(chunk)
```

`word_timestamps` was called `word_boundaries` before 1.13.0. The earlier names still work as deprecated aliases: `word_boundaries=True` maps to `word_timestamps=True` with a `DeprecationWarning` (passing both with different values raises `ValueError`), a `TTSEvents.WordBoundaries` handler receives the same events as a `TTSEvents.WordTimestamps` one, and `TTSWordBoundariesEvent` is the same class as `TTSWordTimestampsEvent`. The session always sends `word_timestamps` and reads the word timings frame under either name, so it also works with a server that still answers with the earlier names.

A refusal of the session raises `TTSError` from the `with`; a failure mid-session raises it from the next `audio()` iteration or send, and reaches the `Error` handler. On a session `status_code` is `None` (there is no HTTP status), `request_id` is the session id and `body["close_code"]` is the WebSocket close code (`biometric_terms_not_accepted` is a `3006`, `auth_unavailable` a retryable `1011`); `retryable=True` means a new session can succeed, such as after an `inactivity_timeout`.

Once the API has ended a session (an `inactivity_timeout`, say), the same `TTSSession` object opens a new one with `with session:` or `session.connect()`.

For a session opened on a user's device, pass a temporary token instead of the key: `aai.TTSSession(token=token)` (mint it server-side on `https://token.assemblyai.com/v1/token?product=tts&expires_in_seconds=60`, which answers `{"token": ..., "expires_in_seconds": 60}`). The API spends the token when the session begins, so a token opens one session: to reconnect, mint a new token and build a new `TTSSession` with it.

The asyncio twin is `aai.AsyncTTSSession`:

```python
async with aai.AsyncTTSSession(config=aai.TTSConfig(voice_id="aai-montgomery")) as session:
    async for chunk in session.speak("Hello there."):
        await play(chunk)
    await session.generate("Streamed ")
    await session.generate("in.")
    request = await session.flush()
    async for chunk in session.audio(request):
        await play(chunk)
```

</details>

<details>
  <summary>Renew a cloned voice's consent</summary>

A voice cloned by your account expires 60 days after its biometric consent was last given. Its owner renews it by sending `extend_biometric_consent=True` with a request that uses the voice; `voice_expires_at` on the response shows the new expiry. The account must have accepted the biometric data terms in the dashboard, or the request is refused with `biometric_terms_not_accepted`.

```python
response = tts.synthesize(
    "Consent renewed.",
    aai.TTSConfig(voice_id="<your cloned voice's UUID>", extend_biometric_consent=True),
)
print(response.voice_expires_at)  # Unix seconds
```

</details>

### **Diarization Examples**

`aai.Diarizer` labels the speakers in an audio file with one request to the Diarization API (`POST /v1/diarize`). Pass the audio with its transcript to get each word's speaker and the utterances; leave the transcript out to get only the speaker turns, so diarization can run alongside transcription instead of after it. Speakers are labelled `A`, `B`, and so on, up to 8.

The audio is a local path, bytes or a binary file object (not a URL). Its Content-Type, which picks the decoder, comes from the file extension: `audio/wav`, `audio/mpeg`, `audio/aac`, `audio/mp4`, `audio/x-m4a` (`.m4a`), `audio/ogg`, `audio/opus`, `audio/flac`, `audio/webm`, or `audio/pcm` for `.pcm`/`.raw` and whenever `sample_rate`/`channels` are set on the `DiarizationConfig`. Audio with no known extension is sent as WAV; pass `content_type=` to set it yourself. `DiarizationConfig` takes `sample_rate` and `channels` (raw PCM only), and rejects unknown fields. Do not set them for WAV or compressed audio: the file is then sent as raw PCM.

Requests go to `aai.settings.diarization_base_url`, `https://diarization.assemblyai.com` by default; set it to `https://diarization.us.assemblyai.com` or `https://diarization.eu.assemblyai.com` to keep them in the US or EU data zone.

<details>
  <summary>Label the words of a sync transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# Word timestamps are needed to place each word: request them.
transcript = aai.SyncTranscriber().transcribe(
    "./call.wav", config=aai.SyncTranscriptionConfig(timestamps=True)
)

result = aai.Diarizer().diarize("./call.wav", transcript=transcript)

for utterance in result.utterances:
    print(f"Speaker {utterance.speaker}: {utterance.text}")

for word in result.words:
    print(word.text, word.start, word.end, word.speaker, word.speaker_confidence)
```

`transcript` also takes a dict with a `words` list, or the list of words alone, each with `text`, `start` and `end` in milliseconds and an optional `confidence`; other fields are ignored. A word without timings gets them from the words next to it. If no word has timings, `diarize()` raises `ValueError` before it sends the audio. An empty list returns empty results.

</details>

<details>
  <summary>Speaker turns only (no transcript)</summary>

```python
result = aai.Diarizer().diarize(
    pcm_bytes,
    config=aai.DiarizationConfig(sample_rate=16000, channels=1),
)

print(result.speakers)  # ["A", "B"]
for segment in result.segments:
    print(segment.speaker, segment.start, segment.end, segment.speaker_confidence)
```

Without a transcript, `words` and `utterances` are empty and `segments` and `speakers` are filled.

</details>

<details>
  <summary>Asyncio and errors</summary>

```python
import asyncio
import assemblyai as aai

async def main():
    async with aai.AsyncDiarizer() as diarizer:
        try:
            result = await diarizer.diarize("./call.mp3")
        except aai.DiarizationError as error:
            print(error.status_code, error.error_code, error)
            return
        print(result.speakers, result.audio_duration_ms)

asyncio.run(main())
```

`aai.AsyncDiarizer` owns an HTTP pool: use `async with` or `await aclose()`, or pass an `aai.AsyncClient` to share one. Refusals raise `aai.DiarizationError` with the HTTP `status_code`, the snake_cased problem `title` as `error_code` (`unauthorized` for a missing or invalid key, `bad_request` for an unknown config field or a transcript without `words`, `audio_too_large`, `unsupported_media_type`, `capacity_exceeded`, `inference_timeout`), and `retry_after` when the API sends `Retry-After`. A `408` means that the upload took too long. A `429` means that the account sent too many requests: wait `retry_after` seconds, then try again. Requests wait up to `aai.settings.diarization_http_timeout` (330 s by default).

</details>

### **Asyncio Examples**

`aai.AsyncTranscriber` is the asyncio counterpart of `aai.Transcriber`. Every method
that calls the API is a coroutine. Hundreds of transcriptions run concurrently on one
thread, with no thread pool.

Use it in asyncio code (FastAPI, aiohttp, voice agents). Do not use
`transcribe_async` there: it returns a
[`concurrent.futures.Future`](https://docs.python.org/3/library/concurrent.futures.html),
which is not awaitable.

<details>
  <summary>Transcribe a file with asyncio</summary>

```python
import asyncio

import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"


async def main():
    config = aai.TranscriptionConfig(
        speech_models=["universal-3-5-pro", "universal-2"],
        speaker_labels=True,
    )

    async with aai.AsyncTranscriber(config=config) as transcriber:
        transcript = await transcriber.transcribe("./example.mp3")

        if transcript.status == aai.TranscriptStatus.error:
            raise RuntimeError(f"Transcription failed: {transcript.error}")

        print(transcript.text)


asyncio.run(main())
```

The transcriber owns an HTTP connection pool. Close it with an async context manager,
or call `await transcriber.aclose()`.

</details>

<details>
  <summary>Transcribe many files concurrently</summary>

```python
import asyncio

import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"


async def main():
    async with aai.AsyncTranscriber() as transcriber:
        # Plain asyncio - one coroutine per file, all in flight at once.
        transcripts = await asyncio.gather(
            transcriber.transcribe("./one.mp3"),
            transcriber.transcribe("./two.mp3"),
        )

        # Or let the transcriber cap how many run at a time. Results come back
        # in the order of the input.
        transcripts = await transcriber.transcribe_group(
            ["./one.mp3", "./two.mp3", "./three.mp3"],
            max_concurrency=2,
        )

        for transcript in transcripts:
            print(transcript.text)


asyncio.run(main())
```

Pass `return_failures=True` to get `(transcripts, errors)` instead of a raised error.

</details>

<details>
  <summary>Submit now, collect later</summary>

```python
import asyncio

import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"


async def main():
    async with aai.AsyncTranscriber() as transcriber:
        # Returns as soon as the job is queued - no polling.
        transcript = await transcriber.submit("https://assembly.ai/wildfires.mp3")
        print(transcript.id, transcript.status)

        # Later, in the same or another process:
        transcript = await transcriber.get_by_id(transcript.id)
        print(transcript.text)

        # Follow-up operations are coroutines too.
        sentences = await transcript.get_sentences()
        srt = await transcript.export_subtitles_srt()


asyncio.run(main())
```

</details>

<details>
  <summary>Share one connection pool across transcribers</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"


async def main():
    async with aai.AsyncClient(settings=aai.settings) as client:
        verbatim = aai.AsyncTranscriber(
            client=client,
            config=aai.TranscriptionConfig(disfluencies=True),
        )
        clean = aai.AsyncTranscriber(client=client)

        # A client that was passed in is not closed by the transcribers - the
        # `async with` above owns it.
        await verbatim.transcribe("./interview.mp3")
        await clean.transcribe("./interview.mp3")
```

</details>

---

### **Speech Understanding Examples**

<details>
  <summary>PII Redact a transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
).set_redact_pii(
    policies=[
        aai.PIIRedactionPolicy.person_name,
        aai.PIIRedactionPolicy.organization,
        aai.PIIRedactionPolicy.occupation,
    ],
    substitution=aai.PIISubstitutionPolicy.hash,
)

transcript = aai.Transcriber().transcribe(audio_file, config)
print(f"Transcript ID:", transcript.id)

print(transcript.text)
```

To request a copy of the original audio file with the redacted information "beeped" out, set `redact_pii_audio=True` in the config.
Once the `Transcript` object is returned, you can access the URL of the redacted audio file with `get_redacted_audio_url`, or save the redacted audio directly to disk with `save_redacted_audio`.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
).set_redact_pii(
    policies=[
        aai.PIIRedactionPolicy.person_name,
        aai.PIIRedactionPolicy.organization,
        aai.PIIRedactionPolicy.occupation,
    ],
    substitution=aai.PIISubstitutionPolicy.hash,
    redact_audio=True
)

transcript = aai.Transcriber().transcribe(audio_file, config)
print(f"Transcript ID:", transcript.id)

print(transcript.text)
print(transcript.get_redacted_audio_url())
```

[Read more about PII redaction here.](https://www.assemblyai.com/docs/pii-redaction)

</details>
<details>
  <summary>Summarize the content of a transcript over time</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
    auto_chapters=True
)

transcript = aai.Transcriber().transcribe(audio_file, config)
print(f"Transcript ID:", transcript.id)

for chapter in transcript.chapters:
  print(f"{chapter.start}-{chapter.end}: {chapter.headline}")
```

[Read more about auto chapters here.](https://www.assemblyai.com/docs/speech-understanding/auto-chapters)

</details>

<details>
  <summary>Summarize the content of a transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
  speech_models=["universal-3-5-pro", "universal-2"],
  language_detection=True,
  summarization=True,
  summary_model=aai.SummarizationModel.informative,
  summary_type=aai.SummarizationType.bullets
)

transcript = aai.Transcriber().transcribe(audio_file, config)

print(f"Transcript ID: ", transcript.id)
print(transcript.summary)
```

By default, the summarization model will be `informative` and the summarization type will be `bullets`. [Read more about summarization models and types here](https://www.assemblyai.com/docs/speech-understanding/summarization).

To change the model and/or type, pass additional parameters to the `TranscriptionConfig`:

```python
config=aai.TranscriptionConfig(
  summarization=True,
  summary_model=aai.SummarizationModel.catchy,
  summary_type=aai.SummarizationType.headline
)
```

</details>
<details>
  <summary>Detect sensitive content in a transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
    content_safety=True
)

transcript = aai.Transcriber().transcribe(audio_file, config)

print(f"Transcript ID:", transcript.id)

for result in transcript.content_safety.results:
    print(result.text)
    print(f"Timestamp: {result.timestamp.start} - {result.timestamp.end}")

    # Get category, confidence, and severity.
    for label in result.labels:
        print(f"{label.label} - {label.confidence} - {label.severity}")  # content safety category

# Get the confidence of the most common labels in relation to the entire audio file.
for label, confidence in transcript.content_safety.summary.items():
    print(f"{confidence * 100}% confident that the audio contains {label}")

# Get the overall severity of the most common labels in relation to the entire audio file.
for label, severity_confidence in transcript.content_safety.severity_score_summary.items():
    print(f"{severity_confidence.low * 100}% confident that the audio contains low-severity {label}")
    print(f"{severity_confidence.medium * 100}% confident that the audio contains medium-severity {label}")
    print(f"{severity_confidence.high * 100}% confident that the audio contains high-severity {label}")
```

[Read more about the content safety categories.](https://www.assemblyai.com/docs/content-moderation)

By default, the content safety model will only include labels with a confidence greater than 0.5 (50%). To change this, pass `content_safety_confidence` (as an integer percentage between 25 and 100, inclusive) to the `TranscriptionConfig`:

```python
config=aai.TranscriptionConfig(
  content_safety=True,
  content_safety_confidence=80,  # only include labels with a confidence greater than 80%
)
```

</details>
<details>
  <summary>Analyze the sentiment of sentences in a transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
    sentiment_analysis=True
)

transcript = aai.Transcriber().transcribe(audio_file, config)
print(f"Transcript ID:", transcript.id)

for sentiment_result in transcript.sentiment_analysis:
    print(sentiment_result.text)
    print(sentiment_result.sentiment)  # POSITIVE, NEUTRAL, or NEGATIVE
    print(sentiment_result.confidence)
    print(f"Timestamp: {sentiment_result.start} - {sentiment_result.end}")
```

If `speaker_labels` is also enabled, then each sentiment analysis result will also include a `speaker` field.

```python
# ...

config = aai.TranscriptionConfig(sentiment_analysis=True, speaker_labels=True)

# ...

for sentiment_result in transcript.sentiment_analysis:
  print(sentiment_result.speaker)
```

[Read more about sentiment analysis here.](https://www.assemblyai.com/docs/speech-understanding/sentiment-analysis)

</details>
<details>
  <summary>Identify entities in a transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
    entity_detection=True
)

transcript = aai.Transcriber().transcribe(audio_file, config)
print(f"Transcript ID:", transcript.id)

for entity in transcript.entities:
    print(entity.text)
    print(entity.entity_type)
    print(f"Timestamp: {entity.start} - {entity.end}\n")
```

[Read more about entity detection here.](https://www.assemblyai.com/docs/speech-understanding/entity-detection)

</details>
<details>
  <summary>Detect topics in a transcript (IAB Classification)</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
    iab_categories=True
)

transcript = aai.Transcriber().transcribe(audio_file, config)
print(f"Transcript ID:", transcript.id)

# Get the parts of the transcript that were tagged with topics
for result in transcript.iab_categories.results:
    print(result.text)
    print(f"Timestamp: {result.timestamp.start} - {result.timestamp.end}")
    for label in result.labels:
        print(f"{label.label} ({label.relevance})")

# Get a summary of all topics in the transcript
for topic, relevance in transcript.iab_categories.summary.items():
    print(f"Audio is {relevance * 100}% relevant to {topic}")
```

[Read more about IAB classification here.](https://www.assemblyai.com/docs/speech-understanding/topic-detection)

</details>
<details>
  <summary>Identify important words and phrases in a transcript</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

# audio_file = "./local_file.mp3"
audio_file = "https://assembly.ai/wildfires.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
    auto_highlights=True
)

transcript = aai.Transcriber().transcribe(audio_file, config)
print(f"Transcript ID:", transcript.id)

for result in transcript.auto_highlights.results:
    print(f"Highlight: {result.text}, Count: {result.count}, Rank: {result.rank}, Timestamps: {result.timestamps}")
```

[Read more about auto highlights here.](https://www.assemblyai.com/docs/speech-understanding/key-phrases)

</details>

---

### **LLM Gateway Examples**

`aai.LLMGateway` is a client for AssemblyAI's LLM Gateway — model listing, OpenAI-shaped chat completions routed to OpenAI/Claude/Gemini/Bedrock models, speech understanding over an existing transcript, and decisions (predicate, choice, and score questions about an input). `aai.AsyncLLMGateway` is the asyncio counterpart, with the same resources and every API call a coroutine.

[Read more about the LLM Gateway.](https://www.assemblyai.com/docs/llm-gateway/quickstart)

<details>
  <summary>List the available models</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

gateway = aai.LLMGateway()

for model in gateway.models.list().data:
    print(model.id, model.context_length, model.pricing.global_.prompt)
```

`models.list()` returns the full response envelope (`LLMGatewayModelList`) with the models on `.data`.

</details>

<details>
  <summary>Create a chat completion</summary>

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

gateway = aai.LLMGateway()

completion = gateway.chat.completions.create(
    model="claude-sonnet-5",
    messages=[{"role": "user", "content": "Summarize this call."}],
    max_tokens=512,
)

print(completion.choices[0].message.content)
print(completion.usage.total_tokens, completion.request_id)
```

Messages are plain dicts (`aai.LLMGatewayMessageParam`) — `role` is `"user"`, `"assistant"`, `"system"`, or `"tool"` (a tool result, paired with `tool_call_id`), and `content` is a string or a list of content-part dicts.

Everything past `model`/`messages`/`stream` is a keyword argument forwarded verbatim into the request body: `max_tokens`, `temperature`, `tools`, `tool_choice`, `response_format`, plus the AssemblyAI extensions (`fallbacks`, `fallback_config`, `zero_data_retention`, `transcript_id`, `reasoning`, `model_region`, `fail_fast`, `max_timeout`, …). There is no client-side check on the name, so spell them carefully.

```python
completion = gateway.chat.completions.create(
    model="claude-sonnet-5",
    messages=[{"role": "user", "content": "..."}],
    fallbacks=[{"model": "gpt-5-mini", "messages": [{"role": "user", "content": "..."}]}],
    zero_data_retention=True,
    transcript_id="transcript_abc123",
)
```

[Read more about model fallbacks](https://www.assemblyai.com/docs/llm-gateway/fallback) and the [available models](https://www.assemblyai.com/docs/llm-gateway/available-models).

</details>

<details>
  <summary>Stream a chat completion</summary>

`stream=True` returns an iterator of `LLMGatewayCompletionChunk`.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

gateway = aai.LLMGateway()

stream = gateway.chat.completions.create(
    model="claude-sonnet-5",
    messages=[{"role": "user", "content": "..."}],
    stream=True,
)

for chunk in stream:
    # The final usage chunk can arrive with an empty `choices` list
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

Chunk parsing is verified for OpenAI-routed models only. Chunks can carry tool-call fragments on `chunk.choices[0].delta.tool_calls`, but this SDK does not reassemble them or accumulate the streamed text for you — collect chunks yourself, or use a non-streaming `create()`.

There is no built-in tool-calling loop: `tools`/`tool_choice` are forwarded like any other request param, and a tool result is a plain `{"role": "tool", "tool_call_id": ..., "content": ...}` message — drive the loop yourself around `create()`. [Read more about tool calling here.](https://www.assemblyai.com/docs/llm-gateway/tool-calling)

</details>

<details>
  <summary>Run speech understanding on a transcript</summary>

Speaker identification, translation, and custom formatting run against an existing transcript, so `transcript_id` is required.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

gateway = aai.LLMGateway()

result = gateway.understanding.create(
    transcript_id="transcript_abc123",
    request={
        "speaker_identification": {
            "speaker_type": "name",
            "speakers": [
                {"name": "Michel Martin", "description": "Hosts the program and interviews the guests"},
                {"name": "Peter DeCarlo", "description": "Answers questions from the interview"},
            ],
        },
    },
)

print(result.speech_understanding["response"])
print(result.utterances)
```

`request` is a plain dict — the server has no fixed schema for it. `validate()` checks a request without running it, returning `None` when it is valid:

```python
try:
    gateway.understanding.validate(request={"translation": {"target_languages": ["es"]}})
except aai.LLMGatewayError as error:
    print(error.errors)  # list of validation messages
```

`validate()` needs the same authorization and balance as a real call — it is not a free dry run.

</details>

<details>
  <summary>Ask decisions questions about an input</summary>

`decisions.create()` answers `predicate`, `choice`, and `score` questions about an input in one request. Each answer carries its question's `name`.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

gateway = aai.LLMGateway()

result = gateway.decisions.create(
    model="gpt-6-luna",
    input="Agent: Is there anything else? Caller: No, that fixed it, thanks!",
    questions=[
        {"type": "predicate", "name": "resolved", "instructions": "Was the caller's issue resolved?"},
        {
            "type": "choice",
            "name": "sentiment",
            "instructions": "Caller sentiment at the end of the call",
            "choices": [
                {"value": "positive", "description": "Satisfied"},
                {"value": "negative", "description": "Unhappy"},
            ],
        },
        {
            "type": "score",
            "name": "politeness",
            "instructions": "How polite was the agent?",
            "levels": [
                {"label": "rude", "description": "Dismissive"},
                {"label": "polite", "description": "Courteous"},
            ],
        },
    ],
)

for answer in result.answers:
    print(answer.name, answer.probability, answer.choice, answer.score)
```

`input` can also be a list of input item dicts. Only some models serve decisions; an unsupported model raises `aai.LLMGatewayError`.

</details>

<details>
  <summary>Use it from asyncio (`AsyncLLMGateway`)</summary>

```python
import asyncio
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

async def main():
    async with aai.AsyncLLMGateway() as gateway:
        completion = await gateway.chat.completions.create(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "Summarize this call."}],
        )
        print(completion.choices[0].message.content)

        stream = await gateway.chat.completions.create(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "..."}],
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices:
                print(chunk.choices[0].delta.content or "", end="")

asyncio.run(main())
```

The gateway owns an HTTP connection pool: use `async with`, or call `await gateway.aclose()`. Pass `client=aai.AsyncClient(settings=aai.settings)` to share one pool between gateways — a client you pass in stays yours to close. Sync `LLMGateway` needs none of this; it borrows the shared default `Client`.

Both gateways also accept `api_key=...` in place of a client and build their own client for it. Given alongside `client`, the key takes precedence and the client you passed is left untouched.

</details>

<details>
  <summary>Handle errors</summary>

Every failure raises `aai.LLMGatewayError`, a subclass of `aai.AssemblyAIError`.

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

gateway = aai.LLMGateway()

try:
    gateway.chat.completions.create(model="claude-sonnet-5", messages=[{"role": "user", "content": "hi"}])
except aai.LLMGatewayError as error:
    print(error.status_code, error.request_id, error.errors, str(error))
```

- `.status_code` — the HTTP status
- `.request_id` — for support correlation
- `.errors` — validation messages when the server sent any (e.g. a failed `understanding.validate()`), `None` otherwise

A stream sends its request when iteration starts, so for a stream the iteration raises the error: before the first chunk if the request is refused, or after the chunks already received if the body is cut mid-stream (retry the request then).

</details>

<details>
  <summary>Change the gateway base URL and timeout</summary>

```python
import assemblyai as aai

# default: https://llmgw.us.assemblyai.com (US)
# for the EU data zone: https://llmgw.eu.assemblyai.com
aai.settings.llm_gateway_base_url = "https://llmgw.us.assemblyai.com"

# The HTTP timeout in seconds for LLM Gateway requests, default is 30.0
aai.settings.llm_gateway_http_timeout = 60.0
```

Both are also settable via the `ASSEMBLYAI_LLM_GATEWAY_BASE_URL` and `ASSEMBLYAI_LLM_GATEWAY_HTTP_TIMEOUT` environment variables.

</details>

<details>
  <summary>Read fields the SDK doesn't model</summary>

Response models keep unrecognized fields instead of dropping them, so a field the gateway adds is readable without an SDK upgrade:

```python
completion = gateway.chat.completions.create(model="claude-sonnet-5", messages=[...])
completion.some_new_field  # reachable as an attribute
```

Collections the server sends as `null` are read as empty, so `completion.choices` is always a list.

</details>

---

### **Streaming Examples**

Real-time speech-to-text via WebSocket against the `universal-3-5-pro` model. The SDK ships two clients with identical option/event/handler surfaces — `RealTimeTranscriber` (threaded) and `AsyncRealTimeTranscriber` (asyncio). Pick whichever fits your codebase.

> The former `Streaming*` names (`StreamingClient`, `AsyncStreamingClient`, `StreamingClientOptions`, `StreamingParameters`, `StreamingSessionParameters`, `StreamingEvents`, `StreamingError`, `StreamingErrorCodes`) remain available as aliases of the `RealTime*` names — same objects, so existing code keeps working unchanged.

**Handler contract**: every handler is called as `handler(client, event)`. Plain functions and `async def` functions both work; `AsyncRealTimeTranscriber` awaits async handlers inline on the read task, so don't block — use `asyncio.create_task(...)` if you need concurrent work.

[Read more about the streaming service.](https://www.assemblyai.com/docs/streaming/getting-started/transcribe-streaming-audio)

<details>
  <summary>Stream a local file (sync)</summary>

```python
import time

from assemblyai.streaming.v3 import (
    BeginEvent, RealTimeTranscriber, RealTimeTranscriberOptions, RealTimeError,
    RealTimeEvents, RealTimeParameters, TerminationEvent, TurnEvent,
)

def stream_file(path: str, sample_rate: int, chunk_duration: float = 0.3):
    bytes_per_chunk = int(sample_rate * chunk_duration) * 2
    with open(path, "rb") as f:
        while chunk := f.read(bytes_per_chunk):
            yield chunk
            time.sleep(chunk_duration)

def on_begin(client, event: BeginEvent):
    print(f"Session started: {event.id}")

def on_turn(client, event: TurnEvent):
    print(f"{event.transcript} (end_of_turn={event.end_of_turn})")

def on_terminated(client, event: TerminationEvent):
    print(f"Done: {event.audio_duration_seconds}s of audio processed")

def on_error(client, error: RealTimeError):
    print(f"Error: {error} (code={error.code})")

client = RealTimeTranscriber(RealTimeTranscriberOptions(api_key="<YOUR_API_KEY>"))
client.on(RealTimeEvents.Begin, on_begin)
client.on(RealTimeEvents.Turn, on_turn)
client.on(RealTimeEvents.Termination, on_terminated)
client.on(RealTimeEvents.Error, on_error)

client.connect(RealTimeParameters(
    sample_rate=16000, speech_model="universal-3-5-pro",
))
try:
    client.stream(stream_file("audio.wav", sample_rate=16000))
finally:
    client.disconnect(terminate=True)
```

</details>

<details>
  <summary>Dual-channel: mic + system audio in one session</summary>

For note-taker apps that capture two live sources (microphone **and** system/speaker output) but want them handled as **one** streaming session — while still knowing which source each word came from — wrap the client in a `ChannelStreamer`.

You declare named channels and feed each channel's PCM separately. The SDK runs per-channel energy VAD, mixes the channels into a single mono stream over one websocket, and — for handlers registered on the coordinator — delivers an enriched `DualChannelTurnEvent` whose words/turn carry their originating channel (`turn.channel` and per-word `word.channel`). The base `Word` / `TurnEvent` stay unchanged, so single-stream payloads aren't affected. Attribution is fully client-side and model-agnostic, so it composes with `speaker_labels`, multilingual, and `universal-3-5-pro`. It is a **separate dimension from diarization** — `word.channel` (physical source) is independent of `word.speaker` (voice): two people on the same `system` channel get distinct speaker labels, while one person heard on two channels keeps a single speaker label.

Unlike a browser sample, the SDK does not capture audio — you supply 16-bit PCM for each channel (from `sounddevice`, `pyaudio`, a loopback device, files, …).

```python
from assemblyai.streaming.v3 import (
    ChannelStreamer, RealTimeTranscriber, RealTimeTranscriberOptions,
    RealTimeEvents, RealTimeParameters,
)

def on_turn(client, event):   # event is a DualChannelTurnEvent
    print(f"[{event.channel}] {event.transcript}")
    for w in event.words:
        print(f"  {w.text!r} -> channel={w.channel} speaker={w.speaker}")

client = RealTimeTranscriber(RealTimeTranscriberOptions(api_key="<YOUR_API_KEY>"))

# Declare the channels and the session sample rate (must be pcm_s16le).
mixer = ChannelStreamer(client, channels=["mic", "system"], sample_rate=16000)
# Register handlers on the mixer: Turn handlers receive the enriched event,
# other events (Begin/Error/…) are forwarded to the client.
mixer.on(RealTimeEvents.Turn, on_turn)
client.connect(RealTimeParameters(
    sample_rate=16000, speech_model="universal-3-5-pro", speaker_labels=True,
))

# Feed each source separately — e.g. from two capture callbacks. Send
# continuous PCM for every channel (silence as zeros), at the same rate.
mixer.stream("mic", mic_pcm)
mixer.stream("system", system_pcm)

mixer.flush()                    # push trailing buffered audio
client.disconnect(terminate=True)
```

`AsyncChannelStreamer` is the asyncio-native equivalent (`await mixer.stream(...)` / `await mixer.close_channel(...)` / `await mixer.flush()`); register handlers the same way with `mixer.on(...)`.

**Sources that end mid-session.** Mixing keeps channels aligned by consuming the shortest buffer, so it assumes every channel keeps delivering PCM (send silence as zeros, don't omit it). When a source genuinely ends (file EOF, screen share stopped, device removed), call `mixer.close_channel(name)` so the session degrades to the surviving channel(s) instead of stalling — the ended channel is then padded with silence.

**Swappable VAD.** The default detector is the built-in energy-based `EnergyVad`. Supply your own (e.g. a DNN VAD such as Silero) via `ChannelAttributionOptions.create_vad`, which is called once per channel with the channel name; subclass `VadDetector` (`process(frame) -> VadResult`, `reset()`). Pass `on_vad=callback` to observe raw per-frame activity (e.g. a live "who's talking" meter). Tune the default with `EnergyVad(threshold_ratio=3.0, noise_floor_alpha=0.05, hangover_frames=10)` — `threshold_ratio` below ~2 is too sensitive, above ~6 misses quiet onsets/offsets.

**Resolving unknown channels.** A word is `"unknown"` when no channel was clearly dominant in its window — silence, or two channels too close to call (the top must beat the runner-up by `dominance_ratio`, default 4). `ChannelAttributionOptions.resolve_unknown_channels_method` back-fills these:

- `"window"` (default) — from the dominant non-`"unknown"` channel among ±`resolution_window_words` neighbor words.
- `"speaker-history"` — from the speaker's session-wide channel evidence (requires `speaker_labels`).
- `"none"` — leave `"unknown"` as-is.

Back-filled words are flagged `word.channel_resolved = True`; confident per-word decisions are never overwritten. The method is validated at construction, so a typo raises immediately rather than silently disabling resolution.

**Caveats.**

- Requires 16-bit PCM (`pcm_s16le`, the default) — linear mixing is invalid for `pcm_mulaw`.
- Capturing the system/speaker output is platform-specific: macOS needs a loopback driver (e.g. BlackHole); Windows uses WASAPI loopback; Linux a PulseAudio/PipeWire monitor source.
- If the mic physically picks up the speakers, that bleed can pull attribution toward `mic`. Apply acoustic echo cancellation at capture (`getUserMedia({ audio: { echoCancellation: true } })` in browser front-ends, or an AEC-capable native path) — the SDK only receives already-captured PCM, so it can't apply AEC itself. Transcription quality is unaffected; only the `channel` field.

</details>

<details>
  <summary>Stream a local file (async)</summary>

`AsyncRealTimeTranscriber` mirrors `RealTimeTranscriber` with async methods. It's safe to use as an async context manager — `disconnect()` runs on block exit even if user code raises. Pace the audio from an async generator so the event loop is never blocked.

```python
import asyncio
from assemblyai.streaming.v3 import (
    AsyncRealTimeTranscriber, RealTimeTranscriberOptions, RealTimeEvents, RealTimeParameters,
)

async def stream_file_async(path: str, sample_rate: int, chunk_duration: float = 0.3):
    bytes_per_chunk = int(sample_rate * chunk_duration) * 2
    with open(path, "rb") as f:
        while chunk := f.read(bytes_per_chunk):
            yield chunk
            await asyncio.sleep(chunk_duration)

async def on_turn(client, event):
    print(f"{event.transcript} (end_of_turn={event.end_of_turn})")

async def main():
    async with AsyncRealTimeTranscriber(RealTimeTranscriberOptions(api_key="<YOUR_API_KEY>")) as client:
        client.on(RealTimeEvents.Turn, on_turn)
        await client.connect(RealTimeParameters(
            sample_rate=16000, speech_model="universal-3-5-pro",
        ))
        await client.stream(stream_file_async("audio.wav", 16000))

asyncio.run(main())
```

</details>

<details>
  <summary>Handle errors</summary>

Server-side errors arrive on the `Error` event rather than being raised. The handler receives a `RealTimeError` (an `Exception` subclass) with `.code: int | None` — **not** the wire `ErrorEvent` class.

When the error comes from the server closing the connection, `.reason` holds the close reason the server sent (`None` if it sent none), and `str(error)` includes it after the `RealTimeErrorCodes` text.

`RealTimeErrorCodes` is a `dict[int, str]` mapping wire codes to human-readable messages. Use `.get(...)` for lookup:

```python
from assemblyai.streaming.v3 import RealTimeErrorCodes

def on_error(client, error):
    message = RealTimeErrorCodes.get(error.code, str(error))
    print(f"Streaming error {error.code}: {message}")
```

Common codes: `4001` Not Authorized, `4002` Insufficient Funds, `4029` Client sent audio too fast, `4031` Session idle for too long.

</details>

<details>
  <summary>Change settings mid-session</summary>

`set_params` updates an active session. Typical use: switch a voice agent to manual turn detection and raise the silence cap mid-session:

```python
from assemblyai.streaming.v3 import RealTimeSessionParameters, StreamingMode

client.set_params(
    RealTimeSessionParameters(mode=StreamingMode.manual, max_turn_silence=1500)
)
# Keyword form of the same call:
client.update_configuration(mode="manual", max_turn_silence=1500)
```

Updatable mid-session: `mode`, `max_turn_duration`, `min_turn_silence`, `max_turn_silence`, `end_of_turn_confidence_threshold`, `vad_threshold`, `turn_left_pad_ms`, `keyterms_prompt`, `prompt`, `agent_context`, `interruption_delay`, `language_codes`, `continuous_partials`, `session_heartbeat`, and `acknowledge_silence`. An unknown field raises a validation error. `format_turns` and `filter_profanity` take effect only at connect; `set_params` sends them but logs a warning, and the server ignores them.

For voice agents, `force_endpoint()` flushes the current turn — useful when an external signal (UI button, barge-in detection) determines the user has stopped speaking before VAD does:

```python
client.force_endpoint()  # ends the current turn immediately
```

</details>

<details>
  <summary>Temporary tokens for browser / edge clients</summary>

Don't ship your API key to browsers. Mint a short-lived token server-side and pass it to the client.

**Sync server (Flask / WSGI / scripts):**
```python
client = RealTimeTranscriber(RealTimeTranscriberOptions(api_key="<YOUR_API_KEY>"))
token = client.create_temporary_token(expires_in_seconds=60)
# Send `token` to the browser, which connects with options(token=token).
```

**Async server (FastAPI / asyncio):** always wrap in `async with` even though you don't call `connect()` — `create_temporary_token` lazily opens an `httpx.AsyncClient` pool. The context manager closes it on exit; without it you leak a pool every request.

```python
from fastapi import FastAPI
from assemblyai.streaming.v3 import AsyncRealTimeTranscriber, RealTimeTranscriberOptions

app = FastAPI()
MASTER_KEY = "<YOUR_API_KEY>"

@app.get("/streaming-token")
async def streaming_token():
    async with AsyncRealTimeTranscriber(RealTimeTranscriberOptions(api_key=MASTER_KEY)) as client:
        return {"token": await client.create_temporary_token(expires_in_seconds=60)}
```

**Browser / edge client:** pass the token via `RealTimeTranscriberOptions(token=...)`:

```python
client = RealTimeTranscriber(RealTimeTranscriberOptions(token="<TOKEN_FROM_SERVER>"))
client.connect(RealTimeParameters(sample_rate=16000, speech_model="universal-3-5-pro"))
```

</details>

---

### **Change the default settings**

You'll find the `Settings` class with all default values in [types.py](./assemblyai/types.py).

<details>
  <summary>Change the default timeout and polling interval</summary>

```python
import assemblyai as aai

aai.settings.base_url = "https://api.assemblyai.com"
aai.settings.api_key = "YOUR_API_KEY"

# The HTTP timeout in seconds for general requests, default is 30.0
aai.settings.http_timeout = 60.0

# The polling interval in seconds for long-running requests, default is 3.0
aai.settings.polling_interval = 10.0

# Per-operation timeouts for the sync API. transcribe(), transcribe_live() and
# open_live() send the audio over the same streamed connection and all use
# sync_live_http_timeout (default 180.0); sync_http_timeout (default 60.0) only
# bounds warm(), which caps it at 10 seconds. Like every httpx timeout these
# bound each socket operation, not the request end to end, so the live value
# does not need to cover the length of the recording.
aai.settings.sync_http_timeout = 60.0
aai.settings.sync_live_http_timeout = 180.0

# The Dictation API host and its per-operation timeout (default 300.0), sized
# to outlast the final segment's inference plus the LLM pass.
aai.settings.dictation_base_url = "https://dictation.assemblyai.com"
aai.settings.dictation_http_timeout = 300.0

# Text-to-Speech: the host (US by default, EU below) and the timeouts
aai.settings.tts_base_url = "https://tts.eu.assemblyai.com"
aai.settings.tts_http_timeout = 30.0  # stream(): each socket operation
aai.settings.tts_synthesize_http_timeout = 610.0  # synthesize(): the wait for the whole clip
aai.settings.tts_keepalive_expiry = 120.0  # seconds an idle connection stays in the TTS pool (unset: 120, or keepalive_expiry when shorter)
```

Set these before creating a client: `aai.TextToSpeech()` (like every client) copies the settings when it is built, so a later change applies to the next instance, not to an existing one. Every setting can also come from the environment with the `ASSEMBLYAI_` prefix, such as `ASSEMBLYAI_TTS_BASE_URL`.

</details>

---

## Playground

Visit our Playground to try our all of our Speech AI models for free:

- [Playground](https://www.assemblyai.com/dashboard/playground/)

# Advanced

## How the SDK handles Default Configurations

### Defining Defaults

When no `TranscriptionConfig` is being passed to the `Transcriber` or its methods, it will use a default instance of a `TranscriptionConfig`.

If you would like to re-use the same `TranscriptionConfig` for all your transcriptions,
you can set it on the `Transcriber` directly:

```python
config = aai.TranscriptionConfig(punctuate=False, format_text=False)

transcriber = aai.Transcriber(config=config)

# will use the same config for all `.transcribe*(...)` operations
transcriber.transcribe("https://assembly.ai/wildfires.mp3")
```

### Overriding Defaults

You can override the default configuration later via the `.config` property of the `Transcriber`:

```python
transcriber = aai.Transcriber()

# override the `Transcriber`'s config with a new config
transcriber.config = aai.TranscriptionConfig(punctuate=False, format_text=False)
```

In case you want to override the `Transcriber`'s configuration for a specific operation with a different one, you can do so via the `config` parameter of a `.transcribe*(...)` method:

```python
config = aai.TranscriptionConfig(punctuate=False, format_text=False)
# set a default configuration
transcriber = aai.Transcriber(config=config)

transcriber.transcribe(
    "https://assembly.ai/wildfires.mp3",
    # overrides the above configuration on the `Transcriber` with the following
    config=aai.TranscriptionConfig(speech_models=["universal-3-5-pro", "universal-2"], multichannel=True, disfluencies=True)
)
```

## Synchronous vs Asynchronous

Currently, the SDK provides two ways to transcribe audio files.

The synchronous approach halts the application's flow until the transcription has been completed.

The asynchronous approach allows the application to continue running while the transcription is being processed. The caller receives a [`concurrent.futures.Future`](https://docs.python.org/3/library/concurrent.futures.html) object which can be used to check the status of the transcription at a later time.

You can identify those two approaches by the `_async` suffix in the `Transcriber`'s method name (e.g. `transcribe` vs `transcribe_async`).

A `concurrent.futures.Future` is not awaitable, and its `.result()` blocks the event
loop. In an asyncio application, use [`AsyncTranscriber`](#asyncio) instead.

## Asyncio

`aai.AsyncTranscriber` mirrors `aai.Transcriber` with coroutines instead of threads:

| `Transcriber` (threads)                | `AsyncTranscriber` (asyncio)                     |
| -------------------------------------- | ------------------------------------------------ |
| `transcribe(...)`                      | `await transcribe(...)`                          |
| `transcribe_async(...)` -> `Future`    | `await transcribe(...)` (or `asyncio.gather`)     |
| `submit(...)`                          | `await submit(...)`                              |
| `transcribe_group(...)`                | `await transcribe_group(...)`                    |
| `Transcript.get_by_id(id)`             | `await transcriber.get_by_id(id)`                |
| `Transcript.delete_by_id(id)`          | `await transcriber.delete_by_id(id)`             |
| `transcript.get_sentences()`           | `await transcript.get_sentences()`               |
| `list_transcripts(...)`                | `await list_transcripts(...)`                    |

Notes:

- Both transcribers live in `assemblyai.prerecorded.v2`, whose version matches
  the `/v2/transcript` API. The top-level `aai.*` names re-export them, so
  `aai.AsyncTranscriber` is all most callers need.
- `AsyncTranscriber` owns an HTTP connection pool. Close it with an async context
  manager, or call `await transcriber.aclose()`.
- Pass `client=aai.AsyncClient(settings=aai.settings)` to share one pool between
  transcribers. A client you pass in stays yours to close.
- There is no process-wide default async client. An `httpx.AsyncClient` pool belongs to
  the event loop that first used it, so a global pool fails on a second `asyncio.run()`.
- `AsyncTranscript` carries the same fields as `Transcript`. Only the methods that call
  the API became coroutines.
- Uploads stream local files and file objects through a thread, so a large upload never
  blocks the loop.
- `transcribe_group` and `submit_group` return results in input order. Both cap in-flight
  work at `max_concurrency`, which defaults to 8.
- Neither group method drops a failure. Either the first error is raised, or you pass
  `return_failures=True` and get `(transcripts, errors)`.

For real-time streaming, use `assemblyai.streaming.v3.AsyncRealTimeTranscriber`.

## Error Handling

The SDK provides specific exception classes and status checks to help you handle various error conditions (e.g., authentication failures, invalid audio formats, rate limits, or streaming disconnections).

### Exception Hierarchy

All custom SDK exceptions inherit from `aai.AssemblyAIError`, except the streaming `RealTimeError`, which subclasses `Exception` directly and is delivered through the `Error` event rather than raised:

| Exception Class | Description | Key Attributes |
|---|---|---|
| `aai.AssemblyAIError` | Base exception for all AssemblyAI errors. | `status_code: Optional[int]` |
| `aai.TranscriptError` | Raised when a prerecorded transcript API call fails at the HTTP level or polling times out. | `status_code: Optional[int]` |
| `aai.SyncTranscriptError` | Raised when synchronous transcription fails (`aai.SyncTranscriber`). | `status_code: Optional[int]`, `error_code: Optional[str]`, `retry_after: Optional[int]` |
| `aai.TTSError` | Raised when a Text-to-Speech request fails (`aai.TextToSpeech`) or a session is refused or fails (`aai.TTSSession`, where `status_code` is `None`, `request_id` is the session id and `body["close_code"]` is the WebSocket close code). | `status_code: Optional[int]`, `error_code: Optional[str]`, `param: Optional[str]`, `request_id: Optional[str]`, `retryable: Optional[bool]`, `retry_after: Optional[int]`, `errors: Optional[List[Dict[str, Optional[str]]]]`, `body: Optional[dict]` |
| `aai.DiarizationError` | Raised when a Diarization API request fails (`aai.Diarizer`, `aai.AsyncDiarizer`). | `status_code: Optional[int]`, `error_code: Optional[str]`, `retry_after: Optional[int]` |
| `assemblyai.types.RedactedAudioIncompleteError` | Raised when requesting redacted audio before processing completes. | `status_code: Optional[int]` |
| `assemblyai.types.RedactedAudioExpiredError` | Raised when requesting redacted audio that has expired and is no longer available. | `status_code: Optional[int]` |
| `assemblyai.types.RedactedAudioUnavailableError` | Raised when requesting redacted audio that is unavailable at the given URL. | `status_code: Optional[int]` |
| `aai.streaming.v3.RealTimeError` *(alias `StreamingError`)* | Dispatched via the `RealTimeEvents.Error` event during WebSocket streaming. | `code: Optional[int]`, `reason: Optional[str]` |

### Catching Specific Exceptions

You can catch specific exceptions to provide differentiated behavior based on the failure type:

```python
import assemblyai as aai

aai.settings.api_key = "<YOUR_API_KEY>"

transcriber = aai.Transcriber()

try:
    transcript = transcriber.transcribe("./audio.mp3")
    if transcript.status == aai.TranscriptStatus.error:
        print(f"Transcription failed: {transcript.error}")
except aai.TranscriptError as e:
    print(f"Transcript error (HTTP {e.status_code}): {e}")
except aai.AssemblyAIError as e:
    print(f"AssemblyAI API error (HTTP {e.status_code}): {e}")
```

### Handling Synchronous Errors (`SyncTranscriptError`)

When using `aai.SyncTranscriber`, failures raise `aai.SyncTranscriptError`. It carries machine-readable `error_code` strings (such as `bad_audio`, `audio_too_short`, `audio_too_large`, `capacity_exceeded`, `inference_timeout`) and `retry_after` (in seconds) on `429` (rate limit) or `503` (service unavailable) responses:

```python
import time
import assemblyai as aai

try:
    result = aai.SyncTranscriber().transcribe("./call.wav")
    print(result.text)
except aai.SyncTranscriptError as error:
    if error.status_code == 429:
        print(f"Rate limited. Waiting {error.retry_after}s before retrying...")
        time.sleep(error.retry_after or 5)
    elif error.error_code == "bad_audio":
        print(f"Unsupported or corrupt audio file: {error}")
    else:
        print(f"Sync transcription failed [{error.error_code}]: {error}")
```

### Inspecting the Raw HTTP Response

To inspect the raw HTTP response from the most recent request:

- All custom AssemblyAI exception classes provide the `status_code` attribute.
- The latest `httpx.Response` object is stored in `aai.Client.get_default().last_response` after every API call (even when no exception is thrown):

```python
import assemblyai as aai

client = aai.Client.get_default()

try:
    transcript = aai.Transcriber().submit("./example.mp3")
except aai.AssemblyAIError as e:
    print(f"HTTP Status: {e.status_code}")
    if client.last_response is not None:
        print(f"Response headers: {client.last_response.headers}")
        print(f"Response body: {client.last_response.text}")
```

### Handling Real-Time Streaming Errors

For WebSocket streaming (`RealTimeTranscriber` or `AsyncRealTimeTranscriber`), server-side errors arrive on the `Error` event instead of being raised. The handler receives a `RealTimeError` with `.code`:

```python
from assemblyai.streaming.v3 import RealTimeError, RealTimeErrorCodes

def on_error(client, error: RealTimeError):
    description = RealTimeErrorCodes.get(error.code, str(error))
    print(f"Streaming error {error.code}: {description}")

    if error.code == 4001:
        print("Invalid or missing API key.")
    elif error.code == 4002:
        print("Insufficient funds on account.")
    elif error.code == 4029:
        print("Client is sending audio faster than real-time.")
```

## Polling Intervals

By default we poll the `Transcript`'s status each `3s`. In case you would like to adjust that interval:

```python
import assemblyai as aai

aai.settings.base_url = "https://api.assemblyai.com"
aai.settings.api_key = "YOUR_API_KEY"

aai.settings.polling_interval = 1.0
```

## Retrieving Existing Transcripts

### Retrieving a Single Transcript

If you previously created a transcript, you can use its ID to retrieve it later.

```python
import assemblyai as aai

aai.settings.base_url = "https://api.assemblyai.com"
aai.settings.api_key = "YOUR_API_KEY"

transcript = aai.Transcript.get_by_id("<TRANSCRIPT_ID>")

print(transcript.id)
print(transcript.text)
```

### Retrieving Multiple Transcripts as a Group

You can also retrieve multiple existing transcripts and combine them into a single `TranscriptGroup` object. This allows you to perform operations on the transcript group as a single unit.

```python
import assemblyai as aai

aai.settings.base_url = "https://api.assemblyai.com"
aai.settings.api_key = "YOUR_API_KEY"

transcript_group = aai.TranscriptGroup.get_by_ids(["<TRANSCRIPT_ID_1>", "<TRANSCRIPT_ID_2>"])

```

### Retrieving Transcripts Asynchronously

Both `Transcript.get_by_id` and `TranscriptGroup.get_by_ids` have asynchronous counterparts, `Transcript.get_by_id_async` and `TranscriptGroup.get_by_ids_async`, respectively. These functions immediately return a `Future` object, rather than blocking until the transcript(s) are retrieved.

See the above section on [Synchronous vs Asynchronous](#synchronous-vs-asynchronous) for more information.
