"""Multipart uploads of finished recordings for both Dictation clients."""

from __future__ import annotations

import io
import os
from typing import BinaryIO, Mapping, Optional, Tuple
from urllib.parse import urlparse

from ... import _audio
from ..._multipart import AudioChunks, StreamingMultipartEncoder
from .models import DictationConfig

# The audio part's Content-Type selects the decoder. M4A is an MP4 container
# and an .opus file carries Opus packets in an Ogg container.
CONTENT_TYPES: Mapping[str, str] = {
    ".wav": "audio/wav",
    ".pcm": "audio/pcm",
    ".raw": "audio/pcm",
    ".mp3": "audio/mpeg",
    ".aac": "audio/aac",
    ".mp4": "audio/mp4",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def _recording_format(
    data: _audio.AudioInput,
    config: DictationConfig,
    filename: Optional[str],
    owner: str,
) -> Tuple[str, str]:
    """Validate the input and determine the format before opening a path."""
    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        if urlparse(path).scheme in ("http", "https"):
            raise ValueError(
                f"{owner} does not accept URLs. Pass a local file or bytes."
            )
        filename = filename or path
    elif isinstance(data, io.TextIOBase):
        raise TypeError("Open the recording in binary mode ('rb').")
    elif hasattr(data, "read"):
        name = getattr(data, "name", None)
        if isinstance(name, str):
            filename = filename or name
    elif not isinstance(data, (bytes, bytearray)):
        raise TypeError(
            "Pass a local path, audio bytes or a binary file object. "
            "Use transcribe_live() for an iterable of chunks."
        )

    # Browser uploads may carry a client-side path. Only send the basename.
    name = os.path.basename((filename or "").replace("\\", "/"))
    return _audio.resolve_format(
        suffix=os.path.splitext(name)[1].lower(),
        filename=name,
        sample_rate=config.sample_rate,
        channels=config.channels,
        config_name="DictationConfig",
        content_types=CONTENT_TYPES,
    )


def _remaining_bytes(source: BinaryIO) -> Optional[int]:
    """Measure from the caller's current position without consuming any audio."""
    if not hasattr(source, "seekable") or not source.seekable():
        return None
    start = source.tell()
    try:
        source.seek(0, os.SEEK_END)
        return max(0, source.tell() - start)
    finally:
        source.seek(start)


class Recording:
    """Prepare a single upload. Only a file opened here belongs to the SDK."""

    def __init__(
        self,
        data: _audio.AudioInput,
        config: DictationConfig,
        filename: Optional[str],
        owner: str,
    ) -> None:
        name, content_type = _recording_format(data, config, filename, owner)
        encoder = StreamingMultipartEncoder()
        config_part = encoder.config_part(_audio._config_to_json(config))
        self.prefix = config_part + encoder.audio_header(name, content_type)
        self.suffix = encoder.closing()
        self.headers = {"Content-Type": encoder.content_type}

        self._owned_file: Optional[BinaryIO] = None
        self.chunks: AudioChunks
        size: Optional[int]
        if isinstance(data, (bytes, bytearray)):
            self.chunks = (bytes(data),)
            size = len(data)
        else:
            if isinstance(data, (str, os.PathLike)):
                self._owned_file = open(data, "rb")
                data = self._owned_file
            self.chunks = data
            try:
                size = _remaining_bytes(data)
            except BaseException:
                self.close()
                raise

        # Non-seekable sources can still be uploaded in one pass. Let httpx
        # use chunked transfer for those instead of buffering to find a size.
        if size is not None:
            self.headers["Content-Length"] = str(
                len(self.prefix) + size + len(self.suffix)
            )

    def close(self) -> None:
        if self._owned_file is not None:
            self._owned_file.close()
