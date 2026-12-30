from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from ... import _audio, types
from ..._audio import AudioInput
from ...dictation.v1._base import _CONTENT_TYPES
from .models import DiarizationConfig

__all__ = [
    "AudioInput",
    "TranscriptInput",
    "check_config",
    "resolve_request",
]

# A transcript to label: the sync API's response (request it with
# `timestamps=True`), a dict with a `words` list, or the list of words alone.
# Each word is a `SyncWord` or a dict with `text`, `start` and `end` in
# milliseconds and an optional `confidence`; other fields are ignored.
TranscriptInput = Union[
    types.SyncTranscriptResponse,
    Mapping[str, Any],
    Sequence[Union[types.SyncWord, Mapping[str, Any]]],
]


def check_config(owner: str, config: Optional[DiarizationConfig]) -> None:
    """Raises unless `config` is a `DiarizationConfig` or `None`."""

    _audio.check_config(owner, config, DiarizationConfig)


def _dump(model: Any) -> Any:
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude_none=True)
    if hasattr(model, "dict"):
        return model.dict(exclude_none=True)
    # json.dumps only handles dicts, but TranscriptInput accepts any Mapping.
    if not isinstance(model, dict) and isinstance(model, Mapping):
        return dict(model)
    return model


def _transcript_json(transcript: Optional[TranscriptInput]) -> Optional[Dict[str, Any]]:
    """The JSON `transcript` part, or `None` to leave the part out."""

    if transcript is None:
        return None
    if isinstance(transcript, Mapping):
        part = dict(transcript)
        words: Any = part.get("words")
        if not isinstance(words, (list, tuple)):
            raise TypeError("a dict transcript needs a `words` list")
    else:
        part = {}
        words = getattr(transcript, "words", transcript)
        if isinstance(words, (str, bytes, bytearray)) or not isinstance(
            words, Sequence
        ):
            raise TypeError(
                "transcript must be a SyncTranscriptResponse, a dict with `words`, "
                f"or a list of words, not {type(transcript).__name__}"
            )
    # A dict can also hold SyncWord items: dump each word to JSON.
    part["words"] = [_dump(w) for w in words]
    _check_timings(part["words"])
    return part


def _check_timings(words: Sequence[Any]) -> None:
    """Raises when no word has both `start` and `end`. The API answers 400 to
    that transcript, but only after the upload."""

    if not words:
        return
    for word in words:
        if not isinstance(word, Mapping):
            return
        if word.get("start") is not None and word.get("end") is not None:
            return
    raise ValueError(
        "no transcript word has `start` and `end`: request the sync "
        "transcript with `timestamps=True`"
    )


def resolve_request(
    owner: str,
    audio: AudioInput,
    transcript: Optional[TranscriptInput],
    config: Optional[DiarizationConfig],
    content_type: Optional[str],
) -> Tuple[bytes, str, str, Optional[dict], Optional[dict]]:
    """
    Reads the audio and builds the parts of a diarize request.

    The audio's Content-Type comes from `content_type` when given. Else it is
    `audio/pcm` when `sample_rate` or `channels` is set, also for a `.wav` or
    `.mp3` path. Else it comes from the file extension (`.mp3` -> `audio/mpeg`,
    ...), and `audio/wav` when the extension is unknown.

    Returns: `(audio_bytes, filename, content_type, transcript_json, config_json)`.
    """

    check_config(owner, config)
    config = config or DiarizationConfig()
    if content_type == "audio/pcm" and (
        config.sample_rate is None or config.channels is None
    ):
        raise ValueError(
            "raw PCM audio requires both sample_rate and channels in DiarizationConfig"
        )
    # Build the transcript part first, so a bad transcript fails before the read.
    transcript_json = _transcript_json(transcript)
    data, filename, inferred = _audio._resolve_audio(
        audio,
        sample_rate=config.sample_rate,
        channels=config.channels,
        owner=owner,
        config_name="DiarizationConfig",
        content_types=_CONTENT_TYPES,
    )
    return (
        data,
        filename,
        content_type or inferred,
        transcript_json,
        _audio._config_to_json(config),
    )
