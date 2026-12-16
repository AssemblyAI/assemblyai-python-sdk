import httpx
import pytest

from assemblyai.sync.v1.api import _error_from_response


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Bad Audio.", "bad_audio"),
        ("Audio-Too-Large", "audio_too_large"),
        ("Too  Many   Requests", "too_many_requests"),
    ],
)
def test_problem_details_title_is_normalized_to_snake_case(title, expected):
    response = httpx.Response(
        400,
        json={"status": 400, "title": title, "detail": "rejected"},
        request=httpx.Request("POST", "https://sync.assemblyai.com/v1/transcribe/live"),
    )

    error = _error_from_response(response)

    assert error.error_code == expected
