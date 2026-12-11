import inspect

import pytest

import assemblyai as aai


def test_configuration_are_none_by_default():
    """
    Tests whether all configurations are None by default.
    """

    config = aai.TranscriptionConfig()
    fields = config.raw.__fields_set__ - {"language_code"}

    for name, value in inspect.getmembers(config):
        if name in fields and value is not None:
            pytest.fail(
                f"Configuration field {name} is {value} and not None by default."
            )


@pytest.mark.parametrize(
    "auth_header",
    [(), ("X-Webhook-Token",), (None, "token")],
)
def test_set_webhook_without_a_full_auth_header_removes_the_previous_one(
    auth_header,
):
    """
    Tests that pointing a config at a new webhook URL does not keep sending
    the auth header that was set for the previous URL.
    """

    config = aai.TranscriptionConfig().set_webhook(
        "https://internal.example.com/hook", "Authorization", "Bearer secret"
    )

    config.set_webhook("https://partner.example.org/hook", *auth_header)

    assert config.raw.dict(exclude_none=True) == {
        "webhook_url": "https://partner.example.org/hook"
    }


def test_config_with_only_a_webhook_auth_header_name_does_not_raise():
    """
    A transcript response carries `webhook_auth_header_name` but never its
    value, and `transcript.config` passes both to the constructor.
    """

    config = aai.TranscriptionConfig(
        webhook_url="https://example.org/hook",
        webhook_auth_header_name="X-Webhook-Token",
    )

    assert config.raw.dict(exclude_none=True) == {
        "webhook_url": "https://example.org/hook"
    }
