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


def test_set_webhook_without_auth_clears_previous_auth_header():
    config = aai.TranscriptionConfig().set_webhook(
        "https://a.example/hook", "Authorization", "secret"
    )
    config.set_webhook("https://b.example/hook")

    assert config.webhook_url == "https://b.example/hook"
    assert config.webhook_auth_header_name is None
    assert config.webhook_auth_header_value is None


def test_set_webhook_requires_both_auth_header_parts():
    with pytest.raises(ValueError):
        aai.TranscriptionConfig().set_webhook("https://a.example/hook", "X-Token")
