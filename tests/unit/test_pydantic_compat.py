import pydantic
import pytest

import assemblyai as aai
from assemblyai import types


def test_package_imports_and_settings_construct():
    """`import assemblyai` must succeed on both pydantic 1.10 and pydantic 2 (#387)."""

    assert types.BaseModel is not None
    assert types.BaseSettings is not None
    settings = types.Settings()
    assert settings.polling_interval > 0
    assert aai.TranscriptionConfig() is not None


def test_pydantic_1_10_imports_from_pydantic_not_the_v2_shim():
    """On pydantic 1.10, types.py must import BaseModel/BaseSettings from `pydantic` (#387)."""

    major = int(pydantic.VERSION.split(".")[0])
    if major >= 2:
        pytest.skip("pydantic 1.10 floor (tox env py311-pydantic1.10)")

    assert types.pydantic_v2 is False
    assert types.BaseModel is pydantic.BaseModel
    assert types.BaseSettings is pydantic.BaseSettings
