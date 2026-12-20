"""Fixtures every test gets."""

import pytest


@pytest.fixture(autouse=True)
def _no_model_label_from_the_shell(monkeypatch):
    """The README has you export this; a test that wants it sets it."""
    monkeypatch.delenv("ANNEAL_MEMORY_MODEL", raising=False)
