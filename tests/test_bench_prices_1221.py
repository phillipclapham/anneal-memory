"""The bench ledger charges the published Claude prices, and the bench takes the 5.6 models."""
from __future__ import annotations

import pytest

from bench.modelrows.ant import Client, Ledger


# USD per 1M tokens: input, 5-minute cache write, cache read, output
# (platform.claude.com/docs/en/about-claude/pricing, read 2026-12-21)
@pytest.mark.parametrize("model, published", [
    ("claude-haiku-5-5", (0.10, 0.125, 0.01, 0.50)),  # prompts up to 100K tokens
    ("claude-sonnet-5-5", (2.00, 2.50, 0.10, 10.00)),
    ("claude-sonnet-5-6", (2.00, 2.50, 0.10, 10.00)),
    ("claude-opus-5-6", (4.00, 5.00, 0.20, 20.00)),
])
def test_ledger_charges_the_published_price(monkeypatch, model, published):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    Client(model, Ledger(), 1.0)  # refuses a model with no price
    charged = []
    for kind in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"):
        ledger = Ledger()
        ledger.add("answer", model, {kind: 1_000_000})
        charged.append(ledger.total_usd())
    assert charged == pytest.approx(published)
