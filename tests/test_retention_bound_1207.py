"""Retention day counts are bounded where the cutoff string is built (Diogenes 12-07).

The cutoff is compared as a string against stored timestamps and ``%Y`` is
unpadded on glibc, so a cutoff before year 1000 can sort after "2026-" (it does
for some year strings, not all) and then looks older than everything. The bound lives in ``_retention``; ``Store.prune``, the
audit cleanup and every flag go through it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from anneal_memory import Store
from anneal_memory._retention import MAX_RETENTION_DAYS, retention_cutoff
from anneal_memory.audit import AuditTrail

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("days", [MAX_RETENTION_DAYS + 1, 400000, 670000, 99999999999, -1, 1.5])
def test_store_prune_refuses_a_day_count_outside_the_bound(tmp_path, days):
    store = Store(tmp_path / "m.db")
    try:
        with pytest.raises(ValueError, match="older_than_days"):
            store.prune(older_than_days=days)
    finally:
        store.close()


def test_store_prune_accepts_the_bound(tmp_path):
    store = Store(tmp_path / "m.db")
    try:
        store.record("ancient", "observation", timestamp="1001-01-01T00:00:00Z")
        store.record("recent", "observation")
        assert store.prune(older_than_days=MAX_RETENTION_DAYS) == 1
        assert store.recall().total_matching == 1
    finally:
        store.close()


@pytest.mark.parametrize("days", [MAX_RETENTION_DAYS + 1, 400000, -1])
def test_configured_retention_days_are_bounded_at_construction(tmp_path, days):
    with pytest.raises(ValueError, match="retention_days"):
        Store(tmp_path / "m.db", retention_days=days)
    with pytest.raises(ValueError, match="retention_days"):
        AuditTrail(tmp_path / "a.db", retention_days=days)
    with pytest.raises(ValueError, match="retention_days"):
        Store(tmp_path / "m2.db", audit_retention_days=days)
    with pytest.raises(ValueError, match="retention_days"):
        Store(tmp_path / "m3.db", audit=False, audit_retention_days=days)


def test_retention_cutoff_year_is_four_digits_at_the_bound_and_value_is_normalised():
    # Within the bound the year is four digits (the explicit padding is
    # defence for a platform whose %Y is unpadded; it cannot be reached here).
    assert retention_cutoff(MAX_RETENTION_DAYS)[4] == "-"
    assert retention_cutoff(0)[4] == "-"
    with pytest.raises(ValueError):
        retention_cutoff(MAX_RETENTION_DAYS + 1)


@pytest.mark.parametrize("module", ["anneal_memory.cli", "anneal_memory.server"])
@pytest.mark.parametrize("value", ["365001", "-1", "abc"])
def test_audit_retention_flag_refuses_out_of_range_in_one_usage_line(tmp_path, module, value):
    argv = [sys.executable, "-m", module, "--db", str(tmp_path / "m.db")]
    if module.endswith("cli"):
        argv = [sys.executable, "-m", module, "--db", str(tmp_path / "m.db"), "serve"]
    argv += ["--audit-retention-days=" + value]
    run = subprocess.run(argv, capture_output=True, text=True, timeout=60,
                         stdin=subprocess.DEVNULL, cwd=ROOT)
    assert run.returncode == 2 and "Traceback" not in run.stderr, run.stderr[-300:]
    assert "0 to 365000" in run.stderr or "not a whole number" in run.stderr, run.stderr[-300:]


def test_prune_removes_only_the_old_episodes_and_the_dry_run_counts_the_same(tmp_path):
    """WHAT gets pruned: the old episode goes, the recent one stays, and
    `prune --dry-run` reports the same count the real prune removes."""
    db = tmp_path / "m.db"
    store = Store(db)
    store.record("old", "observation", timestamp="2020-01-01T00:00:00Z")
    store.record("recent", "observation")
    store.close()
    base = [sys.executable, "-m", "anneal_memory.cli", "--db", str(db), "prune", "--older-than", "30"]
    dry = subprocess.run(base + ["--dry-run", "--json"], capture_output=True, text=True,
                         timeout=60, stdin=subprocess.DEVNULL, cwd=ROOT)
    assert dry.returncode == 0 and '"would_prune": 1' in dry.stdout, dry.stdout + dry.stderr[-200:]
    real = subprocess.run(base + ["--json"], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL, cwd=ROOT)
    assert '"pruned": 1' in real.stdout, real.stdout + real.stderr[-200:]
    store = Store(db)
    try:
        assert store.recall().total_matching == 1
    finally:
        store.close()


def test_an_integral_that_is_not_an_int_is_normalised_through_prune_and_audit(tmp_path):
    import numbers

    class Days(numbers.Integral):
        """A minimal Integral (what numpy ints register as) that is not an int."""
        def __init__(self, n): self.n = n
        def __int__(self): return self.n
        __index__ = __int__
        def __repr__(self): return f"Days({self.n})"
        # The abstract surface is unused by the code under test.
        def __getattr__(self, name):
            raise AttributeError(name)
    for abstract in numbers.Integral.__abstractmethods__ - {"__int__", "__index__"}:
        setattr(Days, abstract, lambda self, *a, **k: NotImplemented)
    Days.__abstractmethods__ = frozenset()
    store = Store(tmp_path / "m.db")
    try:
        store.record("old", "observation", timestamp="2020-01-01T00:00:00Z")
        assert store.prune(older_than_days=Days(30)) == 1
        assert store.status().audit_write_failures == 0
    finally:
        store.close()


def test_a_huge_integer_is_refused_with_the_range_message_not_a_digit_limit_error():
    with pytest.raises(ValueError, match="from 0 to 365000"):
        retention_cutoff(10**5000, "older_than_days")
    import argparse
    from anneal_memory._retention import retention_days_arg
    with pytest.raises(argparse.ArgumentTypeError, match="from 0 to 365000"):
        retention_days_arg("9" * 5000)
    with pytest.raises(argparse.ArgumentTypeError, match="not a whole number"):
        retention_days_arg("abc")
