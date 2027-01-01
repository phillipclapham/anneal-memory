"""anneal-memory#80. On Windows a rename onto, or of, a file that a reader
holds open raises ``PermissionError``, and so can a read during a rename.
SIMULATED here by raising it; not run on Windows."""

import os

import pytest

from anneal_memory import audit
from anneal_memory.audit import AuditTrail


def _held(monkeypatch, call, suffix, times):
    """``os.<call>`` refuses its first ``times`` calls that touch ``*suffix``."""
    real, seen = getattr(os, call), []

    def refuse(src, dst, *a, **k):
        if str(dst if call == "replace" else src).endswith(suffix) and len(seen) < times:
            seen.append(1)
            raise PermissionError(13, "held by a reader", str(dst))
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, call, refuse)
    return seen


@pytest.mark.parametrize("suffix", [".audit.jsonl", ".audit.manifest.json"])
def test_an_append_outlasts_a_reader_on_the_rename_target(tmp_path, monkeypatch, suffix):
    db = tmp_path / "m.db"
    seen = _held(monkeypatch, "replace", suffix, 2)
    AuditTrail(db).log("record", {"n": 1})
    result = AuditTrail.verify(db)
    assert len(seen) == 2 and result.valid and result.total_entries == 1


def test_rotation_outlasts_a_reader_on_the_active_file(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    monkeypatch.setattr(audit, "_iso_week_now", lambda: "2026-W01")
    trail = AuditTrail(db)
    trail.log("record", {"n": 1})
    monkeypatch.setattr(audit, "_iso_week_now", lambda: "2026-W02")
    seen = _held(monkeypatch, "rename", ".audit.jsonl", 2)
    trail.log("record", {"n": 2})
    result = AuditTrail.verify(db)
    assert len(seen) == 2 and result.valid and result.total_entries == 2
    assert (tmp_path / "m.audit.2026-W01.jsonl.gz").is_file()


def test_a_rename_refused_for_good_still_fails(tmp_path, monkeypatch):
    _held(monkeypatch, "replace", ".audit.jsonl", 10**6)
    monkeypatch.setattr(audit.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        AuditTrail(tmp_path / "m.db").log("record", {"n": 1})


def _unreadable(monkeypatch, suffix, times):
    real, seen = audit._open_regular, []

    def refuse(path):
        if str(path).endswith(suffix) and len(seen) < times:
            seen.append(1)
            raise PermissionError(13, "sharing violation", str(path))
        return real(path)

    monkeypatch.setattr(audit, "_open_regular", refuse)


@pytest.mark.parametrize("suffix", [".audit.jsonl", ".audit.manifest.json"])
def test_verify_and_a_file_it_cannot_read(tmp_path, monkeypatch, suffix):
    db = tmp_path / "m.db"
    AuditTrail(db).log("record", {"n": 1})
    with monkeypatch.context() as m:
        _unreadable(m, suffix, 1)
        assert AuditTrail.verify(db).valid
    _unreadable(monkeypatch, suffix, 10**6)
    result = AuditTrail.verify(db)
    assert not result.valid and result.chain_break_at is None
    assert result.error.startswith("Unreadable"), result.error
