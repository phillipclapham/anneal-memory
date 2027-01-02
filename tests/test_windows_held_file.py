"""anneal-memory#80. On Windows a rename onto, or of, a file that a reader
holds open raises ``PermissionError``, and so can a read during a rename.
SIMULATED here by raising it; not run on Windows."""

import json
import os
import pathlib
import sys
import threading
from pathlib import Path

import pytest

from anneal_memory import audit
from anneal_memory.audit import AuditTrail


def _held(monkeypatch, call, suffix, times):
    """``os.<call>`` refuses its first ``times`` calls that touch ``*suffix``,
    and so does ``Path.<call>``: before 3.11 pathlib reaches it through an
    accessor that took ``os.<call>`` at import, past a patch of ``os``."""
    real, seen = getattr(os, call), []

    def refuse(src, dst, *a, **k):
        if str(dst if call == "replace" else src).endswith(suffix) and len(seen) < times:
            seen.append(1)
            raise PermissionError(13, "held by a reader", str(dst))
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, call, refuse)
    if hasattr(pathlib, "_NormalAccessor"):  # Python 3.10
        monkeypatch.setattr(pathlib._NormalAccessor, call, staticmethod(refuse))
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
    seen = _held(monkeypatch, "replace", ".audit.jsonl", 10**6)
    monkeypatch.setattr(audit.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        AuditTrail(tmp_path / "m.db").log("record", {"n": 1})
    assert seen


def _unreadable(monkeypatch, suffix, times):
    real, seen = audit._open_regular, []

    def refuse(path):
        if str(path).endswith(suffix) and len(seen) < times:
            seen.append(1)
            raise PermissionError(13, "sharing violation", str(path))
        return real(path)

    monkeypatch.setattr(audit, "_open_regular", refuse)
    return seen


@pytest.mark.parametrize("suffix", [".audit.jsonl", ".audit.manifest.json"])
def test_verify_and_a_file_it_cannot_read(tmp_path, monkeypatch, suffix):
    db = tmp_path / "m.db"
    AuditTrail(db).log("record", {"n": 1})
    with monkeypatch.context() as m:
        seen = _unreadable(m, suffix, 1)
        assert AuditTrail.verify(db).valid and seen
    seen = _unreadable(monkeypatch, suffix, 10**6)
    result = AuditTrail.verify(db)
    assert seen and not result.valid and result.chain_break_at is None
    assert result.error.startswith("Unreadable"), result.error


def _undeletable(monkeypatch, suffix):
    real, seen = Path.unlink, []

    def refuse(self, *a, **k):
        if self.name.endswith(suffix):
            seen.append(1)
            raise PermissionError(13, "held by a reader", str(self))
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", refuse)
    monkeypatch.setattr(audit.time, "sleep", lambda s: None)
    return seen


def _log_in_week(monkeypatch, trail, week):
    monkeypatch.setattr(audit, "_iso_week_now", lambda: week)
    trail.log("record", {"week": week})


def test_rotation_keeps_the_event_when_the_plain_copy_cannot_be_deleted(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    trail = AuditTrail(db)
    _log_in_week(monkeypatch, trail, "2026-W01")
    seen = _undeletable(monkeypatch, "2026-W01.jsonl")
    _log_in_week(monkeypatch, trail, "2026-W02")
    result = AuditTrail.verify(db)
    assert seen and result.valid and result.total_entries == 2, result.error


def test_retention_stops_at_a_week_it_cannot_delete(tmp_path, monkeypatch):
    """It deleted the week after it and moved the anchor past the kept one. Since
    anneal-memory#83 the weeks leave the manifest first; the one left on disk ends
    on the anchor, and nothing more goes out until it is deleted."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db, retention_days=None)
    for week in ("2026-W01", "2026-W02", "2026-W03"):
        _log_in_week(monkeypatch, trail, week)
    seen = _undeletable(monkeypatch, "2026-W01.jsonl.gz")
    trail._retention_days = 1
    monkeypatch.setattr(audit, "retention_cutoff", lambda *a: "9999-01-01T00:00:00Z")
    with trail._operation_span():
        assert trail._cleanup() == 2
    result = AuditTrail.verify(db)
    assert seen and result.valid and result.total_entries == 1, result.error
    assert (tmp_path / "m.audit.2026-W01.jsonl.gz").exists()


def test_a_sealed_file_it_may_not_stat_is_named_itself(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    trail = AuditTrail(db)
    _log_in_week(monkeypatch, trail, "2026-W01")
    _log_in_week(monkeypatch, trail, "2026-W02")
    real, seen = Path.is_file, []

    def refuse(self, *a, **k):
        if self.name.endswith(".gz"):
            seen.append(1)
            raise PermissionError(13, "denied", str(self))
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "is_file", refuse)
    result = AuditTrail.verify(db)
    assert seen and not result.valid and result.anchor_trusted
    assert result.error.startswith("Unreadable audit file m.audit.2026-W01.jsonl.gz"), result.error


def test_retention_keeps_the_gz_of_a_copy_it_cannot_delete(tmp_path, monkeypatch):
    """Deleted, the leftover copy was an unmanifested sealed file for good."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db)
    _log_in_week(monkeypatch, trail, "2026-W01")
    seen = _undeletable(monkeypatch, "2026-W01.jsonl")
    trail._retention_days = 1
    monkeypatch.setattr(audit, "retention_cutoff", lambda *a: "9999-01-01T00:00:00Z")
    _log_in_week(monkeypatch, trail, "2026-W02")
    result = AuditTrail.verify(db)  # out of the manifest, both copies left (#83)
    assert seen and result.valid and result.total_entries == 1, result.error
    monkeypatch.undo()  # the reader lets go
    monkeypatch.setattr(audit, "retention_cutoff", lambda *a: "9999-01-01T00:00:00Z")
    with trail._operation_span():
        assert trail._cleanup() == 0  # the leftovers go; no week is left to take out
    result = AuditTrail.verify(db)
    assert result.valid and result.total_entries == 1, result.error
    assert not list(tmp_path.glob("*W01*"))


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses a rename of an open file")
def test_an_append_and_a_rotation_outlast_real_read_handles(tmp_path, monkeypatch):
    """The real refusal, not a simulated one: verify()'s handles, held open."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db)
    _log_in_week(monkeypatch, trail, "2026-W01")
    held = [audit._open_regular(tmp_path / n)
            for n in ("m.audit.jsonl", "m.audit.manifest.json")]
    release = threading.Timer(0.3, lambda: [f.close() for f in held])
    release.start()
    try:
        _log_in_week(monkeypatch, trail, "2026-W02")
    finally:
        release.join()
    result = AuditTrail.verify(db)
    assert result.valid and result.total_entries == 2, result.error


def test_retention_keeps_the_gz_of_a_copy_it_cannot_read(tmp_path, monkeypatch):
    """Unread, the copy could not be shown identical, and the .gz went: an
    unmanifested sealed file that ``audit-repair`` cannot clear."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db)
    _log_in_week(monkeypatch, trail, "2026-W01")
    saved = (tmp_path / "m.audit.jsonl").read_bytes()
    _log_in_week(monkeypatch, trail, "2026-W02")
    (tmp_path / "m.audit.2026-W01.jsonl").write_bytes(saved)
    seen = _unreadable(monkeypatch, "2026-W01.jsonl", 10**6)
    trail._retention_days = 1
    monkeypatch.setattr(audit, "retention_cutoff", lambda *a: "9999-01-01T00:00:00Z")
    with trail._operation_span():
        assert trail._cleanup() == 0
    assert seen and (tmp_path / "m.audit.2026-W01.jsonl.gz").is_file()


def test_retention_stops_at_an_unexpired_week(tmp_path, monkeypatch):
    """A clock moved back lists an unexpired week before an expired one
    (anneal-memory#82): deleting the second broke the chain for good."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db)
    for week in ("2026-W01", "2026-W02", "2026-W03"):
        _log_in_week(monkeypatch, trail, week)
    path = tmp_path / "m.audit.manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"][0]["last_ts"] = "9999-06-01T00:00:00Z"
    path.write_text(json.dumps(manifest))
    trail._retention_days = 1
    monkeypatch.setattr(audit, "retention_cutoff", lambda *a: "9999-01-01T00:00:00Z")
    with trail._operation_span():
        assert trail._cleanup() == 0
    result = AuditTrail.verify(db)
    assert result.valid and result.total_entries == 3, result.error


def test_retention_stops_at_a_kept_week_with_no_timestamp(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    trail = AuditTrail(db)
    for week in ("2026-W01", "2026-W02", "2026-W03"):
        _log_in_week(monkeypatch, trail, week)
    path = tmp_path / "m.audit.manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"][0]["last_ts"] = ""
    path.write_text(json.dumps(manifest))
    trail._retention_days = 1
    monkeypatch.setattr(audit, "retention_cutoff", lambda *a: "9999-01-01T00:00:00Z")
    with trail._operation_span():
        assert trail._cleanup() == 0
    result = AuditTrail.verify(db)
    assert result.valid and result.total_entries == 3, result.error
