"""anneal-memory#83, #84, #86 and #87: what audit retention deletes, and when."""

import contextlib
import errno
import gzip
import json
import os
from datetime import datetime, timezone

import pytest

from anneal_memory import audit
from anneal_memory.audit import AuditTrail


def _log_in_week(monkeypatch, trail, week):
    monkeypatch.setattr(audit, "_iso_week_now", lambda: week)
    trail.log("record", {"week": week})


def _records(tmp_path):
    return json.loads((tmp_path / "m.audit.manifest.json").read_text())["files"]


def _expire_everything(monkeypatch, trail):
    trail._retention_days = 1
    monkeypatch.setattr(audit, "retention_cutoff", lambda *a: "9999-01-01T00:00:00Z")


def _cleanup(trail):
    with trail._operation_span():
        return trail._cleanup()


def test_a_clock_set_back_does_not_shorten_a_weeks_retention(tmp_path, monkeypatch):
    """The manifest kept the last line's time, so retention counted from the
    set-back clock: rotation, adoption and repair each record the newest."""
    db = tmp_path / "m.db"
    now = [datetime(2026, 10, 8, 12, tzinfo=timezone.utc)]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now[0]

    monkeypatch.setattr(audit, "datetime", Clock)
    trail = AuditTrail(db)
    _log_in_week(monkeypatch, trail, "2026-W41")
    now[0] = datetime(2026, 10, 6, 12, tzinfo=timezone.utc)
    _log_in_week(monkeypatch, trail, "2026-W41")
    _log_in_week(monkeypatch, trail, "2026-W42")
    newest = "2026-10-08T12:00:00.000000Z"
    assert _records(tmp_path)[0]["last_ts"] == newest  # rotation

    (tmp_path / "m.audit.manifest.json").unlink()
    AuditTrail(db).log("record", {})
    assert _records(tmp_path)[0]["last_ts"] == newest  # adoption

    (tmp_path / "m.audit.manifest.json").unlink()
    assert AuditTrail.repair_manifest(db).repaired
    assert _records(tmp_path)[0]["last_ts"] == newest  # repair


def _failing_saves(monkeypatch, when):
    real = AuditTrail._save_manifest

    def save(self, manifest):
        if when():
            raise OSError(errno.ENOSPC, "No space left on device")
        real(self, manifest)

    monkeypatch.setattr(AuditTrail, "_save_manifest", save)


def _failing_lstat(monkeypatch, matches, *, once=False):
    real = os.lstat
    left = [1]

    def lstat(path, *args, **kwargs):
        if matches(str(path)) and left[0]:
            left[0] -= int(once)
            raise OSError(errno.EIO, "Input/output error")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)


@pytest.mark.parametrize("fault", ["save after publishing", "save before publishing", "unknown status"])
def test_a_deleted_weeks_name_is_not_reused_under_its_mark(tmp_path, monkeypatch, fault):
    """The clock goes back into a week retention deleted but could not forget:
    the next cleanup deleted the new file by the old week's timestamp."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db, retention_days=None)

    class LongAgo(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 5, 12, tzinfo=timezone.utc)

    with monkeypatch.context() as m:
        m.setattr(audit, "datetime", LongAgo)
        for week in ("2026-W01", "2026-W02"):
            _log_in_week(monkeypatch, trail, week)
    trail._retention_days = 10
    name = tmp_path / "m.audit.2026-W01.jsonl.gz"
    with monkeypatch.context() as m:
        _failing_saves(m, lambda: not name.exists())
        with contextlib.suppress(OSError):  # cleanup's last save
            _log_in_week(monkeypatch, trail, "2026-W01")
    assert not name.exists()
    monkeypatch.setattr(audit, "_iso_week_now", lambda: "2026-W01")
    trail.log("fresh", {})

    with monkeypatch.context() as m:
        if fault == "save after publishing":
            _failing_saves(m, name.exists)
        elif fault == "save before publishing":
            _failing_saves(m, lambda: not name.exists())
        else:
            _failing_lstat(m, lambda p: p == str(name), once=True)
        with contextlib.suppress(OSError):
            _log_in_week(monkeypatch, trail, "2026-W04")
    assert name.exists() is (fault == "save after publishing")

    trail = AuditTrail(db, retention_days=10)
    trail.log("record", {})
    _cleanup(trail)
    result = AuditTrail.verify(db)
    assert result.valid, result.error
    text = "".join(
        gzip.decompress(p.read_bytes()).decode() if p.name.endswith(".gz") else p.read_text()
        for p in tmp_path.glob("m.audit*jsonl*")
    )
    assert '"fresh"' in text


@pytest.mark.parametrize("then", ["cleanup", "an old empty record"])
def test_a_cleanup_whose_last_save_fails_leaves_the_trail_valid(tmp_path, monkeypatch, then):
    """It deleted the weeks first, so a failed save left a manifest naming files
    that were gone, until the next week's rotation."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db, retention_days=None)
    for week in ("2026-W01", "2026-W02", "2026-W03"):
        _log_in_week(monkeypatch, trail, week)
    if then == "an old empty record":  # older adoption manifested an empty file
        empty = tmp_path / "m.audit.2025-W50.jsonl.gz"
        empty.write_bytes(gzip.compress(b""))
        mpath = tmp_path / "m.audit.manifest.json"
        manifest = json.loads(mpath.read_text())
        manifest["files"].insert(0, {"filename": empty.name, "period": "2025-W50", "entries": 0,
                                     "first_ts": "", "last_ts": "", "last_hash": ""})
        mpath.write_text(json.dumps(manifest))
    _expire_everything(monkeypatch, trail)
    oldest = tmp_path / "m.audit.2026-W01.jsonl.gz"
    real = AuditTrail._save_manifest

    def disk_full_once_deleted(self, manifest):
        if not oldest.exists():
            raise OSError(28, "No space left on device")
        real(self, manifest)

    with monkeypatch.context() as m:
        m.setattr(AuditTrail, "_save_manifest", disk_full_once_deleted)
        with pytest.raises(OSError):
            _cleanup(trail)
    assert not oldest.exists()
    result = AuditTrail.verify(db)
    assert result.valid and result.total_entries == 1, result.error
    assert trail.stats()["entry_count"] == 1  # the marked weeks are gone
    if then == "an old empty record":  # and the next rotation is interrupted
        orphan = tmp_path / "m.audit.2026-W03.jsonl.gz"
        with monkeypatch.context() as m:
            _failing_saves(m, orphan.exists)
            with contextlib.suppress(OSError):
                _log_in_week(monkeypatch, trail, "2026-W04")
        AuditTrail(db, retention_days=None).log("record", {})
        result = AuditTrail.verify(db)
        assert result.valid and result.total_entries == 2, result.error
        return
    assert _cleanup(trail) == 2
    assert AuditTrail.verify(db).valid
    assert [r["period"] for r in _records(tmp_path) if r["last_hash"]] == []


def test_retention_removes_the_set_aside_copies_of_an_expired_week(tmp_path, monkeypatch):
    """A leftover plain copy is set aside as .dup- on reopen, and its text
    stayed on disk after the week expired."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db, retention_days=None)
    for week in ("2026-W01", "2026-W02"):
        _log_in_week(monkeypatch, trail, week)
    gz = tmp_path / "m.audit.2026-W01.jsonl.gz"
    (tmp_path / "m.audit.2026-W01.jsonl").write_bytes(gzip.decompress(gz.read_bytes()))
    trail = AuditTrail(db, retention_days=None)
    trail.log("record", {})
    assert list(tmp_path.glob("m.audit.2026-W01.jsonl.dup-*"))
    (tmp_path / (gz.name + ".dup-20260101T000000000000Z-1")).write_bytes(gz.read_bytes())
    different = tmp_path / "m.audit.2026-W01.jsonl.dup-20260101T000000000000Z"
    different.write_text("not that week\n")
    _expire_everything(monkeypatch, trail)
    real = audit._open_regular

    def failing_disk(path):
        if path.name.endswith("-1"):
            raise OSError(5, "Input/output error")
        return real(path)

    with monkeypatch.context() as m:
        m.setattr(audit, "_open_regular", failing_disk)
        assert _cleanup(trail) == 0 and gz.exists()
    with monkeypatch.context() as m:
        _failing_lstat(m, lambda p: p.endswith("-1"))
        assert _cleanup(trail) == 0 and gz.exists()
    assert _cleanup(trail)  # the reopen sealed a second week
    assert list(tmp_path.glob("m.audit.2026-W01.*")) == [different]
    assert AuditTrail.verify(db).valid


@pytest.mark.parametrize("same", [True, False])
def test_retention_of_a_plain_week_looks_at_the_gz_beside_it(tmp_path, monkeypatch, same):
    """It deleted the manifested .jsonl and left a .gz that verify() refuses."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db, retention_days=None)
    for week in ("2026-W01", "2026-W02"):
        _log_in_week(monkeypatch, trail, week)
    gz = tmp_path / "m.audit.2026-W01.jsonl.gz"
    plain = gz.with_suffix("")
    plain.write_bytes(gzip.decompress(gz.read_bytes()))
    if not same:
        gz.write_bytes(gzip.compress(b"another segment\n"))
    mpath = tmp_path / "m.audit.manifest.json"
    manifest = json.loads(mpath.read_text())
    manifest["files"][0]["filename"] = plain.name  # as adoption records it
    mpath.write_text(json.dumps(manifest))
    _expire_everything(monkeypatch, trail)
    assert _cleanup(trail) == int(same)
    assert plain.exists() is gz.exists() is (not same)
    if same:
        result = AuditTrail.verify(db)
        assert result.valid, result.error
