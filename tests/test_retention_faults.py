"""anneal-memory#83, #84, #86, #87, #90 and #91: what audit retention deletes, and when."""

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


def _failing_lstat(monkeypatch, matches):
    real = os.lstat

    def lstat(path, *args, **kwargs):
        if matches(str(path)):
            raise OSError(errno.EIO, "Input/output error")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)


def _failing_saves(monkeypatch, when):
    real = AuditTrail._save_manifest

    def save(self, manifest):
        if when():
            raise OSError(errno.ENOSPC, "No space left on device")
        real(self, manifest)

    monkeypatch.setattr(AuditTrail, "_save_manifest", save)


def _audit_text(tmp_path):
    return "".join(
        gzip.decompress(p.read_bytes()).decode() if p.name.endswith(".gz") else p.read_text()
        for p in tmp_path.glob("m.audit*jsonl*")
    )


@pytest.mark.parametrize("saves_failed", [1, 2])
def test_a_fresh_week_is_not_deleted_under_an_old_weeks_record(tmp_path, monkeypatch, saves_failed):
    """anneal-memory#90: a cleanup whose save failed left the record of a week
    it deleted; the clock set back into that week sealed fresh entries under its
    name, and the next cleanup deleted them by the old week's time."""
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
    name = tmp_path / "m.audit.2026-W01.jsonl.gz"
    # Failed save 1, as a release before #83's fix left it: its cleanup
    # deleted W01, then could not save (this one saves first, and deletes
    # nothing when the save fails).
    _log_in_week(monkeypatch, trail, "2026-W01")
    name.unlink()
    assert _records(tmp_path)[0]["filename"] == name.name
    trail._retention_days = 10
    _log_in_week(monkeypatch, trail, "2026-W01")
    trail.log("fresh", {})
    with monkeypatch.context() as m:  # failed save 2: the next cleanup's
        if saves_failed == 2:
            _failing_saves(m, lambda: not name.exists())
        with contextlib.suppress(OSError):
            _log_in_week(monkeypatch, trail, "2026-W04")
    assert '"fresh"' in _audit_text(tmp_path)

    trail = AuditTrail(db, retention_days=10)
    _log_in_week(monkeypatch, trail, "2026-W05")
    assert '"fresh"' in _audit_text(tmp_path)
    result = AuditTrail.verify(db)
    assert result.valid, result.error
    assert not {r["period"] for r in _records(tmp_path)} & {"2026-W01", "2026-W02"}


@pytest.mark.parametrize("fault", ["save fails", "a delete fails", "cut off", "held past a rotation"])
def test_a_cleanup_that_fails_halfway_leaves_the_trail_valid(tmp_path, monkeypatch, fault):
    """anneal-memory#83: it deleted the weeks, then saved, so a failed or
    interrupted cleanup left a manifest naming files that were gone, and
    verify() was invalid until the next rotation."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db, retention_days=None)
    for week in ("2026-W01", "2026-W02", "2026-W03", "2026-W04"):
        _log_in_week(monkeypatch, trail, week)
    _expire_everything(monkeypatch, trail)
    w01, w02 = (tmp_path / f"m.audit.2026-W0{i}.jsonl.gz" for i in (1, 2))
    real_unlink = type(w01).unlink

    def unlink(path, *args, **kwargs):
        if path == w02:
            if fault == "cut off":
                raise KeyboardInterrupt
            raise PermissionError(errno.EACCES, "held open")
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as m:
        if fault == "save fails":
            _failing_saves(m, lambda: True)
        else:
            m.setattr(type(w01), "unlink", unlink)
        raises = fault in ("save fails", "cut off")
        with pytest.raises((OSError, KeyboardInterrupt)) if raises else contextlib.nullcontext():
            _cleanup(trail)
        if fault == "held past a rotation":
            # Its anchor must not move past the file that stays (review of #83).
            _log_in_week(monkeypatch, trail, "2026-W05")
            assert (tmp_path / "m.audit.2026-W04.jsonl.gz").exists()
            assert AuditTrail.verify(db).valid
    if fault != "save fails":
        assert not w01.exists() and w02.exists()
    result = AuditTrail.verify(db)
    assert result.valid, result.error
    left = {"save fails": 3, "held past a rotation": 1}.get(fault, 0)
    assert result.total_entries == left + 1
    assert trail.stats()["entry_count"] == left + 1

    _cleanup(trail)
    assert not w02.exists()
    result = AuditTrail.verify(db)
    assert result.valid and result.total_entries == 1, result.error
    assert [p.name for p in tmp_path.glob("m.audit.2026-*")] == []


def test_retention_keeps_a_file_that_is_not_the_week_its_record_dates(tmp_path, monkeypatch):
    """anneal-memory#90, a store an older release left: it sealed fresh entries
    under a recorded name (the record's week deleted by a cleanup whose save
    failed) and could not save. Retention read the old record's time only."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db, retention_days=None)
    for week in ("2026-W01", "2026-W02", "2026-W03"):
        _log_in_week(monkeypatch, trail, week)
    name = tmp_path / "m.audit.2026-W01.jsonl.gz"
    fresh = json.dumps({"actor": "agent", "event": "fresh", "prev_hash": "sha256:" + "0" * 64,
                        "seq": 0, "ts": "2027-01-01T00:00:00.000000Z", "v": 1})
    name.write_bytes(gzip.compress(fresh.encode() + b"\n"))
    _expire_everything(monkeypatch, trail)
    assert _cleanup(trail) == 0
    assert name.exists() and (tmp_path / "m.audit.2026-W02.jsonl.gz").exists()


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


def _crash_rotation(monkeypatch, trail, week, sealed):
    """Rotate into ``week``; the save after ``sealed`` is published fails."""
    with monkeypatch.context() as m:
        _failing_saves(m, sealed.exists)
        with pytest.raises(OSError):
            _log_in_week(monkeypatch, trail, week)


def test_a_week_sealed_under_a_set_aside_name_keeps_the_gap(tmp_path, monkeypatch):
    """anneal-memory#91: adoption dropped a gap record by its filename alone. A
    crash-left week under the set-aside week's name erased the only evidence of
    the gap, with the set-aside copy still on disk."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db, retention_days=None)
    _log_in_week(monkeypatch, trail, "2026-W01")
    _log_in_week(monkeypatch, trail, "2026-W02")
    w02 = tmp_path / "m.audit.2026-W02.jsonl.gz"
    (tmp_path / "m.audit.jsonl").unlink()  # a rotation that left a corrupt week
    w02.write_bytes(b"\x1f\x8bnot gzip")
    assert AuditTrail.repair_manifest(db, set_aside_unreadable=True).repaired
    trail = AuditTrail(db, retention_days=None)
    _log_in_week(monkeypatch, trail, "2026-W03")
    _log_in_week(monkeypatch, trail, "2026-W02")  # the clock set back
    _crash_rotation(monkeypatch, trail, "2026-W04", w02)
    _log_in_week(monkeypatch, AuditTrail(db, retention_days=None), "2026-W04")
    result = AuditTrail.verify(db)
    assert result.valid, result.error
    assert [r["filename"] for r in result.set_aside] == [w02.name]


def test_an_entry_less_last_record_does_not_block_an_orphan_week(tmp_path, monkeypatch):
    """anneal-memory#91: releases up to 0.8.5 adopted entry-less files as
    records. One last in the manifest was taken as the chain's tip, so a
    crash-left rotation was never adopted and every write was refused."""
    db = tmp_path / "m.db"
    # As 0.8.5 writes it (run on 0.8.5: a torn orphan week, adopted)
    (tmp_path / "m.audit.2026-W03.jsonl").write_bytes(b"{torn\n")
    (tmp_path / "m.audit.manifest.json").write_text(json.dumps({
        "active_file": "m.audit.jsonl", "active_last_hash": "sha256:GENESIS",
        "active_last_seq": 0, "db_path": "m.db", "version": 1,
        "files": [{"entries": 0, "filename": "m.audit.2026-W03.jsonl", "first_ts": "",
                   "last_hash": "", "last_ts": "", "period": "2026-W03", "sha256_file": ""}],
    }))
    trail = AuditTrail(db, retention_days=None)
    _log_in_week(monkeypatch, trail, "2026-W04")
    _crash_rotation(monkeypatch, trail, "2026-W05", tmp_path / "m.audit.2026-W04.jsonl.gz")
    _log_in_week(monkeypatch, AuditTrail(db, retention_days=None), "2026-W05")
    result = AuditTrail.verify(db)
    assert result.valid and result.total_entries == 2, result.error
