"""Tests for the hash-chained JSONL audit trail."""

import gzip
import json
import logging
import os
import re
import sys
import tempfile
import uuid
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import anneal_memory.audit as audit_module
from anneal_memory.audit import GENESIS_HASH, AuditTrail, AuditVerifyResult



def _first_append_never_completed(db):
    """Make a fixture that hand-writes a torn or empty active file over a
    COMPLETED first append match what a real crash leaves: a first append that
    tears or rolls back dies before ``log()`` saves the manifest's
    ``active_begun`` record, so the record is absent. Without this, the
    hand-written state is a completed entry later deleted, which is refused."""
    import json as _json
    mp = db.parent / f"{db.stem}.audit.manifest.json"
    m = _json.loads(mp.read_text())
    m["active_begun"] = None
    mp.write_text(_json.dumps(m))


def _frozen_clock():
    """A ``datetime`` stand-in whose ``now()`` is 2026-10-08 12:00 UTC (ISO week 41)."""
    from datetime import datetime as real_dt

    class Frozen(real_dt):
        @classmethod
        def now(cls, tz=None):
            return real_dt(2026, 10, 8, 12, 0, 0, 0, tzinfo=tz)

    return Frozen

class TestAuditBasics:
    """Basic audit trail operations."""

    def test_log_creates_file(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)
        trail.log("record", {"episode_id": "abc123"})

        audit_path = tmp_path / "test.audit.jsonl"
        assert audit_path.exists()

    def test_log_returns_entry(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)
        entry = trail.log("record", {"episode_id": "abc123"})

        assert entry["v"] == 1
        assert entry["seq"] == 0
        assert entry["event"] == "record"
        assert entry["prev_hash"] == GENESIS_HASH
        assert entry["data"]["episode_id"] == "abc123"
        assert "ts" in entry

    def test_sequential_seq_numbers(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        e0 = trail.log("record", {"id": "1"})
        e1 = trail.log("record", {"id": "2"})
        e2 = trail.log("record", {"id": "3"})

        assert e0["seq"] == 0
        assert e1["seq"] == 1
        assert e2["seq"] == 2

    def test_hash_chain_links(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        e0 = trail.log("record", {"id": "1"})
        e1 = trail.log("record", {"id": "2"})

        assert e0["prev_hash"] == GENESIS_HASH
        assert e1["prev_hash"] != GENESIS_HASH
        assert e1["prev_hash"].startswith("sha256:")

    def test_deterministic_serialization(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)
        trail.log("record", {"z_key": "last", "a_key": "first"})

        audit_path = tmp_path / "test.audit.jsonl"
        line = audit_path.read_text(encoding="utf-8").strip()

        # Keys should be sorted in the JSON
        parsed = json.loads(line)
        keys = list(parsed["data"].keys())
        assert keys == sorted(keys)

        # No spaces in separators
        assert ": " not in line
        assert ", " not in line

    def test_log_without_data(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)
        entry = trail.log("wrap_started")

        assert "data" not in entry

    def test_all_event_types(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        events = ["record", "delete", "prune", "wrap_started",
                  "wrap_completed", "continuity_saved"]
        for event in events:
            entry = trail.log(event, {"test": True})
            assert entry["event"] == event


class TestHashChainVerification:
    """Hash chain integrity verification."""

    def test_verify_valid_chain(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        for i in range(10):
            trail.log("record", {"id": str(i)})

        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 10
        assert result.files_verified == 1
        assert result.chain_break_at is None

    def test_verify_empty(self, tmp_path):
        db = tmp_path / "test.db"
        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 0

    def test_verify_detects_tampering(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        for i in range(5):
            trail.log("record", {"id": str(i)})

        # Tamper with entry 2
        audit_path = tmp_path / "test.audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").strip().split("\n")
        entry2 = json.loads(lines[2])
        entry2["data"]["id"] = "TAMPERED"
        lines[2] = json.dumps(entry2, sort_keys=True, separators=(",", ":"))
        audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        result = AuditTrail.verify(db)
        assert result.valid is False
        assert result.chain_break_at is not None

    def test_verify_detects_deletion(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        for i in range(5):
            trail.log("record", {"id": str(i)})

        # Delete entry 2
        audit_path = tmp_path / "test.audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").strip().split("\n")
        del lines[2]
        audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        result = AuditTrail.verify(db)
        assert result.valid is False

    def test_verify_catches_a_duplicated_seq_with_a_continuous_chain(
        self, tmp_path
    ):
        """`verify()` checked ONLY `prev_hash` linkage — `seq` was parsed
        solely to populate `chain_break_at` on an already-detected break.
        A retry that chains cleanly off an entry still on disk (the
        aborted write wasn't rolled back, but the retry's `prev_hash`
        correctly points at it) reuses that entry's `seq`: every hash
        link is valid and the old code returned `valid=True`. glm-5.3,
        filed in the project tracker 2026-09-07.

        MUTATION-CHECKED: delete the seq-monotonicity check in `verify()`
        and this fails — `valid` comes back `True`.
        """
        db = tmp_path / "test.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("record", {"id": str(i)})

        audit_path = tmp_path / "test.audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").strip().split("\n")
        last_entry_line = lines[-1]
        last_hash = AuditTrail._compute_hash(last_entry_line)

        # A duplicate of the last entry's seq, correctly chained off it —
        # the exact "retry reused the seq, chain stayed continuous" shape.
        dup = json.loads(last_entry_line)
        dup["ts"] = "2099-01-01T00:00:00.000000Z"
        dup["prev_hash"] = last_hash
        lines.append(
            json.dumps(dup, sort_keys=True, separators=(",", ":"))
        )
        audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        result = AuditTrail.verify(db)
        assert result.valid is False, (
            "a duplicated seq with an unbroken hash chain must not read "
            "as a clean trail"
        )
        assert result.chain_break_at == dup["seq"]

    def test_verify_detects_insertion(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        for i in range(5):
            trail.log("record", {"id": str(i)})

        # Insert a fake entry between 2 and 3
        audit_path = tmp_path / "test.audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").strip().split("\n")
        fake = json.dumps({"v": 1, "seq": 99, "ts": "2026-01-01T00:00:00Z",
                          "event": "record", "prev_hash": "sha256:fake",
                          "data": {"id": "injected"}},
                         sort_keys=True, separators=(",", ":"))
        lines.insert(3, fake)
        audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        result = AuditTrail.verify(db)
        assert result.valid is False


class TestTheAppendIsAllOrNothingForTerminalExceptionsToo:
    """codex L3 HIGH, 2026-09-06 — the rollback's own class had a hole."""

    def test_an_interrupt_mid_append_does_not_duplicate_a_sequence_number(
        self, tmp_path, monkeypatch
    ):
        """The write-first rollback was ``except Exception``, so it skipped this.

        ``log()`` is write-first: chain state advances only after fsync
        returns, and the rollback exists because that leaves a THIRD state —
        the line already visible on disk while ``_seq``/``_prev_hash`` are
        unchanged. A caller that swallows and retries then emits the SAME seq
        and the SAME prev_hash.

        The 2026-09-04 HIGH fixed that for ``Exception`` (a failing fsync).
        A ``KeyboardInterrupt`` in the same window walked straight past the
        handler and no rollback ran.

        ⚠ IT BECAME REACHABLE ON 2026-09-06, hours before this test was
        written. Until the store's per-event catch was widened to
        ``BaseException``, an interrupt here abandoned the whole replay — no
        retry followed, so the inconsistency died with the run. Once the store
        began RECORDING the drop and CONTINUING, the next append reused the
        stale sequence. REPRODUCED: seqs on disk ``[0, 1, 1]`` and ``verify()``
        reporting a hash mismatch — the identical signature as the fsync-EIO
        HIGH, reached through the other exception branch. **A durability
        hiccup read as tampering**, on the record whose entire value is
        telling those two apart.
        """
        import json
        import os

        import anneal_memory.audit as audit_module
        from anneal_memory.audit import AuditTrail

        db = tmp_path / "chain.db"
        trail = AuditTrail(db)
        trail.log("record", {"i": 0})

        real_fsync = os.fsync
        fired = {"yet": False}

        def fsync_then_interrupt(fd):
            # The line is already durable when this raises — the exact window
            # between a completed append and the chain-state advance.
            real_fsync(fd)
            if not fired["yet"]:
                fired["yet"] = True
                raise KeyboardInterrupt("Ctrl+C after the line landed")

        monkeypatch.setattr(audit_module.os, "fsync", fsync_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            trail.log("record", {"i": 1})
        monkeypatch.setattr(audit_module.os, "fsync", real_fsync)

        # What the store now does on that path: record the drop and continue.
        trail.note_write_failure()
        trail.log("record", {"i": 2})

        entries = [
            json.loads(line)
            for line in (tmp_path / "chain.audit.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        seqs = [e["seq"] for e in entries]
        assert len(seqs) == len(set(seqs)), (
            f"duplicate sequence numbers on disk ({seqs}) — the interrupted "
            "append was left in place while the chain state stayed behind, so "
            "the retry reused its seq and prev_hash"
        )
        assert AuditTrail.verify(str(db)).valid, (
            "the chain no longer verifies: an interrupted append was read back "
            "as tampering, which is the one thing this record exists to rule "
            "out"
        )

    # -- 2026-09-07: the window above is not the whole window --

    @pytest.mark.parametrize(
        "store_attr",
        ["_prev_hash", "_seq", "_dropped_since_last"],
    )
    def test_an_interrupt_between_the_chain_state_stores_rolls_back_too(
        self, tmp_path, monkeypatch, store_attr
    ):
        """The advance is three stores; a signal can land between any two.

        The sibling test above injects at ``os.fsync`` — INSIDE the ``with``,
        inside the guarded block. The truncate covers that TODAY; it did not
        always, and the sibling's own docstring says so 70-odd lines up: for
        a ``KeyboardInterrupt`` at ``fsync`` — exactly what it injects — the
        handler was ``except Exception`` and no rollback ran until the
        2026-09-06 widening. (An earlier draft of this line said "has always
        covered that", contradicting its own sibling; caught by L1.)
        It is a real arm and it is narrower than the window the handler's own
        comment describes: *"after the line was written and fsynced but before
        the chain state advanced"*. On 2026-09-06 the tail of that window sat
        OUTSIDE the ``try`` entirely, so widening the handler could not reach
        it (diogenes, 2026-09-07).

        Each parameter interrupts immediately BEFORE one of the three stores,
        so the arms bracket the whole advance:

        · ``_prev_hash``          — nothing stored yet
        · ``_seq``                — ``_prev_hash`` stored, ``_seq`` not
        · ``_dropped_since_last`` — ``_prev_hash`` and ``_seq`` both stored

        ⛔ MUTATION RECIPE — BOTH MUTANTS BUILT AND RUN 2026-09-07, ARM
        SETS TRANSCRIBED FROM THE RUN. Selected alone
        (``-k between_the_chain_state_stores``), three arms, 3 passed at
        HEAD:

        1. Move the three chain-state stores back OUT of the ``try`` in
           ``AuditTrail.log``, below the handler's ``raise`` (where they sat
           until 09-07) → ``_prev_hash`` and ``_seq`` FAIL on DUPLICATE SEQS
           (``[0, 1, 2, 2]``: nothing rolls back, so the retry reuses the
           seq); ``_dropped_since_last`` PASSES, because by then ``_seq``
           has already advanced and the retry gets a fresh number.
        2. Move them INSIDE the ``try`` but delete the chain-state restore
           at the top of the handler → ``_seq`` and ``_dropped_since_last``
           FAIL on ``verify(): valid=False`` — the file rolled back and
           memory did not, so the retry chains over a hole. ⚠ THE TWO ARMS
           LEAVE DIFFERENT DISKS: ``_seq`` gives seqs ``[0, 1, 2]``,
           mismatch at 2 — CONTIGUOUS, no gap to spot — and
           ``_dropped_since_last`` gives ``[0, 1, 3]``, mismatch at 3. An
           earlier draft gave ``[0, 1, 3]`` for both and hid the alarming
           one. ``_prev_hash`` PASSES, because nothing had been stored.

        ⚠ THE TWO MUTANTS OVERLAP AT ``_seq`` AND EACH LEAVES A DIFFERENT
        ARM GREEN — they are NOT disjoint, and an earlier draft of this
        docstring said they were, which is why the sets above are
        transcribed from the run rather than reasoned from the diff. What
        the arms actually establish: no single arm grades both containment
        layers, and neither layer can be dropped on the grounds that the
        suite still passes without it.
        """
        import json

        from anneal_memory.audit import AuditTrail

        shadow = "__shadow" + store_attr
        armed = {"attr": None}

        def _getter(self):
            return self.__dict__[shadow]

        def _setter(self, value):
            if armed["attr"] == store_attr:
                armed["attr"] = None
                raise KeyboardInterrupt(f"Ctrl+C just before {store_attr}")
            self.__dict__[shadow] = value

        monkeypatch.setattr(
            AuditTrail, store_attr, property(_getter, _setter), raising=False
        )

        db = tmp_path / "chain.db"
        trail = AuditTrail(db)
        trail.log("record", {"i": 0})
        trail.log("record", {"i": 1})

        armed["attr"] = store_attr
        with pytest.raises(KeyboardInterrupt):
            trail.log("record", {"i": 2})

        # Caller contract: swallow, record the drop, retry.
        trail.note_write_failure()
        trail.log("record", {"i": 3})

        entries = [
            json.loads(line)
            for line in (tmp_path / "chain.audit.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        seqs = [e["seq"] for e in entries]
        assert len(seqs) == len(set(seqs)), (
            f"duplicate sequence numbers on disk ({seqs}) after an interrupt "
            f"before the {store_attr} store"
        )
        assert AuditTrail.verify(str(db)).valid, (
            f"an interrupt before the {store_attr} store left disk and the "
            f"in-memory chain state disagreeing, so the retry chained over a "
            f"hole and verify() reports tampering — seqs on disk {seqs}"
        )


    @pytest.mark.parametrize(
        "store_attr",
        ["_prev_hash", "_seq", "_dropped_since_last"],
    )
    def test_the_rollback_truncates_before_it_restores(
        self, tmp_path, monkeypatch, store_attr
    ):
        """ORDER, not presence: the fallible step must run first.

        The handler does two things — truncate the file back, and restore
        the in-memory chain state. It shipped restore-first for an hour on
        2026-09-07 on the argument that the restore cannot raise. codex (L3)
        pointed out that this optimises the wrong thing: the TRUNCATE is the
        step that must happen, and a terminal signal delivered inside the
        handler kills everything after where it lands.

        The realistic case needs only ONE terminal signal, because the
        original failure need not be terminal at all — here an ordinary
        ``OSError`` (ENOSPC) after a successful write+flush puts us in the
        handler, and a single ``KeyboardInterrupt`` during the restore then
        skips the truncate. Restore-first leaves the entry on disk with the
        chain state never advanced, so the caller's retry reuses the seq:
        ``[0, 1, 2, 2]`` and ``verify(): valid=False`` — a durability
        hiccup read as tampering, which is the one verdict this record
        exists to make impossible.

        ⛔ MUTATION-CHECKED 2026-09-07: move the chain-state restore back
        ABOVE the truncate's ``try`` in ``AuditTrail.log``'s handler and all
        three arms fail with ``valid=False``. Selected alone
        (``-k truncates_before_it_restores``).
        """
        import json

        import anneal_memory.audit as audit_module
        from anneal_memory.audit import AuditTrail

        shadow = "__order" + store_attr
        armed = {"attr": None, "fired": 0}

        def _getter(self):
            return self.__dict__[shadow]

        def _setter(self, value):
            if armed["attr"] == store_attr:
                armed["attr"] = None
                armed["fired"] += 1
                raise KeyboardInterrupt("Ctrl+C inside the rollback handler")
            self.__dict__[shadow] = value

        monkeypatch.setattr(
            AuditTrail, store_attr, property(_getter, _setter), raising=False
        )

        db = tmp_path / "order.db"
        trail = AuditTrail(db)
        trail.log("record", {"i": 0})
        trail.log("record", {"i": 1})

        real_fsync = audit_module.os.fsync
        fsyncs = {"n": 0}

        def fsync_then_enospc(fd):
            # The line is durable; the failure is ORDINARY, not terminal.
            #
            # ⛔ FIRE ONCE, ON THE ENTRY'S OWN FSYNC ONLY. Until 2026-09-07
            # this raised on EVERY fsync, so the rollback's own
            # ``os.fsync(f_trunc.fileno())`` raised too and the scenario
            # actually run was TWO I/O failures — not the one this
            # docstring describes and grades. It passed anyway because
            # ``truncate()`` takes effect before its fsync, so the file was
            # rolled back regardless and the restore-order property was
            # still the only thing left to observe.
            #
            # ⚠ IT STOPPED BEING HARMLESS THE MOMENT THE RESTORE BECAME
            # CONDITIONAL. A handler that asks "did the truncate block
            # succeed?" reads the injected second failure as "it did not",
            # takes the invalidation branch, and never reaches the restore
            # this test exists to order — the arm then fires inside
            # ``_initialize`` during the RETRY, outside the
            # ``pytest.raises`` below, and escapes as a bare
            # ``KeyboardInterrupt`` that aborts the whole run.
            #
            # ⚖ THE GENERAL RULE, and this file already knew it one layer
            # over: scope a fault injection to the CALL SITE it names.
            # The project tracker recorded the identical defect being caught in
            # a hand probe the same day ("my probe raised ENOSPC on *every*
            # fsync including the truncate's") — in the shipped test it went
            # unchecked.
            real_fsync(fd)
            fsyncs["n"] += 1
            if fsyncs["n"] == 1:
                raise OSError(28, "No space left on device")

        monkeypatch.setattr(audit_module.os, "fsync", fsync_then_enospc)
        armed["attr"] = store_attr
        # ⛔ ``KeyboardInterrupt``, NOT ``BaseException``. The injected
        # ``OSError`` also satisfies a bare ``BaseException``, so the loose
        # form passes on a tree where the restore stopped running and the
        # interrupt therefore never fired — it would grade nothing and say
        # nothing. Named by codex (L3, 2026-09-07) as a false-green risk;
        # ⚠ MEASURED the same hour, the setter DOES fire on all three arms
        # today (`fired=1`, ``KeyboardInterrupt`` escaping, seqs [0,1,2]),
        # so the gate is under-asserted rather than broken. The counter
        # below is what makes the difference detectable.
        with pytest.raises(KeyboardInterrupt):
            trail.log("record", {"i": 2})
        assert armed["fired"] == 1, (
            "the interrupt never fired at the "
            f"{store_attr} store, so this arm graded nothing"
        )
        monkeypatch.setattr(audit_module.os, "fsync", real_fsync)

        trail.note_write_failure()
        trail.log("record", {"i": 3})

        entries = [
            json.loads(line)
            for line in (tmp_path / "order.audit.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        seqs = [e["seq"] for e in entries]
        assert len(seqs) == len(set(seqs)), (
            f"duplicate sequence numbers on disk ({seqs}): one terminal "
            f"signal during the restore of {store_attr} skipped the "
            f"truncate, so the aborted entry stayed on disk"
        )
        assert AuditTrail.verify(str(db)).valid, (
            f"a single terminal signal during the restore of {store_attr} "
            f"produced a false tampering verdict — seqs on disk {seqs}"
        )

    def test_the_restore_puts_prev_hash_before_seq(self):
        """The restore's element order is load-bearing, so it is asserted.

        Two terminal signals — one mid-advance (leaving memory partly
        advanced), one mid-restore between two of the three stores:

          ``_prev_hash`` first ... ``_prev_hash`` is back at hash(E1) while
            ``_seq`` stays advanced. The next entry chains CORRECTLY and
            merely skips a seq number; ``verify()`` checks linkage, not seq
            monotonicity. MEASURED 2026-09-07: valid=True.
          ``_seq`` first .......... ``_prev_hash`` is still pointing at the
            entry the truncate just removed, so the next entry chains from
            a line that is no longer on disk. MEASURED: valid=False, "Hash
            mismatch at seq 2" — with CONTIGUOUS seqs, so nothing looks
            wrong until verify() runs.

        ⚠ THIS ORDER WAS ACCIDENTAL UNTIL IT WAS MEASURED. It is written
        the way the snapshot tuple happens to be written, and nothing said
        it mattered. Asserted structurally rather than commented, because a
        future edit reordering a three-element tuple for tidiness would not
        think to re-derive any of the above.

        ⛔ MUTATION-CHECKED 2026-09-07: swap the first two names in the
        restore tuple and this test fails.
        """
        import ast
        import inspect

        import anneal_memory.audit as audit_module

        tree = ast.parse(inspect.getsource(audit_module))
        cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "AuditTrail"
        )
        log = next(
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "_log_locked"
        )
        # ⛔ ANCHORED TO THE HANDLER, AND TO THE SNAPSHOT IT RESTORES FROM.
        # This search was ``ast.walk(log)`` for any single-target tuple
        # assign whose elements are Attributes — it required neither
        # ``self`` as the base, nor placement inside the rollback handler,
        # nor ``saved_chain_state`` as the RHS. So a dead or unrelated
        # correctly-ordered tuple anywhere in ``log()`` satisfied it while
        # the REAL restore was reversed, or expressed as sequential
        # ``Assign``s, and this gate stayed green. codex (L3, 2026-09-07).
        handlers = [
            h for n in ast.walk(log) if isinstance(n, ast.Try)
            for h in n.handlers
            if isinstance(h.type, ast.Name) and h.type.id == "BaseException"
        ]
        assert len(handlers) == 1, (
            f"expected exactly one BaseException handler in log(), found "
            f"{len(handlers)}"
        )
        handler = handlers[0]

        def _is_self_attr(e):
            return (
                isinstance(e, ast.Attribute)
                and isinstance(e.value, ast.Name)
                and e.value.id == "self"
            )

        restores = [
            n for n in ast.walk(handler)
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Tuple)
            and n.targets[0].elts
            and all(_is_self_attr(e) for e in n.targets[0].elts)
            and isinstance(n.value, ast.Name)
            and n.value.id == "saved_chain_state"
        ]
        assert len(restores) == 1, (
            f"expected exactly one tuple restore from ``saved_chain_state`` "
            f"inside the rollback handler, found {len(restores)} — if the "
            f"rollback grew a second one, or the restore stopped reading the "
            f"snapshot, this test no longer knows which order it is grading"
        )
        names = [e.attr for e in restores[0].targets[0].elts]
        assert names[0] == "_prev_hash", (
            f"the rollback restores {names} — ``_prev_hash`` must come "
            f"FIRST. A terminal signal between it and ``_seq`` otherwise "
            f"leaves _prev_hash pointing at the entry the truncate removed, "
            f"and the next append chains from a line that is not on disk: "
            f"verify() reports a hash mismatch over contiguous seqs."
        )
        assert names == ["_prev_hash", "_seq", "_dropped_since_last"], (
            f"the rollback restores {names}; the measured-safe order is "
            f"['_prev_hash', '_seq', '_dropped_since_last']"
        )

    def test_a_signal_inside_the_truncate_is_still_an_open_window(
        self, tmp_path, monkeypatch
    ):
        """Pins the residual the ordering table does NOT cover.

        ``test_the_rollback_truncates_before_it_restores`` interrupts at the
        three restore stores — the one place truncate-first wins. It never
        interrupts the truncate. That gap is exactly where the handler's
        comment briefly claimed "TWO terminal signals" and was wrong: in the
        ordinary-entry regime BOTH orderings need only one, and truncate-
        first merely narrows WHERE it has to land.

        So this arm lands it there: ENOSPC after a successful write+flush
        puts us in the handler, then a single ``KeyboardInterrupt`` at the
        truncate's ``open`` — before ``truncate(resume_at)`` takes effect.
        The aborted line stays on disk, the retry reuses its seq, and
        ``verify()`` reports tampering. Measured: seqs ``[0, 1, 2, 2]``,
        ``valid=False``.

        ⚠ A signal at the truncate's *fsync* is SAFE — ``truncate()`` has
        already taken effect by then — which is why the window is "before it
        takes effect" and not "anywhere in the truncate".
        """
        import builtins
        import json

        import anneal_memory.audit as audit_module
        from anneal_memory.audit import AuditTrail

        db = tmp_path / "resid.db"
        trail = AuditTrail(db)
        trail.log("record", {"i": 0})
        trail.log("record", {"i": 1})

        real_fsync = audit_module.os.fsync
        real_open = builtins.open
        phase = {"at": "append"}

        def fsync_then_enospc(fd):
            if phase["at"] == "append":
                real_fsync(fd)
                phase["at"] = "handler"
                raise OSError(28, "No space left on device")
            return real_fsync(fd)

        def open_that_dies_in_the_handler(*args, **kwargs):
            mode = args[1] if len(args) > 1 else kwargs.get("mode", "")
            if phase["at"] == "handler" and "b" in str(mode):
                phase["fired"] = phase.get("fired", 0) + 1
                raise KeyboardInterrupt("Ctrl+C before the truncate landed")
            return real_open(*args, **kwargs)

        monkeypatch.setattr(audit_module.os, "fsync", fsync_then_enospc)
        monkeypatch.setattr(builtins, "open", open_that_dies_in_the_handler)
        with pytest.raises(KeyboardInterrupt):
            trail.log("record", {"i": 2})
        monkeypatch.setattr(builtins, "open", real_open)
        monkeypatch.setattr(audit_module.os, "fsync", real_fsync)

        trail.note_write_failure()
        trail.log("record", {"i": 3})

        entries = [
            json.loads(line)
            for line in (tmp_path / "resid.audit.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        seqs = [e["seq"] for e in entries]
        r = AuditTrail.verify(str(db))

        # ⛔ THE PRECONDITIONS ARE HARD FAILURES, NOT PART OF THE xfail.
        # This gate used ``@pytest.mark.xfail(strict=True)``, which treats
        # ANY failure anywhere in the test as the expected one — so if the
        # residual were CLOSED but the fixture, the retry or the parsing
        # developed a different bug, CI would still print XFAIL and the
        # promised XPASS notification would never arrive. **A gate whose
        # green covers every possible red is not reporting on its subject.**
        # Named by codex (L3, 2026-09-07).
        assert phase.get("fired") == 1, (
            "the interrupt never landed inside the truncate, so this test "
            "did not reach the window it exists to describe"
        )

        # ✅ CLOSED 2026-09-07 (same day it was opened). Kept as a POSITIVE
        # assertion rather than deleted: the window is narrow, reachable only
        # by an ordinary I/O failure plus a terminal signal in a specific
        # place, and nothing else in the suite would notice it reopening.
        #
        # ⚡ THIS GATE ANNOUNCED ITS OWN CLOSURE. It had been rewritten hours
        # earlier so that anything OTHER than the exact known-bad signature
        # fails loudly — and on its first real occasion it printed
        # "the known-open residual did NOT reproduce. THIS IS THE
        # NOTIFICATION" with seqs [0,1,2,3] and valid=True. A blanket
        # ``xfail(strict=True)`` would have swallowed the good news as an
        # expected failure.
        assert len(seqs) == len(set(seqs)), (
            f"the closed residual REOPENED — duplicate seqs on disk: {seqs}"
        )
        assert r.valid, (
            f"the closed residual REOPENED — one ordinary I/O failure plus "
            f"one terminal signal inside the truncate produced a false "
            f"tampering verdict again: seqs {seqs}, {r.error}"
        )
        return

    def test_the_guarded_region_cannot_be_widened_into_something_self_touching(
        self,
    ):
        """Structural: the rollback is only sound because the region is tiny.

        The handler restores a snapshot of ``_prev_hash`` / ``_seq`` /
        ``_dropped_since_last``. That is correct ONLY while nothing inside
        the guarded ``try`` can legitimately change them — otherwise the
        restore would UNDO a real change instead of an aborted one. Today
        that holds because the region contains three stores and five calls
        (``open``, ``write``, ``flush``, ``fsync``, ``fileno``), none of
        which can reach ``self``.

        That is a property of the region's SHAPE, so it is asserted rather
        than commented: a future edit that moves a store out, or that calls
        a method on ``self`` in there (a rotation, a re-seed, anything
        re-entering ``log()``), silently invalidates the rollback and is
        exactly the kind of change nobody re-derives this argument for.

        ⛔ MUTATION-CHECKED 2026-09-07, FOUR mutants, each verified present
        on disk by re-parsing before the test was run, selected alone:

          move ``self._seq += 1`` below the handler ... the OUTSIDE-the-try
            assertion fires
          ``self._initialize()`` inside the ``try`` ... the allow-list
            assertion fires
          ``finally: self._rotate_if_needed()`` on the try ... the
            no-else/finally assertion fires
          ``(self._seq, self._prev_hash) = (...)`` outside the try ... the
            OUTSIDE-the-try assertion fires, via the tuple-unpack path

        ⚠ THE LAST TWO WERE HOLES IN THIS TEST UNTIL 2026-09-07, both found
        by L1 and both demonstrated with a mutant that left it GREEN. They
        are listed here as arms rather than as history because a gate's
        recipe should name every hole that was ever in it — the next edit
        that reintroduces one will reintroduce it the same way.
        """
        import ast
        import inspect

        import anneal_memory.audit as audit_module

        src = inspect.getsource(audit_module)
        tree = ast.parse(src)
        cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "AuditTrail"
        )
        log = next(
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "_log_locked"
        )
        guarded = [
            n for n in ast.walk(log)
            if isinstance(n, ast.Try)
            and any(
                isinstance(h.type, ast.Name) and h.type.id == "BaseException"
                for h in n.handlers
            )
        ]
        assert len(guarded) == 1, (
            f"expected exactly one BaseException-guarded try in log(), "
            f"found {len(guarded)}"
        )
        try_node = guarded[0]
        lo = try_node.body[0].lineno
        hi = try_node.body[-1].end_lineno

        # ⛔ NO ``else:`` / ``finally:`` ON THIS TRY. Both run outside the
        # body the allow-list below walks, so either one is a hole straight
        # through this test — measured 2026-09-07: adding
        # ``finally: self._rotate_if_needed()``, the exact hazard this
        # docstring names, left the invariant GREEN. Refusing the clauses
        # outright beats walking them, because it cannot be half-done.
        assert not try_node.orelse and not try_node.finalbody, (
            "the guarded try grew an else/finally clause. Code there runs "
            "outside the region this test checks, so it can reach `self` "
            "unseen. Put it before the try or after the whole statement."
        )

        trio = {"_prev_hash", "_seq", "_dropped_since_last"}

        # ⛔ ENUMERATE THE NODE TYPES THE PROPERTY CAN BE EXPRESSED IN, NOT
        # THE SCENARIOS. Mutation-checking the arms that exist cannot find a
        # MISSING arm: every mutant anyone wrote for this gate happened to
        # be an ``Assign`` or an ``AugAssign``, so the gate scored perfectly
        # while being blind to most of Python's store forms. codex (L3,
        # 2026-09-07) enumerated what it could not see: ``AnnAssign``,
        # ``For``/``AsyncFor``, ``With``/``AsyncWith``, comprehension and
        # walrus targets, ``Delete``, ``Starred``, nesting deeper than one
        # level, ``self.__dict__[...]`` subscript writes, and
        # ``setattr``/``object.__setattr__``. **Each is a store to the trio
        # that would have left this gate GREEN.**
        def _leaves(tgt):
            """Every leaf target, through arbitrary nesting."""
            if isinstance(tgt, (ast.Tuple, ast.List)):
                out = []
                for e in tgt.elts:
                    out.extend(_leaves(e))
                return out
            if isinstance(tgt, ast.Starred):
                return _leaves(tgt.value)
            return [tgt]

        def trio_targets(node):
            """Every trio attribute this statement stores to.

            ⚠ TUPLE-UNPACK IS NOT OPTIONAL TO HANDLE: the handler's own
            restore is written that way, so it is the local idiom a future
            edit copies. Matching only ``ast.Attribute`` left
            ``(self._seq, self._prev_hash) = (...)`` invisible anywhere in
            ``log()`` — measured green 2026-09-07.
            """
            if isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
                raw = _leaves(node.target)
            elif isinstance(node, ast.Assign):
                raw = []
                for tgt in node.targets:
                    raw.extend(_leaves(tgt))
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                raw = _leaves(node.target)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                raw = []
                for item in node.items:
                    if item.optional_vars is not None:
                        raw.extend(_leaves(item.optional_vars))
            elif isinstance(node, ast.Delete):
                raw = []
                for tgt in node.targets:
                    raw.extend(_leaves(tgt))
            else:
                return []
            return [
                t.attr for t in raw
                if isinstance(t, ast.Attribute)
                and t.attr in trio
                and isinstance(t.value, ast.Name)
                and t.value.id == "self"
            ]

        def walk_this_scope(root):
            """``ast.walk``, but never descending into a NESTED scope.

            ⛔ ``ast.walk`` descends ``FunctionDef``/``Lambda``/``ClassDef``,
            so a trio store inside a nested closure — which does NOT run when
            ``log()`` runs — counted toward ``stored_inside`` and could
            satisfy the ``== trio`` assertion on its own. A gate satisfied by
            code that never executes is worse than no gate.
            """
            todo = [root]
            while todo:
                n = todo.pop()
                for child in ast.iter_child_nodes(n):
                    if isinstance(
                        child,
                        (ast.FunctionDef, ast.AsyncFunctionDef,
                         ast.Lambda, ast.ClassDef),
                    ):
                        continue
                    todo.append(child)
                    yield child

        # ⛔ NO INDIRECT MUTATION. These reach the trio without ever
        # producing an ``ast.Attribute`` target, so every name-based check
        # above is blind to them by construction.
        for node in walk_this_scope(log):
            if isinstance(node, ast.Call):
                fname = ast.unparse(node.func)
                assert fname not in {"setattr", "object.__setattr__"}, (
                    f"{fname}() inside log() can store to the trio without "
                    f"an Attribute target, making every check in this test "
                    f"blind to it. Assign directly."
                )
            if isinstance(node, ast.Attribute) and node.attr == "__dict__":
                raise AssertionError(
                    "log() reaches self.__dict__ — a subscript write there "
                    "mutates the trio invisibly to this gate. Assign to the "
                    "attribute directly."
                )

        stored_inside = set()
        for node in walk_this_scope(log):
            attrs = trio_targets(node)
            if not attrs:
                continue
            # the handler's restore is allowed to store — that is its job
            if any(
                h.lineno <= node.lineno <= h.end_lineno
                for h in try_node.handlers
            ):
                continue
            for attr in attrs:
                assert lo <= node.lineno <= hi, (
                    f"self.{attr} is assigned at line {node.lineno}, "
                    f"OUTSIDE the guarded try ({lo}-{hi}). An interrupt "
                    f"there advances the chain state with no rollback — the "
                    f"2026-09-06 defect, reintroduced."
                )
                stored_inside.add(attr)
        assert stored_inside == trio, (
            f"the guarded region advances {sorted(stored_inside)} but the "
            f"rollback restores {sorted(trio)} — the two sets must match or "
            f"the restore is either incomplete or clobbering"
        )

        # ``os.replace`` and ``_fsync_dir`` (KL-24 r6: the first entry of an
        # active file is a staged temp renamed into place) are module-level
        # calls on paths; neither can reach ``self``.
        allowed = {"open", "f.write", "f.flush", "os.fsync", "f.fileno",
                   "os.replace", "_fsync_dir",
                   # a module function: tries the rename again, no ``self``
                   "_past_readers"}
        for node in ast.walk(try_node):
            if not isinstance(node, ast.Call):
                continue
            if not (lo <= node.lineno <= hi):
                continue
            name = ast.unparse(node.func)
            assert name in allowed, (
                f"a new call {name!r} appeared inside the guarded try at "
                f"line {node.lineno}. If it can reach `self`, the handler's "
                f"snapshot restore may now UNDO a legitimate change rather "
                f"than an aborted one. Widen this allow-list only after "
                f"establishing that it cannot touch "
                f"_prev_hash / _seq / _dropped_since_last."
            )


class TestAZeroByteActiveFileIsNotAnActiveFile:
    """L2 (L3 domain lens), 2026-09-07 — the rollback can create this state."""

    def test_a_rolled_back_first_append_does_not_restart_the_chain(
        self, tmp_path
    ):
        """A zero-byte active file must fall through to the manifest.

        ``log()``'s rollback truncates back to the pre-append size. When the
        failing append is the FIRST write into a freshly rotated file that
        size is 0, so a successful rollback leaves a zero-byte active file
        on disk. ``_initialize`` tested ``active.exists()`` alone, read that
        as "an active file with entries", skipped the manifest continuity
        branch, and kept ``_prev_hash = GENESIS`` — while the sealed files
        ended somewhere else entirely. The next process then wrote seq 0
        chained from GENESIS and ``verify()`` cried tampering.

        ⚖ The same file already had the right predicate in
        ``_rotate_if_needed`` (``not exists() or st_size == 0``). Two places
        computing one thing, disagreeing exactly where the rollback puts
        you. **This is a false tampering verdict produced by the rollback
        SUCCEEDING**, which is why it is graded here rather than filed.

        ⛔ MUTATION-CHECKED 2026-09-07, verified on disk: drop the
        ``or active.stat().st_size == 0`` clause from ``_initialize`` and
        this test fails with ``Hash mismatch at seq 0 ... got
        sha256:GENESIS...``.
        """
        from anneal_memory.audit import AuditTrail

        db = tmp_path / "zero.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("before", {"i": i})

        # force the weekly rotation, then fail the first append into the new
        # file at its fsync, so log() rolls it back itself. (This fixture used
        # to land the entry and empty the file by hand; with the manifest now
        # recording an active file's first entry, that shape is a DELETED
        # active file, which is refused, not a rollback, which saves nothing.)
        import anneal_memory.audit as audit_mod

        trail._last_week = "1999-W01"
        real_fsync = audit_mod.os.fsync
        calls = {"n": 0}

        def fsync_failing_once(fd):
            # Only the first entry's own fsync: it is staged in a temp that is
            # renamed into place, after its manifest record is saved (KL-24 r6).
            st = audit_mod.os.fstat(fd)
            target = trail._first_entry_path()
            if (calls["n"] == 0 and target.exists()
                    and (st.st_dev, st.st_ino) == (target.stat().st_dev, target.stat().st_ino)):
                calls["n"] += 1
                raise OSError(5, "injected fsync failure")
            return real_fsync(fd)

        with trail._operation_span():  # rotate first: its own fsyncs are not the target
            trail._rotate_if_needed()
        audit_mod.os.fsync = fsync_failing_once
        try:
            with pytest.raises(OSError):
                trail.log("after_rotation", {})
        finally:
            audit_mod.os.fsync = real_fsync
        active = trail._active_path

        # what a rolled-back first-append-into-a-fresh-file leaves behind: no
        # active file (its first entry is staged and renamed in, KL-24 r6), or
        # an empty one
        assert not active.exists() or active.stat().st_size == 0

        AuditTrail(db).log("next_process", {})

        result = AuditTrail.verify(str(db))
        assert result.valid, (
            f"a zero-byte active file restarted the chain from GENESIS "
            f"instead of continuing from the manifest: {result.error}"
        )


class TestCrashRecovery:
    """Recovery from crashes and restarts."""

    def test_recover_from_existing_file(self, tmp_path):
        db = tmp_path / "test.db"

        # First writer
        trail1 = AuditTrail(db)
        for i in range(5):
            trail1.log("record", {"id": str(i)})

        # New writer (simulates restart)
        trail2 = AuditTrail(db)
        trail2.log("record", {"id": "5"})

        # Chain should be unbroken
        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 6

    def test_recover_seq_continuity(self, tmp_path):
        db = tmp_path / "test.db"

        trail1 = AuditTrail(db)
        for i in range(3):
            trail1.log("record", {"id": str(i)})

        trail2 = AuditTrail(db)
        entry = trail2.log("record", {"id": "3"})

        assert entry["seq"] == 3

    def test_partial_write_recovery(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        for i in range(3):
            trail.log("record", {"id": str(i)})

        # Simulate crash: append partial JSON
        audit_path = tmp_path / "test.audit.jsonl"
        with open(audit_path, "a") as f:
            f.write('{"v":1,"seq":3,"ts":"2026-')  # Incomplete

        # Verify should skip the partial line
        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 3


class TestWeeklyRotation:
    """Weekly rotation with gzip compression."""

    def test_rotation_creates_gzip(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        # Write some entries
        trail.log("record", {"id": "1"})
        trail.log("record", {"id": "2"})

        # Force rotation by changing the last_week
        trail._last_week = "2026-W01"  # Pretend we're in a past week

        # Next log triggers rotation
        trail.log("record", {"id": "3"})

        # Should have a gzipped file
        gz_files = list(tmp_path.glob("*.audit.2026-W01.jsonl.gz"))
        assert len(gz_files) == 1

        # Active file should have the new entry
        active = tmp_path / "test.audit.jsonl"
        lines = active.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 1  # Just entry 3

    def test_rotation_updates_manifest(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        trail.log("record", {"id": "1"})
        trail._last_week = "2026-W01"
        trail.log("record", {"id": "2"})

        manifest_path = tmp_path / "test.audit.manifest.json"
        assert manifest_path.exists()

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert len(manifest["files"]) == 1
        assert manifest["files"][0]["period"] == "2026-W01"
        assert manifest["files"][0]["entries"] == 1

    def test_rotation_and_manifest_save_fsync_their_directory(
        self, tmp_path, monkeypatch
    ):
        """audit.py was the only durability-sensitive module without the
        directory-fsync idiom (:func:`anneal_memory._fsdir._fsync_dir`);
        a crash between a rename's file fsync and its directory entry
        landing durably could leave the renamed target missing on
        recovery. Rotation makes THREE renames durable this way: the
        active-file seal, the gzip atomic replace, and the manifest
        save's atomic replace. MUTATION-CHECKED, each re-read off disk:
        drop any ONE of the three `_fsync_dir` call sites and this fails
        — the spy sees 2 calls instead of 3.
        """
        synced_dirs = []
        real_fsync_dir = audit_module._fsync_dir

        def spy(path):
            synced_dirs.append(path)
            real_fsync_dir(path)

        monkeypatch.setattr(audit_module, "_fsync_dir", spy)
        # This pins rotation's own call sites; the active-file record a first
        # append saves (one more manifest save each) is not one of them.
        monkeypatch.setattr(AuditTrail, "_record_active_begun", lambda *a: None)

        db = tmp_path / "test.db"
        trail = AuditTrail(db)
        trail.log("record", {"id": "1"})
        synced_dirs.clear()  # the first entry's own rename (KL-24 r6) is not rotation's
        trail._last_week = "2026-W01"
        trail.log("record", {"id": "2"})  # triggers rotation

        assert len(synced_dirs) == 4, (
            "rotation must fsync its directory 3 times: the seal rename, "
            "the gzip atomic replace, and the manifest save; the 4th is the "
            "new active file's first entry renamed into place"
        )
        assert all(d == tmp_path for d in synced_dirs)

    def test_chain_survives_rotation(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        trail.log("record", {"id": "1"})
        trail.log("record", {"id": "2"})
        trail._last_week = "2026-W01"
        trail.log("record", {"id": "3"})
        trail.log("record", {"id": "4"})

        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 4
        assert result.files_verified == 2  # gzipped + active

    def test_seq_resets_after_rotation(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        trail.log("record", {"id": "1"})
        trail.log("record", {"id": "2"})
        trail._last_week = "2026-W01"
        entry = trail.log("record", {"id": "3"})

        assert entry["seq"] == 0  # Reset for new file

    def test_gzip_content_readable(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        trail.log("record", {"id": "1", "content": "test episode"})
        trail._last_week = "2026-W01"
        trail.log("record", {"id": "2"})

        gz_files = list(tmp_path.glob("*.jsonl.gz"))
        assert len(gz_files) == 1

        # Verify gzip is readable
        with gzip.open(gz_files[0], "rt", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["data"]["content"] == "test episode"

    def test_a_torn_tail_inside_a_sealed_gz_file_is_skipped_not_raised(
        self, tmp_path
    ):
        """The gzip branch of ``_iter_lines`` carries the identical
        conflation the plain-text branch had, and diogenes (2026-09-08)
        flagged it as NEVER EXERCISED: the HIGH measured only the
        plain-text branch, "the ``gzip.open(..., 'rt')`` branch carries the
        identical conflation by inspection and I did not plant an
        undecodable byte in a sealed ``.gz``". An unexercised branch of the
        same defect is how the class survives its own fix.

        A torn multibyte tail inside a SEALED (already-rotated) file must
        not raise ``UnicodeDecodeError`` out of ``verify()`` any more than
        one in the active file does.
        """
        db = tmp_path / "sealed.db"
        trail = AuditTrail(db)
        trail.log("record", {"id": "1"})
        trail._last_week = "1999-W01"
        trail.log("record", {"id": "2"})       # forces rotation, seals W01

        gz_files = list(tmp_path.glob("*.audit.1999-W01.jsonl.gz"))
        assert len(gz_files) == 1
        gz_path = gz_files[0]

        content = gzip.decompress(gz_path.read_bytes())
        torn = '{"v":1,"seq":9,"ts":"2026-09-08T00:00:00.0000⛔'.encode("utf-8")[:-1]
        gz_path.write_bytes(gzip.compress(content + b"\n" + torn))

        result = AuditTrail.verify(db)  # must NOT raise
        assert result.skipped_lines >= 1, (
            "a torn multibyte tail inside a sealed .gz file must be "
            "counted as a skipped line, not silent or fatal"
        )


class TestMultiRotationIntegration:
    """Multi-rotation → crash → recovery integration tests."""

    def test_multi_rotation_verify_and_recovery(self, tmp_path):
        """3+ organic rotations, verify after each, new writer, verify again.

        Exercises the full rotation lifecycle end-to-end: multiple week
        boundaries, chain continuity across rotated files, and recovery
        from a fresh AuditTrail instance reading the existing state.
        """
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        # Week 1: write 3 entries
        trail.log("record", {"id": "w1-1"})
        trail.log("record", {"id": "w1-2"})
        trail.log("record", {"id": "w1-3"})

        # Rotate to week 2
        trail._last_week = "2026-W10"
        trail.log("record", {"id": "w2-1"})
        trail.log("record", {"id": "w2-2"})

        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 5
        assert result.files_verified == 2  # W10.gz + active

        # Rotate to week 3
        trail._last_week = "2026-W11"
        trail.log("record", {"id": "w3-1"})

        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 6
        assert result.files_verified == 3  # W10.gz + W11.gz + active

        # Rotate to week 4
        trail._last_week = "2026-W12"
        trail.log("record", {"id": "w4-1"})
        trail.log("record", {"id": "w4-2"})

        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 8
        assert result.files_verified == 4  # W10 + W11 + W12 + active

        # Simulate crash: create a brand new AuditTrail instance
        # This tests recovery from manifest + active file state
        trail2 = AuditTrail(db)
        trail2.log("record", {"id": "recovery-1"})

        # Full chain should still verify end-to-end
        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 9
        assert result.files_verified == 4  # 3 sealed + active

        # Verify all .gz files exist
        gz_files = sorted(tmp_path.glob("*.jsonl.gz"))
        assert len(gz_files) == 3
        prefix = "test.audit."
        periods = {
            f.name.removeprefix(prefix).removesuffix(".jsonl.gz")
            for f in gz_files
        }
        assert periods == {"2026-W10", "2026-W11", "2026-W12"}

    def test_rotation_atomic_gz_no_tmp_residue(self, tmp_path):
        """Rotation should not leave .tmp files after successful completion."""
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        trail.log("record", {"id": "1"})
        trail._last_week = "2026-W01"
        trail.log("record", {"id": "2"})

        # No .tmp files should remain after successful rotation
        tmp_files = list(tmp_path.glob("*.tmp"))
        assert len(tmp_files) == 0

        # .gz should exist and be valid
        gz_files = list(tmp_path.glob("*.jsonl.gz"))
        assert len(gz_files) == 1

        result = AuditTrail.verify(db)
        assert result.valid is True


class TestRetentionCleanup:
    """Automatic cleanup of old rotated files."""

    def test_cleanup_removes_old_files(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db, retention_days=7)

        # Create a fake old rotated file + manifest
        old_gz = tmp_path / "test.audit.2025-W01.jsonl.gz"
        line = '{"v":1,"seq":0,"ts":"2025-01-06T00:00:00Z","event":"record","prev_hash":"sha256:GENESIS"}'
        with gzip.open(old_gz, "wt", encoding="utf-8") as f:
            f.write(line + "\n")

        manifest = {
            "version": 1,
            "db_path": "test.db",
            "active_file": "test.audit.jsonl",
            "active_last_hash": GENESIS_HASH,
            "active_last_seq": 0,
            "files": [{
                "filename": "test.audit.2025-W01.jsonl.gz",
                "period": "2025-W01",
                "entries": 1,
                "first_ts": "2025-01-06T00:00:00Z",
                "last_ts": "2025-01-06T00:00:00Z",
                "last_hash": AuditTrail._compute_hash(line),  # its tip (#90)
                "sha256_file": "sha256:test",
            }],
        }
        manifest_path = tmp_path / "test.audit.manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        # Trigger cleanup via rotation
        trail.log("record", {"id": "1"})
        trail._last_week = "2026-W13"
        trail.log("record", {"id": "2"})

        # Old file should be gone
        assert not old_gz.exists()

        # Manifest should be updated
        updated = json.loads(manifest_path.read_text(encoding="utf-8"))
        old_periods = [f["period"] for f in updated["files"]]
        assert "2025-W01" not in old_periods

    def test_no_cleanup_when_retention_none(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db, retention_days=None)

        trail.log("record", {"id": "1"})
        trail._last_week = "2026-W01"
        trail.log("record", {"id": "2"})

        # No files should be deleted (rotation happens but no cleanup)
        gz_files = list(tmp_path.glob("*.jsonl.gz"))
        assert len(gz_files) == 1


class TestOnEventCallback:
    """Cloud/SIEM integration callback."""

    def test_callback_receives_entry(self, tmp_path):
        db = tmp_path / "test.db"
        received = []
        trail = AuditTrail(db, on_event=lambda e: received.append(e))

        trail.log("record", {"id": "1"})

        assert len(received) == 1
        assert received[0]["event"] == "record"

    def test_callback_failure_doesnt_break_trail(self, tmp_path):
        db = tmp_path / "test.db"

        def bad_callback(entry):
            raise RuntimeError("Cloud is down!")

        trail = AuditTrail(db, on_event=bad_callback)

        # Should NOT raise despite callback failure
        entry = trail.log("record", {"id": "1"})
        assert entry["seq"] == 0

        # File should still be written
        audit_path = tmp_path / "test.audit.jsonl"
        assert audit_path.exists()

    def test_callback_called_after_write(self, tmp_path):
        db = tmp_path / "test.db"
        audit_path = tmp_path / "test.audit.jsonl"

        def check_file_exists(entry):
            # At callback time, file should already have the entry
            assert audit_path.exists()
            content = audit_path.read_text(encoding="utf-8")
            assert entry["event"] in content

        trail = AuditTrail(db, on_event=check_file_exists)
        trail.log("record", {"id": "1"})


class TestActorIdentity:
    """Actor identity field in audit entries (EU AI Act Article 12(2))."""

    def test_default_actor(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)
        entry = trail.log("record", {"id": "1"})
        assert entry["actor"] == "agent"

    def test_custom_actor(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)
        entry = trail.log("record", {"id": "1"}, actor="research-agent-1")
        assert entry["actor"] == "research-agent-1"

    def test_actor_persisted_in_jsonl(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)
        trail.log("record", {"id": "1"}, actor="my-agent")

        audit_path = tmp_path / "test.audit.jsonl"
        entry = json.loads(audit_path.read_text(encoding="utf-8").strip())
        assert entry["actor"] == "my-agent"


class TestOrphanAdoption:
    """Recovery from crash during rotation (orphaned sealed files)."""

    def test_adopt_orphaned_gz(self, tmp_path):
        db = tmp_path / "test.db"

        # Create a valid orphaned .gz file (simulates crash after rename
        # but before manifest update)
        orphan_name = "test.audit.2026-W13.jsonl.gz"
        entry_json = json.dumps({
            "v": 1, "seq": 0, "ts": "2026-03-24T12:00:00.000000Z",
            "event": "record", "actor": "agent",
            "prev_hash": GENESIS_HASH, "data": {"id": "orphan"}
        }, sort_keys=True, separators=(",", ":"))
        with gzip.open(tmp_path / orphan_name, "wt", encoding="utf-8") as f:
            f.write(entry_json + "\n")

        # New trail should adopt the orphan on initialize
        trail = AuditTrail(db)
        trail.log("record", {"id": "new"})

        # Manifest should now include the orphaned file
        manifest_path = tmp_path / "test.audit.manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        filenames = [f["filename"] for f in manifest["files"]]
        assert orphan_name in filenames

    def test_no_double_adopt(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        # Normal rotation creates a known .gz file
        trail.log("record", {"id": "1"})
        trail._last_week = "2026-W01"
        trail.log("record", {"id": "2"})

        # Re-initialize should not adopt the known file again
        trail2 = AuditTrail(db)
        trail2.log("record", {"id": "3"})

        manifest = json.loads(
            (tmp_path / "test.audit.manifest.json").read_text(encoding="utf-8")
        )
        # Should have exactly 1 sealed file, not duplicated
        periods = [f["period"] for f in manifest["files"]]
        assert periods.count("2026-W01") == 1


class TestLargeEntryRecovery:
    """Recovery from large entries (>8KB) and corrupt-then-valid sequences."""

    def test_large_entry_recovery(self, tmp_path):
        """Entries >8KB must not break crash recovery."""
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        # Record a large entry (10KB+ content)
        large_content = "x" * 12000
        trail.log("record", {"content": large_content})
        trail.log("record", {"id": "2"})

        # New writer should recover correctly
        trail2 = AuditTrail(db)
        entry = trail2.log("record", {"id": "3"})
        assert entry["seq"] == 2

        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 3

    def test_recovery_skips_corrupt_finds_valid(self, tmp_path):
        """If last line is corrupt, recovery should find previous valid entry."""
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        trail.log("record", {"id": "1"})
        trail.log("record", {"id": "2"})
        trail.log("record", {"id": "3"})

        # Append corrupt line
        audit_path = tmp_path / "test.audit.jsonl"
        with open(audit_path, "a") as f:
            f.write('{"v":1,"seq":3,"CORRUPT\n')

        # New writer should recover from entry 3 (seq=2), continue at seq=3
        trail2 = AuditTrail(db)
        entry = trail2.log("record", {"id": "4"})
        assert entry["seq"] == 3

        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 4  # 3 valid + 1 new (corrupt skipped)


class TestChainAnchorAfterCleanup:
    """Verification works correctly after retention cleanup removes old files."""

    def test_verify_after_cleanup(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db, retention_days=7)

        # Write entries, rotate with old week to trigger cleanup
        trail.log("record", {"id": "1"})
        trail.log("record", {"id": "2"})
        trail._last_week = "2025-W01"  # Very old

        # This rotation + new log should trigger cleanup of the old file
        trail.log("record", {"id": "3"})

        # Force another rotation with current week
        # The 2025-W01 file should get cleaned up
        result = AuditTrail.verify(db)
        assert result.valid is True

    def test_verify_fails_on_missing_sealed_file(self, tmp_path):
        db = tmp_path / "test.db"
        trail = AuditTrail(db, retention_days=None)

        trail.log("record", {"id": "1"})
        trail._last_week = "2026-W01"
        trail.log("record", {"id": "2"})

        # Manually delete the sealed gz file (simulating external tampering)
        gz_files = list(tmp_path.glob("*.jsonl.gz"))
        assert len(gz_files) == 1
        gz_files[0].unlink()

        result = AuditTrail.verify(db)
        assert result.valid is False
        assert "Missing sealed files" in result.error


class TestWrapCancelled:
    """wrap_cancelled audit events."""

    def test_wrap_cancelled_logged(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "test.db"
        store = Store(db)
        store.wrap_started(token=uuid.uuid4().hex, episode_ids=[])
        store.wrap_cancelled()

        audit_path = tmp_path / "test.audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").strip().split("\n")
        events = [json.loads(l)["event"] for l in lines]
        assert "wrap_started" in events
        assert "wrap_cancelled" in events
        store.close()


class TestDiogenesBugFixes:
    """Regression tests for bugs found by Diogenes code review (sweeps 4-7)."""

    def test_double_orphan_prefers_gz_and_sets_jsonl_aside(self, tmp_path):
        """MEDIUM: If both .gz and .jsonl exist for same period (crash between
        gzip-complete and sealed_path.unlink()), prefer .gz and move the .jsonl
        out of the way. Without fix: both adopted into manifest → verify()
        false chain break. Round 10: the .jsonl is renamed aside, never
        deleted, and only because the two copies hold the same bytes."""
        db = tmp_path / "test.db"
        stem = "test"

        # Create the same content in both .gz and .jsonl for same period
        entry_json = json.dumps({
            "v": 1, "seq": 0, "ts": "2026-03-24T12:00:00.000000Z",
            "event": "record", "actor": "agent",
            "prev_hash": GENESIS_HASH, "data": {"id": "1"}
        }, sort_keys=True, separators=(",", ":"))

        # .gz file (gzip completed)
        gz_path = tmp_path / f"{stem}.audit.2026-W13.jsonl.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as f:
            f.write(entry_json + "\n")

        # .jsonl file (not yet deleted — crash scenario)
        jsonl_path = tmp_path / f"{stem}.audit.2026-W13.jsonl"
        jsonl_path.write_text(entry_json + "\n", encoding="utf-8")

        # Initialize trail — should adopt .gz, set the .jsonl aside
        trail = AuditTrail(db)
        trail.log("record", {"id": "new"})

        # .jsonl duplicate is off its sealed name, its bytes kept
        assert not jsonl_path.exists()
        assert gz_path.exists()
        aside = _set_aside_copies(tmp_path, jsonl_path.name, "dup")
        assert [p.read_text(encoding="utf-8") for p in aside] == [entry_json + "\n"]

        # Manifest should have exactly one entry for this period
        manifest = json.loads(
            (tmp_path / f"{stem}.audit.manifest.json").read_text(encoding="utf-8")
        )
        periods = [f["period"] for f in manifest["files"]]
        assert periods.count("2026-W13") == 1
        assert manifest["files"][0]["filename"].endswith(".gz")

        # Chain should verify cleanly
        result = AuditTrail.verify(db)
        assert result.valid is True

    def test_init_failure_allows_retry(self, tmp_path):
        """MEDIUM: _initialized must not be set before init completes.
        If orphan adoption raises, next log() should retry init, not
        write with seq=0 + GENESIS_HASH."""
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        # Write some entries so there's state to recover
        trail.log("record", {"id": "1"})
        trail.log("record", {"id": "2"})

        # Create a new trail and monkeypatch adoption to fail once
        trail2 = AuditTrail(db)
        assert trail2._initialized is False

        call_count = 0
        original_adopt = trail2._adopt_orphaned_files

        def failing_adopt():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OSError("Simulated disk full during orphan adoption")
            return original_adopt()

        trail2._adopt_orphaned_files = failing_adopt

        # First log() attempt: init fails, should propagate the error
        with pytest.raises(OSError, match="disk full"):
            trail2.log("record", {"id": "3"})

        # _initialized should still be False after failure
        assert trail2._initialized is False

        # Second log() attempt: init retries and succeeds
        entry = trail2.log("record", {"id": "3"})
        assert trail2._initialized is True
        assert entry["seq"] == 2  # Continues from where trail1 left off

        # Chain should be valid
        result = AuditTrail.verify(db)
        assert result.valid is True

    def test_jsonl_orphan_period_not_mangled(self, tmp_path):
        """LOW: Uncompressed .jsonl orphan should have clean period field,
        not ' 2026-W14.jsonl'."""
        db = tmp_path / "test.db"
        stem = "test"

        # Create uncompressed orphan (crash before gzip)
        entry_json = json.dumps({
            "v": 1, "seq": 0, "ts": "2026-03-31T12:00:00.000000Z",
            "event": "record", "actor": "agent",
            "prev_hash": GENESIS_HASH, "data": {"id": "1"}
        }, sort_keys=True, separators=(",", ":"))

        jsonl_path = tmp_path / f"{stem}.audit.2026-W14.jsonl"
        jsonl_path.write_text(entry_json + "\n", encoding="utf-8")

        trail = AuditTrail(db)
        trail.log("record", {"id": "new"})

        manifest = json.loads(
            (tmp_path / f"{stem}.audit.manifest.json").read_text(encoding="utf-8")
        )
        orphan_entry = [f for f in manifest["files"] if "2026-W14" in f["filename"]]
        assert len(orphan_entry) == 1
        assert orphan_entry[0]["period"] == "2026-W14"  # Not "2026-W14.jsonl"

    def test_seq_consistent_after_rotation_crash_recovery(self, tmp_path):
        """LOW: Seq should be 0 after rotation whether via normal path or
        crash recovery. Manifest must store active_last_seq=0 after rotation."""
        db = tmp_path / "test.db"
        trail = AuditTrail(db)

        # Write entries and rotate
        trail.log("record", {"id": "1"})
        trail.log("record", {"id": "2"})
        trail._last_week = "2026-W01"
        trail.log("record", {"id": "3"})  # Triggers rotation, seq resets to 0

        # Verify manifest has seq=0 (not the pre-rotation value)
        manifest = json.loads(
            (tmp_path / "test.audit.manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["active_last_seq"] == 0

        # Delete the active file, which holds entry 3 (written just above)
        active = tmp_path / "test.audit.jsonl"
        active.unlink()

        # New trail recovers from manifest — should start at seq 0
        # Entry 3 was in the deleted file: since 1003+12 that is a loss the
        # manifest's ``active_begun`` record exposes, so the append refuses
        # until audit-repair records the gap (before, it silently continued).
        from anneal_memory.audit import _ManifestUnavailable
        with pytest.raises(_ManifestUnavailable):
            AuditTrail(db).log("record", {"id": "4"})
        repair = AuditTrail.repair_manifest(db)
        assert repair.repaired and [r["set_aside_as"] for r in repair.set_aside] == [""]

        trail2 = AuditTrail(db)
        entry = trail2.log("record", {"id": "4"})
        assert entry["seq"] == 0  # Matches normal rotation behavior

        # Chain should still verify
        result = AuditTrail.verify(db)
        assert result.valid is True

    def test_cleanup_preserves_files_with_empty_last_ts(self, tmp_path):
        """LOW: Files with empty last_ts should not be deleted by cleanup.
        Empty string < any date string in Python → was always deleting."""
        db = tmp_path / "test.db"
        trail = AuditTrail(db, retention_days=7)

        # Create a sealed file with empty last_ts (simulates orphan adoption
        # of file with no valid entries)
        empty_gz = tmp_path / "test.audit.2026-W13.jsonl.gz"
        with gzip.open(empty_gz, "wt", encoding="utf-8") as f:
            f.write("")  # Empty content

        manifest = trail._load_manifest()
        manifest["files"].append({
            "filename": "test.audit.2026-W13.jsonl.gz",
            "period": "2026-W13",
            "entries": 0,
            "first_ts": "",
            "last_ts": "",  # Empty — the bug trigger
            "last_hash": "",
            "sha256_file": "",
        })
        with trail._operation_span():
            trail._save_manifest(manifest)

        # Run cleanup — should NOT delete file with empty last_ts
        with trail._operation_span():
            removed = trail._cleanup()
        assert removed == 0
        assert empty_gz.exists()

    def test_multi_period_orphans_adopted_in_order(self, tmp_path):
        """Orphans from multiple periods must be adopted in chronological
        order so active_last_hash reflects the most recent file's chain."""
        db = tmp_path / "test.db"
        stem = "test"

        # Create two orphans: W13 and W14, each with one chained entry
        entry_w13 = json.dumps({
            "v": 1, "seq": 0, "ts": "2026-03-24T12:00:00.000000Z",
            "event": "record", "actor": "agent",
            "prev_hash": GENESIS_HASH, "data": {"id": "w13"}
        }, sort_keys=True, separators=(",", ":"))
        # Compute hash of W13 entry for W14's prev_hash
        w13_hash = "sha256:" + __import__("hashlib").sha256(
            entry_w13.encode("utf-8")
        ).hexdigest()

        entry_w14 = json.dumps({
            "v": 1, "seq": 0, "ts": "2026-03-31T12:00:00.000000Z",
            "event": "record", "actor": "agent",
            "prev_hash": w13_hash, "data": {"id": "w14"}
        }, sort_keys=True, separators=(",", ":"))

        with gzip.open(tmp_path / f"{stem}.audit.2026-W13.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write(entry_w13 + "\n")
        with gzip.open(tmp_path / f"{stem}.audit.2026-W14.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write(entry_w14 + "\n")

        # Initialize — should adopt both in order
        trail = AuditTrail(db)
        trail.log("record", {"id": "new"})

        manifest = json.loads(
            (tmp_path / f"{stem}.audit.manifest.json").read_text(encoding="utf-8")
        )
        periods = [f["period"] for f in manifest["files"]]
        assert "2026-W13" in periods
        assert "2026-W14" in periods

        # Chain should verify end-to-end
        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 3  # W13(1) + W14(1) + new(1)


class TestDiogenesSweep8Fixes:
    """Regression tests for Diogenes Sweep 8 bugs (Apr 2026)."""

    def test_orphan_adoption_chronological_order_with_mixed_types(self, tmp_path):
        """LOW: When mixed .gz and .jsonl orphans span non-adjacent periods,
        orphan adoption must sort by period before appending to manifest.
        Without fix: two-pass glob inserts all .gz periods before all .jsonl
        periods → manifest breaks chronological order → verify() chain break.

        Scenario: W13 exists as .jsonl (crash before gzip), W14 as .gz (normal).
        Without sort: W14.gz adopted first (glob *.gz runs first), then W13.jsonl.
        With sort: W13 first, W14 second → correct chain order."""
        import hashlib as _hl

        db = tmp_path / "test.db"
        stem = "test"

        # W13 as .jsonl (uncompressed orphan — crash before gzip)
        entry_w13 = json.dumps({
            "v": 1, "seq": 0, "ts": "2026-03-24T12:00:00.000000Z",
            "event": "record", "actor": "agent",
            "prev_hash": GENESIS_HASH, "data": {"id": "w13"}
        }, sort_keys=True, separators=(",", ":"))
        w13_hash = "sha256:" + _hl.sha256(entry_w13.encode("utf-8")).hexdigest()

        # W14 as .gz (normal sealed file)
        entry_w14 = json.dumps({
            "v": 1, "seq": 0, "ts": "2026-03-31T12:00:00.000000Z",
            "event": "record", "actor": "agent",
            "prev_hash": w13_hash, "data": {"id": "w14"}
        }, sort_keys=True, separators=(",", ":"))

        # Write .jsonl for W13 (no gzip)
        jsonl_w13 = tmp_path / f"{stem}.audit.2026-W13.jsonl"
        jsonl_w13.write_text(entry_w13 + "\n", encoding="utf-8")

        # Write .gz for W14
        with gzip.open(tmp_path / f"{stem}.audit.2026-W14.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write(entry_w14 + "\n")

        # Initialize — should adopt W13 first, W14 second (chronological)
        trail = AuditTrail(db)
        trail.log("record", {"id": "new"})

        manifest = json.loads(
            (tmp_path / f"{stem}.audit.manifest.json").read_text(encoding="utf-8")
        )
        periods = [f["period"] for f in manifest["files"]]
        assert periods == ["2026-W13", "2026-W14"], (
            f"Manifest periods should be chronological, got: {periods}"
        )

        # Chain should verify end-to-end
        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 3  # W13(1) + W14(1) + new(1)

    def test_stale_tmp_gz_files_cleaned_on_init(self, tmp_path):
        """LOW: Crash during gzip write leaves *.jsonl.gz.tmp files forever.
        These are not caught by orphan adoption (looks for .gz and .jsonl only)
        and not by _cleanup (only removes manifest-tracked files). Should be
        cleaned up during _adopt_orphaned_files on next init."""
        db = tmp_path / "test.db"
        stem = "test"

        # Create a stale .tmp file (simulates crash during gzip write)
        tmp_gz = tmp_path / f"{stem}.audit.2026-W12.jsonl.gz.tmp"
        tmp_gz.write_bytes(b"partial gzip data")

        # Also create a second one to verify all are cleaned
        tmp_gz2 = tmp_path / f"{stem}.audit.2026-W11.jsonl.gz.tmp"
        tmp_gz2.write_bytes(b"more partial data")

        assert tmp_gz.exists()
        assert tmp_gz2.exists()

        # Initialize trail — should move the .tmp files out of the way
        trail = AuditTrail(db)
        trail.log("record", {"id": "1"})

        # .tmp files are off their names, bytes kept (round 10: recovery
        # never deletes; a partial gzip may be the last trace of a week)
        assert not tmp_gz.exists()
        assert not tmp_gz2.exists()
        assert [p.read_bytes() for p in _set_aside_copies(tmp_path, tmp_gz.name, "stale")] == [
            b"partial gzip data"
        ]
        assert [p.read_bytes() for p in _set_aside_copies(tmp_path, tmp_gz2.name, "stale")] == [
            b"more partial data"
        ]

        # No .tmp files in manifest either
        manifest_path = tmp_path / f"{stem}.audit.manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for f in manifest.get("files", []):
                assert ".tmp" not in f["filename"]

    def test_stale_tmp_cleanup_does_not_affect_active_file(self, tmp_path):
        """Ensure .tmp cleanup only targets gzip temp files, not the active file
        or any other files."""
        db = tmp_path / "test.db"
        stem = "test"

        # Create stale .tmp
        tmp_gz = tmp_path / f"{stem}.audit.2026-W12.jsonl.gz.tmp"
        tmp_gz.write_bytes(b"partial")

        # Initialize and write some entries
        trail = AuditTrail(db)
        trail.log("record", {"id": "1"})
        trail.log("record", {"id": "2"})

        # Active file should still exist and be valid
        active = tmp_path / f"{stem}.audit.jsonl"
        assert active.exists()

        # Chain should verify
        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 2


class TestStoreIntegration:
    """Audit trail integration with Store."""

    def test_store_creates_audit_by_default(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "test.db"
        store = Store(db)
        assert store._audit is not None
        store.close()

    def test_store_no_audit_flag(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "test.db"
        store = Store(db, audit=False)
        assert store._audit is None
        store.close()

    def test_record_writes_audit(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "test.db"
        store = Store(db)
        store.record("Test episode", "observation")

        audit_path = tmp_path / "test.audit.jsonl"
        assert audit_path.exists()
        line = audit_path.read_text(encoding="utf-8").strip()
        entry = json.loads(line)
        assert entry["event"] == "record"
        assert entry["data"]["content_hash"]  # Hash, not raw content
        assert "content" not in entry["data"]  # No raw content in audit
        assert entry["data"]["type"] == "observation"
        assert entry["actor"] == "agent"  # source forwarded as actor
        store.close()

    def test_delete_writes_audit(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "test.db"
        store = Store(db)
        ep = store.record("Delete me", "observation")
        store.delete(ep.id)

        audit_path = tmp_path / "test.audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2
        delete_entry = json.loads(lines[1])
        assert delete_entry["event"] == "delete"
        assert delete_entry["data"]["episode_id"] == ep.id
        assert "content_hash" in delete_entry["data"]
        store.close()

    def test_wrap_lifecycle_writes_audit(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "test.db"
        store = Store(db)
        store.record("Episode 1", "observation")
        store.wrap_started(token=uuid.uuid4().hex, episode_ids=[])
        store.save_continuity("## State\nTest\n## Patterns\n\n## Decisions\n\n## Context\n")
        store.wrap_completed(episodes_compressed=1, continuity_chars=50)

        audit_path = tmp_path / "test.audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").strip().split("\n")

        events = [json.loads(l)["event"] for l in lines]
        assert "record" in events
        assert "wrap_started" in events
        assert "continuity_saved" in events
        assert "wrap_completed" in events
        store.close()

    def test_prune_writes_audit(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "test.db"
        store = Store(db)

        # Record with old timestamp
        store.record("Old episode", "observation",
                     timestamp="2020-01-01T00:00:00.000000Z")
        store.prune(older_than_days=1)

        audit_path = tmp_path / "test.audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").strip().split("\n")

        events = [json.loads(l)["event"] for l in lines]
        assert "prune" in events
        prune_entry = json.loads(lines[-1])
        assert prune_entry["data"]["count"] == 1
        store.close()

    def test_full_chain_valid_through_store(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "test.db"
        store = Store(db)

        store.record("Episode 1", "observation")
        store.record("Episode 2", "decision")
        store.wrap_started(token=uuid.uuid4().hex, episode_ids=[])
        store.save_continuity("## State\nTest\n## Patterns\n\n## Decisions\n\n## Context\n")
        store.wrap_completed(episodes_compressed=2, continuity_chars=50)
        store.record("Episode 3", "outcome")

        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 6  # 2 records + wrap_started + continuity + wrap_completed + 1 record
        store.close()

    def test_no_audit_means_no_files(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "test.db"
        store = Store(db, audit=False)
        store.record("Episode 1", "observation")
        store.wrap_started(token=uuid.uuid4().hex, episode_ids=[])
        store.save_continuity("## State\nTest\n## Patterns\n\n## Decisions\n\n## Context\n")
        store.wrap_completed(episodes_compressed=1, continuity_chars=50)

        audit_path = tmp_path / "test.audit.jsonl"
        assert not audit_path.exists()
        store.close()


# ---------------------------------------------------------------------------
# AM-AUDIT-AFTER-COMMIT (2026-09-04)
#
# ⛔ WHY THIS BLOCK EXISTS, AND IT IS THE POINT OF IT. On 2026-09-03 a codex L3
# HIGH established the policy "an audit-sink failure must not propagate once the
# work is committed" and it was implemented as an inline try/except at ONE call
# site (``wrap_cancelled``). Measured 2026-09-04: SIXTEEN post-commit emit sites
# existed and the correction reached one of them. The class is the day's
# portfolio-wide one — a guard that cannot see its own subject: the guard was
# real, correct, and scoped to the site that happened to be reported.
#
# ⚠ AND THE FIRST COUNT WAS ITSELF WRONG, WHICH IS THE POINT. The opening
# census said EIGHT, because it scoped by the SYMPTOM — the literal text
# ``self._audit.log`` — and so could not see seven methods (3.x's association
# writers, since removed) that reach their commit through a helper's ``commit=`` argument and emit via
# ``_audit_log``. The L1 pass found them by asking about POSITION rather than
# spelling. A census scoped by symptom missed the class, inside the census
# taken to fix a guard scoped by symptom.
#
# So the policy now has one home (``Store._audit_log_after_commit``) and two
# tests: a BEHAVIOURAL one that drives every affected public method with a
# failing sink, and a MECHANICAL one that fails if a ninth site is ever written
# bare. Neither is a proxy for the other — the behavioural test proves the
# policy holds for the methods that exist, the mechanical one proves no new
# method can quietly opt out.
# ---------------------------------------------------------------------------

def _sink_that_fails(store, exc):
    """Replace the store's audit sink with one that raises ``exc``."""
    def boom(*args, **kwargs):
        raise exc
    store._audit.log = boom
    # The sink has two doors (log() and the outbox flush's _append_once); a failing one fails both.
    store._audit._append_once = boom


def _committed_op_cases(tmp_path_factory=None):
    """(label, setup, act, assert_committed) for every post-commit emit site."""
    from anneal_memory.store import Store

    def mk(sub):
        return Store(sub / "memory.db")

    def c_record(sub):
        s = mk(sub)
        return s, lambda: s.record("hello", episode_type="observation"), \
            lambda: len(s.recall(limit=99).episodes) == 1

    def c_delete(sub):
        s = mk(sub)
        s.record("bye", episode_type="observation")
        ep = s.recall(limit=1).episodes[0].id
        return s, lambda: s.delete(ep), \
            lambda: len(s.recall(limit=99).episodes) == 0

    def c_wrap_started(sub):
        s = mk(sub)
        s.record("e", episode_type="observation")
        ids = [e.id for e in s.recall(limit=9).episodes]
        return s, lambda: s.wrap_started(episode_ids=ids, token="tok"), \
            lambda: s._get_metadata("wrap_token") == "tok"

    def c_wrap_completed(sub):
        s = mk(sub)
        s.record("e", episode_type="observation")
        ids = [e.id for e in s.recall(limit=9).episodes]
        s.wrap_started(episode_ids=ids, token="tok")
        return s, lambda: s.wrap_completed(
            episodes_compressed=1, continuity_chars=10, wrap_token="tok"
        ), lambda: len(s.get_wrap_history()) == 1

    def c_wrap_cancelled(sub):
        s = mk(sub)
        s.record("e", episode_type="observation")
        ids = [e.id for e in s.recall(limit=9).episodes]
        s.wrap_started(episode_ids=ids, token="tok")
        return s, lambda: s.wrap_cancelled(), \
            lambda: not s._get_metadata("wrap_started_at")

    def c_prune(sub):
        s = mk(sub)
        s.record("old", episode_type="observation")
        return s, lambda: s.prune(older_than_days=0), \
            lambda: len(s.recall(limit=99).episodes) == 0

    def c_save_continuity(sub):
        s = mk(sub)
        return s, lambda: s.save_continuity("# hi\n"), \
            lambda: s.continuity_path.exists()

    return [
        ("record", c_record),
        ("delete", c_delete),
        ("wrap_started", c_wrap_started),
        ("wrap_completed", c_wrap_completed),
        ("wrap_cancelled", c_wrap_cancelled),
        ("prune", c_prune),
        ("save_continuity", c_save_continuity),
    ]


CASES = _committed_op_cases()


class TestAuditAfterCommitPolicy:
    """A failing audit sink must never fail an operation that already landed."""

    @pytest.mark.parametrize("label,builder", CASES, ids=[c[0] for c in CASES])
    @pytest.mark.parametrize(
        "exc",
        [OSError(28, "No space left on device"), RuntimeError("rotation failed")],
        ids=["oserror", "non-oserror"],
    )
    def test_sink_failure_does_not_fail_committed_work(
        self, tmp_path, label, builder, exc
    ):
        # ⚠ The non-OSError case is not decoration: a site that caught only
        # OSError propagated a RuntimeError from the sink, failing a completed
        # migration (measured 2026-09-04).
        sub = tmp_path / f"{label}-{type(exc).__name__}"
        sub.mkdir()
        store, act, committed = builder(sub)
        _sink_that_fails(store, exc)

        with pytest.warns(UserWarning, match="COMMITTED"):
            act()

        assert committed(), f"{label}: the work did not land"

    @pytest.mark.parametrize("label,builder", CASES, ids=[c[0] for c in CASES])
    def test_sink_failure_survives_warnings_as_errors(self, tmp_path, label, builder):
        # ⛔ THE CASE THE GUARD'S OWN TEST ONCE MASKED. ``pytest.warns`` installs
        # a capturing filter, so a test written only in the form above cannot
        # see that ``warnings.warn`` ITSELF raises under ``-W error`` /
        # PYTHONWARNINGS=error — which recreates the exact "committed, then
        # reported as failed" path the policy exists to eliminate. This test
        # takes the filter away on purpose.
        sub = tmp_path / f"{label}-werror"
        sub.mkdir()
        store, act, committed = builder(sub)
        _sink_that_fails(store, OSError(28, "No space left on device"))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            act()  # must not raise, not even the warning

        assert committed(), f"{label}: the work did not land"


class TestNoBareAuditEmitSites:
    """Mechanically: every ``self._audit.log`` call lives inside a policy helper.

    ⚠ WHAT THIS DOES AND DOES NOT PROVE. It proves no emit site bypasses the two
    helpers, which is the drift this exists to stop. It does NOT prove a site
    picked the RIGHT helper (``_audit_log`` is correct pre-commit, and
    ``_audit_log_after_commit`` post-commit) — that judgment is what the
    behavioural tests above cover for the methods that exist. Two tests, two
    subjects, on purpose.
    """

    ALLOWED_ENCLOSING_DEFS = {"_audit_log", "_audit_log_after_commit"}
    # ⚠ These names are matched UNQUALIFIED, across every module. A future
    # class defining its own ``_audit_log``, or a nested closure with that
    # name, would inherit the exemption. Named here rather than engineered
    # around: qualifying it needs a class-path walk, and the next test in
    # this class closes the reachable half of the gap by asserting the
    # exempt helper has no production callers at all.

    def _bare_sites(self, module_path):
        import ast

        source = module_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        # Map every node to its enclosing function name.
        enclosing: dict[int, str] = {}

        class Walk(ast.NodeVisitor):
            def __init__(self):
                self.stack: list[str] = []

            def visit_FunctionDef(self, node):
                self.stack.append(node.name)
                for child in ast.iter_child_nodes(node):
                    self.visit(child)
                self.stack.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

            def generic_visit(self, node):
                if isinstance(node, ast.Call):
                    enclosing[id(node)] = self.stack[-1] if self.stack else "<module>"
                super().generic_visit(node)

        walker = Walk()
        walker.visit(tree)

        found = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            # match `<anything>._audit.log(...)`
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "log"
                and isinstance(fn.value, ast.Attribute)
                and fn.value.attr == "_audit"
            ):
                where = enclosing.get(id(node), "<unknown>")
                if where not in self.ALLOWED_ENCLOSING_DEFS:
                    found.append((module_path.name, node.lineno, where))
        return found

    def test_no_audit_emit_outside_the_policy_helpers(self):
        import anneal_memory

        pkg = Path(anneal_memory.__file__).parent
        offenders = []
        # rglob, not glob: the package is flat today, so these are the same
        # set — but this is a structural-invariant test, and a subpackage
        # added later must not silently drop out of its scope.
        for module in sorted(pkg.rglob("*.py")):
            offenders.extend(self._bare_sites(module))

        assert not offenders, (
            "bare `._audit.log(...)` call site(s) outside the policy helpers — "
            "use Store._audit_log (pre-commit) or Store._audit_log_after_commit "
            "(post-commit): " + ", ".join(f"{m}:{ln} in {fn}" for m, ln, fn in offenders)
        )

    def test_the_pre_commit_helper_has_no_production_callers(self):
        """⛔ THE GUARD THAT WOULD HAVE CAUGHT THE SEVEN.

        ``_audit_log`` fires immediately outside a batch. That is correct for a
        PRE-commit site (a raise aborts the operation, which is what the caller
        should hear) and wrong for a post-commit one. Seven methods (3.x's
        association writers, since removed) used it at a post-commit position — they reach their commit through a
        free-function helper's ``commit=`` argument — and two of them DELETED
        edges and then raised a raw OSError.

        None of the three guards written that day could see them: the census
        scoped by the text ``self._audit.log``, the mechanical scan matches
        that same AST shape, and the behavioural table enumerated the methods
        the census produced. Three guards, one inherited scoping decision. The
        third guard in a row sharing a blind spot is not defence in depth.

        So: ``_audit_log`` now has ZERO production call sites, and this asserts
        it. A future site that genuinely needs pre-commit emission has to come
        back here and say so — which is exactly the judgment that went
        unstated last time. Cheaper and more exact than inferring each call's
        position relative to its commit.
        """
        import ast
        from pathlib import Path

        import anneal_memory

        pkg = Path(anneal_memory.__file__).parent
        callers = []
        for module in sorted(pkg.rglob("*.py")):
            tree = ast.parse(module.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "_audit_log"
                ):
                    callers.append(f"{module.name}:{node.lineno}")

        assert not callers, (
            "`_audit_log` (the PRE-commit, batch-aware emit helper) has "
            "production call site(s): " + ", ".join(callers) + ". If the "
            "mutation is already committed or externalized at that point, use "
            "`_audit_log_after_commit` — a raise there reports a completed "
            "operation as failed. If the site is genuinely pre-commit, add it "
            "to this test's expected set WITH the reason, so the choice is on "
            "the record instead of inferred from the helper's name."
        )

    def test_the_scan_can_actually_see_a_bare_site(self, tmp_path):
        # Non-vacuity: the scan must FAIL on a module that contains one.
        probe = tmp_path / "probe.py"
        probe.write_text(
            "class X:\n"
            "    def some_method(self):\n"
            "        self._audit.log('evt', {})\n"
        )
        found = self._bare_sites(probe)
        assert found == [("probe.py", 3, "some_method")], found


class TestSwallowedWriteIsStillVisible:
    """The four channels a swallowed post-commit write reports on.

    ⚠ WHY THIS CLASS EXISTS SEPARATELY. ``TestAuditAfterCommitPolicy`` varies
    the sink outcome and the method, and holds CONSTANT the thing that reports
    it — every one of its assertions is ``pytest.warns``. So it cannot see a
    regression in any channel except the warning, and mutation proved it:
    deleting the ``note_write_failure`` call left all 96 tests green. The
    defect lives in the dimension the fixture held constant.
    """

    def _failing(self, tmp_path, sub):
        from anneal_memory.store import Store

        d = tmp_path / sub
        d.mkdir()
        store = Store(d / "memory.db")

        def boom(*args, **kwargs):
            raise OSError(28, "No space left on device")

        store._audit.log = boom
        return store

    def test_the_gap_rides_into_the_next_entry_that_lands(self, tmp_path):
        """⛔ Channel 1 — the only DURABLE one, and the reason it is needed.

        ``AuditTrail`` is write-first: chain state advances only after fsync,
        so a failed write leaves ``_prev_hash``/``_seq`` untouched and the next
        entry chains cleanly OVER the hole. Measured 2026-09-04: 8 mutations
        with 7 dropped writes produced ONE entry and ``verify()`` returned
        ``valid=True, chain_break_at=None`` — the gap was not merely
        undetectable-as-tampering, it was indistinguishable from the mutations
        never happening, under a verifier reporting a clean bill of health.
        """
        import json

        from anneal_memory.audit import AuditTrail
        from anneal_memory.store import Store

        d = tmp_path / "chained"
        d.mkdir()
        store = Store(d / "memory.db")
        real = store._audit.log

        def boom(*args, **kwargs):
            raise OSError(28, "No space left on device")

        store._audit.log = boom
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(3):
                store.record(f"dropped {i}", episode_type="observation")

        store._audit.log = real
        store.record("this one lands", episode_type="observation")

        entries = [
            json.loads(line)
            for line in store._audit._active_path.read_text().splitlines()
            if line.strip()
        ]
        landed = entries[-1]
        assert landed["dropped_before"] == 3, (
            "the three swallowed writes left no trace in the chain — "
            f"entry was {landed!r}"
        )
        # And it is a CHAINED fact, not a side note: the trail still verifies,
        # now while carrying the loss instead of hiding it.
        assert AuditTrail.verify(store._path).valid

        # The pending count resets, so the next entry does not double-report.
        store.record("and this one", episode_type="observation")
        tail = json.loads(store._audit._active_path.read_text().splitlines()[-1])
        assert "dropped_before" not in tail

    def test_status_reports_degraded_audit_health(self, tmp_path):
        """Channel 2 — the POLLABLE one.

        A warning must have been caught at the moment it fired; an agent that
        started later, or ran under ``-W error``, has no way to ask. ``status()``
        can be asked at any time.
        """
        store = self._failing(tmp_path, "status")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            store.record("one", episode_type="observation")
            store.record("two", episode_type="observation")

        status = store.status()
        assert status.audit_write_failures == 2
        assert status.audit_last_failure is not None
        assert "record" in status.audit_last_failure
        # The divergence that was previously computable-but-uncomputed.
        assert status.total_episodes == 2
        assert status.audit_entry_count == 0

    def test_the_logger_still_fires_when_warnings_are_errors(self, tmp_path, caplog):
        """Channel 3 — the one that survives ``-W error``.

        Measured 2026-09-04: under ``simplefilter("error")`` the warning path
        raises, the nested guard swallows it, and the caller sees ZERO signal.
        The logger is what remains.
        """
        import logging

        store = self._failing(tmp_path, "logged")
        with caplog.at_level(logging.WARNING, logger="anneal-memory"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                store.record("x", episode_type="observation")

        assert any(
            "audit write failed" in r.getMessage() for r in caplog.records
        ), f"no log record: {[r.getMessage() for r in caplog.records]}"

    def test_an_unconditional_commit_does_not_defer_its_audit(self, tmp_path):
        """⛔ AUDIT ORDERING MUST MATCH DURABILITY ORDERING, SITE BY SITE.

        ``prune`` / ``save_continuity`` /
        ``wrap_started`` / ``wrap_cancelled`` commit or externalize
        UNCONDITIONALLY — they carry no ``_defer_commit`` guard. Routing them
        through a batch-AWARE helper queued their events while their work
        landed immediately, so a batch that then rolled back discarded the
        record of a mutation that had already happened, with no warning.
        Measured 2026-09-04 (L2/L1 agreeing independently); the pre-change
        bare emit wrote it. Hence ``batch_aware=False`` at those sites.
        """
        import json

        from anneal_memory.store import Store

        d = tmp_path / "inversion"
        d.mkdir()
        store = Store(d / "memory.db")

        # Generation 3 closes the inversion for save_continuity structurally:
        # inside a batch it refuses before writing, so nothing lands and no
        # event is owed.
        from anneal_memory.store import StoreError

        with pytest.raises(StoreError, match="inside a batch"):
            with store._batch():
                store.save_continuity("# externalized\n")

        assert not store.continuity_path.exists(), "the refused save externalized"
        assert store.load_continuity() is None
        active = store._audit._active_path
        events = [
            json.loads(line)["event"]
            for line in (active.read_text().splitlines() if active.exists() else [])
            if line.strip()
        ]
        assert "continuity_saved" not in events, f"an event for nothing: {events}"


class TestDegradedAuditHealthReachesEveryTransport:
    """⛔ A FIELD ON A DATACLASS IS NOT A SURFACE — AND A GREP FOR ITS NAME IS
    NOT A TRANSPORT TEST.

    Both halves of the history are the lesson.

    2026-09-04 L4 found ``audit_write_failures`` reaching NONE of the three
    transports: the CLI ``--json`` payload builds its own ``audit`` sub-object,
    the CLI human output prints its own keys, and the MCP ``status`` handler
    composes its own line. Found by running the real CLI — not by any of the
    1812 tests then passing, all of which asked the Python API.

    ⛔ THE REGRESSION TEST WRITTEN FROM THAT LESSON DID NOT RUN THE CLI EITHER.
    It read cli.py off disk and asserted ``"status.audit_write_failures" in
    text``. MUTATION-PROVEN HOLLOW the same day: hardcoding
    ``"write_failures": 0`` in the --json payload with the token left alive in
    a COMMENT, plus ``if False:`` on the human branch, left all three tests
    PASSING and the full 1822-test suite green. A substring assertion is
    satisfied by a comment, a docstring, or a dead branch.

    ⚡ AND THE DEEPER HALF, which is why every test here crosses a PROCESS
    boundary instead of merely executing more code. The field was also
    structurally always zero on the CLI: it was a plain instance attribute,
    and a CLI invocation is a one-shot process that opens a Store, runs one
    subcommand and exits — so the surface an operator polls could never report
    non-zero however correctly cli.py read it. A test that degrades and
    asserts inside ONE Store cannot see that. So each test below loses the
    audit write in one Store, CLOSES it, and asks a different reader.
    """

    def _store_that_lost_audit_writes(self, db_path, count=2):
        """Commit ``count`` episodes whose audit writes are refused, then close.

        Returns with nothing live: the only record that anything was lost is
        whatever survived to disk. That is the property under test.
        """
        from anneal_memory.store import Store

        store = Store(db_path)

        def boom(*args, **kwargs):
            raise OSError(28, "No space left on device")

        store._audit.log = boom
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(count):
                store.record(f"lost-{i}", episode_type="observation")
        store.close()
        return db_path

    def _run_cli(self, argv):
        """Dispatch through the REAL parser and the REAL command function.

        In-process on purpose. The venv installs anneal_memory as a COPY in
        site-packages rather than an editable link, so a naive
        ``subprocess([sys.executable, "-m", "anneal_memory", ...])`` grades
        whatever was last installed instead of the tree under test — which is
        the very defect class this file exists to catch, one level out. Going
        through ``build_parser()`` keeps the argv path real; importing the
        module here keeps the SOURCE real.
        """
        from anneal_memory.cli import build_parser

        args = build_parser().parse_args(argv)
        args.func(args)

    def test_cli_json_status_reports_a_write_lost_by_an_EARLIER_process(
        self, tmp_path, capsys
    ):
        """The transport the README points operators at, across the boundary."""
        db = self._store_that_lost_audit_writes(tmp_path / "memory.db")

        self._run_cli(["--db", str(db), "status", "--json"])
        payload = json.loads(capsys.readouterr().out)

        audit = payload["audit"]
        assert audit["write_failures"] == 2, (
            "the CLI --json status reports a clean audit trail for a store "
            "that lost two audit writes. This is what an operator polls; "
            f"got {audit!r}"
        )
        assert audit["last_failure"] is not None
        assert "record" in audit["last_failure"]
        # The pair is the whole point: what the trail HAS beside what it LOST.
        # Reporting entry_count alone is how a hole reads as health.
        assert audit["entry_count"] == 0

    def test_cli_human_status_reports_a_write_lost_by_an_EARLIER_process(
        self, tmp_path, capsys
    ):
        db = self._store_that_lost_audit_writes(tmp_path / "memory.db")

        self._run_cli(["--db", str(db), "status"])
        out = capsys.readouterr().out

        assert "2 audit write(s) FAILED" in out, (
            "the human `status` output — the other surface an operator "
            f"actually reads — shows no degradation. got:\n{out}"
        )
        assert "record" in out

    def test_mcp_status_reports_a_write_lost_by_an_EARLIER_process(self, tmp_path):
        from anneal_memory.server import Server
        from anneal_memory.store import Store

        db = self._store_that_lost_audit_writes(tmp_path / "memory.db")

        reopened = Store(db)
        try:
            result = Server(reopened)._tool_status({})
            text = result["content"][0]["text"]
        finally:
            reopened.close()

        assert "2 write(s) FAILED" in text, (
            "an MCP agent asking status cannot see that the trail is "
            f"incomplete. got:\n{text}"
        )

    def test_the_count_is_monotonic_across_processes_and_never_resets(
        self, tmp_path
    ):
        """A lost entry is lost forever, so the number must not heal.

        ``verify()`` walks a clean chain over the hole and returns valid=True
        indefinitely, which is exactly why this counter may not reset: it is
        the only durable statement that the trail is incomplete.
        """
        from anneal_memory.store import Store

        db = self._store_that_lost_audit_writes(tmp_path / "memory.db", count=2)

        # A healthy session afterwards must not launder the earlier loss.
        store = Store(db)
        store.record("this one is fine", episode_type="observation")
        assert store.status().audit_write_failures == 2
        store.close()

        # And a further loss accumulates rather than replacing.
        self._store_that_lost_audit_writes(db, count=1)
        store = Store(db)
        try:
            assert store.status().audit_write_failures == 3
        finally:
            store.close()

    def test_a_read_only_handle_also_sees_the_loss(self, tmp_path):
        """A reader that reports audit health must report the write side too."""
        from anneal_memory.store import Store

        db = self._store_that_lost_audit_writes(tmp_path / "memory.db")

        reader = Store(db, read_only=True)
        try:
            assert reader.status().audit_write_failures == 2
        finally:
            reader.close()

    def test_every_transport_that_reports_audit_health_reports_the_write_side(self):
        """A SECONDARY NET, AND LABELLED AS ONE — it is not the guard.

        Any module reporting ``audit_entry_count`` (what the trail HAS) must
        also report ``audit_write_failures`` (what it LOST). Reporting only the
        first is how a trail missing entries reads as healthy.

        ⚠ This is a source scan and therefore CANNOT see whether the reporting
        works — that is measured by the four behavioural tests above, and the
        2026-09-04 mutation showed a scan like this one passing over a
        hardcoded zero. What it CAN do that they cannot is notice a NEW module
        that starts reporting audit health and forgets the write side. Keep it
        for that reach; never read a pass here as coverage.
        """
        import anneal_memory

        pkg = Path(anneal_memory.__file__).parent
        offenders = []
        for module in sorted(pkg.rglob("*.py")):
            text = module.read_text(encoding="utf-8")
            if "audit_entry_count" not in text:
                continue
            if module.name in {"types.py", "store.py"}:
                continue  # the definition and the producer, not reporters
            if "audit_write_failures" not in text:
                offenders.append(module.name)
        assert not offenders, (
            "module(s) report what the audit trail HAS without reporting what "
            "it LOST: " + ", ".join(offenders) + ". A swallowed write is "
            "invisible to verify(); this is the only surface it is visible on."
        )


class TestCodexL3TwentySixOhNineOhFour:
    """Seven defects codex found in code I had shipped AND mutation-tested.

    ⛔ WHY THESE EXIST AS A BLOCK: every one of them lived in the audit-health
    persistence or the schema guard I wrote on 2026-09-04, both of which I had
    already pinned with mutation-checked tests. The mutations passed because I
    mutated the path I HAD IN MIND. codex drove the paths I had not.
    """

    def _boom(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    # -- #1: the standalone commit must not publish a caller's transaction --

    def test_a_health_write_never_commits_someone_elses_open_batch(self, tmp_path):
        """``save_continuity`` is NOT batch-aware, and that is the whole bug.

        My earlier test drove ``record()`` inside a batch — which DEFERS its
        audit write, so the failure handler never ran and the commit never
        happened. ``save_continuity`` logs immediately, so its audit failure
        committed the batch's uncommitted DML. Measured: two episodes survived
        a batch that rolled back.
        """
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)
        store.record("seed", episode_type="observation")
        store.close()

        store = Store(db)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with pytest.raises(RuntimeError):
                    with store._batch():
                        store.record("inside the batch", episode_type="observation")
                        store._audit.log = self._boom
                        store._audit_log_after_commit("continuity_saved", {"chars": 18}, method="save_continuity", committed="the continuity file", batch_aware=False)  # gen 3: save_continuity refuses in a batch; its non-batch-aware emit, directly
                        raise RuntimeError("force rollback")
        finally:
            store.close()

        reopened = Store(db)
        try:
            assert reopened.status().total_episodes == 1, (
                "the audit-health commit published DML from a batch that then "
                "rolled back"
            )
        finally:
            reopened.close()

    def test_a_health_write_never_destroys_a_batch_that_SUCCEEDS(self, tmp_path):
        """The discriminator the rolled-back version could not provide.

        ⚠ Mutation-driven. Reverting the ``in_transaction`` guard left the
        rolled-back test PASSING, because the mutant's failure mode —
        ``BEGIN IMMEDIATE`` raising inside an open transaction, then the
        handler's own ``rollback()`` destroying the caller's work — produces
        the SAME observable as a batch that was going to roll back anyway.
        Both end with the DML gone.

        So drive a batch that COMMITS. Correct code leaves the delta pending
        and the batch intact; the mutant rolls the caller's transaction back
        underneath it and the episode vanishes from a batch that reported
        success. A test whose scenario cannot separate the two outcomes is not
        a test of the guard.
        """
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with store._batch():
                    store.record("must survive", episode_type="observation")
                    store._audit.log = self._boom
                    store._audit_log_after_commit("continuity_saved", {"chars": 18}, method="save_continuity", committed="the continuity file", batch_aware=False)  # gen 3: save_continuity refuses in a batch; its non-batch-aware emit, directly
                # batch exits normally — its DML must be committed
            assert store.status().total_episodes == 1, (
                "a batch that completed successfully lost its DML — the "
                "audit-health write rolled back the caller's transaction"
            )
        finally:
            store.close()

        reopened = Store(db)
        try:
            assert reopened.status().total_episodes == 1
        finally:
            reopened.close()

    # -- #4b: the deferred delta must actually reach disk (2026-09-05) --

    def test_a_delta_deferred_inside_a_batch_survives_the_process(self, tmp_path):
        """The property the test above drives the path of and never asserts.

        ⛔ THE DEFECT THIS PINS, found by Diogenes 2026-09-05 and reproduced
        before the fix: ``_persist_audit_health`` correctly refuses to commit
        inside a caller's transaction and leaves the delta pending — and until
        2026-09-05 the ONLY thing that ever flushed it was a LATER audit
        failure landing outside a transaction. Its own comment named three
        flush points; ``grep`` returned one. So a store really lost an audit
        write, reported it correctly in-process, and reported ZERO after
        reopen — while README.md, types.py and CHANGELOG.md all state the
        field is durable and lifetime-scoped, on the batched path
        ``validated_save_continuity`` actually uses.

        ⚡ WHY THE SIBLING ABOVE CANNOT CATCH IT: it drives this exact batched
        scenario and then asserts ``total_episodes == 1``. It grades whether
        the CALLER'S DML survived — the guard's other half — and never asks
        whether the count landed. The batch case was exercised and the batch
        case's own property was not.

        THE ONE EXTRA BEAT that separates this from the sibling: the sink
        HEALS before the batch exits (a transient ENOSPC; the disk is freed).
        Without it the deferred ``record()`` audit replays, fails again
        OUTSIDE the transaction, and THAT handler flushes both deltas — the
        loss needs the last audit failure of the process to be one the guard
        deferred.

        MUTATION-CHECKED: removing the ``_persist_audit_health()`` at
        ``_batch()`` exit returns after-reopen to 0 and this test to red.
        """
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with store._batch():
                    store.record("must survive", episode_type="observation")
                    healthy = store._audit.log
                    store._audit.log = self._boom
                    store._audit_log_after_commit("continuity_saved", {"chars": 18}, method="save_continuity", committed="the continuity file", batch_aware=False)  # gen 3: save_continuity refuses in a batch; its non-batch-aware emit, directly
                    store._audit.log = healthy  # the sink heals mid-batch
            assert store._audit_failures_unpersisted == 0, (
                "the batch exited with a degraded-audit delta still pending — "
                "nothing after this point is guaranteed to run"
            )
        finally:
            store.close()

        reopened = Store(db)
        try:
            status = reopened.status()
            assert status.audit_write_failures == 1, (
                "a lost audit write did not survive the process that saw it. "
                "audit_write_failures is documented as durable and "
                "lifetime-scoped (README.md, types.py, CHANGELOG.md) and the "
                "canonical wrap pipeline is batched"
            )
            assert status.audit_last_failure is not None
            assert "save_continuity" in status.audit_last_failure
            assert status.total_episodes == 1, (
                "the flush published or destroyed the batch's own DML"
            )
        finally:
            reopened.close()

    def test_close_is_the_last_flush_point_when_the_batch_never_reaches_its(
        self, tmp_path
    ):
        """A batch that RAISES skips its own flush; ``close()`` is all that is left.

        The flush at ``_batch()`` exit sits after the deferred-audit replay,
        which a propagating exception never reaches. That is correct — the
        rollback path must not linger — but it means the batch-exit flush is
        not a total guarantee, and the delta is real either way: an audit
        write was attempted and lost, whether or not the caller's DML
        survived. ``close()`` is the process's last chance to write it down.

        MUTATION-CHECKED: removing the ``_persist_audit_health()`` in
        ``close()`` returns after-reopen to 0 and this test to red, while the
        test above stays green — the two flush points are pinned separately.
        """
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)
        store.record("seed", episode_type="observation")
        store.close()

        store = Store(db)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with pytest.raises(RuntimeError):
                    with store._batch():
                        store.record("inside", episode_type="observation")
                        healthy = store._audit.log
                        store._audit.log = self._boom
                        store._audit_log_after_commit("continuity_saved", {"chars": 18}, method="save_continuity", committed="the continuity file", batch_aware=False)  # gen 3: save_continuity refuses in a batch; its non-batch-aware emit, directly
                        store._audit.log = healthy
                        raise RuntimeError("force rollback")
                assert store._audit_failures_unpersisted == 1, (
                    "scenario no longer reaches close() with a pending delta "
                    "— it is not testing the close() flush point any more"
                )
        finally:
            store.close()

        reopened = Store(db)
        try:
            assert reopened.status().audit_write_failures == 1, (
                "the delta died with the process — close() did not flush"
            )
        finally:
            reopened.close()

    # -- #4c: a post-commit BaseException must not reach the caller (09-05) --

    def test_a_keyboardinterrupt_in_the_replay_cannot_look_like_a_failed_batch(
        self, tmp_path
    ):
        """codex L3 HIGH, 2026-09-05 — the data-loss path the guard walked past.

        ⛔ ``_audit_log_after_commit`` swallows with ``except Exception``. A
        ``KeyboardInterrupt`` raised while replaying a deferred audit therefore
        escaped ``_batch()`` AFTER its outer commit had already landed. The
        caller cannot tell that from a batch that failed to commit — and
        ``validated_save_continuity`` does not try: it sets ``db_committed =
        True`` only after the ``with`` block returns, and its ``except
        BaseException`` then unlinks BOTH staged sidecars. The comment on that
        cleanup says removing them "would destroy committed state permanently".
        It was written for ``Exception``.

        A Ctrl+C during a CLI wrap reaches this window, and the loss is the
        new continuity text while the wrap row and the episodes' wrap
        assignments stay durable.

        MUTATION-CHECKED, and the failure MODE is the point: narrowing the
        post-commit ``except BaseException`` in ``_batch()`` back to ``except
        Exception`` does not turn THIS test red — the interrupt escapes the
        ``with`` block and ABORTS the pytest run at that line.

        ⛔ AMENDED 2026-09-06 (Diogenes MED, tests/test_audit.py). That abort
        is a fact about THIS coordinate, not about the property, and the
        paragraph above originally read as though a red test were therefore
        unavailable. It is not: the interrupt is catchable one frame out, at
        the ``validated_save_continuity`` CALL rather than at the batch. What
        this test grades is that the batch exited and the caller's DML
        survived — it never reads the continuity file, which is what the HIGH
        is about. The regression gate for THAT is
        ``test_an_interrupt_in_the_replay_cannot_destroy_a_committed_wrap``
        below; it asserts on the file and it does go red.
        """
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)

        def interrupt(*a, **k):
            raise KeyboardInterrupt("user hit Ctrl+C during the audit replay")

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with store._batch():
                    store.record("committed work", episode_type="observation")
                    store._audit.log = interrupt
                    store._audit._append_once = interrupt
            # Reaching here at all is the property: the batch exited normally,
            # so a caller's ``db_committed = True`` runs and its cleanup does
            # not fire.
            assert store.status().total_episodes == 1
        finally:
            store._audit.log = None
            store._audit._append_once = None
            store.close()

        reopened = Store(db)
        try:
            assert reopened.status().total_episodes == 1, (
                "the committed episode did not survive — a post-commit "
                "interrupt was allowed to look like a failed batch"
            )
        finally:
            reopened.close()

    def test_an_interrupt_in_the_replay_cannot_destroy_a_committed_wrap(
        self, tmp_path
    ):
        """Diogenes MED, 2026-09-06 — the same guard, graded on the ARTIFACT.

        The sibling test above drives ``store._batch()`` directly and asserts
        ``total_episodes == 1``. That grades whether the batch exited and
        whether the caller's DML survived. It never reads the continuity
        file — and a destroyed continuity file is the entire loss the HIGH
        describes. Removing the guard does not turn it red, so the property
        had no regression gate at all: a green check that cannot fail for the
        reason it exists (``a_gate_nothing_can_pass_is_not_a_gate``, this
        repo, 2026-09-05).

        This one drives the CANONICAL pipeline — ``prepare_wrap`` ->
        ``validated_save_continuity`` — with ``_audit.log`` raising
        ``KeyboardInterrupt`` on its first call of the second wrap. That call
        lands inside ``_replay_deferred_audits``, the post-commit window the
        guard exists to contain (verified by stack trace at
        ``store.py`` ``_replay_deferred_audits`` -> ``_audit_log_after_commit``
        -> ``self._audit.log``, not assumed from the call order).

        ⛔ MUTATION RECIPE — THE SINGLE-SITE FORM THIS DOCSTRING CARRIED
        UNTIL 2026-09-07 WAS FALSE, AND IT IS THE RECIPE, NOT THE GATE, THAT
        WAS BROKEN. It read: narrow ``_batch()``'s post-commit
        ``except BaseException`` to ``except Exception`` and this test goes
        red. Run verbatim it returns ``1 passed``. The claim was true when
        written (``7de2007``) and two commits LATER IN THE SAME WINDOW —
        ``926be6a`` widening ``_audit_log_after_commit``'s catch, ``200382d``
        adding the per-event catch in ``_replay_deferred_audits`` — each
        independently contains the interrupt before it can reach ``_batch``.

        ▶ WHY NO SINGLE-SITE MUTATION CAN WORK, which is the part worth
        keeping: the three handlers are a NESTED CONTAINMENT CHAIN on one
        path, so only the innermost ever fires and defeating any one of them
        just hands the interrupt to the next. The containment chain, from
        outermost to innermost:

            validated_save_continuity   (continuity.py)
            _batch                      (store.py, its POST-COMMIT handler)
            _replay_deferred_audits     (store.py, the per-event handler)
            _audit_log_after_commit     (store.py, innermost)

        ⛔ **DERIVE THE COORDINATES; DO NOT READ THEM FROM HERE.** This
        docstring carried literal line numbers until 2026-09-07 and **every
        one of them was stale** — it named ``store.py`` 5212 / 5798 / 5858
        while the handlers had moved to 5242 / 5827 / 5887. Following it
        verbatim narrows a COMMENT and an ASSIGNMENT, changes nothing, and
        returns the reassuring green this docstring warns about. Caught by
        codex (L3, 2026-09-07). ⚡ **A stored coordinate is an answer, and
        answers rot; this file moves on almost every touch.**
        ⚠ **AND A BARE ``grep -n "except BaseException" store.py`` IS NOT
        ENOUGH EITHER** — ``_batch`` has THREE of them and only the
        post-commit one (the LAST in the function) is on this path. Use:

            python3 - <<'EOF'
            import ast, pathlib
            src = pathlib.Path("anneal_memory/store.py").read_text()
            want = {"_batch", "_replay_deferred_audits",
                    "_audit_log_after_commit"}
            for n in ast.walk(ast.parse(src)):
                if isinstance(n, ast.FunctionDef) and n.name in want:
                    for h in ast.walk(n):
                        if (isinstance(h, ast.ExceptHandler) and h.type
                                and "BaseException" in ast.unparse(h.type)):
                            print(n.name, h.lineno)
            EOF

        ⛔ THE WORKING RECIPE, RUN 2026-09-07, ALL FOUR ARMS, THIS TEST
        SELECTED ALONE (``-k cannot_destroy_a_committed_wrap``). Narrow
        ``except BaseException`` -> ``except Exception`` at:

            the _batch post-commit handler ALONE ...... 1 passed
            innermost + per-event ..................... 1 passed
            ALL THREE ................................ 1 FAILED
            control (no mutation) .................... 1 passed

        The red arm fails on the assertion below: the interrupt escapes the
        batch, ``validated_save_continuity`` never reaches
        ``db_committed = True``, its own handler unlinks BOTH staged
        sidecars, and the continuity file is left holding the PREVIOUS
        session's text while the wrap row and the episodes' wrap assignments
        stay durable.

        ⚠ VERIFY THAT YOUR MUTATION APPLIED, BY READING IT BACK OFF DISK.
        Two of the three sites are ``except BaseException:`` and one is
        ``except BaseException as exc:``; a mutator that string-matches the
        first form silently no-ops on the third site and reports success,
        and the resulting ``1 passed`` is indistinguishable from containment
        working. That is not hypothetical — it happened while this docstring
        was being repaired, and it produced a confident, wrong contradiction
        of a correct finding.

        ⚠ RE-RUN WITH THIS TEST SELECTED ALONE, by node id or
        ``-k cannot_destroy_a_committed_wrap``. Under the mutant the SIBLING
        test above aborts the whole pytest session before this one is
        reached, so a mutation run that selects both (``-k interrupt``)
        reports an abort and looks like this test cannot go red either.

        ▶ NOT SPLIT INTO PER-LAYER ARMS, and the reason is structural rather
        than effort: because the layers are nested on ONE path, no injection
        point exists that only one of them can contain. An arm that graded a
        single layer would have to assert that layer's own distinctive side
        effect (the drop is RECORDED, the replay CONTINUES, the sidecars are
        NOT unlinked) rather than that the wrap survived — a different test
        with a different subject. Worth building; it is not this test.
        """
        from anneal_memory import prepare_wrap, validated_save_continuity
        from anneal_memory.store import EpisodeType, Store

        def continuity_text(marker: str) -> str:
            return (
                "# Interrupt — Memory (v1)\n\n"
                f"## State\n{marker}\n\n"
                "## Patterns\nNone yet.\n\n"
                "## Decisions\nNone.\n\n"
                f"## Context\n{marker}\n"
            )

        db = tmp_path / "memory.db"
        store = Store(str(db), project_name="Interrupt")
        try:
            # Wrap 1 is not scaffolding — it is what makes the mutant
            # distinguishable. Without a prior wrap the regression leaves NO
            # continuity file, and a weaker assertion ("the file exists")
            # would report the loss as a pass. With one, the destroyed wrap
            # shows up as the OLD text sitting where the NEW text belongs,
            # which is the loss the CHANGELOG actually describes.
            store.record("first observation", EpisodeType.OBSERVATION)
            wrap_one = prepare_wrap(store)
            validated_save_continuity(
                store, continuity_text("OLDTEXT"), wrap_token=wrap_one["wrap_token"])
            assert "OLDTEXT" in store.continuity_path.read_text(
                encoding="utf-8"
            ), "wrap 1 did not land — the baseline for wrap 2 is not set up"

            store.record("second observation", EpisodeType.OBSERVATION)
            wrap_two = prepare_wrap(store)

            real_log = store._audit.log
            calls = {"n": 0}

            def interrupt_once(*args, **kwargs):
                # ONE-SHOT on purpose. The first audit emit of this wrap is
                # the deferred ``wrap_completed`` replay; later emits must run
                # normally or the arms stop discriminating. Phase 4's
                # post-rename ``continuity_saved`` site swallows only
                # ``Exception``, so a second interrupt would escape THERE and
                # the failure would no longer name the handler under test.
                calls["n"] += 1
                if calls["n"] == 1:
                    raise KeyboardInterrupt("Ctrl+C during the audit replay")
                return real_log(*args, **kwargs)

            real_append_once = store._audit._append_once

            def interrupt_once_append(*args, **kwargs):
                # The same one-shot counter on the boxed door.
                calls["n"] += 1
                if calls["n"] == 1:
                    raise KeyboardInterrupt("Ctrl+C during the audit replay")
                return real_append_once(*args, **kwargs)

            escaped: BaseException | None = None
            store._audit.log = interrupt_once
            store._audit._append_once = interrupt_once_append
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    validated_save_continuity(
                        store, continuity_text("NEWTEXT"), wrap_token=wrap_two["wrap_token"])
            except BaseException as exc:  # noqa: BLE001
                # DELIBERATE, and it is the whole reason this test can go red
                # where its sibling cannot. An uncaught ``KeyboardInterrupt``
                # ABORTS the pytest run rather than failing a test; catching
                # it one frame out converts the regression into the
                # assertions below. Nothing is swallowed — ``escaped`` is
                # asserted on.
                escaped = exc
            finally:
                store._audit.log = real_log
                store._audit._append_once = real_append_once

            assert calls["n"] >= 1, (
                "the interrupt never fired — the post-commit replay no longer "
                "emits an audit event, so this test is not exercising the "
                "guard it was written for"
            )
            assert store.continuity_path.exists(), (
                "the continuity file is gone entirely after an interrupted "
                "wrap"
            )
            body = store.continuity_path.read_text(encoding="utf-8")
            assert "NEWTEXT" in body and "OLDTEXT" not in body, (
                "a post-commit interrupt DESTROYED a committed wrap: the "
                "continuity file still holds the previous session's text "
                "while the wrap row and the episodes' wrap assignments are "
                "durable. This is the data-loss path the post-commit "
                "``except BaseException`` in ``_batch()`` exists to close."
            )
            assert escaped is None, (
                f"{type(escaped).__name__} escaped the pipeline after the "
                "batch committed; the caller cannot tell that from a batch "
                "that failed, which is what triggers the sidecar unlink"
            )
        finally:
            store.close()

        reopened = Store(str(db))
        try:
            assert reopened.status().total_episodes == 2, (
                "the committed episodes did not survive — a post-commit "
                "interrupt was allowed to look like a failed batch"
            )
        finally:
            reopened.close()

    def test_an_interrupt_mid_health_write_does_not_hold_the_writer_lock(
        self, tmp_path
    ):
        """The second half of the same HIGH, in ``_persist_audit_health``.

        Its rollback sat under ``except Exception``, so an interrupt landing
        between ``BEGIN IMMEDIATE`` and ``commit()`` left the transaction OPEN
        — holding SQLite's writer lock against every other process, which is
        the exact failure that rollback exists to prevent.

        MUTATION-CHECKED: narrowing that handler back to ``except Exception``
        makes the interrupt escape ``_persist_audit_health()`` itself and abort
        the run at that call — with the transaction still open behind it. The
        sibling test above stays unaffected, so the two are pinned separately.
        """
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)
        try:
            store._audit_failures_unpersisted = 1
            store._audit_last_failure = "synthetic"

            real_conn = store._conn

            class _InterruptOnCommit:
                # sqlite3.Connection.commit is read-only, so proxy instead of
                # patching. Everything else delegates to the real connection,
                # including ``in_transaction`` — which is the thing under test.
                def __init__(self, conn):
                    self._conn = conn

                def __getattr__(self, name):
                    return getattr(self._conn, name)

                def commit(self, *a, **k):
                    raise KeyboardInterrupt("Ctrl+C between BEGIN and COMMIT")

            store._conn = _InterruptOnCommit(real_conn)
            store._persist_audit_health()  # must not raise
            store._conn = real_conn

            assert not real_conn.in_transaction, (
                "an interrupt left the health transaction open — the writer "
                "lock is held against every other process"
            )
            assert store._audit_failures_unpersisted == 1, (
                "the delta was cleared despite the write never committing"
            )
        finally:
            store.close()

    # -- #4d: nor may the last-failure POINTER go backwards (codex, 09-05) --

    def test_a_stale_pending_failure_cannot_overwrite_a_newer_persisted_one(
        self, tmp_path
    ):
        """codex L3 MED, 2026-09-05 — opened by that morning's own HIGH fix.

        Writer A defers a failure inside a transaction; writer B persists a
        newer one; A then closes and its flush wrote A's OLDER string over B's
        via ``INSERT OR REPLACE``. The count is additive and unaffected — this
        is the forensic pointer naming the wrong final loss.

        ⚡ The window is NEW as of 2026-09-05. Before the ``_batch()``-exit and
        ``close()`` flush points were added that morning, the only flush ran
        inside the failure handler microseconds after the string was assigned,
        so a flush could never carry a stale value. A fix reintroducing a
        neighbour of the class it closed is why L3 runs after the fix and not
        before it.

        MUTATION-CHECKED: restoring the unconditional ``INSERT OR REPLACE``
        makes the final assertion fail with A's older record in the row.
        """
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        seed = Store(db)
        seed.record("seed", episode_type="observation")
        seed.close()

        a = Store(db)
        try:
            # A holds an OLD pending failure it could not commit (the
            # in_transaction guard) — synthesised at a stamp that is
            # unambiguously earlier than B's.
            a._audit_failures_unpersisted = 1
            a._audit_last_failure = (
                "record: OSError(28, 'No space left on device') "
                "[dropped before audit seq 1] at 2026-09-05T10:00:00Z"
            )

            b = Store(db)
            try:
                b._audit_failures_unpersisted = 1
                b._audit_last_failure = (
                    "save_continuity: OSError(28, 'No space left on device') "
                    "[dropped before audit seq 4] at 2026-09-05T11:00:00Z"
                )
                b._persist_audit_health()
            finally:
                b.close()

            a._persist_audit_health()  # A's close-time flush, with a stale value
        finally:
            a.close()

        reopened = Store(db)
        try:
            status = reopened.status()
            assert status.audit_write_failures == 2, (
                "the additive count lost an update"
            )
            assert status.audit_last_failure is not None
            assert "11:00:00Z" in status.audit_last_failure, (
                "a stale pending failure overwrote a newer persisted one — "
                f"the row reads {status.audit_last_failure!r}"
            )
        finally:
            reopened.close()

    # -- #4e: the 3.10 fallback must recognise SQLITE_LOCKED (codex, 09-05) --

    def test_the_textual_fallback_recognises_every_measured_lock_message(self):
        """The branch three Diogenes nights named as never exercised here.

        ``_is_write_lock_contention`` classifies by primary result code when
        ``sqlite_errorcode`` exists — Python 3.11+. ``requires-python`` is
        >=3.10, and on 3.10 the TEXT fallback is the whole classifier. It read
        ``"database is locked" or "database is busy"``.

        ⛔ MEASURED on live connections, with the codes captured alongside, not
        reasoned from the docs:
          SQLITE_BUSY (5)                 -> 'database is locked'
          SQLITE_LOCKED_SHAREDCACHE (262) -> 'database table is locked: sqlite_master'
        The second matched NEITHER clause, so real contention was classified as
        not-contention: the CLI rethrew a low-level ``StoreDatabaseError`` and
        MCP missed its contention response.

        ⚠ The negative cases are the point of the ``"database"`` conjunct. The
        measured message carries an OBJECT NAME, so a bare ``"locked" in text``
        would also fire on an unrelated error that happens to name a table
        called ``locked_items``.
        """
        import sqlite3
        from anneal_memory.store import StoreDatabaseError, _is_write_lock_contention

        def _NoCode(msg):
            # The function reads ``exc.__cause__``, never the wrapper's own
            # message (which embeds the store PATH). A hand-built
            # OperationalError carries no ``sqlite_errorcode`` — the C layer
            # sets it — so this exercises the TEXT branch on any interpreter,
            # which is the 3.10 path the repo supports and never runs here.
            cause = sqlite3.OperationalError(msg)
            err = StoreDatabaseError("wrapped", operation="record")
            err.__cause__ = cause
            return err

        contention = [
            "database is locked",                          # SQLITE_BUSY, measured
            "database table is locked: sqlite_master",      # SQLITE_LOCKED_SHAREDCACHE, measured
            "database schema is locked",                    # SQLITE_LOCKED, documented
            "database is busy",
        ]
        for msg in contention:
            exc = _NoCode(msg)
            assert not isinstance(
                getattr(exc.__cause__, "sqlite_errorcode", None), int
            ), "this test must exercise the TEXT branch, not the code branch"
            assert _is_write_lock_contention(exc), (
                f"real lock contention classified as not-contention: {msg!r}"
            )

        not_contention = [
            "no such table: locked_items",   # names a table, is not a lock
            "attempt to write a readonly database",
            "unable to open database file",
            "cannot start a transaction within a transaction",
            # ⛔ codex L3 MED, 2026-09-06. The row above it was already here
            # and passed for the WRONG REASON: it happens to omit the word
            # "database", so the old two-substring test never fired on it. Put
            # "database" INTO the identifier and the same predicate classified
            # a schema error as write-lock contention, and the operator was
            # told another process was writing right now. The list looked like
            # it covered this class and covered one spelling of it.
            "no such table: database_locked_items",
            "no such column: database_is_locked",
            "table locked_database has no column named x",
        ]
        for msg in not_contention:
            assert not _is_write_lock_contention(_NoCode(msg)), (
                f"non-contention classified as contention: {msg!r}"
            )

    # -- #4h2: a terminal exception must not silently eat the replay tail --

    def test_an_interrupt_in_the_replay_does_not_silently_eat_the_tail(
        self, tmp_path
    ):
        """codex L3 HIGH, 2026-09-06 — the swallow HAD become silence.

        ``_audit_log_after_commit``'s per-event catch was ``except
        Exception``, so a ``KeyboardInterrupt`` from the sink walked past it
        and out of ``_replay_deferred_audits``. ``_batch()``'s post-commit
        handler caught it, warned once, and ABANDONED THE REST OF THE QUEUE.

        MEASURED BEFORE THE FIX, with a four-episode batch: four episodes
        committed, ONE audit emit attempted, ``audit_write_failures`` 0,
        nothing pending, and no audit file at all. Every one of the four
        "swallow must not become silence" channels stayed quiet because none
        of them ran, and ``verify()`` would have walked the hole clean.

        Two properties, and the second is the one the four channels exist for:
        the tail is still written, by the next flush since L3 r1 (a real Ctrl-C is delivered ONCE, so
        containing it per event costs the one interrupted emit), and the drop
        is RECORDED in the hash chain rather than only as a warning.

        ⚠ "RECORDED IN THE CHAIN" CARRIES ``spore-774``'s BOUND AND IS NOT THE
        SAME AS "DURABLE". The ``dropped_before`` marker rides into the NEXT
        entry that lands, so it survives the process only once a later write
        actually happens — a crash before that still loses it. What this test
        pins is that the marker is EMITTED at all, which it was not before:
        the pre-fix measurement had zero entries and zero counters. The field
        is best-effort by design; do not restate it as durable.
        """
        import json

        from anneal_memory.store import Store

        db = tmp_path / "tail.db"
        store = Store(db)
        real_log = store._audit.log
        attempts = {"n": 0}

        def interrupt_the_first_emit(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise KeyboardInterrupt("Ctrl+C on the first replayed event")
            return real_log(*args, **kwargs)

        real_append_once = store._audit._append_once

        def interrupt_the_first_append(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise KeyboardInterrupt("Ctrl+C on the first replayed event")
            return real_append_once(*args, **kwargs)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with store._batch():
                    for i in range(4):
                        store.record(f"episode {i}", episode_type="observation")
                    store._audit.log = interrupt_the_first_emit
                    store._audit._append_once = interrupt_the_first_append
            store._audit.log = real_log
            store._audit._append_once = real_append_once

            assert store.status().total_episodes == 4, (
                "the committed episodes did not survive"
            )
            # L3 r1 (bound): the flush stops at the first failed append and
            # releases the tail for the next flush.
            assert attempts["n"] == 1
            assert store._conn.execute(
                "SELECT COUNT(*) FROM audit_outbox").fetchone()[0] == 4, (
                "the interrupted event and the tail after it were not kept "
                "for the next flush")
            assert store.status().audit_write_failures == 1, (
                "the dropped audit event left the failure counter at zero, so "
                "a caller polling for degraded audit health sees a clean trail "
                "over a real hole"
            )
            # The interrupted row is back in the outbox with a retry backoff
            # (counted in audit_write_failures, not toward dead: an interrupt
            # is not the row's fault); once that lapses the next flush
            # delivers all four, in emit order.
            store._conn.execute("UPDATE audit_outbox SET not_before = NULL")
            store._conn.commit()
            store._flush_audit_outbox()
            assert store._conn.execute(
                "SELECT COUNT(*) FROM audit_outbox").fetchone()[0] == 0
        finally:
            store._audit.log = real_log
            store._audit._append_once = real_append_once
            store.close()

        entries = [
            json.loads(line)
            for line in (tmp_path / "tail.audit.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        assert entries, "the tail was never written"
        assert [e["event"] for e in entries].count("record") == 4, (
            "the kept rows were not appended by the next flush")
        # Nothing was dropped (the interrupted row was retried and delivered),
        # so the chain claims no drop; a dead row is marked by an outbox_gap
        # entry instead (TestOutboxPoisonBound, tests/test_outbox_claim_ack.py).
        assert not any(e.get("dropped_before") for e in entries)

        # Review r1 F6, restated for claim/ack: an unreadable outbox row goes
        # dead (retained, never retried), an outbox_gap entry in the chain names
        # it, the readable rows around it are delivered, and it is counted once.
        store = Store(db)
        good = json.dumps({"event": "outbox_good", "payload": {}, "kwargs": {},
                           "method": "t", "committed": "t"})
        store._conn.execute("INSERT INTO audit_outbox (event_json, created_at) "
                            "VALUES (?, 'x'), ('not json', 'x')", (good,))
        store._conn.commit()
        failures = store.status().audit_write_failures
        store.close()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(3):
                Store(db).close()
        store = Store(db)
        try:
            assert [tuple(r) for r in store._conn.execute(
                "SELECT state, gap_logged FROM audit_outbox")] == [("dead", 1)]
            assert store.status().audit_write_failures == failures + 1
            # L3 r1 R6, restated: an append that escapes (an exception, or an
            # interrupt the batched replay contains) never deletes its row.
            store._conn.execute("INSERT INTO audit_outbox (event_json, created_at) "
                                "VALUES (?, 'x')", (good.replace("outbox_good", "outbox_kept"),))
            store._conn.commit()
            real_append = store._audit._append_once
            for escaped in (RuntimeError("uncounted"), KeyboardInterrupt()):
                def escaping(*args, _exc=escaped, **kwargs):
                    raise _exc
                store._audit._append_once = escaping
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    store._flush_audit_outbox(contain_terminal=True)
                store._audit._append_once = real_append
                store._conn.execute("UPDATE audit_outbox SET not_before = NULL")
                store._conn.commit()
                assert store._conn.execute(
                    "SELECT COUNT(*) FROM audit_outbox WHERE state != 'dead'"
                ).fetchone()[0] == 1, escaped
            # A row whose append fails every time HOLDS the queue behind it
            # (order is the emit order) until it is dead after MAX claims; then
            # an outbox_gap entry marks it and the healthy row is delivered.
            store._conn.execute("INSERT INTO audit_outbox (event_json, created_at) "
                                "VALUES (?, 'x')", (good.replace("outbox_good", "outbox_after"),))
            store._conn.commit()

            def poisoned(event, *args, **kwargs):
                if event == "outbox_kept":
                    raise RuntimeError("this row, every time")
                return real_append(event, *args, **kwargs)
            store._audit._append_once = poisoned
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(8):
                    store._conn.execute(
                        "UPDATE audit_outbox SET not_before = NULL, "
                        "claim_expires_at = NULL WHERE state != 'dead'")
                    store._conn.commit()
                    store._flush_audit_outbox()
            store._audit._append_once = real_append
            assert [(json.loads(r[0])["event"], r[1]) for r in store._conn.execute(
                "SELECT event_json, state FROM audit_outbox WHERE state != 'dead'"
                " OR event_json LIKE '%outbox_kept%'")] == [("outbox_kept", "dead")]
        finally:
            store.close()
        lines = [json.loads(line) for line in (tmp_path / "tail.audit.jsonl")
                 .read_text(encoding="utf-8").splitlines()]
        logged = [e["event"] for e in lines]
        assert logged.count("outbox_good") == 1
        assert logged.count("outbox_after") == 1 and logged.count("outbox_kept") == 0
        assert logged.count("outbox_gap") == 2  # the unreadable row and the poisoned one
        assert logged.index("outbox_gap", logged.index("outbox_gap") + 1) < logged.index("outbox_after")

    # -- #4h3: WHERE a terminal exception is suppressed is a policy (09-06) --

    def test_the_terminal_exception_policy_is_split_by_call_site(self, tmp_path):
        """codex L3 MED x2, 2026-09-06 — round 1's fix over-applied.

        Widening ``_audit_log_after_commit``'s catch to ``BaseException`` was
        right for RECORDING and wrong for POLICY: it swallowed an explicit
        termination request on EVERY post-commit call. An unbatched
        ``record()`` whose sink raised ``SystemExit`` committed, recorded, and
        returned — a SIGTERM handler written as ``sys.exit()`` eaten, and the
        server running on until something killed it. That is the fail-open
        ``_persist_audit_health`` refuses one level down, acquired by the same
        edit that fixed the replay tail.

        Three behaviours, and they must hold TOGETHER — each one alone is
        satisfied by a wrong fix:

        A. unbatched + ``SystemExit`` → PROPAGATES, after recording. A
           termination request is not the audit layer's to eat.
        B. unbatched + ``KeyboardInterrupt`` → still swallowed. That trade
           dates to 2026-09-05 and reversing it reintroduces the data-loss
           defect that was mutation-tested and refused.
        C. batched + ``SystemExit`` → suppressed, and the tail kept in the
           outbox for the next flush (L3 r1 bound; it once replayed at once).
           The batched path is the one place a raise makes the caller read a
           committed wrap as failed and unlink its staged sidecars, so
           suppression lives at that call site, visibly, rather than in the
           shared handler on everyone's behalf.
        """
        from anneal_memory.store import Store

        def sink_raising(exc):
            def raise_it(*args, **kwargs):
                raise exc
            return raise_it

        # A -- the termination request must get out.
        store = Store(tmp_path / "a.db")
        store._audit.log = sink_raising(SystemExit(3))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with pytest.raises(SystemExit):
                    store.record("unbatched", episode_type="observation")
            assert store.status().total_episodes == 1, (
                "the episode was rolled back; the exit must not undo a "
                "committed write"
            )
            assert store.status().audit_write_failures == 1, (
                "the drop was not recorded before the exit propagated"
            )
        finally:
            store._audit.log = None
            store.close()

        # B -- Ctrl-C stays swallowed.
        store = Store(tmp_path / "b.db")
        store._audit.log = sink_raising(KeyboardInterrupt("ctrl-c"))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                store.record("unbatched", episode_type="observation")
        finally:
            store._audit.log = None
            store.close()

        # C -- batched: suppressed, and the tail kept for the next flush.
        store = Store(tmp_path / "c.db")
        real_log = store._audit.log
        attempts = {"n": 0}

        def exit_on_the_first_emit(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise SystemExit(0)
            return real_log(*args, **kwargs)

        real_append_once = store._audit._append_once

        def exit_on_the_first_append(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise SystemExit(0)
            return real_append_once(*args, **kwargs)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with store._batch():
                    for i in range(4):
                        store.record(f"episode {i}", episode_type="observation")
                    store._audit.log = exit_on_the_first_emit
                    store._audit._append_once = exit_on_the_first_append
            store._audit.log = real_log
            store._audit._append_once = real_append_once
            # L3 r1 (bound): the flush stops at the failed append and keeps
            # it and the tail for the next flush (the failed row after its
            # retry backoff), which appends them.
            assert attempts["n"] == 1
            assert store.status().total_episodes == 4
            assert store.status().audit_write_failures == 1
            assert store._conn.execute(
                "SELECT COUNT(*) FROM audit_outbox").fetchone()[0] == 4
            store._conn.execute("UPDATE audit_outbox SET not_before = NULL")
            store._conn.commit()
            store._flush_audit_outbox()
            assert store._conn.execute(
                "SELECT COUNT(*) FROM audit_outbox").fetchone()[0] == 0
        finally:
            store._audit.log = real_log
            store._audit._append_once = real_append_once
            store.close()

    # -- #4i: the ordering key must be a TIME, not a 20-char string (09-06) --

    def test_a_corrupt_stamp_cannot_pin_the_last_failure_forever(self):
        """codex L3 LOW, 2026-09-06 — the shape check accepted impossible dates.

        ``_failure_stamp`` tested for "20 characters, ends in Z, hyphen at
        index 4" and returned the STRING for a lexicographic compare. So
        ``9999-99-99T99:99:99Z`` passed, and it string-compares GREATER than
        every real timestamp — one corrupt stored value pinned
        ``audit_last_failure`` permanently, which is the exact opposite of the
        function's documented "fails toward REPLACING an unreadable stored
        value".
        """
        from anneal_memory.store import Store

        for impossible in (
            "9999-99-99T99:99:99Z",
            "2026-13-45T99:99:99Z",
            "2026-02-30T00:00:00Z",
        ):
            assert Store._failure_stamp(f"record: X at {impossible}") is None, (
                f"{impossible!r} passed the stamp check; it compares greater "
                "than every real timestamp and pins the field forever"
            )

    def test_two_failures_in_one_second_are_ordered(self):
        """codex L3 MED, 2026-09-06 — second resolution made the guard a tie.

        The stale-writer guard exists so a writer flushing an OLD failure
        cannot overwrite a newer one. At second resolution any two failures
        inside the same second compared EQUAL, ``theirs > mine`` was False,
        and the older one won by falling through to the replace branch —
        exactly the overwrite the guard was written to prevent.

        ⚠ THE LEGACY FORM MUST STILL ORDER CORRECTLY AGAINST THE NEW ONE, and
        this is why the comparison is on parsed datetimes rather than text: in
        a string compare ``Z`` sorts after ``.``, so a stored
        ``...:00:00Z`` would compare GREATER than a newer
        ``...:00:00.500000Z`` and win the second it was supposed to lose.
        """
        from anneal_memory.store import Store

        early = Store._failure_stamp("record: A at 2026-09-06T10:00:00.100000Z")
        late = Store._failure_stamp("record: B at 2026-09-06T10:00:00.900000Z")
        assert early is not None and late is not None
        assert early < late, (
            "two failures in the same second did not order — the stale-writer "
            "guard cannot fire inside one second"
        )

        legacy = Store._failure_stamp("record: OLD at 2026-09-06T10:00:00Z")
        assert legacy is not None, (
            "a stamp written before 2026-09-06 no longer parses; stores in the "
            "wild hold this form"
        )
        assert legacy < late, (
            "a legacy second-resolution stamp compared NEWER than a sub-second "
            "one from later in the same second"
        )

    def test_status_reports_the_genuinely_newer_failure_not_just_the_local_one(
        self, tmp_path
    ):
        """codex L3 MED, 2026-09-06 — the stale-writer class, on the READ side.

        ``_current_audit_last_failure`` returned this process's own unflushed
        failure whenever it had one, on the written premise that it "is
        strictly newer than anything already committed". False as soon as a
        second writer exists: A's flush fails and its failure stays pending, B
        persists a LATER one, and A's ``status()`` kept reporting its own older
        string without ever reading the row — the forensic pointer naming the
        wrong final loss.

        Both directions are asserted, because returning the stored value
        unconditionally would pass the first half and be just as wrong.
        """
        from anneal_memory.store import Store, _AUDIT_LAST_FAILURE_KEY

        db = tmp_path / "status.db"
        store = Store(db)
        try:
            store.record("seed", episode_type="observation")
            store._audit_failures_unpersisted = 1

            def persist_from_another_writer(value):
                other = Store(db)
                try:
                    other._conn.execute(
                        "INSERT OR REPLACE INTO metadata (key, value) "
                        "VALUES (?, ?)",
                        (_AUDIT_LAST_FAILURE_KEY, value),
                    )
                    other._conn.commit()
                finally:
                    other.close()

            persist_from_another_writer(
                "record: THEIRS at 2026-09-06T10:00:05.000000Z"
            )

            store._audit_last_failure = (
                "record: MINE at 2026-09-06T10:00:00.100000Z"
            )
            assert "THEIRS" in (store.status().audit_last_failure or ""), (
                "status reported this process's older pending failure while a "
                "newer one was already persisted by another writer"
            )

            store._audit_last_failure = (
                "record: MINE at 2026-09-06T10:00:09.000000Z"
            )
            assert "MINE" in (store.status().audit_last_failure or ""), (
                "status ignored a genuinely newer local failure in favour of "
                "the stored one"
            )
        finally:
            store.close()

    def test_mixed_precision_in_one_second_does_not_clobber_the_stored_value(
        self, tmp_path
    ):
        """codex L3 MED, 2026-09-06 — a gap opened by the precision fix itself.

        Writing microseconds fixed same-second ties between two NEW writers and
        created a new hazard for a MIXED-VERSION fleet: a legacy stamp parses
        as ``.000000``, which is not the same as being older — it is UNKNOWN
        within its second. So a new writer overwrote a genuinely NEWER failure
        persisted by an old one: A fails at ``10:00:00.100000`` and stays
        pending, B fails LATER and persists ``10:00:00Z``, A flushes, reads B
        as ``.000000`` and clobbers it. The stale-writer race this guard exists
        to prevent, reopened by the fix meant to close it.

        ⚠ This is the ONE case that does not fail toward replacing. The general
        direction exists so an UNREADABLE stored value cannot pin the field; a
        READABLE value of coarser precision cannot be shown to be older, so it
        is kept. The unambiguous cases are asserted alongside so the exception
        cannot quietly widen into "never replace".
        """
        from anneal_memory.store import Store, _AUDIT_LAST_FAILURE_KEY

        def stored_is_newer(stored, candidate):
            store = Store(tmp_path / f"p{abs(hash((stored, candidate)))}.db")
            try:
                store.record("seed", episode_type="observation")
                store._conn.execute(
                    "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                    (_AUDIT_LAST_FAILURE_KEY, f"record: X at {stored}"),
                )
                store._conn.commit()
                return store._stored_failure_is_newer(f"record: Y at {candidate}")
            finally:
                store.close()

        assert stored_is_newer(
            "2026-09-06T10:00:00Z", "2026-09-06T10:00:00.100000Z"
        ), (
            "a sub-second writer overwrote a legacy stamp from the same second "
            "— coarser precision was read as older, which it is not"
        )

        # The unambiguous cases must be unaffected.
        assert stored_is_newer(
            "2026-09-06T10:00:00.900000Z", "2026-09-06T10:00:00.100000Z"
        )
        assert not stored_is_newer(
            "2026-09-06T10:00:00.100000Z", "2026-09-06T10:00:00.900000Z"
        )
        assert not stored_is_newer(
            "2026-09-06T09:00:00Z", "2026-09-06T10:00:00.100000Z"
        ), "a legacy stamp from an EARLIER second must still lose"
        assert stored_is_newer(
            "2026-09-06T11:00:00Z", "2026-09-06T10:00:00.100000Z"
        ), "a legacy stamp from a LATER second must still win"

    # -- #4f: DIRECTION, not just frequency, for every conditional write --

    @pytest.mark.parametrize(
        "stored,expect_kept",
        [
            ("record: X [dropped before audit seq 1] at 2099-01-01T00:00:00Z", True),
            ("record: X [dropped before audit seq 1] at 2020-01-01T00:00:00Z", False),
            ("record: OSError(28) written before the stamp format existed", False),
            (None, False),
        ],
        ids=["stored-newer", "stored-older", "stored-legacy-unstamped", "stored-absent"],
    )
    def test_the_last_failure_write_fires_in_the_right_DIRECTION(
        self, tmp_path, stored, expect_kept
    ):
        """⚖ The lens this test exists for, named by ``0905+1 fanin`` 2026-09-05:

        **A conditional write has TWO questions — how often it fires, and WHICH
        WAY it fires — and reviewing only the first is the checkable-proxy
        class.** That is not hypothetical here. The `format_version` stamp
        shipped the same day with the predicate ``metadata.value IS NOT
        excluded.value``, which reads as "only when it changed" and actually
        says "whenever they differ, in EITHER direction". It was reviewed for
        frequency, ratified, and wrote a version marker BACKWARDS.

        So this pins the OTHER conditional write introduced that day — the
        ``audit_last_failure`` guard — as an explicit direction matrix rather
        than a "does it skip the redundant write" assertion. Every row was
        MEASURED before being written down.

        The one fail-open branch (a candidate with no parseable stamp
        overwrites a stamped stored value) is structurally unreachable: a write
        requires a pending delta, a delta requires a failure, and every failure
        restamps ``_audit_last_failure`` with a fresh ``at <ISO-Z>``. Recorded
        rather than guarded, because unreachability is not a property to lean
        on silently — see ``_RESERVED_AUDIT_KWARGS``, which makes the same
        argument in the other direction.
        """
        import sqlite3

        from anneal_memory.store import Store, register_writer_schema

        db = tmp_path / "m.db"
        seed = Store(db)
        seed.record("seed", episode_type="observation")
        seed.close()

        if stored is not None:
            conn = sqlite3.connect(db)
            register_writer_schema(conn)
            conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) "
                "VALUES ('audit_last_failure', ?)",
                (stored,),
            )
            conn.commit()
            conn.close()

        writer = Store(db)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            writer._audit.log = self._boom
            writer.record("provokes a real, freshly stamped failure",
                          episode_type="observation")
        writer.close()

        reopened = Store(db)
        try:
            final = reopened.status().audit_last_failure
        finally:
            reopened.close()

        if expect_kept:
            assert final == stored, (
                "a stale pending failure overwrote a NEWER persisted one"
            )
        else:
            assert final != stored and "No space left on device" in (final or ""), (
                "the newer failure did not replace an older/unorderable record"
            )

    # -- #4g: SystemExit is not KeyboardInterrupt (complement L3, 09-05) --

    def test_systemexit_propagates_but_ctrl_c_is_still_swallowed(self, tmp_path):
        """⚖ complement L3 MED — conflating the two was the morning's mistake.

        Widening ``_persist_audit_health``'s handler to ``BaseException`` was
        correct for ``KeyboardInterrupt``: swallowing Ctrl-C for a few
        statements protects a committed wrap whose staged sidecars would
        otherwise be unlinked. **``SystemExit`` is a different fail-open with
        no equivalent justification.** A long-lived MCP server whose SIGTERM
        handler calls ``sys.exit(0)`` would run on past the point something
        explicitly told it to stop, and an orchestrator waiting out a grace
        period would SIGKILL it instead.

        ⚠ THE WRAP STAYS PROTECTED, which is why the re-raise lives here and
        NOT in ``_batch()``: on the batched path it is caught by ``_batch()``'s
        own post-commit ``except BaseException``. What changes is ``close()``,
        where nothing is staged and the caller genuinely is exiting.

        ⛔ Both cases must also leave NO OPEN TRANSACTION — the rollback is the
        reason the handler was widened in the first place, and an early
        ``raise`` that skipped it would hold SQLite's writer lock against every
        other process.
        """
        from anneal_memory.store import Store

        def _store_with_a_pending_delta(db):
            store = Store(db)
            store.record("seed", episode_type="observation")
            store._audit_failures_unpersisted = 1
            store._audit_last_failure = "synthetic at 2026-09-05T10:00:00Z"
            return store

        class _Raises:
            """Proxy: sqlite3.Connection.commit is read-only, so wrap it."""

            def __init__(self, conn, exc):
                self._conn = conn
                self._exc = exc

            def __getattr__(self, name):
                return getattr(self._conn, name)

            def commit(self, *a, **k):
                raise self._exc

        # (1) KeyboardInterrupt — swallowed, as the wrap-protection argument requires.
        store = _store_with_a_pending_delta(tmp_path / "a.db")
        try:
            real = store._conn
            store._conn = _Raises(real, KeyboardInterrupt("ctrl-c"))
            store._persist_audit_health()  # must NOT raise
            store._conn = real
            assert not real.in_transaction, "Ctrl-C left the writer lock held"
        finally:
            store.close()

        # (2) SystemExit — propagates, and still rolls back first.
        store = _store_with_a_pending_delta(tmp_path / "b.db")
        try:
            real = store._conn
            store._conn = _Raises(real, SystemExit(0))
            with pytest.raises(SystemExit):
                store._persist_audit_health()
            store._conn = real
            assert not real.in_transaction, (
                "the SystemExit re-raise skipped the rollback and left the "
                "writer lock held against every other process"
            )
        finally:
            store.close()

    # -- #4h: and close() is the ONE site that re-raise changes (09-06) --

    def test_a_systemexit_in_the_close_flush_still_closes_the_connection(
        self, tmp_path
    ):
        """Diogenes MED, 2026-09-06 — the call site #4g's rationale singles out.

        ``_persist_audit_health`` re-raises ``SystemExit``. That re-raise's own
        comment says sites 1 and 2 are unaffected (both sit under
        ``_batch()``'s post-commit ``except BaseException``) and that
        ``close()`` is the one path that changes. ``close()`` called it BEFORE
        ``self._conn.close()``, under a comment promising the flush "cannot
        turn a clean close into a raising one" — true when written, false
        twelve commits later in the same window.

        MEASURED BEFORE THE FIX: the exit skipped the sqlite close entirely.
        ``self._closed`` stayed False and the handle stayed USABLE, so a
        caller that catches the exit — a CLI wrapper, a test, an embedding
        app — inherits a live connection holding its locks while the store
        reports itself open.

        BOTH halves are asserted, because either one alone can be satisfied by
        the wrong fix: swallowing the exit would close the handle and lose the
        termination request; leaving it as it was propagates the request and
        leaks the handle.
        """
        from anneal_memory.store import Store

        store = Store(tmp_path / "exit_close.db")

        def exit_during_the_flush() -> None:
            # Stands in for a SIGTERM handler's ``sys.exit(0)`` landing inside
            # the flush window. Patched at the method rather than driven
            # through a real signal so the test is deterministic; #4g above
            # already pins that the real handler re-raises this exception.
            raise SystemExit(0)

        store._persist_audit_health = exit_during_the_flush  # type: ignore[method-assign]

        with pytest.raises(SystemExit):
            store.close()

        assert store._closed, (
            "close() left _closed False after a SystemExit in the flush — the "
            "store believes it is still open"
        )
        with pytest.raises(Exception):
            store._conn.execute("select 1")

    # -- #5: the count must never go backwards between writers --

    def test_two_writers_cannot_make_the_lifetime_count_decrease(self, tmp_path):
        """codex's exact interleaving: both seed 5, one persists 6 then 7, the
        other persists its stale 6. A whole-value write loses an update; an
        UPSERT that adds a delta cannot."""
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        seed = Store(db)
        seed.record("seed", episode_type="observation")
        seed.close()

        a, b = Store(db), Store(db)
        a._audit.log = self._boom
        b._audit.log = self._boom
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a.record("a1", episode_type="observation")
                a.record("a2", episode_type="observation")
                b.record("b1", episode_type="observation")
        finally:
            a.close()
            b.close()

        reopened = Store(db)
        try:
            assert reopened.status().audit_write_failures == 3, (
                "three writes were lost; a stale-seeded writer overwrote the "
                "count instead of adding to it"
            )
        finally:
            reopened.close()

    # -- #6: a long-lived handle must not report a constructor-time cache --

    def test_a_long_lived_reader_sees_a_loss_from_another_process(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        seed = Store(db)
        seed.record("seed", episode_type="observation")
        seed.close()

        reader = Store(db, read_only=True)
        try:
            assert reader.status().audit_write_failures == 0

            writer = Store(db)
            writer._audit.log = self._boom
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                writer.record("lost", episode_type="observation")
            writer.close()

            assert reader.status().audit_write_failures == 1, (
                "a long-lived handle reports the count it cached at "
                "construction, so an MCP server or reader is permanently stale"
            )
        finally:
            reader.close()

    # -- #8: a failed health transaction must not keep the writer lock --

    def test_a_failed_health_write_rolls_back_and_keeps_the_delta(self, tmp_path):
        import sqlite3

        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        seed = Store(db)
        seed.record("seed", episode_type="observation")
        seed.close()

        # Abort the SECOND statement, so the failure lands mid-transaction.
        conn = sqlite3.connect(db)
        conn.execute(
            "CREATE TRIGGER boom_on_last_failure BEFORE INSERT ON metadata "
            "WHEN NEW.key = 'audit_last_failure' "
            "BEGIN SELECT RAISE(ABORT, 'simulated mid-transaction failure'); END;"
        )
        conn.commit()
        conn.close()

        store = Store(db)
        store._audit.log = self._boom
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                store.record("triggers a failed health write", episode_type="observation")

            assert store._conn.in_transaction is False, (
                "a failed health transaction was left open, holding SQLite's "
                "writer lock against every other process until close"
            )
            assert store._audit_failures_unpersisted == 1, (
                "the delta was cleared despite the commit failing, so the "
                "count cannot be recovered by a later flush"
            )

            other = sqlite3.connect(db, timeout=1.0)
            try:
                other.execute("BEGIN IMMEDIATE")
                other.rollback()
            finally:
                other.close()
        finally:
            store.close()


class TestTheGapLocationSurvivesTheProcess:
    """spore-745, the half that could be closed without an outbox.

    The hash-chained ``dropped_before`` marker pins WHERE a gap sits, and it
    becomes durable only once a later write lands IN THE SAME PROCESS. A close
    or crash before that loses it and ``verify()`` walks cleanly over the hole.
    The spore asked for a transactional outbox.

    ⛔ AN OUTBOX WAS NOT BUILT, AND THE REASONING IS THE POINT. What the
    chained marker uniquely provides is TAMPER-EVIDENCE — it is inside the
    hash chain. An outbox staged in the SQLite metadata table is not chained
    either, so it does not deliver that property during the window it exists;
    it delivers DURABILITY OF A LOCATION. That is obtainable far more cheaply,
    because ``note_write_failure`` already knows the seq and was discarding it.

    ⚡ ALSO FALSIFIED BEFORE BUILDING: "advance ``_seq`` on a dropped write so
    verify sees a numeric gap" looks cheaper still and buys NOTHING —
    ``_initialize`` recovers ``_seq`` from the last entry ON DISK
    (``last_entry["seq"] + 1``), so a reopen erases the gap. Identical
    durability to the marker it was meant to replace.

    So the location now rides the durable ``audit_last_failure`` record, and
    the chained marker keeps its own separate job. Both are reported; neither
    pretends to be the other.
    """

    def test_the_location_outlives_the_process_that_saw_it(self, tmp_path):
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)
        store.record("landed-0", episode_type="observation")
        store.record("landed-1", episode_type="observation")

        real = store._audit.log

        def boom(*args, **kwargs):
            raise OSError(28, "No space left on device")

        store._audit.log = boom
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            store.record("this one loses its audit write", episode_type="observation")
        store._audit.log = real
        store.close()

        reopened = Store(db)
        try:
            last = reopened.status().audit_last_failure
        finally:
            reopened.close()

        assert last is not None, "the failure record did not survive the process"
        assert "dropped before audit seq 2" in last, (
            "the durable record says a write was lost but not WHERE, so an "
            f"operator cannot locate the gap in the chain. got: {last!r}"
        )

    def test_the_wording_matches_the_chained_marker_rather_than_contradicting_it(
        self, tmp_path
    ):
        """"dropped before seq N", never "missing seq N".

        ``_seq`` advances only on a SUCCESSFUL append, so the next entry that
        lands REUSES the number the dropped one was assigned. Phrasing it as
        "missing seq N" would point an operator at an entry that exists — and
        would contradict the chained marker sitting on that very entry.
        """
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)
        try:
            store.record("landed-0", episode_type="observation")
            store.record("landed-1", episode_type="observation")
            real = store._audit.log

            def boom(*args, **kwargs):
                raise OSError(28, "No space left on device")

            store._audit.log = boom
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                store.record("lost", episode_type="observation")
            store._audit.log = real
            store.record("landed-after", episode_type="observation")

            last = store.status().audit_last_failure
        finally:
            store.close()

        assert "missing audit seq" not in last

        # The entry the chained marker rode in on must be the same seq the
        # durable record names — the two records agree by construction.
        entries = [
            json.loads(line)
            for line in (db.parent / f"{db.stem}.audit.jsonl").read_text().splitlines()
            if line.strip()
        ]
        carrier = [e for e in entries if e.get("dropped_before")]
        assert carrier, "no chained marker was written at all"
        assert f"dropped before audit seq {carrier[0]['seq']}" in last


class TestAFailedRotationDoesNotLeaveAFalseTamperingVerdict:
    """"Active file missing" is not proof the rotation succeeded (spore-746).

    Rotation renames the active file before it compresses it and records
    the week in the manifest. If a later step raises — disk full during the gzip is the
    measured case — the sealed file exists, the manifest does not know about
    it, and the active file is gone. The next call arrived at the
    "active missing" branch and simply advanced ``_last_week``, recording a
    rotation that never completed; the following append then started a fresh
    file chaining to the orphan's hash.

    ⛔ THE COST IS A FALSE TAMPERING VERDICT, NOT A LOST FILE. Measured
    2026-09-04, same process, no crash: ``verify()`` returned
    ``valid=False, "Hash mismatch at seq 3: expected sha256:GENESIS..."`` on a
    store where nothing had been tampered with and no data was lost.

    ⚠ AND THE RECOVERY COULD NOT BE REACHED BY THE COMMAND AN OPERATOR RUNS.
    ``_adopt_orphaned_files`` already existed and is idempotent, but only ran
    from ``_initialize``. ``AuditTrail.verify`` is a CLASSMETHOD and never
    constructs a trail, so ``anneal-memory verify`` — precisely what someone
    runs when they suspect tampering — could not trigger it. The store read as
    tampered until some unrelated operation happened to open it.
    """

    def _trail_whose_rotation_failed(self, tmp_path):
        import gzip as gzip_mod

        import anneal_memory.audit as audit_mod
        from anneal_memory.audit import AuditTrail

        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("record", {"i": i})

        # Make the next append cross a week boundary, then break the gzip so
        # rotation dies AFTER the rename and BEFORE the manifest update.
        trail._last_week = "2026-W01"
        real_gzipfile = gzip_mod.GzipFile

        def boom(*args, **kwargs):
            # Rotation writes the gzip temp through ``gzip.GzipFile`` over a
            # raw handle it can fsync (round 10b), opened BEFORE the rename,
            # so the failure has to come from a write for the rename to happen.
            handle = real_gzipfile(*args, **kwargs)

            def no_space(_data):
                raise OSError(28, "No space left on device")

            handle.write = no_space
            return handle

        audit_mod.gzip.GzipFile = boom
        try:
            with pytest.raises(OSError):
                trail.log("record", {"i": "during the failed rotation"})
        finally:
            audit_mod.gzip.GzipFile = real_gzipfile
        return db, trail

    def test_the_orphan_is_adopted_by_the_process_that_created_it(self, tmp_path):
        from anneal_memory.audit import AuditTrail

        db, trail = self._trail_whose_rotation_failed(tmp_path)

        # The sealed orphan exists and the manifest does not know it yet.
        assert (tmp_path / "m.audit.2026-W01.jsonl").exists()
        assert trail._load_manifest()["files"] == []

        # The next append in the SAME process must repair rather than paper over.
        trail.log("record", {"i": "after"})

        assert [f["filename"] for f in trail._load_manifest()["files"]] == [
            "m.audit.2026-W01.jsonl"
        ], "the orphaned sealed file was never adopted; the manifest still omits it"

        result = AuditTrail.verify(db)
        assert result.valid is True, (
            "verify reports a broken chain after a failed rotation that lost "
            f"no data — a tampering-shaped verdict from a disk error. {result.error}"
        )

    def test_a_reopen_still_recovers_too(self, tmp_path):
        """The pre-existing path must keep working — the fix adds, not replaces."""
        from anneal_memory.audit import AuditTrail

        db, _ = self._trail_whose_rotation_failed(tmp_path)
        AuditTrail(db).log("record", {"i": "reopened"})
        assert AuditTrail.verify(db).valid is True


class TestAnInvalidTrailStillReportsWhatItCouldNotRead:
    """A tampering verdict must not also claim the file was fully readable.

    ``AuditTrail.verify`` counts malformed lines it skips, and the SUCCESS
    return has always carried that count out. The chain-break return —
    the one INSIDE the counting loop — omitted ``skipped_lines``, so the
    dataclass default of 0 overwrote a number already incremented. An operator
    investigating "possible tampering" was told zero lines were unreadable
    while unreadable lines sat in the very file they were being asked to
    distrust.

    ⚠ Unreadable lines are a COMPETING EXPLANATION for a chain break, not a
    footnote to it: a truncated write and a malicious edit both produce a
    break, and the skipped count is part of telling them apart.

    ⛔ Behavioural, not a scan over the return sites. Three of the four
    early returns in ``verify`` legitimately omit the field — they run before
    ``skipped`` exists — so a structural "every construction must pass it"
    assertion would be WRONG, and a scan tuned to exempt them would encode
    today's line numbers. Drive the real function instead.
    """

    def _trail_with(self, tmp_path, malformed: bool, break_chain: bool):
        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)
        for i in range(3):
            store.record(f"ep-{i}", episode_type="observation")
        store.close()

        audit = db.parent / f"{db.stem}.audit.jsonl"
        lines = audit.read_text(encoding="utf-8").splitlines()
        if malformed:
            lines.insert(1, "{ this line is not json")
        if break_chain:
            last = json.loads(lines[-1])
            last["prev_hash"] = "0" * 64
            lines[-1] = json.dumps(last)
        audit.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return db

    def test_a_chain_break_carries_the_skipped_count_out(self, tmp_path):
        from anneal_memory.audit import AuditTrail

        db = self._trail_with(tmp_path, malformed=True, break_chain=True)
        result = AuditTrail.verify(db)

        assert result.valid is False
        assert result.skipped_lines == 1, (
            "verify reported a chain break and skipped_lines=0 while a "
            "malformed line was present. The count is incremented and then "
            "discarded by the invalid return, so an operator investigating a "
            "tampering verdict is told the file was fully readable."
        )

    def test_the_valid_path_still_carries_it(self, tmp_path):
        """The half that already worked — pinned so a fix cannot trade one for the other."""
        from anneal_memory.audit import AuditTrail

        db = self._trail_with(tmp_path, malformed=True, break_chain=False)
        result = AuditTrail.verify(db)

        assert result.valid is True
        assert result.skipped_lines == 1

    def test_a_torn_multibyte_tail_reports_skipped_not_a_traceback(
        self, tmp_path
    ):
        """The HIGH one layer out from the recovery fix (diogenes,
        2026-09-08): ``_iter_lines`` opened in text mode, so a torn
        multibyte tail raised ``UnicodeDecodeError`` straight out of
        ``verify()``'s scan loop — the one surface ``AuditTrail.verify``
        (a classmethod that never constructs a trail) cannot recover
        itself, and the one an operator runs FIRST to ask "was my log
        tampered with". It answered with a bare traceback.

        ``AuditVerifyResult`` already carries ``skipped_lines`` for exactly
        this condition; a decodable torn tail already reports it via
        ``json.JSONDecodeError``. This pins the undecodable case getting
        the same treatment instead of escaping the generator entirely.
        """
        from anneal_memory.audit import AuditTrail

        db = tmp_path / "torn_verify.db"
        store_trail = AuditTrail(db)
        for i in range(3):
            store_trail.log(f"ep-{i}", {"i": i})

        active = db.parent / "torn_verify.audit.jsonl"
        with open(active, "ab") as f:
            f.write(b"\n")
            # Cut one byte inside a multibyte character (⛔, U+26D4).
            f.write('{"v":1,"seq":9,"ts":"2026-09-08T00:00:00.0000⛔'.encode("utf-8")[:-1])

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is True
        assert result.skipped_lines == 1, (
            "a torn multibyte tail must be counted the same way a torn "
            "JSON line already is, not silently dropped or fatal"
        )

    def test_the_cli_tells_the_operator_on_BOTH_paths(self, tmp_path, capsys):
        """The dataclass is not the surface — this is the operator's actual view."""
        from anneal_memory.cli import build_parser

        broken = self._trail_with(tmp_path / "a", malformed=True, break_chain=True)
        args = build_parser().parse_args(["--db", str(broken), "verify"])
        with pytest.raises(SystemExit):
            args.func(args)
        err = capsys.readouterr().err
        assert "malformed" in err, (
            "the CLI's INVALID branch prints the chain break and says nothing "
            f"about unreadable lines. got:\n{err}"
        )

        ok = self._trail_with(tmp_path / "b", malformed=True, break_chain=False)
        args = build_parser().parse_args(["--db", str(ok), "verify"])
        args.func(args)
        assert "malformed" in capsys.readouterr().out


class TestThePersistCommitDoesNotLeakOtherWork:
    """The durable counter writes with a standalone ``commit()``. Prove it is safe.

    ``_persist_audit_health`` runs inside the post-commit audit-failure handler
    and issues its own ``INSERT OR REPLACE`` + ``commit()``. That is only
    correct if there is genuinely no in-flight transaction at that point — and
    "there isn't one" was an ARGUMENT in a docstring, which is the weakest kind
    of claim in this repo. A stray commit here would publish another method's
    uncommitted DML, and the wrap state machine's whole invariant is that its
    metadata writes share ONE commit.

    So: reproduce both hazards rather than reason about them.
    """

    def _boom(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    def test_a_failure_inside_a_rolled_back_batch_publishes_nothing(self, tmp_path):
        from anneal_memory.store import Store

        store = Store(tmp_path / "memory.db")
        store._audit.log = self._boom
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with pytest.raises(RuntimeError):
                    with store._batch():
                        store.record("in a batch that fails", episode_type="observation")
                        raise RuntimeError("force rollback")

            assert store.status().total_episodes == 0, (
                "the audit-health commit published DML from a batch that rolled "
                "back — a standalone commit in the post-commit handler is not "
                "safe after all"
            )
        finally:
            store.close()

        reopened = Store(tmp_path / "memory.db")
        try:
            assert reopened.status().total_episodes == 0
        finally:
            reopened.close()

    def test_a_failure_during_an_open_wrap_leaves_the_wrap_intact(self, tmp_path):
        """The wrap state machine must not notice this write at all."""
        import uuid

        from anneal_memory.store import Store

        db = tmp_path / "memory.db"
        store = Store(db)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                seed = store.record("seed", episode_type="observation")
                store.wrap_started(
                    token=uuid.uuid4().hex,
                    episode_ids=[seed["id"] if isinstance(seed, dict) else str(seed)],
                )
                # Break the sink only once the wrap is open.
                store._audit.log = self._boom
                store.record("during the wrap", episode_type="observation")
                status = store.status()

            assert status.wrap_in_progress is True
            assert status.audit_write_failures == 1
        finally:
            store.close()

        reopened = Store(db)
        try:
            after = reopened.status()
            assert after.wrap_in_progress is True, (
                "an audit-write failure during a wrap destroyed the in-progress "
                "wrap state — this is Alex's lockout class from the other side"
            )
            assert after.audit_write_failures == 1
        finally:
            reopened.close()


class TestL3ResidualsClosed:
    """Findings from the 2026-09-04 L3 mesh, each verified against disk first.

    ⚠ THE PASS ITSELF WAS NOT COVERAGE AND IS RECORDED AS SUCH: codex timed out
    and produced nothing, and glm was cut off part-way through the target. What
    is closed here is what two partial seats reached, not a clean bill.
    """

    def test_queued_audit_kwargs_may_not_shadow_the_flush_call_site(self, tmp_path):
        """complement MED — a collision would raise from the post-commit path.

        The ``_batch`` flush calls ``_audit_log_after_commit`` with
        ``method=``/``committed=``/``stacklevel=``/``batch_aware=`` explicit and
        then splats the QUEUED kwargs. A queued key with one of those names
        makes Python raise ``TypeError: got multiple values`` **at the call
        site, before the callee runs** — so it fires after ``commit_succeeded``
        and propagates a raw TypeError out of a fully committed batch.

        ⚠ THE FIRST FIX FOR THIS WAS UNREACHABLE, and the test is what proved
        it. A guard placed INSIDE ``_audit_log_after_commit`` can never fire:
        Python binds every one of those names to the PARAMETER, so they never
        arrive in that method's ``**kwargs``. The assertion's subject was the
        callee's kwargs; the claim's subject is the caller's splat. Hence a
        free function checked at ENQUEUE, which is the only path that can carry
        a bad key to the flush.
        """
        from anneal_memory.store import (
            _RESERVED_AUDIT_KWARGS,
            _reject_reserved_audit_kwargs,
        )

        # ⛔ DERIVED, NOT TYPED — and the test derives it INDEPENDENTLY from
        # the same ground truth. The hand-written version listed four names
        # and the method has six collision-capable parameters: ``event`` and
        # ``payload`` are supplied POSITIONALLY at the flush splat, which
        # collides identically. Measured 2026-09-04: {"event": "x"} passed the
        # guard and raised out of a fully committed batch. Asserting against
        # a re-typed literal is what let that sit — the old test derived its
        # cases FROM the set under test, so it could only ever confirm the
        # names already there.
        import inspect

        from anneal_memory.store import Store

        collision_capable = {
            name
            for name, param in inspect.signature(
                Store._audit_log_after_commit
            ).parameters.items()
            if name != "self" and param.kind is not inspect.Parameter.VAR_KEYWORD
        }
        assert _RESERVED_AUDIT_KWARGS == collision_capable, (
            "the guarded set has drifted from the callee's signature: "
            f"guarded={sorted(_RESERVED_AUDIT_KWARGS)} "
            f"collision-capable={sorted(collision_capable)}. A parameter added "
            "to _audit_log_after_commit widens the hole silently unless the "
            "set is derived."
        )
        assert {"event", "payload"} <= _RESERVED_AUDIT_KWARGS

        # The pass-through actually in use survives untouched.
        assert _reject_reserved_audit_kwargs({"actor": "src"}) == {"actor": "src"}

        for name in sorted(collision_capable):
            with pytest.raises(TypeError, match="may not use"):
                _reject_reserved_audit_kwargs({name: "collision"})

    def test_every_reserved_name_really_does_collide_at_the_flush_splat(
        self, tmp_path
    ):
        """The set must be justified by BEHAVIOUR, not by its own definition.

        Deriving the guarded set from the signature keeps it in sync, but on
        its own it is circular: it would happily guard a name that cannot
        actually collide, and the argument for refusing these keys is that
        Python raises at the call site before the callee's try/except can see
        it. So reproduce the splat and watch it raise, once per name.

        Nothing executes inside the method — argument binding fails first,
        which is the entire point of the finding.
        """
        from anneal_memory.store import _RESERVED_AUDIT_KWARGS, Store

        store = Store(tmp_path / "memory.db")
        try:
            # The flush passes event/payload positionally and the rest by
            # keyword; mirror that shape, then splat one candidate over it.
            by_keyword = {
                name: None
                for name in _RESERVED_AUDIT_KWARGS - {"event", "payload"}
            }
            for name in sorted(_RESERVED_AUDIT_KWARGS):
                with pytest.raises(TypeError, match="multiple values"):
                    store._audit_log_after_commit(
                        "evt", None, **by_keyword, **{name: "collision"}
                    )
        finally:
            store.close()

    def test_both_enqueue_paths_run_the_reserved_kwarg_check(self):
        """The guard must sit on EVERY path that can feed the flush splat.

        Two methods append to ``_deferred_audits``. A check on one of them is
        the same one-of-N shape this whole change set is about.
        """
        import ast
        from pathlib import Path

        import anneal_memory.store as store_mod

        tree = ast.parse(Path(store_mod.__file__).read_text(encoding="utf-8"))
        unguarded = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if not (isinstance(fn, ast.Attribute) and fn.attr == "append"):
                continue
            if not (
                isinstance(fn.value, ast.Attribute)
                and fn.value.attr == "_deferred_audits"
            ):
                continue
            src = ast.unparse(node)
            if "_reject_reserved_audit_kwargs" not in src:
                unguarded.append(node.lineno)
        assert not unguarded, (
            "append(s) to _deferred_audits that do not sanitise their kwargs, "
            f"at line(s) {unguarded}. Every enqueue path feeds the flush splat."
        )

    def test_a_stray_frozen_schema_is_named_in_the_cancel_audit(self, tmp_path):
        """glm LOW — confirmed on disk before believing it.

        ``had_any`` counts FOUR lifecycle keys; the audit payload named three.
        A store carrying only a stray ``wrap_section_schema`` — a crash between
        wrap_started's schema INSERT and its token INSERT — fired the event with
        an EMPTY payload plus ``partial_state``: a forensic record saying
        something was cleared without saying what, on the very recovery case the
        marker exists to flag.
        """
        import json

        from anneal_memory.store import Store

        store = Store(tmp_path / "memory.db")
        # Exactly the partial state: schema set, nothing else.
        store._conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            ("wrap_section_schema", json.dumps([{"heading": "State",
                                                 "role": "live-state"}])),
        )
        store._conn.commit()

        receipt = store.wrap_cancelled()
        assert receipt.partial_state is True

        events = [
            json.loads(line)
            for line in store._audit._active_path.read_text().splitlines()
            if line.strip()
        ]
        cancelled = [e for e in events if e["event"] == "wrap_cancelled"]
        assert cancelled, "no wrap_cancelled audit event was written at all"
        data = cancelled[-1].get("data", {})
        assert data.get("wrap_section_schema_cleared") is True, (
            "the cancel audit event does not name the one key that was "
            f"actually cleared. payload={data!r}"
        )

    def test_the_drop_count_survives_a_rotation_and_is_carried_once(self, tmp_path):
        """Accounting across the two events that could corrupt it.

        ``log()`` calls ``_rotate_if_needed()`` BEFORE building the entry, and
        the chain is write-first, so a drop pending across a rotation boundary
        could plausibly be lost with the old file or double-counted into both.
        Measured 2026-09-04: it rides into the first entry of the NEW file,
        exactly once, and the chain still verifies across both files.
        """
        import json

        from anneal_memory.audit import AuditTrail
        from anneal_memory.store import Store

        store = Store(tmp_path / "memory.db")
        store.record("first", episode_type="observation")
        real = store._audit.log

        def boom(*args, **kwargs):
            raise OSError(28, "No space left on device")

        store._audit.log = boom
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(3):
                store.record(f"drop{i}", episode_type="observation")
        store._audit.log = real
        assert store._audit._dropped_since_last == 3

        store._audit._last_week = "1970-W01"  # force the weekly rotation
        store.record("after rotation", episode_type="observation")

        assert store._audit._dropped_since_last == 0
        last = json.loads(store._audit._active_path.read_text().splitlines()[-1])
        assert last["dropped_before"] == 3
        result = AuditTrail.verify(store._path)
        assert result.valid and result.files_verified == 2, result

    def test_repeated_failures_accumulate_and_are_not_reset_early(self, tmp_path):
        """The count clears only after fsync, never on a failed attempt.

        Clearing on the attempt would lose the very fact the mechanism exists
        to preserve — the failure that carried it.
        """
        import json

        from anneal_memory.store import Store

        store = Store(tmp_path / "memory.db")
        store.record("first", episode_type="observation")
        real = store._audit.log

        def boom(*args, **kwargs):
            raise OSError(28, "No space left on device")

        store._audit.log = boom
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(3):
                store.record(f"d{i}", episode_type="observation")
        assert store._audit._dropped_since_last == 3

        store._audit.log = real
        store.record("lands", episode_type="observation")
        last = json.loads(store._audit._active_path.read_text().splitlines()[-1])
        assert last["dropped_before"] == 3, "carried the wrong count"

        # And exactly once: the entry after it must be clean.
        store.record("next", episode_type="observation")
        tail = json.loads(store._audit._active_path.read_text().splitlines()[-1])
        assert "dropped_before" not in tail


class TestFailureLandsAtDifferentPointsInTheWrite:
    """⛔ THE DIMENSION EVERY OTHER TEST IN THIS FILE HOLDS CONSTANT.

    codex named it at L3 on 2026-09-04, and it was aimed at these tests:
    *"The current regression tests replace ``AuditTrail.log`` wholesale with a
    function that raises before writing, so they cannot detect the post-write
    ambiguity or incomplete-rotation paths."* Correct. Every fixture above
    swaps in a ``boom`` that raises BEFORE any bytes reach the file, so they
    vary the sink outcome and the method while holding constant WHERE IN THE
    WRITE the failure happens — and that is exactly where the defect lived.

    Same discriminator that killed two mutants earlier in this file, one layer
    deeper. Ask what the fixture varies, and whether the defect lives in the
    dimension it holds fixed.
    """

    def _store_with_pending_drops(self, tmp_path, n=2):
        from anneal_memory.store import Store

        store = Store(tmp_path / "memory.db")
        store.record("first", episode_type="observation")
        real = store._audit.log

        def boom(*args, **kwargs):
            raise OSError(28, "No space left on device")

        store._audit.log = boom
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(n):
                store.record(f"dropped{i}", episode_type="observation")
        store._audit.log = real
        assert store._audit._dropped_since_last == n
        return store

    def test_a_post_write_fsync_failure_does_not_corrupt_the_chain(self, tmp_path):
        """codex HIGH — reproduced before the fix, pinned after it.

        write + flush succeed, fsync raises EIO. The complete line is already
        on disk while ``_seq``/``_prev_hash``/the drop counter are unchanged, so
        the retry re-emits the SAME seq and prev_hash.

        MEASURED BEFORE THE FIX: seqs ``[0, 1, 1]``, dropped_before
        ``[None, 2, 3]`` — the pending drops counted twice AND the entry that
        actually landed counted as dropped — with ``verify()`` returning
        ``valid=False``. A durability hiccup reported as TAMPERING, by the
        record whose whole job is telling those apart.
        """
        import json

        from anneal_memory.audit import AuditTrail

        store = self._store_with_pending_drops(tmp_path, n=2)

        real_fsync = os.fsync

        def fsync_eio(fd):
            raise OSError(5, "EIO")

        os.fsync = fsync_eio
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                store.record("the ambiguous one", episode_type="observation")
        finally:
            os.fsync = real_fsync

        store.record("the retry", episode_type="observation")

        entries = [
            json.loads(line)
            for line in store._audit._active_path.read_text().splitlines()
            if line.strip()
        ]
        seqs = [e["seq"] for e in entries]
        assert len(seqs) == len(set(seqs)), f"duplicate seq on disk: {seqs}"
        assert AuditTrail.verify(store._path).valid, (
            "a post-write fsync failure broke the hash chain — a durability "
            "problem is now indistinguishable from tampering"
        )
        # The rolled-back entry counts as dropped exactly once: 2 + itself.
        assert entries[-1]["dropped_before"] == 3, entries[-1]

    def test_a_partial_write_is_rolled_back_not_left_to_concatenate(self, tmp_path):
        """The same seam, entered mid-line instead of at fsync.

        An ENOSPC part-way through the line leaves a truncated fragment that
        the next append concatenates with, producing one unparseable line and
        a permanent chain break. The pre-append size is restored instead.
        """
        import json

        from anneal_memory.audit import AuditTrail

        store = self._store_with_pending_drops(tmp_path, n=1)
        active = store._audit._active_path
        size_before = active.stat().st_size

        real_open = __builtins__["open"] if isinstance(__builtins__, dict) else open

        class HalfWriter:
            def __init__(self, fh):
                self._fh = fh

            def write(self, data):
                self._fh.write(data[: max(1, len(data) // 2)])
                raise OSError(28, "No space left on device")

            def __getattr__(self, name):
                return getattr(self._fh, name)

        import anneal_memory.audit as audit_mod

        def patched_open(path, mode="r", *args, **kwargs):
            fh = real_open(path, mode, *args, **kwargs)
            if "a" in mode and str(path) == str(active):
                return _Ctx(HalfWriter(fh), fh)
            return fh

        class _Ctx:
            def __init__(self, wrapper, fh):
                self._w, self._fh = wrapper, fh

            def __enter__(self):
                return self._w

            def __exit__(self, *exc):
                self._fh.close()
                return False

        audit_mod.open = patched_open  # type: ignore[assignment]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                store.record("the half-written one", episode_type="observation")
        finally:
            del audit_mod.open

        assert active.stat().st_size == size_before, (
            "a partial write was left on disk; the next append will "
            "concatenate with it into unparseable JSON"
        )
        store.record("the next one", episode_type="observation")
        for line in active.read_text().splitlines():
            if line.strip():
                json.loads(line)  # must all parse
        assert AuditTrail.verify(store._path).valid


def _audit_lines(active):
    """(events, seqs) off disk, malformed lines named rather than skipped."""
    events, seqs = [], []
    for line in active.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            e = json.loads(s)
            events.append(e.get("event"))
            seqs.append(e.get("seq"))
        except json.JSONDecodeError:
            events.append(f"MALFORMED({len(s)}B)")
            seqs.append(f"MALFORMED({len(s)}B)")
    return events, seqs


class TestAnAppendNeverMergesIntoATornTail:
    """L2 HIGH, filed 2026-09-07 and closed 2026-09-07 by the next seat.

    ``_read_last_valid_entry`` recovers ``seq``/``prev_hash`` from the last
    line that PARSES and leaves the unparseable tail in place. The next
    ``open(active, "a")`` then writes straight onto those bytes, and the
    merged line parses as nothing — **so the entry that is destroyed is the
    NEW one, not the torn one**, and the writer sees a successful append.

    ⛔ WHY IT WAS FILED RATHER THAN FIXED, AND WHY THAT PREMISE DID NOT
    SURVIVE RE-TESTING. The recorded reason was that the fix "is a
    recovery-time truncation — it DELETES bytes at open — which is not a
    thing to land unreviewed". That is an argument against ONE FIX SHAPE,
    and it was never an argument against the fix: the damage comes from the
    CONCATENATION, not from the fragment existing. Terminating the fragment
    costs one byte and deletes nothing.
    """

    def test_the_entry_after_a_torn_tail_survives_a_reopen(self, tmp_path):
        """The re-opening-process shape — the general case on the CLI.

        ``audit.py`` records that EVERY CLI INVOCATION OPENS AND CLOSES A
        STORE, so this is the shape an operator actually meets.

        ⛔ MUTATION-CHECKED 2026-09-07, mutant re-read off disk before the
        run: drop the ``needs_boundary`` prefix from ``payload`` in
        ``log()`` and this fails with the third event MISSING and
        ``verify()`` still reporting ``valid=True`` — which is the whole
        finding: the loss is silent.
        """
        db = tmp_path / "torn.db"
        AuditTrail(db).log("first")
        active = db.parent / "torn.audit.jsonl"
        AuditTrail(db).log("second")

        # A torn write: a partial line with NO terminating newline.
        with open(active, "a", encoding="utf-8") as f:
            f.write('{"v":1,"seq":2,"ts":"2026-09-07T00:00:00.0000')

        AuditTrail(db).log("third")          # the entry at risk
        AuditTrail(db).log("fourth")

        events, _ = _audit_lines(active)
        assert "third" in events, (
            f"the entry written after a torn tail was merged into it and "
            f"destroyed — events on disk: {events}"
        )
        assert events[:2] == ["first", "second"] and events[-1] == "fourth"

        r = AuditTrail.verify(db)
        assert r.valid, f"chain broken at {r.chain_break_at}: {r.error}"
        # ⚠ PAIRED POSITIVE — without it this test passes on a tree that
        # "fixed" the merge by DELETING the fragment, which is the fix this
        # change deliberately rejected. The evidence must still be there.
        assert r.skipped_lines == 1, (
            f"the torn bytes were removed rather than terminated "
            f"(skipped_lines={r.skipped_lines}). On a tamper-evident log a "
            f"repair that deletes is the wrong primitive — terminate the "
            f"fragment and leave it readable."
        )

    def test_the_guard_is_on_the_append_not_on_init(self, tmp_path):
        """PLACEMENT, not presence — the arm an init-time fix would fail.

        ``log()`` calls ``_initialize()`` only when ``_initialized`` is
        False, so a LONG-LIVED process that tore its own tail mid-run never
        re-initialises. A repair living in ``_initialize`` never fires for
        it and this shape stays broken; a repair on the APPEND covers both.

        ⛔ This is the arm that distinguishes the two candidate homes, and
        nothing else in this file does. ⚠ Mutation-checked BOTH ways: with
        the boundary prefix dropped it fails; with the repair moved into
        ``_initialize`` it also fails, while the sibling test above passes.
        """
        db = tmp_path / "live.db"
        trail = AuditTrail(db)
        trail.log("first")
        trail.log("second")
        active = db.parent / "live.audit.jsonl"

        assert trail._initialized is True, (
            "fixture precondition: this arm only grades placement while the "
            "trail is already initialised, so _initialize() cannot run again"
        )

        with open(active, "a", encoding="utf-8") as f:
            f.write('{"v":1,"seq":2,"ts":"2026-09-07T00:00:00.0000')

        trail.log("third")                   # SAME instance — no re-init

        events, _ = _audit_lines(active)
        assert "third" in events, (
            f"a long-lived process merged its next entry into its own torn "
            f"tail — an init-time repair cannot reach this. events: {events}"
        )


class TestAFailedRollbackDoesNotRewindMemoryPastDisk:
    """L2 HIGH, filed 2026-09-07 and closed 2026-09-07 by the next seat.

    The truncate is best-effort; the restore was unconditional. So a failed
    truncate left the entry ON DISK while memory was rewound to "nothing
    landed", and the caller's contracted retry reused the seq.

    ⛔ THE FIX RECORDED AT THE SITE WAS WRONG, AND WRONG IN THE DANGEROUS
    DIRECTION. It read: "leave memory ADVANCED — the entry is still on
    disk." That assumes the on-disk line is COMPLETE, which it is not when
    the failure was an ENOSPC mid-``write``. MEASURED 2026-09-07 with that
    fix in place: seqs ``[0, 1, MALFORMED, 3]``, ``verify(): valid=False`` —
    the exact false-tampering verdict the handler exists to prevent.
    Invalidating the cache instead asserts nothing about disk and is
    therefore correct in every branch.
    """

    @staticmethod
    def _sick_disk(monkeypatch, active, mode):
        """Ordinary exceptions only — NO terminal signal anywhere.

        ``mode='complete'``: fsync reports EIO after a full line landed.
        ``mode='partial'``:  write dies mid-line (ENOSPC).
        Both then fail the rollback's ``open`` with EROFS, same sick disk.

        ⛔ EACH INJECTION FIRES **ONCE** AND RECORDS THAT IT FIRED, AND THE
        FIRST VERSION OF THIS HELPER DID NEITHER — written by the same seat,
        in the same file, hours after it FOUND AND FIXED exactly this defect
        in ``test_the_rollback_truncates_before_it_restores`` and wrote a
        rule about it. Knowing the class does not immunise you against
        producing it.
        ⚡ AND CODEX (L3, 2026-09-07) NAMED THE TRIGGER THAT MAKES IT LIVE,
        WHICH IS ALREADY ON THIS REPO'S OWN OPEN LIST: *if ``log()`` gains an
        earlier directory fsync inside the guarded region, that call consumes
        the fault before any line is written* — the arm then passes without
        ever grading the complete-line ambiguity. The project tracker's item 2
        was precisely "add the ``_fsync_dir`` idiom to this module". **The latent
        defect was scheduled to be activated by this repo's next filed task.**
        ▶ So the counters are not bookkeeping: ``fired`` is asserted by the
        caller, and an injection that stops reaching its intended call site
        fails LOUDLY instead of quietly passing.
        """
        import builtins

        real_open, real_fsync = builtins.open, os.fsync
        armed = {"on": True, "write": 0, "fsync": 0, "rollback_open": 0}

        class _Sick:
            def __init__(self, f):
                self._f = f

            def write(self, s):
                if armed["on"] and mode == "partial" and not armed["write"]:
                    armed["write"] += 1
                    self._f.write(s[:60])
                    self._f.flush()
                    raise OSError(28, "No space left on device")
                return self._f.write(s)

            def __getattr__(self, n):
                return getattr(self._f, n)

        class _SickCtx:
            def __init__(self, f):
                self._f = f

            def __enter__(self):
                return _Sick(self._f.__enter__())

            def __exit__(self, *a):
                return self._f.__exit__(*a)

        def sick_open(path, mode_="r", *a, **kw):
            if armed["on"] and str(path) == str(active):
                if mode_ == "a":
                    return _SickCtx(real_open(path, mode_, *a, **kw))
                if mode_ == "r+b":
                    armed["rollback_open"] += 1
                    raise OSError(30, "Read-only file system")

            return real_open(path, mode_, *a, **kw)

        def sick_fsync(fd):
            # FIRE ONCE — see the class note in this helper's docstring.
            if armed["on"] and mode == "complete" and not armed["fsync"]:
                armed["fsync"] += 1
                raise OSError(5, "Input/output error")
            return real_fsync(fd)

        monkeypatch.setattr(builtins, "open", sick_open)
        monkeypatch.setattr(os, "fsync", sick_fsync)
        return armed

    @pytest.mark.parametrize("mode", ["complete", "partial"])
    def test_the_retry_after_a_failed_rollback_does_not_reuse_the_seq(
        self, tmp_path, monkeypatch, caplog, mode
    ):
        """⛔ MUTATION-CHECKED 2026-09-07, each mutant re-read off disk:

          restore unconditionally (delete the ``if truncated``) .......
            ``complete`` fails on ``[0, 1, 2, 2]`` / valid=False
          leave memory ADVANCED instead of invalidating (the fix that was
          recorded at the site) ......................................
            ``partial`` fails on ``[0, 1, MALFORMED, 3]`` / valid=False

        ⚠ THE TWO ARMS FAIL UNDER DIFFERENT MUTANTS AND THAT IS THE POINT.
        One mutant alone leaves the other arm green, so a single-arm test
        would have graded whichever half its author happened to write.
        """
        db = tmp_path / "sick.db"
        trail = AuditTrail(db)
        trail.log("first")
        trail.log("second")
        active = db.parent / "sick.audit.jsonl"

        armed = self._sick_disk(monkeypatch, active, mode)
        with caplog.at_level(logging.WARNING, logger="anneal-memory"):
            with pytest.raises(OSError):
                trail.log("third")
        armed["on"] = False

        # ⛔ THE INJECTIONS MUST HAVE REACHED THE SITES THEY NAME. Without
        # this the arm can pass having graded nothing — the failure mode
        # codex found in this file's other gates, asserted rather than
        # assumed.
        assert armed["rollback_open"] == 1, (
            "the rollback's open() was never reached, so the failed-truncate "
            "branch this test exists to grade never ran"
        )
        if mode == "complete":
            assert armed["fsync"] == 1, "the entry's fsync fault never fired"
        else:
            assert armed["write"] == 1, "the mid-line write fault never fired"

        assert any("audit rollback failed" in r.message for r in caplog.records), (
            "the rollback failed and left no breadcrumb — this is the branch "
            "an operator reaches with a red verdict and nothing to read"
        )

        trail.note_write_failure()           # caller contract: swallow, retry
        trail.log("retry")

        events, seqs = _audit_lines(active)
        real = [s for s in seqs if isinstance(s, int)]
        assert len(real) == len(set(real)), (
            f"the retry reused a seq already on disk: {seqs}. Memory was "
            f"rewound past what the failed truncate left behind."
        )
        assert "retry" in events, f"the retry entry never landed: {events}"

        r = AuditTrail.verify(db)
        assert r.valid, (
            f"a durability failure was read as TAMPERING — seqs {seqs}, "
            f"break at {r.chain_break_at}: {r.error}"
        )


class TestRecoveryHasAnAnchorOrRefusesToInitialise:
    """codex L3, 2026-09-07 — three ways ``_initialize`` claimed to have
    recovered when it had not. All three end in the same place: a false
    tampering verdict from ``verify()``, which is the one verdict this
    record exists to make impossible.
    """

    def test_a_torn_only_active_file_still_anchors_on_the_manifest(
        self, tmp_path
    ):
        """The zero-byte fix was scoped by symptom; this is the class.

        A nonempty active file holding no line that PARSES gives no chain
        anchor, exactly as a zero-byte one gives none — but the branch for
        it fell through on the constructor defaults and started a fresh
        chain from genesis after sealed files that ended elsewhere.

        ⛔ MUTATION-CHECKED 2026-09-07, mutant re-read off disk: drop the
        ``_seed_from_manifest()`` call from the no-valid-entry branch and
        this fails with ``Hash mismatch at seq 0: expected sha256:...,
        got sha256:GENESIS...``.

        ⛔ AND THIS CHANGE RETIRED THE SIBLING GATE'S MUTATION CLAIM, WHICH
        IS A COST AND IS RECORDED AS ONE. An earlier draft of this docstring
        cited "the zero-byte sibling stays green under that mutant" as a
        PAIRED POSITIVE proving correct scoping. **That was worthless as a
        control**: codex (L3, 2026-09-07) showed the sibling no longer
        discriminates that mutant — this gate does, in
        :meth:`test_the_zero_byte_fast_path_avoids_a_read_that_can_now_raise`
        below.
        ⚡ Because ``_seed_from_manifest()`` here catches the empty file as
        well, so the zero-byte clause stopped being load-bearing FOR
        CORRECTNESS the moment this branch was added. **A gate written and
        mutation-verified that morning became decoration by lunchtime,
        without being edited, while staying green** — the same shape as an
        answer invalidated by something that never touched it.
        ▶ The clause is KEPT because it is still load-bearing for a
        different property — it avoids a read that can now raise — and that
        property gets its own gate below rather than an obsolete claim.
        """
        db = tmp_path / "rot.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("before", {"i": i})
        trail._last_week = "1999-W01"          # force the weekly rotation
        trail.log("after_rotation", {})

        active = db.parent / "rot.audit.jsonl"
        # what a failed rollback on a freshly rotated file leaves behind
        active.write_text('{"v":1,"seq":4,"ts":"2026-09-07T00:00:00.0000')
        _first_append_never_completed(db)
        assert active.stat().st_size > 0, "fixture: must be NONEMPTY"

        fresh = AuditTrail(db)
        with fresh._operation_span():
            fresh._initialize()
        assert fresh._prev_hash != GENESIS_HASH, (
            "recovery restarted the chain from genesis over a torn-only "
            "active file, ignoring the sealed files the manifest names"
        )

        fresh.log("next", {})
        r = AuditTrail.verify(db)
        assert r.valid, f"false tampering verdict: {r.error}"

    def test_the_zero_byte_fast_path_avoids_a_read_that_can_now_raise(
        self, tmp_path, monkeypatch
    ):
        """What the ``st_size == 0`` clause still protects, now that
        ``_seed_from_manifest()`` covers its correctness case.

        Read errors propagate from the scan as of 2026-09-07. So on a sick
        disk an empty active file MUST NOT be routed through
        ``_read_last_valid_entry`` — there is nothing in it to read, and
        attempting the read turns a recoverable state into a raise.

        ⛔ MUTATION-CHECKED 2026-09-07, mutant re-read off disk: delete
        ``or active.stat().st_size == 0`` from ``_initialize`` and this
        fails with the injected OSError escaping. **This is the claim the
        sibling gate can no longer make** — it is stated here because the
        clause is now a durability guard rather than a correctness one.
        """
        import builtins

        db = tmp_path / "fast.db"
        trail = AuditTrail(db)
        for i in range(2):
            trail.log("before", {"i": i})
        trail._last_week = "1999-W01"
        trail.log("after_rotation", {})

        active = db.parent / "fast.audit.jsonl"
        active.write_text("")                      # the rolled-back state
        _first_append_never_completed(db)
        assert active.stat().st_size == 0

        real_open = builtins.open

        def sick_open(path, mode="r", *a, **kw):
            if str(path) == str(active) and "r" in mode and "+" not in mode:
                raise OSError(5, "Input/output error")
            return real_open(path, mode, *a, **kw)

        monkeypatch.setattr(builtins, "open", sick_open)
        fresh = AuditTrail(db)
        with fresh._operation_span():
            fresh._initialize()                        # must NOT raise
        monkeypatch.undo()

        assert fresh._initialized is True
        assert fresh._prev_hash != GENESIS_HASH, (
            "the fast path ran but did not anchor on the manifest"
        )

    @pytest.mark.parametrize(
        "exc",
        [OSError(5, "Input/output error")],
        ids=["OSError"],
    )
    def test_a_read_failure_during_recovery_is_not_an_empty_file(
        self, tmp_path, monkeypatch, exc
    ):
        """A failed scan must not be mistaken for a completed empty one.

        ``_read_last_valid_entry`` suppressed ``OSError`` and returned
        whatever it had found so far; ``_initialize`` then set
        ``_initialized = True`` on that partial answer. The failure is
        CORRELATED with the caller that most needs recovery — a rollback
        that already failed on this disk.

        ⛔ MUTATION-CHECKED 2026-09-07: restore the
        ``except (OSError, UnicodeDecodeError): pass`` around the scan and
        this fails — ``_initialize`` returns having "recovered" from a read
        that died, with ``_initialized`` True and ``_seq`` short.

        ⚠ **THE UnicodeDecodeError ARM RETIRED 2026-09-08 (diogenes), AND
        THIS IS THE COST STATED IN THE FINDING, NOT A QUIET DROP.** The
        scan now opens ``rb`` and decodes per line, so ``for raw in f``
        itself can never raise ``UnicodeDecodeError`` — only the explicit
        ``.decode()`` inside the loop can, and that is now CAUGHT AND
        SKIPPED, not propagated (a torn line is not a failed read). The
        injected-iterator shape this test used for that arm modelled a
        text-mode ``for line in f`` raising mid-iteration, which is no
        longer the code path; re-pointing it at bytes would test a
        scenario the source can't produce. The real behaviour — a torn
        multibyte tail on disk is skipped, not raised — is pinned by
        ``test_a_torn_multibyte_tail_is_skipped_not_raised`` below, using a
        real torn byte instead of an injected exception. OSError still
        must propagate, so that arm stays and is the only one left.
        """
        db = tmp_path / "eio.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("entry", {"i": i})
        active = db.parent / "eio.audit.jsonl"

        # The scan opens the active file through _open_regular since re-pass
        # f0b24290a7232c06, so the dying reader is injected there.
        real_open_regular = audit_module._open_regular
        state = {"armed": True}

        class _DyingReader:
            """Yields the first line, then the disk gives out."""

            def __init__(self, f):
                self._f = f
                self._n = 0

            def __iter__(self):
                return self

            def __next__(self):
                self._n += 1
                if self._n > 1:
                    raise exc
                return next(iter(self._f))

            def __getattr__(self, n):
                return getattr(self._f, n)

        class _Ctx:
            def __init__(self, f):
                self._f = f

            def __enter__(self):
                return _DyingReader(self._f.__enter__())

            def __exit__(self, *a):
                return self._f.__exit__(*a)

        def dying_open(path):
            if state["armed"] and str(path) == str(active):
                return _Ctx(real_open_regular(path))
            return real_open_regular(path)

        monkeypatch.setattr(audit_module, "_open_regular", dying_open)
        fresh = AuditTrail(db)
        with pytest.raises(type(exc)):
            with fresh._operation_span():
                fresh._initialize()
        assert state["armed"], "fixture never armed"
        assert fresh._initialized is False, (
            "the trail marked itself initialised after a scan that FAILED "
            "— the next append writes a chain derived from a partial read"
        )

    def test_a_torn_multibyte_tail_is_skipped_not_raised(self, tmp_path):
        """The class diogenes named HIGH (2026-09-08): propagation scoped
        by EXCEPTION TYPE instead of by what failed.

        A ``UnicodeDecodeError`` off a torn multibyte tail is not a failed
        read — it's the same "incomplete entry" shape ``json.JSONDecodeError``
        already gets skipped for four lines below in this same loop.
        Before the fix this raised out of ``_read_last_valid_entry``,
        ``_initialized`` stayed False, and ``_seed_from_manifest`` (added
        this same window for exactly this no-valid-entry case) never ran —
        every subsequent ``log()`` re-scanned and re-raised. Permanent,
        silent trail loss while the store kept writing.
        """
        db = tmp_path / "torn.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("before", {"i": i})
        trail._last_week = "1999-W01"          # force a weekly rotation
        trail.log("after_rotation", {})

        active = db.parent / "torn.audit.jsonl"
        # A JSON line cut one byte inside a multibyte character (⛔,
        # U+26D4) — the diogenes probe's arm B, the untested half of the
        # already-tested arm A (a torn ASCII tail).
        active.write_bytes(
            '{"v":1,"seq":4,"ts":"2026-09-07T00:00:00.0000⛔'.encode("utf-8")[:-1]
        )
        assert active.stat().st_size > 0, "fixture: must be NONEMPTY"
        _first_append_never_completed(db)

        fresh = AuditTrail(db)
        with fresh._operation_span():
            fresh._initialize()  # must NOT raise
        assert fresh._initialized is True
        assert fresh._prev_hash != GENESIS_HASH, (
            "a torn multibyte tail left the trail unanchored — recovery "
            "should fall back to the manifest, not stay uninitialised"
        )

        fresh.log("next", {})
        r = AuditTrail.verify(db)
        assert r.valid, f"false tampering verdict: {r.error}"

    def test_a_raising_log_handler_does_not_skip_the_invalidation(
        self, tmp_path, monkeypatch
    ):
        """Logging is an application callback; it can raise.

        The rollback's ``logger.warning`` ran BEFORE ``_initialized`` was
        cleared, so a handler that raised took the safe state with it and
        the next append reused the seq.

        ⛔ MUTATION-CHECKED 2026-09-07: move ``self._initialized = False``
        back below the ``logger.warning`` call and this fails on duplicate
        seqs with ``verify(): valid=False``.
        """
        import builtins

        db = tmp_path / "loud.db"
        trail = AuditTrail(db)
        trail.log("first")
        trail.log("second")
        active = db.parent / "loud.audit.jsonl"

        real_open, real_fsync = builtins.open, os.fsync
        armed = {"on": True, "fsync": 0, "rollback_open": 0}
        exploded = {"n": 0}

        def sick_open(path, mode="r", *a, **kw):
            if armed["on"] and str(path) == str(active) and mode == "r+b":
                armed["rollback_open"] += 1
                raise OSError(30, "Read-only file system")
            return real_open(path, mode, *a, **kw)

        def sick_fsync(fd):
            # FIRE ONCE, on the entry's own fsync.
            if armed["on"] and not armed["fsync"]:
                armed["fsync"] += 1
                raise OSError(5, "Input/output error")
            return real_fsync(fd)

        def exploding_log(level, msg, *a, **kw):
            # ⛔ SCOPED TO THE ROLLBACK WARNING. Exploding on EVERY
            # ``logger.warning`` grades more than this test claims and would
            # pass if some unrelated warning happened to fire first —
            # the same unscoped-injection class codex found across this
            # file's gates on 2026-09-07.
            if isinstance(msg, str) and "audit rollback failed" in msg:
                exploded["n"] += 1
                raise RuntimeError("a logging handler blew up")
            return None

        monkeypatch.setattr(builtins, "open", sick_open)
        monkeypatch.setattr(os, "fsync", sick_fsync)
        monkeypatch.setattr(audit_module.logger, "log", exploding_log)

        with pytest.raises(BaseException):
            trail.log("third")
        armed["on"] = False
        monkeypatch.undo()

        assert exploded["n"] == 1, (
            "the rollback warning never fired, so the raising-handler "
            "scenario this test names was never actually exercised"
        )
        assert armed["rollback_open"] == 1 and armed["fsync"] == 1

        trail.note_write_failure()
        trail.log("retry")

        _, seqs = _audit_lines(active)
        real = [s for s in seqs if isinstance(s, int)]
        assert len(real) == len(set(real)), (
            f"a raising log handler skipped the invalidation and the retry "
            f"reused a seq: {seqs}"
        )
        assert AuditTrail.verify(db).valid

    def test_note_write_failure_reports_no_location_when_invalidated(
        self, tmp_path, monkeypatch
    ):
        """Flagged by BOTH L3 seats — a knowingly-stale seq made durable.

        After a failed rollback ``_seq`` is deliberately stale until the
        next ``_initialize()``. ``note_write_failure`` handed it back, and
        ``Store`` folds it into the durable ``audit_last_failure`` record,
        so an operator is pointed at an entry that exists.

        ⛔ MUTATION-CHECKED 2026-09-07: drop the ``if self._initialized``
        guard and this fails — a seq is returned where the location is not
        known. The docstring already promises ``None`` means exactly that.
        """
        import builtins

        db = tmp_path / "loc.db"
        trail = AuditTrail(db)
        trail.log("first")
        trail.log("second")

        assert trail.note_write_failure() is not None, (
            "paired positive: a HEALTHY trail must still report the "
            "location, or this test passes on a method that always "
            "returns None"
        )
        trail._dropped_since_last = 0

        # ⛔ REACH THE STATE THROUGH A REAL FAILED ROLLBACK, NOT BY FLIPPING
        # THE FLAG. An earlier draft set ``_initialized = False`` by hand
        # after two healthy writes — where ``_seq`` is 2, disk ends at seq 1,
        # and 2 is therefore the CORRECT location. It asserted the guard
        # fires without ever creating the staleness the guard exists for,
        # so it could not distinguish "returns None when invalidated" from
        # "returns None usefully". Named by codex (L3, 2026-09-07).
        active = db.parent / "loc.audit.jsonl"
        real_open, real_fsync = builtins.open, os.fsync
        armed = {"on": True, "fsync": 0, "rollback_open": 0}

        def sick_open(path, mode="r", *a, **kw):
            if armed["on"] and str(path) == str(active) and mode == "r+b":
                armed["rollback_open"] += 1
                raise OSError(30, "Read-only file system")
            return real_open(path, mode, *a, **kw)

        def sick_fsync(fd):
            if armed["on"] and not armed["fsync"]:
                armed["fsync"] += 1
                raise OSError(5, "Input/output error")
            return real_fsync(fd)

        monkeypatch.setattr(builtins, "open", sick_open)
        monkeypatch.setattr(os, "fsync", sick_fsync)
        with pytest.raises(OSError):
            trail.log("third")
        monkeypatch.undo()
        armed["on"] = False

        assert armed["fsync"] == 1 and armed["rollback_open"] == 1
        assert trail._initialized is False, (
            "fixture precondition: the failed rollback must have invalidated"
        )
        # the entry IS on disk at seq 2 — the stale value would name it
        _, seqs = _audit_lines(active)
        assert 2 in seqs, f"fixture: seq 2 should be on disk, got {seqs}"

        assert trail.note_write_failure() is None, (
            f"a seq known to be stale was handed back to be persisted as "
            f"the durable location of the gap — and seq 2 is ON DISK "
            f"({seqs}), so it names an entry that exists"
        )


class TestDiogenes20260909StillOpen:
    """diogenes, 2026-09-09 — the two real-code items from the STILL OPEN
    (9) slot at HEAD 43cea97 that were not test-covered when filed, plus
    two real HIGH/MED findings codex (L3) raised against this window's
    own fix on 2026-09-13.
    """

    def test_manifest_readers_reject_a_non_object_root(self, tmp_path):
        """HIGH, codex L3 2026-09-13 against ``audit.py:762``. A
        syntactically valid JSON document whose root isn't an object
        (``null``, a list, a bare number) parsed fine under every
        manifest reader's exception tuple and then crashed with
        ``AttributeError``/``TypeError`` at the first ``.get()`` —
        uncaught, because the tuples only expected parse/decode
        failures. Measured: ``json.loads(b"null")`` then ``.get(...)``
        raises ``AttributeError``.

        ⛔ MUTATION-CHECKED: replace ``_parse_manifest_bytes``'s
        ``isinstance(manifest, dict)`` check with a bare ``return
        manifest`` and this fails with an uncaught ``AttributeError``
        instead of a clean ``AuditVerifyResult``.
        """
        db = tmp_path / "non_object_root.db"
        trail = AuditTrail(db)
        trail.log("before", {"i": 0})
        trail._manifest_path.write_bytes(b"null")

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        assert result.error is not None and "Corrupt manifest" in result.error

    def test_seed_from_manifest_degrades_on_invalid_utf8_that_json_loads_bytes_tolerates(
        self, tmp_path
    ):
        """MED, codex L3 2026-09-13 against ``audit.py:1020``.
        ``json.loads(bytes)`` decodes via ``surrogatepass``, which does
        NOT raise on a byte sequence that is invalid strict UTF-8 but
        happens to be a valid lone-surrogate encoding — so the
        2026-09-09 fix's own premise ("bytes, not text: json.loads
        raises UnicodeDecodeError alongside JSONDecodeError from one
        call") was false for this shape. Measured:
        ``json.loads(b'{"active_last_hash":"\\xed\\xa0\\x80",...}')``
        parses without raising, producing ``'\\ud800'`` in the field.

        ⛔ MUTATION-CHECKED: change ``_parse_manifest_bytes`` back to
        ``json.loads(raw)`` (bytes, not ``raw.decode("utf-8")`` first)
        and this fails — the corrupt anchor is silently accepted instead
        of degrading to genesis.
        """
        db = tmp_path / "surrogate.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})
        assert trail._prev_hash != GENESIS_HASH

        # A byte sequence that is invalid strict UTF-8 (an unpaired
        # UTF-8-encoded surrogate) but that json.loads(bytes) accepts
        # via surrogatepass without raising.
        trail._manifest_path.write_bytes(
            b'{"active_last_hash":"\xed\xa0\x80","active_last_seq":7,'
            b'"files":[]}'
        )

        # ⚖ HYBRID (Phill, 2026-09-13): a corrupt manifest is quarantined, not
        # degraded to genesis; with no sealed file to seed from, seeding refuses.
        with pytest.raises(audit_module._ManifestQuarantined):
            with trail._operation_span():
                trail._seed_from_manifest(adopted=True)

        assert trail._prev_hash == GENESIS_HASH, (
            "a manifest field containing an invalid-UTF-8-derived lone "
            "surrogate was silently accepted as the chain anchor instead "
            "of being treated as corrupt"
        )
        assert trail._seq == 0

    def test_manifest_readers_degrade_to_genesis_on_a_torn_multibyte(
        self, tmp_path
    ):
        """HIGH ``audit.py:1016`` — the window titled ``bbc79f4``
        "read-error propagation stops being scoped by exception type" and
        the manifest reader was still scoped by exception type: a torn
        multibyte tail raises ``UnicodeDecodeError`` before ``json.loads``
        is ever reached, and that matches none of the three manifest
        readers' catch tuples. Driven through the real CLI-facing entry
        point, ``AuditTrail.verify()`` tracebacked instead of reporting a
        corrupt manifest.

        ⛔ MUTATION-CHECKED: revert ``verify()``'s manifest read from
        ``read_bytes()``/``(JSONDecodeError, UnicodeDecodeError, KeyError)``
        back to ``read_text(encoding="utf-8")``/``(JSONDecodeError,
        KeyError)`` and this raises ``UnicodeDecodeError`` instead of
        returning a result.
        """
        db = tmp_path / "manifest_tear.db"
        trail = AuditTrail(db)
        trail.log("before", {"i": 0})

        manifest_path = trail._manifest_path
        valid_manifest = json.dumps({
            "version": 1,
            "db_path": db.name,
            "active_file": trail._active_path.name,
            "active_last_hash": GENESIS_HASH,
            "active_last_seq": 0,
            "files": [],
        }).encode("utf-8")
        # A torn multibyte tail (⛔, U+26D4) appended to otherwise-valid
        # manifest bytes — a byte sequence that is not valid UTF-8.
        manifest_path.write_bytes(valid_manifest + "⛔".encode("utf-8")[:-1])

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        assert result.error is not None and "Corrupt manifest" in result.error

    def test_seed_from_manifest_resets_to_genesis_on_an_unparseable_manifest(
        self, tmp_path
    ):
        """MEDIUM ``audit.py:946`` (carried) + a MEDIUM from the project
        tracker — ``_seed_from_manifest``'s
        genesis reset was completely ungraded: a mutant deleting
        ``self._prev_hash = GENESIS_HASH; self._seq = 0`` passed the full
        suite unchanged (measured 2026-09-09: 1899 passed / 5 skipped,
        byte-identical to baseline). The record's claim that "the existing
        manifest-corruption fixtures cover the parse-failure path" was
        asserted, not run — a mutant deleting the JSON-decode degrade
        left 172 passed / exit 0, zero red.

        ⛔ MUTATION-CHECKED: delete either reset line at the top of
        ``_seed_from_manifest`` and this fails — the trail is DIRTY
        (non-genesis ``_prev_hash``/``_seq``) before the corrupt manifest
        is read, so a missing reset leaves the dirty values standing
        instead of anchoring on genesis.
        """
        db = tmp_path / "seed_reset.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})
        assert trail._prev_hash != GENESIS_HASH
        assert trail._seq != 0

        trail._manifest_path.write_text("{not valid json", encoding="utf-8")

        # ⚖ HYBRID (Phill, 2026-09-13): the unparseable manifest is quarantined
        # and, with no sealed tail, seeding refuses — but the dirty state must
        # already have been reset by the time it does.
        with pytest.raises(audit_module._ManifestQuarantined):
            with trail._operation_span():
                trail._seed_from_manifest(adopted=True)

        assert trail._prev_hash == GENESIS_HASH, (
            "an unparseable manifest left the dirty chain state standing "
            "instead of resetting to genesis"
        )
        assert trail._seq == 0

    def test_the_early_return_rotation_path_does_not_reset_seq(
        self, tmp_path
    ):
        """MEDIUM ``audit.py:800`` — the seq-monotonicity comment at
        ``verify()`` claimed rotation ALWAYS restarts ``_seq`` at 0.
        False on ``_rotate_if_needed``'s early-return branch (active
        file missing at rotation time): that branch runs orphan adoption
        and advances ``_last_week`` without touching ``self._seq`` at
        all — only the sealing path resets it. Pins the corrected claim
        so a future edit that makes the branches agree cannot silently
        re-break ``verify()``'s per-file assumption.

        ⚠ CORRECTED 2026-09-13 (codex L3 MED, against the first draft of
        this test): the original fixture bare-``unlink()``ed the active
        file, which destroys the three entries with no orphan left for
        ``_adopt_orphaned_files()`` to find — not the crash shape the
        early-return branch's own docstring describes (:1153: rename
        succeeded, gzip/manifest update did not). Fixed to rename the
        active file to the sealed name first, matching that documented
        shape, and to close with an actual ``log()`` + ``verify()`` so
        the fixture proves the chain stays valid, not merely that one
        attribute was untouched.

        ⛔ MUTATION-CHECKED: add ``self._seq = 0`` to the early-return
        branch and this fails.
        """
        db = tmp_path / "early_return.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("before", {"i": i})
        assert trail._seq == 3

        # The documented crash shape (audit.py:1153): rename() succeeded,
        # the process died before gzip + manifest update, so a sealed
        # orphan sits on disk and the active file is genuinely gone.
        real_period = trail._last_week
        sealed_name = f"early_return.audit.{real_period}.jsonl"
        trail._active_path.rename(trail._active_path.parent / sealed_name)
        trail._last_week = "1999-W01"  # force the rotation check to fire

        with trail._operation_span():
            trail._rotate_if_needed()

        # Re-pinned 2026-10-03 (orphan L3 r1, codex HIGH): this branch now
        # re-seeds from the manifest instead of keeping cached chain state, so
        # _seq is what a fresh open of the same disk state would seed.
        assert trail._seq == trail._load_manifest()["active_last_seq"]

        trail.log("next", {})
        result = AuditTrail.verify(db)
        assert result.valid, f"false tampering verdict: {result.error}"


class TestFixDiffRound2Ac055fb:
    """codex + complement L3, 2026-09-13, second fix-diff pass — three
    real findings against ``ac055fb`` (the first fix-diff, which itself
    closed two real findings against the original 09-09 fix). The class
    kept surfacing new instances of itself inside its own fix each
    round, which is the point of re-reviewing a fix rather than trusting
    it because it closed the finding that prompted it.
    """

    def test_verify_decodes_before_parsing_an_entry_line(self, tmp_path):
        """HIGH, complement L3. ``verify()``'s per-entry loop called
        ``json.loads(line)`` on raw bytes (tolerant of invalid-strict-
        UTF-8-but-surrogatepass-valid sequences), then re-decoded the
        same bytes strictly OUTSIDE the try/except with a comment
        claiming that was "safe" — it wasn't, because ``json.loads``
        succeeding does not prove ``bytes.decode("utf-8")`` (strict)
        will. Measured: ``json.loads(b'{"a":"\\xed\\xa0\\x80"}')``
        parses; ``.decode("utf-8")`` on the same bytes raises. A crafted
        entry line crashed ``verify()`` with an uncaught
        ``UnicodeDecodeError`` instead of returning a skipped-line
        result.

        ⛔ MUTATION-CHECKED: move the decode back outside the try (after
        ``json.loads(line)`` on bytes) and this raises instead of
        returning a result.
        """
        db = tmp_path / "entry_surrogate.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        active = trail._active_path
        lines = active.read_bytes().splitlines()
        assert len(lines) == 1
        # A JSON entry line whose only field value is the same invalid-
        # strict-UTF-8-but-surrogatepass-valid byte sequence used above.
        bad_line = b'{"v":1,"seq":1,"ts":"x","event":"bad",' \
            b'"actor":"a","prev_hash":"\xed\xa0\x80"}'
        active.write_bytes(lines[0] + b"\n" + bad_line + b"\n")

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is True, f"unexpected: {result.error}"
        assert result.skipped_lines == 1, (
            "the malformed entry line should be counted as skipped, not "
            "crash the walk"
        )

    def test_rotation_sealing_decodes_before_parsing_a_torn_entry(
        self, tmp_path
    ):
        """MED, complement L3 — the same decode-outside-try class as the
        HIGH above, in the rotation sealing path's gzip loop. Pre-
        existing (untouched by the 2026-09-09 or first fix-diff
        commits), needs a torn active-file tail that survived its own
        rollback truncate to reach — rare, but the same shape, fixed in
        the same pass.

        ⛔ MUTATION-CHECKED: move the decode back outside the try (before
        ``entry_count += 1`` check, as ``line.decode("utf-8").strip()``)
        and this raises ``UnicodeDecodeError`` out of ``_rotate_if_needed``
        instead of sealing the file with the malformed line counted but
        skipped for timestamp extraction.
        """
        db = tmp_path / "seal_torn.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        active = trail._active_path
        good_line = active.read_bytes().rstrip(b"\n")
        bad_line = b'{"ts":"\xed\xa0\x80"}'
        active.write_bytes(good_line + b"\n" + bad_line + b"\n")

        trail._last_week = "1999-W01"  # force the weekly rotation

        with trail._operation_span():
            trail._rotate_if_needed()  # must NOT raise

        sealed = active.parent / "seal_torn.audit.1999-W01.jsonl.gz"
        assert sealed.exists()

    def test_parse_manifest_bytes_rejects_wrong_field_types(self, tmp_path):
        """HIGH, codex L3, second pass. A manifest whose root is an
        object but whose FIELDS carry the wrong type parsed fine past
        the first fix-diff's root-only validation and then crashed
        downstream: ``{"chain_anchor": 1}`` degrades ``verify()`` into
        ``expected_hash[:20]`` on an int (``TypeError``, uncaught).

        ⛔ MUTATION-CHECKED: remove the ``chain_anchor``/``active_last_hash``
        field-type check from ``_parse_manifest_bytes`` and this fails
        with an uncaught ``TypeError`` instead of a clean
        ``AuditVerifyResult``.
        """
        db = tmp_path / "bad_field_type.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        trail._manifest_path.write_text(
            '{"chain_anchor": 1, "files": []}', encoding="utf-8"
        )

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        assert result.error is not None and "Corrupt manifest" in result.error


class TestFixDiffRound3EntryLineTypeSweep:
    """complement + codex L3, round 3, 2026-09-13 — the fan-in asked for
    a full sweep after two rounds each found the next site of the same
    class (bytes parsed as JSON without a strict decode first, and
    without validating the parsed shape). This class covers the four
    ``audit.py`` entry-line readers newly routed through the shared
    ``_require_entry_dict`` helper; ``cli.py``'s ``cmd_audit`` (a fourth
    manifest reader plus its own entry-line reader, never touched by any
    prior round) is covered in ``tests/test_cli.py::TestCmdAudit``.
    """

    def test_verify_skips_a_non_object_entry_line(self, tmp_path):
        """``verify()``'s entry loop parsed the line and called
        ``.get("prev_hash")``/``.get("seq")`` without checking the
        result was an object — a line that parses to a list crashed
        with an uncaught ``AttributeError``.

        ⛔ MUTATION-CHECKED: replace ``_require_entry_dict(json.loads(line))``
        with a bare ``json.loads(line)`` at this site and this raises
        instead of counting the line as skipped.
        """
        db = tmp_path / "entry_non_object.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        active = trail._active_path
        active.write_bytes(active.read_bytes() + b"[1, 2, 3]\n")

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is True, f"unexpected: {result.error}"
        assert result.skipped_lines == 1

    def test_initialize_skips_a_last_valid_line_that_is_not_an_object(
        self, tmp_path
    ):
        """``_read_last_valid_entry`` validated only that a line PARSED,
        not that it parsed to an object — ``_initialize`` then called
        ``.get("seq", 0)`` on whatever came back. A file whose only line
        is valid JSON but not an object (``[1, 2, 3]``) crashed recovery
        with an uncaught ``AttributeError`` instead of falling through to
        the manifest, exactly like an empty or all-malformed file would.

        ⛔ MUTATION-CHECKED: revert ``_read_last_valid_entry`` to bare
        ``json.loads(stripped)`` (no ``_require_entry_dict``) and this
        raises instead of anchoring on genesis.
        """
        db = tmp_path / "recovery_non_object.db"
        active = db.parent / "recovery_non_object.audit.jsonl"
        active.parent.mkdir(parents=True, exist_ok=True)
        active.write_bytes(b"[1, 2, 3]\n")

        trail = AuditTrail(db)
        with trail._operation_span():
            trail._initialize()  # must NOT raise

        assert trail._initialized is True
        assert trail._prev_hash == GENESIS_HASH, (
            "a non-object 'valid JSON' line should be treated the same "
            "as no valid entry at all"
        )

    def test_adopt_orphaned_files_skips_a_non_object_entry_line(
        self, tmp_path
    ):
        """``_adopt_orphaned_files``'s per-line loop called
        ``e.get("ts", "")`` without checking ``e`` was an object — an
        orphan file with a non-object JSON line crashed adoption with
        an uncaught ``AttributeError``.

        ⛔ MUTATION-CHECKED: revert to bare
        ``e = json.loads(stripped_str)`` (no ``_require_entry_dict``)
        and this raises instead of adopting the orphan with the
        malformed line's timestamp simply not counted.
        """
        db = tmp_path / "orphan_non_object.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})
        active = trail._active_path

        # An orphan: renamed as if rotation had sealed it, with a
        # trailing line that parses but isn't an object.
        orphan = active.parent / "orphan_non_object.audit.1999-W01.jsonl"
        active.rename(orphan)
        orphan.write_bytes(orphan.read_bytes() + b"[1, 2, 3]\n")

        fresh = AuditTrail(db)
        with fresh._operation_span():
            fresh._adopt_orphaned_files()  # must NOT raise

        manifest = fresh._load_manifest()
        assert any(
            f["filename"] == orphan.name for f in manifest.get("files", [])
        ), "the orphan should still be adopted despite the trailing junk line"

    def test_rotation_sealing_skips_a_non_object_entry_line(self, tmp_path):
        """The rotation-sealing gzip loop called ``e.get("ts", "")``
        without checking ``e`` was an object — a non-object JSON line in
        the file being sealed crashed rotation with an uncaught
        ``AttributeError``.

        ⛔ MUTATION-CHECKED: revert to bare
        ``e = json.loads(line.decode("utf-8").strip())`` (no
        ``_require_entry_dict``) and this raises out of
        ``_rotate_if_needed`` instead of sealing the file.
        """
        db = tmp_path / "seal_non_object.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        active = trail._active_path
        active.write_bytes(active.read_bytes() + b"[1, 2, 3]\n")

        trail._last_week = "1999-W01"  # force the weekly rotation

        with trail._operation_span():
            trail._rotate_if_needed()  # must NOT raise

        sealed = active.parent / "seal_non_object.audit.1999-W01.jsonl.gz"
        assert sealed.exists()


class TestFixDiffRound4FieldTypeCompleteness:
    """complement + codex L3, round 4, 2026-09-13 — the sweep's own
    validators had gaps: a bool where an int was expected, a filename
    resolving to the audit directory, a missing (not merely wrong-typed)
    ``"files"`` key crashing the two writer call sites, and entry-line
    field types (``prev_hash``/``seq``/``ts``) never checked past the
    root.
    """

    def test_active_last_seq_rejects_a_bool(self, tmp_path):
        """MED, codex. ``bool`` is an ``int`` subclass in Python, so
        ``isinstance(x, int)`` accepted ``true``/``false`` for
        ``active_last_seq`` — ``_seed_from_manifest`` then set
        ``self._seq = True``, and the next entry was written with
        ``"seq": true``, which ``verify()`` also accepted as a valid int.

        ⛔ MUTATION-CHECKED: drop the ``isinstance(seq, bool)`` exclusion
        from ``_parse_manifest_bytes`` and this fails — the manifest is
        accepted instead of degrading to genesis.
        """
        db = tmp_path / "bool_seq.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        trail._manifest_path.write_text(
            '{"active_last_hash": "sha256:GENESIS", '
            '"active_last_seq": true, "files": []}',
            encoding="utf-8",
        )

        # ⚖ HYBRID (Phill, 2026-09-13): rejected means quarantined; with no
        # sealed tail to seed from, seeding refuses instead of guessing genesis.
        with pytest.raises(audit_module._ManifestQuarantined):
            with trail._operation_span():
                trail._seed_from_manifest(adopted=True)

        assert trail._prev_hash == GENESIS_HASH, (
            "a boolean active_last_seq should be rejected as corrupt, "
            "not accepted as an int"
        )
        assert trail._seq == 0
        assert not isinstance(trail._seq, bool)

    def test_manifest_rejects_an_empty_filename(self, tmp_path):
        """HIGH, codex. ``{"filename": ""}`` resolved to the audit
        DIRECTORY itself (``audit_dir / ""`` == ``audit_dir``), which
        ``.exists()`` returns ``True`` for — so ``verify()`` then called
        ``open(audit_dir, "rb")`` and crashed with an uncaught
        ``IsADirectoryError`` instead of reporting "Corrupt manifest."

        ⛔ MUTATION-CHECKED: drop the ``f["filename"]`` truthiness check
        from ``_parse_manifest_bytes`` and this fails — the manifest is
        accepted and ``verify()`` raises ``IsADirectoryError`` instead of
        returning a result.
        """
        db = tmp_path / "empty_filename.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        trail._manifest_path.write_text(
            '{"files": [{"filename": ""}]}', encoding="utf-8"
        )

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        assert result.error is not None and "Corrupt manifest" in result.error

    def test_manifest_missing_files_key_does_not_crash_rotation(
        self, tmp_path
    ):
        """HIGH, complement. ``_parse_manifest_bytes`` validated
        ``"files"``'s type ONLY IF THE KEY WAS PRESENT, never requiring
        it to exist — a manifest that's a valid object but omits
        ``"files"`` entirely parsed clean, then crashed
        ``_rotate_if_needed``'s unguarded ``manifest["files"].append(...)``
        with a ``KeyError`` (the reader sites already used
        ``.get("files", [])`` and were unaffected).

        ⛔ MUTATION-CHECKED: revert ``_parse_manifest_bytes`` to only
        validate ``"files"`` inside an ``if "files" in manifest:`` guard
        (no normalization) and this fails with an uncaught ``KeyError``
        instead of sealing the file.
        """
        db = tmp_path / "missing_files_key.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        # A valid object manifest that simply omits "files".
        trail._manifest_path.write_text(
            '{"version": 1, "active_last_hash": "sha256:GENESIS", '
            '"active_last_seq": 0}',
            encoding="utf-8",
        )

        trail._last_week = "1999-W01"  # force the weekly rotation
        with trail._operation_span():
            trail._rotate_if_needed()  # must NOT raise

        manifest = trail._load_manifest()
        assert isinstance(manifest.get("files"), list)
        assert len(manifest["files"]) == 1

    def test_verify_rejects_a_non_string_prev_hash(self, tmp_path):
        """HIGH, codex. ``entry.get("prev_hash", "")`` was never
        type-checked — ``{"prev_hash": 1}`` reached
        ``actual_prev[:20]`` in the hash-mismatch error message and
        crashed with an uncaught ``TypeError``.

        ⛔ MUTATION-CHECKED: drop the ``prev_hash`` check from
        ``_require_entry_dict`` and this fails — the malformed entry is
        treated as a value instead of being skipped.
        """
        db = tmp_path / "bad_prev_hash.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        active = trail._active_path
        active.write_bytes(
            active.read_bytes()
            + b'{"v":1,"seq":1,"ts":"x","event":"bad","actor":"a",'
            b'"prev_hash":1}\n'
        )

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is True, f"unexpected: {result.error}"
        assert result.skipped_lines == 1

    def test_initialize_rejects_a_non_int_seq_on_recovery(self, tmp_path):
        """HIGH, codex. ``_initialize()``'s
        ``last_entry.get("seq", 0) + 1`` was never type-checked — a
        string ``seq`` crashed recovery with an uncaught ``TypeError``.

        ⛔ MUTATION-CHECKED: drop the ``seq`` check from
        ``_require_entry_dict`` and this fails.
        """
        db = tmp_path / "bad_seq_recovery.db"
        active = db.parent / "bad_seq_recovery.audit.jsonl"
        active.parent.mkdir(parents=True, exist_ok=True)
        active.write_bytes(
            b'{"v":1,"seq":"not-an-int","ts":"2026-01-01T00:00:00.0000Z",'
            b'"event":"bad","actor":"a","prev_hash":"sha256:GENESIS"}\n'
        )

        trail = AuditTrail(db)
        with trail._operation_span():
            trail._initialize()  # must NOT raise

        assert trail._initialized is True
        assert trail._prev_hash == GENESIS_HASH, (
            "an entry with a non-int seq should be treated as no valid "
            "entry, not crash recovery"
        )


class TestFixDiffRound5DotFilenamesAndTextRenderFields:
    """complement + glm (consensus) + codex, round 5, 2026-09-13 — the
    round-4 filename hardening was itself incomplete, and the entry
    field-type sweep missed the two fields the CLI's text (non-JSON)
    rendering path dereferences unsafely.
    """

    def test_manifest_rejects_dot_and_dotdot_filenames(self, tmp_path):
        """HIGH, complement + glm (independent consensus). ``"."`` and
        ``".."`` are nonempty and contain no path separator, so both
        passed round 4's filename check — and both resolve to a
        directory the same way an empty string did (``audit_dir / "."``
        is ``audit_dir`` itself), reproducing the identical uncaught
        ``IsADirectoryError`` round 4 was supposed to close.

        ⛔ MUTATION-CHECKED: drop the ``not in (".", "..")`` clause from
        ``_parse_manifest_bytes`` and this fails — ``verify()`` raises
        ``IsADirectoryError`` instead of returning a result.
        """
        db = tmp_path / "dot_filename.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        trail._manifest_path.write_text(
            '{"files": [{"filename": ".."}]}', encoding="utf-8"
        )

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        assert result.error is not None and "Corrupt manifest" in result.error

    # ⚠ CORRECTED 2026-09-13: the ``data``/``event`` non-dict/non-str
    # crash sites are in ``cli.py``'s TEXT (non-``--json``) rendering
    # path, not in ``AuditTrail.verify()`` — verify() never dereferences
    # either field. A first draft of these two tests went through
    # ``verify()`` and passed for the WRONG reason (a hash mismatch from
    # a hand-crafted ``prev_hash``, not the crash being tested for).
    # Moved to ``tests/test_cli.py::TestCmdAudit`` where the vulnerable
    # code actually runs.


class TestFixDiffRound6WriterReaderConsistency:
    """complement + codex L3, round 6, 2026-09-13 — a real HIGH still in
    the twin of a fix landed the same round, plus a writer/reader schema
    mismatch the round-5 sweep created without noticing.
    """

    def test_verify_survives_an_unreadable_manifest(self, tmp_path, monkeypatch):
        """HIGH, complement. ``verify()``'s manifest read lacked
        ``OSError`` — the exact twin of `cmd_audit`'s round-4 fix, on
        the classmethod every "is this trail intact" check depends on.

        ⛔ MUTATION-CHECKED: drop ``OSError`` from the except tuple and
        this raises ``PermissionError`` instead of returning a result.
        """
        db = tmp_path / "unreadable_manifest.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        manifest_path = trail._manifest_path
        manifest_path.write_text('{"files": []}', encoding="utf-8")
        # Every audit-file read goes through _read_regular_bytes / _open_regular
        # since re-pass f0b24290a7232c06, so the failure is injected there.
        real_read_bytes = audit_module._read_regular_bytes

        def sick_read_bytes(path):
            if path == manifest_path:
                raise PermissionError(13, "Permission denied")
            return real_read_bytes(path)

        monkeypatch.setattr(audit_module, "_read_regular_bytes", sick_read_bytes)

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        # anneal-memory#80: a file it may not read is not called damaged.
        assert result.error is not None and "Unreadable manifest" in result.error

    def test_manifest_filename_must_match_the_sealed_pattern(self, tmp_path):
        """HIGH, codex. The filename blacklist (empty, path separators,
        ``.``/``..``) could never close the general case: any basename
        matching an EXISTING REGULAR FILE that isn't a legitimate sealed
        audit file (this ``is_file()`` alone cannot distinguish from a
        real one) passes it, then gets read and hash-chain-walked as if
        it were audit data. Replaced with a positive requirement
        matching the shape ``_rotate_if_needed`` is the only thing that
        generates.

        ⛔ MUTATION-CHECKED: revert to the blacklist form (drop the
        ``_is_sealed_filename`` check) and this fails — an unrelated
        existing file is accepted as a sealed audit file instead of
        being rejected.
        """
        db = tmp_path / "subdir_filename.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        decoy = trail._active_path.parent / "notes.txt"
        decoy.write_text("not an audit file", encoding="utf-8")
        trail._manifest_path.write_text(
            '{"files": [{"filename": "notes.txt"}]}', encoding="utf-8"
        )

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        assert result.error is not None and "Corrupt manifest" in result.error

    def test_manifest_rejects_a_duplicate_filename(self, tmp_path):
        """MED, codex. A manifest listing the same sealed file twice
        passed every per-record check and made every reader walk that
        file twice — doubled totals in `cmd_audit`, a duplicated
        hash-chain segment in `verify()`.

        ⛔ MUTATION-CHECKED: drop the duplicate-filename check from
        ``_parse_manifest_bytes`` and this fails — the manifest is
        accepted instead of rejected.
        """
        db = tmp_path / "dup_filename.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("before", {"i": i})
        trail._last_week = "1999-W01"
        trail.log("after_rotation", {})

        sealed_name = "dup_filename.audit.1999-W01.jsonl.gz"
        assert (trail._active_path.parent / sealed_name).exists()

        manifest = trail._load_manifest()
        manifest["files"] = manifest["files"] * 2
        with trail._operation_span():
            trail._save_manifest(manifest)

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        # Discriminator is the ERROR SHAPE, not bare invalidity: without
        # the dedup guard, verify() still ends up valid=False (walking the
        # sealed file twice re-chains from GENESIS a second time and trips
        # a hash mismatch) — codex's own named harm, "a duplicated
        # hash-chain segment" — so bare invalidity can't tell the fix from
        # the mutant. The guard's own early return names it explicitly.
        assert result.error is not None and "Corrupt manifest" in result.error

    def test_log_rejects_a_non_string_event_before_writing(self, tmp_path):
        """HIGH, codex + fan-in: writer/reader schema mismatch.
        ``log()`` enforced nothing at runtime (``event: str`` was a type
        hint only) while every READER now rejects the same shape via
        ``_require_entry_dict`` — so a caller passing a non-str
        ``event`` wrote a record that recovery then treats as NOT A
        VALID ENTRY, silently resetting the chain to genesis and
        reusing ``seq``. ``log()`` now calls the SAME validator before
        writing, so writer and reader cannot disagree by construction.

        ⛔ MUTATION-CHECKED: drop the ``_require_entry_dict(entry)`` call
        from ``log()`` and this fails — the malformed entry is written
        successfully instead of being refused.
        """
        db = tmp_path / "bad_write.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        with pytest.raises(TypeError):
            trail.log([], {"i": 1})  # type: ignore[arg-type]

        # the trail must be exactly as it was before the refused write
        assert trail._seq == 1
        result = AuditTrail.verify(db)
        assert result.valid is True
        assert result.total_entries == 1
    # test_cmd_audit_survives_a_file_removed_mid_iteration lives in
    # tests/test_cli.py::TestCmdAudit — it needs that file's fixtures
    # and imports cmd_audit directly.


class TestFixDiffRound7OneFilenameLanguage:
    """complement + glm + codex L3, round 7 (input_id acb99206c42693f8),
    2026-09-13 — the round-6 filename regex was a DIFFERENT language from
    what rotation and orphan adoption write, so a writer could put a name
    into the manifest that the next read rejected, and the fresh-manifest
    fallback then wiped history. Both reproduced by running them before
    any seat reported them.
    """

    @staticmethod
    def _rotate(trail, week):
        trail._last_week = week
        trail.log("after_rotation", {"week": week})

    def test_dot_prefixed_database_rotates_without_losing_manifest_history(self, tmp_path):
        """HIGH. ``.vault.db`` generates ``.vault.audit.<week>.jsonl.gz``;
        round 6's regex refused a leading dot, so every read rejected the
        manifest, ``verify()`` said "Corrupt manifest" forever, and each
        rotation rewrote the manifest holding only its newest record.

        ⛔ MUTATION-CHECKED: make ``_is_sealed_filename`` refuse a leading
        ``.`` and this fails — one manifest record survives, not two, and
        verify is invalid.
        """
        db = tmp_path / ".vault.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})
        self._rotate(trail, "1999-W01")
        self._rotate(trail, "1999-W02")

        names = [f["filename"] for f in trail._load_manifest()["files"]]
        assert names == [
            ".vault.audit.1999-W01.jsonl.gz",
            ".vault.audit.1999-W02.jsonl.gz",
        ]
        result = AuditTrail.verify(db)
        assert result.valid is True, result.error
        assert result.total_entries == 3

    def test_a_stray_file_matching_the_orphan_glob_is_not_adopted(self, tmp_path):
        """HIGH. Adoption globbed ``<stem>.audit.*.jsonl`` — wider than the
        parser's language — so one stray copy got written into the
        manifest, the next read rejected the manifest whole, and a rotation
        replaced it with a fresh one missing the real sealed records.

        ⛔ MUTATION-CHECKED: drop the ``_is_sealed_filename`` condition from
        ``_adopt_orphaned_files`` and this fails — the stray is adopted and
        the sealed record is lost.
        """
        import gzip

        db = tmp_path / "memory.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})
        self._rotate(trail, "1999-W01")
        sealed = tmp_path / "memory.audit.1999-W01.jsonl.gz"
        stray = tmp_path / "memory.audit.1999-W01 copy.jsonl"
        stray.write_bytes(gzip.decompress(sealed.read_bytes()))

        reopened = AuditTrail(db)
        reopened.log("after_reopen", {})
        self._rotate(reopened, "1999-W02")

        names = [f["filename"] for f in reopened._load_manifest()["files"]]
        assert stray.name not in names
        assert "memory.audit.1999-W01.jsonl.gz" in names
        assert AuditTrail.verify(db).valid is True

    def test_a_manifest_cannot_reference_another_databases_sealed_file(self, tmp_path):
        """HIGH, codex. The round-6 check was not bound to the database:
        ``a``'s manifest naming ``b``'s sealed file verified ``b``'s records
        as ``a``'s trail.

        ⛔ MUTATION-CHECKED: ignore ``stem`` in ``_is_sealed_filename`` and
        this fails — ``verify("a.db")`` returns valid over b's history.
        """
        b = AuditTrail(tmp_path / "b.db")
        b.log("first", {"i": 0})
        self._rotate(b, "1999-W01")
        (tmp_path / "a.audit.manifest.json").write_text(
            '{"files": [{"filename": "b.audit.1999-W01.jsonl.gz"}]}',
            encoding="utf-8",
        )

        result = AuditTrail.verify(tmp_path / "a.db")

        assert result.valid is False
        assert result.error is not None and "Corrupt manifest" in result.error

    def test_a_trailing_newline_is_not_a_sealed_filename(self):
        """``re.match`` with ``$`` accepts a name ending in ``\\n``.

        ⛔ MUTATION-CHECKED: use ``re.match(... + "$")`` instead of
        ``fullmatch`` and this fails.
        """
        from anneal_memory.audit import _is_sealed_filename

        assert _is_sealed_filename("x.audit.2026-W01.jsonl.gz", "x")
        assert not _is_sealed_filename("x.audit.2026-W01.jsonl\n", "x")

    def test_verify_reports_a_truncated_sealed_gzip_instead_of_raising(self, tmp_path):
        """HIGH, codex. A truncated gzip stream raises ``EOFError`` (not an
        ``OSError``), which escaped ``verify()``.

        ⛔ MUTATION-CHECKED: remove the ``EOFError``/``zlib.error``
        normalization from ``_iter_lines`` and this raises ``EOFError``.
        """
        db = tmp_path / "memory.db"
        trail = AuditTrail(db)
        for i in range(50):
            trail.log("before", {"i": i, "pad": "x" * 200})
        self._rotate(trail, "1999-W01")
        sealed = tmp_path / "memory.audit.1999-W01.jsonl.gz"
        raw = sealed.read_bytes()
        sealed.write_bytes(raw[: len(raw) // 2])

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        assert result.error is not None and "Unreadable audit file" in result.error
        assert result.chain_break_file == sealed.name

    def test_verify_reports_a_file_that_vanishes_mid_read(self, tmp_path, monkeypatch):
        """HIGH, complement + glm consensus. Round 6 guarded ``cmd_audit``'s
        per-file read against a concurrent rotation/cleanup but not
        ``verify()``'s.

        ⛔ MUTATION-CHECKED: iterate ``_iter_lines`` directly in ``verify()``
        (no ``_guarded_lines``) and this raises ``FileNotFoundError``.
        """
        import anneal_memory.audit as audit_mod

        db = tmp_path / "memory.db"
        trail = AuditTrail(db)
        trail.log("first", {"i": 0})

        def vanished(path):
            raise FileNotFoundError(2, "No such file", str(path))
            yield  # pragma: no cover — makes this a generator

        monkeypatch.setattr(audit_mod, "_iter_lines", vanished)

        result = AuditTrail.verify(db)  # must NOT raise

        assert result.valid is False
        assert result.error is not None and "Unreadable audit file" in result.error

    def test_an_unreadable_orphan_does_not_make_the_trail_unwritable(self, tmp_path):
        """HIGH, complement, round 8 (input_id 7240dbf9a80216ae). Adoption
        read orphans with no OSError path, from ``_initialize()`` — which
        re-runs on every ``log()`` until it succeeds — so one truncated
        orphan ``.gz`` made EVERY write raise, measured 3 of 3.

        ⛔ MUTATION-CHECKED: read orphans with ``_iter_lines`` directly in
        ``_adopt_orphaned_files`` and this raises ``OSError``.
        """
        db = tmp_path / "memory.db"
        trail = AuditTrail(db)
        for i in range(50):
            trail.log("before", {"i": i, "pad": "x" * 200})
        self._rotate(trail, "1999-W01")
        raw = (tmp_path / "memory.audit.1999-W01.jsonl.gz").read_bytes()
        orphan = tmp_path / "memory.audit.1998-W52.jsonl.gz"
        orphan.write_bytes(raw[: len(raw) // 2])

        reopened = AuditTrail(db)
        reopened.log("after_reopen", {})  # must NOT raise
        reopened.log("again", {})

        names = [f["filename"] for f in reopened._load_manifest()["files"]]
        assert orphan.name not in names

    def test_a_refused_log_call_does_not_rotate_first(self, tmp_path):
        """MED, codex, round 8. The type check ran on the finished entry,
        AFTER initialization and rotation — ``log(123, {})`` at a week
        boundary sealed the active file and saved a manifest, measured,
        before raising.

        ⛔ MUTATION-CHECKED: delete the entry-time ``_require_entry_dict(probe)``
        call from ``log()`` and this fails — the directory changes.
        """
        db = tmp_path / "memory.db"
        trail = AuditTrail(db)
        trail.log("first", {})
        trail._last_week = "1999-W01"
        before = sorted(p.name for p in tmp_path.iterdir())

        with pytest.raises(TypeError):
            trail.log(123, {})  # type: ignore[arg-type]

        assert sorted(p.name for p in tmp_path.iterdir()) == before


class TestFixDiffRound9LoudNotSilent:
    """glm + codex L3, round 9 (input_id b10cfdecea5fdd9d), 2026-09-13.
    Round 8 made an unreadable orphan skippable so writes could continue,
    and in doing so turned a loud failure into a SILENT gap: ``verify()``
    returned valid=True over omitted history. And a readable file could
    still block every write through a JSON parse error no tuple caught.
    All reproduced before fixing.
    """

    HUGE = "1" * 5000  # past CPython's 4300-digit int-string limit

    @staticmethod
    def _failed_rotation(tmp_path, monkeypatch, segment=40):
        """A rotation that crashed after the rename, before its manifest
        update: the sealed segment exists as an orphan ``.jsonl`` and the
        active file is gone."""
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("pre", {"i": i})
        trail._last_week = "1999-W01"
        trail.log("rot0", {})
        for i in range(segment):
            trail.log("seg", {"i": i, "pad": "x" * 200})
        trail._last_week = "1999-W02"
        # Keep the manifest's record of this active file in the week this
        # fixture forces, as real code would have it (``_last_week`` changes
        # only by rotating, so the record and the seal name one week).
        mpath = tmp_path / "m.audit.manifest.json"
        manifest = json.loads(mpath.read_text())
        manifest["active_begun"]["period"] = "1999-W02"
        mpath.write_text(json.dumps(manifest))

        real_gzipfile = gzip.GzipFile

        def boom(*args, **kwargs):
            # Rotation writes the gzip temp through ``gzip.GzipFile`` over a
            # raw handle it can fsync (round 10b), opened BEFORE the rename,
            # so the failure has to come from a write for the rename to happen.
            handle = real_gzipfile(*args, **kwargs)

            def no_space(_data):
                raise OSError(28, "No space left on device")

            handle.write = no_space
            return handle

        with monkeypatch.context() as m:
            m.setattr(audit_module.gzip, "GzipFile", boom)
            with pytest.raises(OSError):
                trail.log("during_failed_rotation", {})
        orphan = tmp_path / "m.audit.1999-W02.jsonl"
        assert orphan.exists() and not (tmp_path / "m.audit.jsonl").exists()
        return db, orphan

    def test_a_huge_integer_in_a_readable_orphan_does_not_block_writes(self, tmp_path):
        """HIGH, glm. ``json.loads`` raises ``ValueError`` (not
        ``JSONDecodeError``) past the int-string limit; adoption's tuple
        missed it and every ``log()`` raised, measured 3 of 3.

        ⛔ MUTATION-CHECKED: drop ``ValueError`` from ``_UNPARSEABLE_JSON``
        and this raises ``ValueError``.
        """
        db = tmp_path / "m.db"
        AuditTrail(db).log("first", {})
        line = f'{{"v":1,"seq":{self.HUGE},"event":"x","prev_hash":"sha256:GENESIS"}}\n'
        (tmp_path / "m.audit.1998-W52.jsonl.gz").write_bytes(gzip.compress(line.encode()))

        reopened = AuditTrail(db)
        reopened.log("after", {})  # must NOT raise
        reopened.log("again", {})

    def test_a_huge_integer_in_the_active_tail_does_not_block_writes(self, tmp_path):
        """HIGH, glm. Same parse error through ``_read_last_valid_entry``
        on reopen, and ``verify()`` raised it too.

        ⛔ MUTATION-CHECKED: drop ``ValueError`` from ``_UNPARSEABLE_JSON``
        and this raises ``ValueError``.
        """
        db = tmp_path / "m.db"
        AuditTrail(db).log("first", {})
        with open(tmp_path / "m.audit.jsonl", "ab") as f:
            f.write(f'{{"v":1,"seq":{self.HUGE},"event":"x"}}\n'.encode())

        AuditTrail(db).log("after", {})  # must NOT raise
        result = AuditTrail.verify(db)  # must NOT raise
        assert result.skipped_lines >= 1

    def test_deeply_nested_json_in_the_active_tail_does_not_block_writes(self, tmp_path):
        """HIGH. Deep nesting raises ``RecursionError``, which is not a
        ``ValueError`` at all — measured to block ``log()`` the same way.

        ⛔ MUTATION-CHECKED: drop ``RecursionError`` from
        ``_UNPARSEABLE_JSON`` and this raises ``RecursionError``.
        """
        db = tmp_path / "m.db"
        AuditTrail(db).log("first", {})
        with open(tmp_path / "m.audit.jsonl", "ab") as f:
            f.write(("[" * 200000 + "]" * 200000 + "\n").encode())

        AuditTrail(db).log("after", {})  # must NOT raise

    def test_a_huge_integer_in_the_manifest_is_a_corrupt_manifest_verdict(self, tmp_path):
        """MED, codex round 8. ``verify()`` raised ``ValueError``.

        ⛔ MUTATION-CHECKED: drop ``ValueError`` from ``_UNPARSEABLE_JSON``
        and ``verify()`` raises instead of returning a result.
        """
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        trail.log("first", {})
        trail._manifest_path.write_text(f'{{"active_last_seq": {self.HUGE}}}', encoding="utf-8")

        result = AuditTrail.verify(db)

        assert result.valid is False
        assert result.error is not None and "Corrupt manifest" in result.error

    def test_a_corrupt_orphan_refuses_writes_until_repair_sets_it_aside(self, tmp_path, monkeypatch):
        """HIGH, codex #1 (round 9): a corrupt orphan was skipped, init seeded
        from the stale manifest hash, and ``verify()`` returned valid=True over
        5 entries while 41 were missing, measured. Rounds 8-10 then let writes
        continue past it with ``verify()`` reporting the file; that was round
        10's SEAT ruling, which Phill superseded 2026-10-03: with no usable
        active file, the write is refused, naming the file and audit-repair;
        repair sets the file aside (kept, recorded); writes resume; verify()
        names the gap.

        ⛔ MUTATION-CHECKED: drop the refusal in ``_seed_from_manifest`` and the
        first ``log()`` here is accepted.
        """
        db, orphan = self._failed_rotation(tmp_path, monkeypatch)
        packed = gzip.compress(orphan.read_bytes())
        corrupt = tmp_path / "m.audit.1999-W02.jsonl.gz"
        corrupt.write_bytes(packed[: len(packed) // 2])
        orphan.unlink()
        corrupt_bytes = corrupt.read_bytes()

        with pytest.raises(audit_module._ManifestUnavailable) as refused:
            AuditTrail(db).log("after_reopen", {})
        assert corrupt.name in str(refused.value)
        assert re.search(r"anneal-memory --db .+ audit-repair", str(refused.value))
        result = AuditTrail.verify(db)
        assert result.valid is False
        assert "Unmanifested sealed audit file" in (result.error or "")

        repair = AuditTrail.repair_manifest(db)
        assert repair.repaired is True, repair.error
        [record] = repair.set_aside
        assert record["filename"] == corrupt.name and record["period"] == "1999-W02"
        assert (tmp_path / record["set_aside_as"]).read_bytes() == corrupt_bytes
        assert not corrupt.exists()

        AuditTrail(db).log("after_repair", {})
        result = AuditTrail.verify(db)
        assert result.valid is True, result.error
        assert [r["filename"] for r in result.set_aside] == [corrupt.name]

    def test_a_transient_read_error_during_adoption_is_retried(self, tmp_path, monkeypatch):
        """HIGH, codex #1. A one-off EIO during adoption was treated like
        corruption: init seeded past the orphan, and when it became readable
        a later open spliced it behind newer entries (valid=False), measured.

        Round 10: round 9 answered this by raising the error out of ``log()``
        so the NEXT call retried, which let a permanently unreadable orphan
        block every write (complement). The retry now happens inside the
        call, bounded by ``_ADOPTION_READ_ATTEMPTS``, so a one-off error costs
        neither the event nor the segment.

        ⛔ MUTATION-CHECKED: set ``_ADOPTION_READ_ATTEMPTS`` to 1 and this
        fails — the orphan is not adopted and the trail no longer verifies.
        """
        db, orphan = self._failed_rotation(tmp_path, monkeypatch, segment=5)
        real_iter = audit_module._iter_lines
        calls = {"n": 0}

        def flaky(path):
            if path.name == orphan.name and calls["n"] == 0:
                calls["n"] += 1
                raise OSError(5, "Input/output error")
            return real_iter(path)

        monkeypatch.setattr(audit_module, "_iter_lines", flaky)
        reopened = AuditTrail(db)
        reopened.log("during_transient", {})  # retried inside the call, adopted

        assert calls["n"] == 1, "the injected read error never fired"
        names = [f["filename"] for f in reopened._load_manifest()["files"]]
        assert orphan.name in names
        assert AuditTrail.verify(db).valid is True

    def test_dedup_keeps_the_intact_jsonl_when_the_gz_is_corrupt(self, tmp_path):
        """HIGH, codex #2. Dedup deleted the intact ``.jsonl`` before reading
        a truncated ``.gz``, then the ``.gz`` was skipped: the only readable
        copy was destroyed, measured.

        ⛔ MUTATION-CHECKED: restore "prefer the .gz without reading it" in
        dedup and this fails — the ``.jsonl`` is gone.
        """
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(40):
            trail.log("pre", {"i": i, "pad": "x" * 200})
        trail._last_week = "1999-W01"
        trail.log("rot", {})
        sealed = tmp_path / "m.audit.1999-W01.jsonl.gz"
        plain = tmp_path / "m.audit.1999-W01.jsonl"
        plain.write_bytes(gzip.decompress(sealed.read_bytes()))
        manifest = trail._load_manifest()
        manifest["files"] = []
        with trail._operation_span():
            trail._save_manifest(manifest)
        raw = sealed.read_bytes()
        sealed.write_bytes(raw[: len(raw) // 2])

        AuditTrail(db).log("after", {})

        assert plain.exists(), "the only readable copy was deleted"
        names = [f["filename"] for f in AuditTrail(db)._load_manifest()["files"]]
        assert plain.name in names
        # L3 of round 10b (codex, reproduced): a copy that is not a readable,
        # byte-identical duplicate stays on its own name, bytes intact, where
        # verify() reports it. Round 10 set it aside, which hid what it held.
        assert sealed.read_bytes() == raw[: len(raw) // 2]
        assert _set_aside_copies(tmp_path, sealed.name, "dup") == []


def _set_aside_copies(directory, name, reason):
    """Files recovery renamed aside from ``name`` (round 10)."""
    return sorted(p for p in directory.iterdir() if p.name.startswith(f"{name}.{reason}-"))


_RUNS_AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


class TestFixDiffRound10RecoveryNeverDeletes:
    """complement + codex L3, round 10 (input_id 110815bd496759e4), 2026-09-13.

    Rounds 7, 8 and 9 each lost history in a recovery path that deleted a
    copy on a precondition the next review showed was insufficient, and
    round 9's own fixes made a permanently unreadable orphan block writes
    again and made ``verify()`` call a healthy rotation broken. The
    structural answer adopted with the fan-in desk: recovery never deletes
    an audit file, it renames the copy it does not adopt aside.
    """

    @staticmethod
    def _trail_with_a_sealed_week(tmp_path, entries=5):
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(entries):
            trail.log("pre", {"i": i})
        trail._last_week = "1999-W01"
        trail.log("rot", {})
        return db, trail, tmp_path / "m.audit.1999-W01.jsonl.gz"

    def test_a_leftover_copy_of_a_manifested_week_is_set_aside_not_adopted(self, tmp_path):
        """HIGH, codex #1. A crash after the manifest named the ``.gz`` and
        before its ``.jsonl`` counterpart was removed: the next open adopted
        the leftover as a second segment and ``verify()`` reported a hash
        mismatch at seq 0.

        ⛔ MUTATION-CHECKED: drop the "this week is already in the manifest"
        branch from ``_adopt_orphaned_files`` and this fails — the leftover
        is adopted.
        """
        db, _, sealed = self._trail_with_a_sealed_week(tmp_path)
        raw = gzip.decompress(sealed.read_bytes())
        leftover = tmp_path / "m.audit.1999-W01.jsonl"
        leftover.write_bytes(raw)

        AuditTrail(db).log("after", {})

        assert not leftover.exists()
        assert [p.read_bytes() for p in _set_aside_copies(tmp_path, leftover.name, "dup")] == [raw]
        names = [f["filename"] for f in AuditTrail(db)._load_manifest()["files"]]
        assert names == [sealed.name]
        assert AuditTrail.verify(db).valid is True

    def test_when_the_two_copies_differ_the_uncompressed_one_is_adopted(self, tmp_path):
        """HIGH, codex #2. Dedup trusted a ``.gz`` because it decompressed to
        EOF, not because it held the same entries: a valid gzip whose last
        entry was torn won, the intact ``.jsonl`` was deleted, and the entry
        was gone behind a ``skipped_lines`` count.

        ⛔ MUTATION-CHECKED: adopt the ``.gz`` whenever it reads, ignoring the
        digest, and this fails — the manifest names the ``.gz``.
        """
        db, trail, sealed = self._trail_with_a_sealed_week(tmp_path)
        raw = gzip.decompress(sealed.read_bytes())
        plain = tmp_path / "m.audit.1999-W01.jsonl"
        plain.write_bytes(raw)
        lines = raw.splitlines(keepends=True)
        torn = gzip.compress(b"".join(lines[:-1]) + lines[-1][: len(lines[-1]) // 2] + b"\n")
        sealed.write_bytes(torn)
        manifest = trail._load_manifest()
        manifest["files"] = []
        with trail._operation_span():
            trail._save_manifest(manifest)

        AuditTrail(db).log("after", {})

        names = [f["filename"] for f in AuditTrail(db)._load_manifest()["files"]]
        assert names == [plain.name]
        # L3 of round 10b (codex, reproduced): the differing .gz stays on its
        # name and verify() reports it, instead of being set aside.
        assert sealed.read_bytes() == torn
        assert _set_aside_copies(tmp_path, sealed.name, "dup") == []
        assert AuditTrail.verify(db).valid is False

    def test_recovery_leaves_every_original_byte_on_disk(self, tmp_path):
        """HIGH, codex #1-#3, as a property rather than one path: whatever
        recovery decides about a week, no sealed or temp file's bytes may
        leave the directory.

        ⛔ MUTATION-CHECKED: make ``_set_aside`` unlink instead of rename and
        this fails.
        """
        db, _, known = self._trail_with_a_sealed_week(tmp_path)
        base = gzip.decompress(known.read_bytes())

        def body(week):
            # Every file's bytes are unique, so a deleted file cannot hide
            # behind an identical copy of itself elsewhere in the directory
            # (the first draft of this test used one body for every week,
            # and the unmodified code "kept" a deleted .jsonl that way).
            return base + json.dumps({"marker": week}).encode() + b"\n"

        (tmp_path / "m.audit.1999-W01.jsonl").write_bytes(base)  # leftover of a known week
        (tmp_path / "m.audit.1998-W40.jsonl").write_bytes(body(40))  # equal pair
        (tmp_path / "m.audit.1998-W40.jsonl.gz").write_bytes(gzip.compress(body(40)))
        (tmp_path / "m.audit.1998-W41.jsonl").write_bytes(body(41))  # differing pair
        (tmp_path / "m.audit.1998-W41.jsonl.gz").write_bytes(gzip.compress(base))
        (tmp_path / "m.audit.1998-W42.jsonl").write_bytes(body(42))  # corrupt .gz
        packed = gzip.compress(body(42))
        (tmp_path / "m.audit.1998-W42.jsonl.gz").write_bytes(packed[: len(packed) // 2])
        (tmp_path / "m.audit.1998-W43.jsonl").write_bytes(body(43))  # compression interrupted
        (tmp_path / "m.audit.1998-W43.jsonl.gz.tmp").write_bytes(gzip.compress(body(43))[:20])
        (tmp_path / "m.audit.1998-W44.jsonl.gz").write_bytes(gzip.compress(body(44))[:30])  # lone corrupt
        keep_out = {"m.audit.jsonl", "m.audit.manifest.json"}
        # Lock files hold no bytes (two of them are both empty), so they are
        # not fixture blobs.
        before = [
            p.read_bytes() for p in tmp_path.iterdir()
            if p.name not in keep_out and not p.name.endswith(".lock")
        ]
        assert len(before) == len(set(before)), "fixture blobs must be unique"

        AuditTrail(db).log("after", {})

        after = [p.read_bytes() for p in tmp_path.iterdir()]
        missing = [len(b) for b in before if b not in after]
        assert missing == [], f"recovery removed {len(missing)} file(s) of bytes"

    @pytest.mark.skipif(_RUNS_AS_ROOT, reason="root reads a mode-000 file")
    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="chmod on Windows/NTFS toggles only the read-only attribute, "
        "not POSIX-style access bits; a mode-000 file stays readable there, "
        "so this simulation never reaches the code path under test",
    )
    def test_an_unreadable_orphan_refuses_until_access_is_fixed_with_no_gap(
        self, tmp_path, monkeypatch
    ):
        """Phill 2026-10-03, "corrupt-only by default plus the flag": a week
        that fails only to READ refuses writes, and audit-repair refuses it too,
        naming the error and the flag, writing nothing. Fixing access resumes
        writes with no gap: the week is adopted, nothing is set aside."""
        db, orphan = TestFixDiffRound9LoudNotSilent._failed_rotation(tmp_path, monkeypatch, segment=5)
        orphan.chmod(0)
        try:
            with pytest.raises(audit_module._ManifestUnavailable) as refused:
                AuditTrail(db).log("after", {})
            assert orphan.name in str(refused.value) and "chmod" in str(refused.value)
            names_before = sorted(p.name for p in tmp_path.iterdir())
            repair = AuditTrail.repair_manifest(db)
            assert sorted(p.name for p in tmp_path.iterdir()) == names_before
        finally:
            orphan.chmod(0o600)
        assert repair.repaired is False
        assert orphan.name in repair.error and "--set-aside-unreadable" in repair.error
        AuditTrail(db).log("after_chmod", {})
        result = AuditTrail.verify(db)
        assert result.valid is True, result.error
        assert result.set_aside == []

    def test_a_corrupt_orphan_is_set_aside_by_default_and_named_as_a_gap(
        self, tmp_path, monkeypatch
    ):
        """Phill 2026-10-03: a CORRUPT newer week refuses writes, and plain
        audit-repair sets it aside (never deleted, recorded); writes resume and
        verify() names the gap."""
        db, plain = TestFixDiffRound9LoudNotSilent._failed_rotation(tmp_path, monkeypatch, segment=5)
        # Corrupt = a broken compressed stream (the only thing the reader calls
        # corrupt): the week sealed as .gz, then truncated to half.
        orphan = plain.with_name(plain.name + ".gz")
        packed = gzip.compress(plain.read_bytes())
        orphan.write_bytes(packed[: len(packed) // 2])
        plain.unlink()
        original = orphan.read_bytes()
        with pytest.raises(audit_module._ManifestUnavailable):
            AuditTrail(db).log("after", {})
        repair = AuditTrail.repair_manifest(db)
        assert repair.repaired is True, repair.error
        [record] = repair.set_aside
        assert record["filename"] == orphan.name
        assert (tmp_path / record["set_aside_as"]).read_bytes() == original
        AuditTrail(db).log("after_repair", {})
        result = AuditTrail.verify(db)
        assert result.valid is True, result.error
        [line] = audit_module.set_aside_report_lines(result.set_aside, db)
        assert line.startswith("GAP: ") and record["set_aside_as"] in line

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="chmod 000 does not make a file unreadable on Windows",
    )
    def test_the_flag_sets_aside_an_unreadable_orphan(self, tmp_path, monkeypatch):
        """Phill 2026-10-03: `--set-aside-unreadable` is the explicit opt-in
        for a week that only fails to read."""
        db, orphan = TestFixDiffRound9LoudNotSilent._failed_rotation(tmp_path, monkeypatch, segment=5)
        original = orphan.read_bytes()
        orphan.chmod(0)
        try:
            repair = AuditTrail.repair_manifest(db, set_aside_unreadable=True)
            AuditTrail(db).log("after_repair", {})
            result = AuditTrail.verify(db)
        finally:
            for p in tmp_path.iterdir():
                if p.name.startswith(orphan.name):
                    p.chmod(0o600)
        assert repair.repaired is True, repair.error
        [record] = repair.set_aside
        assert (tmp_path / record["set_aside_as"]).read_bytes() == original
        assert result.valid is True, result.error
        assert [r["filename"] for r in result.set_aside] == [orphan.name]

    @pytest.mark.skipif(
        sys.platform == "win32", reason="chmod 000 does not make a file unreadable on Windows"
    )
    def test_a_repair_by_another_instance_before_the_retry_does_not_fork_the_chain(
        self, tmp_path, monkeypatch
    ):
        """L3 r1 10-03 on 54a40c9 (codex HIGH; glm + complement on the same
        branch): after a failed rotation, another instance set the orphan aside;
        the original object's next log() found nothing to refuse and wrote from
        its cached hash, the removed week's tip, and verify() broke. The
        missing-active branch now re-seeds from the manifest."""
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        trail.log("a", {})
        trail._last_week = "1999-W01"
        trail.log("b", {})
        for i in range(5):
            trail.log("seg", {"i": i})
        trail._last_week = "1999-W02"
        real_gzip = audit_module.gzip.GzipFile

        def full_disk(*a, **k):
            handle = real_gzip(*a, **k)
            handle.write = lambda data: (_ for _ in ()).throw(OSError(28, "No space left"))
            return handle

        with monkeypatch.context() as m:
            m.setattr(audit_module.gzip, "GzipFile", full_disk)
            with pytest.raises(OSError):
                trail.log("rotation_fails", {})
        orphan = tmp_path / "m.audit.1999-W02.jsonl"
        orphan.chmod(0)
        try:
            assert AuditTrail.repair_manifest(db, set_aside_unreadable=True).repaired is True
            trail.log("original_object_retries", {})
            result = AuditTrail.verify(db)
        finally:
            for p in tmp_path.iterdir():
                if p.name.startswith(orphan.name):
                    p.chmod(0o600)
        assert result.valid is True, result.error

    @pytest.mark.skipif(
        sys.platform == "win32", reason="chmod 000 does not make a file unreadable on Windows"
    )
    def test_a_week_restored_before_any_write_leaves_no_stale_record(
        self, tmp_path, monkeypatch
    ):
        """L3 r1 10-03 on 54a40c9 (codex + glm): a set-aside week renamed back
        before the next write was adopted, but its record stayed and printed a
        stale line forever. (Repair does NOT drop a record whose file is gone:
        L3 r2 10-03, a record is the only evidence of a gap.)"""
        db, orphan = TestFixDiffRound9LoudNotSilent._failed_rotation(tmp_path, monkeypatch, segment=5)
        orphan.chmod(0)
        try:
            repair = AuditTrail.repair_manifest(db, set_aside_unreadable=True)
        finally:
            for p in tmp_path.iterdir():
                if p.name.startswith(orphan.name):
                    p.chmod(0o600)
        [record] = repair.set_aside
        (tmp_path / record["set_aside_as"]).rename(orphan)  # restored before any write
        AuditTrail(db).log("after_restore", {})
        result = AuditTrail.verify(db)
        assert result.valid is True, result.error
        assert result.set_aside == []

    @pytest.mark.skipif(
        sys.platform == "win32", reason="chmod 000 does not make a file unreadable on Windows"
    )
    def test_the_same_process_cannot_write_past_an_unreadable_newer_week(
        self, tmp_path, monkeypatch
    ):
        """L1 10-03 on a1c88d2 (probe run): the refusal sat only on the seed path.
        After a failed rotation, the SAME process's next log() took the rotation
        path, adopted nothing, kept its in-memory hash (the unreadable week's
        tip) and wrote; after audit-repair set the week aside, verify() was
        permanently invalid (hash mismatch). Now the rotation path refuses too,
        and the next call re-seeds instead of trusting the cached hash."""
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        trail.log("a", {})
        trail._last_week = "1999-W01"
        trail.log("b", {})
        for i in range(5):
            trail.log("seg", {"i": i})
        trail._last_week = "1999-W02"
        # the record of this active file names the forced week, as a real seal would
        mpath = tmp_path / "m.audit.manifest.json"
        manifest = json.loads(mpath.read_text())
        manifest["active_begun"]["period"] = "1999-W02"
        mpath.write_text(json.dumps(manifest))
        real_gzip = audit_module.gzip.GzipFile

        def full_disk(*a, **k):
            handle = real_gzip(*a, **k)
            handle.write = lambda data: (_ for _ in ()).throw(OSError(28, "No space left"))
            return handle

        with monkeypatch.context() as m:
            m.setattr(audit_module.gzip, "GzipFile", full_disk)
            with pytest.raises(OSError):
                trail.log("rotation_fails", {})
        orphan = tmp_path / "m.audit.1999-W02.jsonl"
        assert orphan.exists()
        orphan.chmod(0)
        try:
            for _ in range(2):  # the refusal holds on the retry too
                with pytest.raises(audit_module._ManifestUnavailable) as refused:
                    trail.log("same_process", {})
                assert orphan.name in str(refused.value)
            assert AuditTrail.repair_manifest(db, set_aside_unreadable=True).repaired is True
            trail.log("after_repair", {})
            result = AuditTrail.verify(db)
        finally:
            for p in tmp_path.iterdir():
                if p.name.startswith(orphan.name):
                    p.chmod(0o600)
        assert result.valid is True, result.error
        assert [r["filename"] for r in result.set_aside] == [orphan.name]

    @pytest.mark.parametrize(
        "stall_at", ["after_rename", "after_replace", "before_manifest_save", "after_manifest_save"]
    )
    def test_verify_inside_a_stalled_rotation_step_settles_to_valid(
        self, tmp_path, monkeypatch, stall_at
    ):
        """complement C1, and the fan-in desk's positive control, round 10: a
        rotation that stalls at any step, with ``verify()`` run inside the
        stall. On 93895d8 a stall after the rename, after the ``.gz``
        replace, or between the unlink and the manifest save each gave a
        false invalid in about 0.1s, measured: two failing passes with no
        rotation visible; only a stall while the temp file existed settled.

        ⛔ THE STALL IS HELD BY EVENTS, NOT BY THE CLOCK (am-1230: on a slow CI
        runner the 300ms sleep this used failed after_replace with "The
        manifest changed during verification"). Once the sleep ran out, the
        test's verdict hung on where verify's 0.1s polls fell against the
        rest of ``log()``: the first entry of the new active file is staged,
        its record saved, then renamed in, and on 4a24d0a verify did not count
        that as in flight (it does since am-1230, ``_first_entry_in_flight``,
        tested on its own below). A delay of 0.2s each side of that record's
        directory fsync failed three of the four points, every run. The rotation waits at
        its step until verify has made TWO passes over the stalled shape,
        which is what the old code needed to give up; only then is it let go
        and run to the end of ``log()`` before verify's third pass. Every
        verdict here is reached at a forced point, whatever the speed.

        The on-disk shape at the stall is asserted AFTER the verdict, so this
        proves which window it hit rather than trusting the hook count.

        ⛔ MUTATION-CHECKED, one mutant per window: open the gzip temp after
        the rename (after_rename fails); drop "an unmanifested .gz beside its
        .jsonl" from the in-flight markers (after_replace fails); unlink the
        .jsonl before saving the manifest (before_manifest_save fails; the
        hybrid loads the manifest before the rename, so the stall hooks the
        save rather than a reload); stop
        ignoring a covered week's leftover .jsonl (after_manifest_save fails).
        """
        import threading

        db, trail, _ = self._trail_with_a_sealed_week(tmp_path)
        trail.log("seg", {})
        stalled = threading.Event()
        release = threading.Event()
        rotator: list[int] = []
        fsyncs = [0]
        seen: dict = {}
        passes: list[bool] = []
        real_fsync = audit_module._fsync_dir
        real_save = AuditTrail._save_manifest
        real_once = AuditTrail._verify_once.__func__

        def mine():
            return bool(rotator) and threading.get_ident() == rotator[0]

        def snapshot_and_stall():
            seen["names"] = {p.name for p in tmp_path.iterdir()}
            manifest = json.loads((tmp_path / "m.audit.manifest.json").read_text())
            seen["manifested"] = {f["filename"] for f in manifest["files"]}
            stalled.set()
            seen["released"] = release.wait(30)

        def fsync(path):
            real_fsync(path)
            if mine():
                fsyncs[0] += 1
                if (stall_at, fsyncs[0]) in {
                    ("after_rename", 1), ("after_replace", 2), ("after_manifest_save", 3)
                }:
                    snapshot_and_stall()

        def save(self, *args, **kwargs):
            # Once: the rotation's own save. The first append's active-file
            # record is a later save on the same thread (1003+12).
            if mine() and stall_at == "before_manifest_save" and not seen:
                snapshot_and_stall()
            return real_save(self, *args, **kwargs)

        def verify_once(cls, db_path):
            if len(passes) == 2:
                # Two passes inside the stall, and verify chose to look again:
                # let the rotation finish its whole log() first. Done at the
                # start of this pass, not the end of the last, so verify's own
                # cap is not spent waiting here (its result is read first).
                release.set()
                worker.join(30)
            result = real_once(cls, db_path)
            passes.append(result[0].valid)
            return result

        monkeypatch.setattr(audit_module, "_fsync_dir", fsync)
        monkeypatch.setattr(AuditTrail, "_save_manifest", save)
        monkeypatch.setattr(AuditTrail, "_verify_once", classmethod(verify_once))
        trail._last_week = "1999-W02"

        failures: list[BaseException] = []

        def rotate():
            rotator.append(threading.get_ident())
            try:
                trail.log("rot2", {})
            except BaseException as exc:  # surfaced below, not lost in the thread
                failures.append(exc)

        worker = threading.Thread(target=rotate)
        worker.start()
        try:
            assert stalled.wait(30), f"the rotation never reached {stall_at}"
            result = AuditTrail.verify(db)
        finally:
            release.set()
            worker.join(30)

        assert seen["released"], "the rotation was never let go"
        assert not worker.is_alive() and not failures, failures
        assert result.valid is True, result.error
        # Either the stalled shape already reads valid (one pass), or verify
        # kept looking through the two stalled passes and settled after.
        assert passes == [True] or (len(passes) >= 3 and passes[:2] == [False, False]), passes
        plain, packed = "m.audit.1999-W02.jsonl", "m.audit.1999-W02.jsonl.gz"
        names, manifested = seen["names"], seen["manifested"]
        if stall_at == "after_rename":
            assert plain in names and packed + ".tmp" in names and "m.audit.jsonl" not in names
        elif stall_at in ("after_replace", "before_manifest_save"):
            assert packed in names and plain in names and packed not in manifested
        else:
            assert packed in manifested and plain in names

    def _stall_a_first_entry(self, live, monkeypatch, start):
        """Run one ``log()`` in a thread that stages the active file's first
        entry and stops after its record is saved, before the rename. Returns
        (db, worker, release, seen, failures); ``seen["names"]`` is the
        listing at the stall."""
        import threading

        db, trail = start(live)
        stalled = threading.Event()
        release = threading.Event()
        seen: dict = {}
        failures: list[BaseException] = []
        real_record = AuditTrail._record_active_begun

        def record(self, *args, **kwargs):
            real_record(self, *args, **kwargs)
            seen["names"] = sorted(p.name for p in live.iterdir())
            stalled.set()
            seen["released"] = release.wait(30)

        monkeypatch.setattr(AuditTrail, "_record_active_begun", record)

        def run():
            try:
                trail.log("first", {})
            except BaseException as exc:  # surfaced below, not lost in the thread
                failures.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        assert stalled.wait(30), "the first entry was never staged"
        return db, worker, release, seen, failures

    @staticmethod
    def _fresh_trail(live):
        db = live / "m.db"
        return db, AuditTrail(db)

    @classmethod
    def _rotating_trail(cls, live):
        db, trail, _ = cls._trail_with_a_sealed_week(live)
        trail.log("seg", {})
        trail._last_week = "1999-W02"
        return db, trail

    @pytest.mark.parametrize("start", ["fresh", "after_rotation"])
    def test_verify_inside_a_stalled_first_entry_settles_to_valid(
        self, tmp_path, monkeypatch, start
    ):
        """am-1230: ``verify()`` in another process while ``log()`` commits the
        first entry of a new active file (the ``.first`` staged, its
        ``active_begun`` record saved, the rename still to come). On 4a24d0a
        nothing in that shape counted as in flight: two failing passes, about
        0.1s, and a false invalid on a slow disk. Now a listed ``.first`` beside
        a recorded ``active_begun`` and an active file with no entry keeps
        verify looking within its cap (``_first_entry_in_flight``).

        ⛔ HELD BY EVENTS, NOT THE CLOCK: the log() waits after its record until
        verify has made two passes over the shape, and is let go to finish at
        the start of the third (as in the stalled-rotation test above).
        """
        live = tmp_path / "live"
        live.mkdir()
        starter = self._fresh_trail if start == "fresh" else self._rotating_trail
        passes: list[bool] = []
        real_once = AuditTrail._verify_once.__func__
        db, worker, release, seen, failures = self._stall_a_first_entry(
            live, monkeypatch, starter
        )

        def verify_once(cls, db_path):
            if len(passes) == 2:
                release.set()
                worker.join(30)
            result = real_once(cls, db_path)
            passes.append(result[0].valid)
            return result

        monkeypatch.setattr(AuditTrail, "_verify_once", classmethod(verify_once))
        try:
            result = AuditTrail.verify(db)
        finally:
            release.set()
            worker.join(30)

        assert "m.audit.jsonl.first" in seen["names"]
        assert seen["released"], "the log() was never let go"
        assert not worker.is_alive() and not failures, failures
        assert passes[:2] == [False, False], passes  # the shape read invalid
        assert result.valid is True, result.error
        assert len(passes) == 3, passes

    def test_a_first_that_does_not_commit_or_was_left_by_a_crash_hides_nothing(
        self, tmp_path, monkeypatch
    ):
        """am-1230, the other side. verify() never opens ``.first`` (round 2,
        Windows), so a crash-left one, and a forged one beside the same empty
        active file, both look in flight: verify keeps looking to its cap, and
        the verdict is still the one the trail gives without it, invalid with
        the same message, and a missing sealed week is still named. A
        ``.first`` beside an active file that holds entries is not in flight:
        a broken trail fails after two passes, as before.

        The crash-left state is a copy of the directory taken at the stall.
        """
        import shutil

        live = tmp_path / "live"
        live.mkdir()
        crash = tmp_path / "crash"
        db, worker, release, seen, failures = self._stall_a_first_entry(
            live, monkeypatch, self._rotating_trail
        )
        try:
            shutil.copytree(live, crash)
        finally:
            release.set()
            worker.join(30)
        assert not worker.is_alive() and not failures, failures
        first = crash / "m.audit.jsonl.first"
        assert first.is_file() and not (crash / "m.audit.jsonl").exists()

        passes: list[bool] = []
        real_once = AuditTrail._verify_once.__func__

        def verify_once(cls, db_path):
            result = real_once(cls, db_path)
            passes.append(result[0].valid)
            return result

        monkeypatch.setattr(AuditTrail, "_verify_once", classmethod(verify_once))
        monkeypatch.setattr(audit_module, "_ROTATION_SETTLE_MAX_SECONDS", 0.5)
        cdb = crash / "m.db"

        def verdict():
            passes.clear()
            return AuditTrail.verify(cdb)

        # Without the .first: the trail's own verdict, after two passes.
        first.rename(crash / "aside")
        plain = verdict()
        assert plain.valid is False and len(passes) == 2, passes
        (crash / "aside").rename(first)

        # Crash-left and committing: looks in flight, so verify waits to the
        # cap, and the answer is unchanged.
        left = verdict()
        assert len(passes) > 2, passes
        assert left.valid is False and left.error == plain.error

        # The same with a sealed week deleted: still invalid, still named.
        sealed = crash / "m.audit.1999-W01.jsonl.gz"
        sealed.rename(crash / "gone")
        missing = verdict()
        assert missing.valid is False and "1999-W01" in str(missing.error), missing.error
        (crash / "gone").rename(sealed)

        # Mismatching: an entry that is not the recorded first entry. It is
        # never read, so it costs the cap like the crash-left one; same verdict.
        good = first.read_bytes()
        entry = json.loads(good.decode().strip().splitlines()[-1])
        entry["event"] = "forged"
        first.write_text(json.dumps(entry) + "\n")
        forged = verdict()
        assert forged.valid is False and len(passes) > 2, passes
        assert forged.error == plain.error

        # Stale: the active file holds entries, a tampered one among them.
        first.write_bytes(good)
        active = live / "m.audit.jsonl"
        lines = active.read_bytes().splitlines(keepends=True)
        tampered = json.loads(lines[0])
        tampered["prev_hash"] = "sha256:" + "0" * 64
        (crash / "m.audit.jsonl").write_bytes(
            (json.dumps(tampered) + "\n").encode() + b"".join(lines[1:])
        )
        stale = verdict()
        assert stale.valid is False and len(passes) == 2, passes

    def test_verify_never_opens_the_staged_first_entry(self, tmp_path, monkeypatch):
        """am-1230 round 2 (outside reader HIGH): on Windows an open handle on
        ``.first`` makes the writer's ``os.replace`` fail and its rollback can
        lose an audit event. verify() of a trail with a staged, recorded first
        entry must decide from names and the manifest and open ``.first``
        never. Every open in the process is watched; no Windows needed.
        On 2ad1155 the probe read it to compare its hash."""
        import builtins
        import io
        import shutil

        live = tmp_path / "live"
        live.mkdir()
        crash = tmp_path / "crash"
        db, worker, release, seen, failures = self._stall_a_first_entry(
            live, monkeypatch, self._rotating_trail
        )
        try:
            shutil.copytree(live, crash)
        finally:
            release.set()
            worker.join(30)
        assert not worker.is_alive() and not failures, failures
        assert (crash / "m.audit.jsonl.first").is_file()

        opened: list[str] = []

        def watch(real):
            def opener(path, *args, **kwargs):
                if str(path).endswith(".first"):
                    opened.append(str(path))
                return real(path, *args, **kwargs)
            return opener

        monkeypatch.setattr(audit_module, "_ROTATION_SETTLE_MAX_SECONDS", 0.3)
        monkeypatch.setattr(os, "open", watch(os.open))
        monkeypatch.setattr(builtins, "open", watch(builtins.open))
        monkeypatch.setattr(io, "open", watch(io.open))
        result = AuditTrail.verify(crash / "m.db")
        assert opened == [], opened
        assert result.valid is False

    @pytest.mark.parametrize("start", ["fresh", "after_rotation"])
    def test_a_first_entry_renamed_in_between_the_pass_and_the_probe_settles(
        self, tmp_path, monkeypatch, start
    ):
        """am-1230 round 2 (outside reader MED), held by events. Pass one lists
        the directory before the log() runs; the log() then rotates (or not),
        stages and records its first entry, so pass one fails on what moved
        under it, with no ``.first`` in its listing. Pass two lists ``.first``
        and fails; the log() then finishes its rename before that pass's
        in-flight probe looks. A ``.first`` listed and gone when looked at is a
        reason for one more pass: pass three is valid. On 2ad1155 the probe
        found it gone, called nothing in flight, and two failing passes with
        nothing in flight gave a false invalid."""
        import threading

        live = tmp_path / "live"
        live.mkdir()
        starter = self._fresh_trail if start == "fresh" else self._rotating_trail
        db, trail = starter(live)
        stalled = threading.Event()
        release = threading.Event()
        failures: list[BaseException] = []
        real_record = AuditTrail._record_active_begun

        def record(self, *args, **kwargs):
            real_record(self, *args, **kwargs)
            stalled.set()
            release.wait(30)

        monkeypatch.setattr(AuditTrail, "_record_active_begun", record)

        def run():
            try:
                trail.log("first", {})
            except BaseException as exc:  # surfaced below, not lost in the thread
                failures.append(exc)

        worker = threading.Thread(target=run)
        listings: list[set] = []
        passes: list[bool] = []
        real_listed = AuditTrail._verify_listed.__func__
        real_once = AuditTrail._verify_once.__func__

        def verify_listed(cls, db_path, names, signature):
            listings.append(set(names))
            if len(listings) == 1:  # pass one has listed: the log() runs now
                worker.start()
                assert stalled.wait(30), "the first entry was never staged"
            result = real_listed(cls, db_path, names, signature)
            if len(listings) == 2:  # pass two failed: the rename lands now
                release.set()
                worker.join(30)
            return result

        def verify_once(cls, db_path):
            result = real_once(cls, db_path)
            passes.append(result[0].valid)
            return result

        monkeypatch.setattr(AuditTrail, "_verify_listed", classmethod(verify_listed))
        monkeypatch.setattr(AuditTrail, "_verify_once", classmethod(verify_once))
        try:
            result = AuditTrail.verify(db)
        finally:
            release.set()
            if worker.is_alive():
                worker.join(30)

        assert not worker.is_alive() and not failures, failures
        assert "m.audit.jsonl.first" not in listings[0]
        assert "m.audit.jsonl.first" in listings[1]
        assert passes[:2] == [False, False], passes
        assert result.valid is True, result.error
        assert len(passes) == 3, passes

    def test_a_rotation_between_the_manifest_read_and_the_active_read_settles(
        self, tmp_path, monkeypatch
    ):
        """The same race one step later: a whole rotation lands after
        ``verify()`` has walked the sealed files and before it reads the
        active file, so the new active file chains from a week the pass
        never read — a hash mismatch on a healthy trail. Reproduced here
        by running the rotation at that exact point.

        ⛔ MUTATION-CHECKED: re-check only "Unmanifested" results and this
        fails with "Hash mismatch".
        """
        db, trail, _ = self._trail_with_a_sealed_week(tmp_path)
        trail.log("seg", {})
        real_iter = audit_module._iter_lines
        fired = []

        def rotate_first(path):
            if path.name == "m.audit.jsonl" and not fired:
                fired.append(path)
                trail._last_week = "1999-W02"
                trail.log("rot2", {})
            return real_iter(path)

        monkeypatch.setattr(audit_module, "_iter_lines", rotate_first)
        result = AuditTrail.verify(db)

        assert fired, "the rotation never ran inside verify()"
        assert result.valid is True, result.error

    def test_a_lone_corrupt_orphan_still_fails_quickly_and_says_why(self, tmp_path):
        """The settle loop must not turn a real finding into a slow one: a
        corrupt orphan with no compression in progress fails after one
        re-check, and the error says a re-run may clear it.

        ⛔ MUTATION-CHECKED: keep polling while any unmanifested file exists
        (ignoring the temp-file marker) and this fails — it takes the full
        settle cap.
        """
        import time

        db, _, sealed = self._trail_with_a_sealed_week(tmp_path)
        raw = sealed.read_bytes()
        (tmp_path / "m.audit.1998-W52.jsonl.gz").write_bytes(raw[: len(raw) // 2])

        started = time.monotonic()
        result = AuditTrail.verify(db)
        elapsed = time.monotonic() - started

        assert result.valid is False
        assert result.error is not None and "Unmanifested sealed audit file" in result.error
        assert "re-run verify" in result.error
        assert elapsed < 1.0

    @pytest.mark.skipif(_RUNS_AS_ROOT, reason="root lists a mode-000 directory")
    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="chmod on Windows/NTFS does not restrict directory listing "
        "(no POSIX permission bits, and CI runs as an admin account that "
        "bypasses ACL restrictions anyway); the unsearchable-directory "
        "condition never occurs",
    )
    @pytest.mark.parametrize("mode", [0o000, 0o600])
    def test_verify_on_an_unsearchable_audit_directory_is_a_result(self, tmp_path, mode):
        """HIGH, codex #5, reproduced as a traceback: ``verify()`` on an audit
        directory without search permission raised ``PermissionError`` from
        ``manifest_path.exists()``.

        ⛔ MUTATION-CHECKED: restore the ``exists()`` checks and this raises.
        """
        store = tmp_path / "store"
        store.mkdir()
        db, _, _ = self._trail_with_a_sealed_week(store)
        store.chmod(mode)
        try:
            result = AuditTrail.verify(db)  # must NOT raise
        finally:
            store.chmod(0o700)

        assert result.valid is False
        assert result.error is not None

    def test_verify_where_the_directory_does_not_exist_is_an_empty_valid_trail(self, tmp_path):
        """The other side of codex #5's split: an absent directory means no
        trail yet, not an unreadable one.

        ⛔ MUTATION-CHECKED: treat ``FileNotFoundError`` like any other
        ``OSError`` and this fails.
        """
        result = AuditTrail.verify(tmp_path / "absent" / "m.db")

        assert result.valid is True
        assert result.total_entries == 0

    def test_set_aside_names_are_outside_the_sealed_language_and_stay_put(self, tmp_path):
        """Fan-in desk, round 10: the claim that a ``.dup-`` or ``.stale-`` name
        is outside the sealed-file language was a docstring. Round 5's
        dot-filename bugs lived in exactly this kind of unasserted name rule.
        Set-aside files must not be adopted, must not be reported as
        unmanifested, and a second open must neither rename nor adopt them.

        ⛔ MUTATION-CHECKED: let ``_SEALED_SUFFIX_PATTERN`` accept any tail after
        ``.jsonl`` and this fails.
        """
        db, _, sealed = self._trail_with_a_sealed_week(tmp_path)
        (tmp_path / "m.audit.1999-W01.jsonl").write_bytes(gzip.decompress(sealed.read_bytes()))
        (tmp_path / "m.audit.1998-W40.jsonl.gz.tmp").write_bytes(b"partial")

        def set_aside_names():
            return sorted(p.name for p in tmp_path.iterdir() if ".dup-" in p.name or ".stale-" in p.name)

        AuditTrail(db).log("first_open", {})
        aside = set_aside_names()
        assert len(aside) == 2, aside
        assert not any(audit_module._is_sealed_filename(n, "m") for n in aside)
        manifest_after_first = (tmp_path / "m.audit.manifest.json").read_bytes()

        AuditTrail(db).log("second_open", {})

        assert set_aside_names() == aside
        assert (tmp_path / "m.audit.manifest.json").read_bytes() == manifest_after_first
        result = AuditTrail.verify(db)
        assert result.valid is True, result.error

    @pytest.mark.skipif(_RUNS_AS_ROOT, reason="root reads a mode-000 file")
    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="chmod on Windows/NTFS toggles only the read-only attribute, "
        "not POSIX-style access bits; a mode-000 file stays readable there, "
        "so this simulation never reaches the code path under test",
    )
    def test_an_orphan_skipped_while_unreadable_is_never_spliced_in_later(
        self, tmp_path, monkeypatch
    ):
        """HIGH, L1 + L2, round 10, reproduced. An orphan unreadable past the
        retries was skipped and writes continued from the sealed tip; once
        readable, the next open appended it after them and ``verify()``
        reported "Hash mismatch" on every later run. (A ``rotated_past`` case
        here re-ran the same init path, L1 10-03; the rotation path is
        test_the_same_process_cannot_write_past_an_unreadable_newer_week.)

        Round 10's answer (its SEAT ruling: writes continue, the week is never
        adopted) was superseded by Phill 2026-10-03: with no usable active
        file the writes are refused while the orphan is unreadable, so nothing
        is written past it, and once readable it is adopted into one chain.
        """
        db, orphan = TestFixDiffRound9LoudNotSilent._failed_rotation(tmp_path, monkeypatch, segment=5)
        orphan.chmod(0)
        try:
            reopened = AuditTrail(db)
            with pytest.raises(audit_module._ManifestUnavailable):
                reopened.log("while_unreadable", {})
        finally:
            orphan.chmod(0o600)

        AuditTrail(db).log("readable_again", {})

        names = [f["filename"] for f in AuditTrail(db)._load_manifest()["files"]]
        assert orphan.name in names
        result = AuditTrail.verify(db)
        assert result.valid is True, result.error

    def test_an_orphan_that_does_not_continue_the_sealed_chain_is_not_adopted(
        self, tmp_path, monkeypatch
    ):
        """The chain-tip half of the no-splice rule, isolated: the active file
        is gone, so only the tip check can refuse. Shape: a second failed
        rotation after a week was skipped leaves an orphan that links to an
        older week than the manifest's last one.

        ⛔ MUTATION-CHECKED: drop the chain-tip check and this fails — the
        orphan is adopted and ``verify()`` reports a hash mismatch.
        """
        db, orphan = TestFixDiffRound9LoudNotSilent._failed_rotation(tmp_path, monkeypatch, segment=5)
        foreign = json.dumps(
            {"v": 1, "seq": 0, "ts": "1999-01-10T00:00:00.000000Z", "event": "x",
             "actor": "a", "prev_hash": GENESIS_HASH},
            sort_keys=True, separators=(",", ":"),
        )
        orphan.write_text(foreign + "\n", encoding="utf-8")

        # The active file's entries were in the orphan this fixture overwrote,
        # so nothing holds them now: since 1003+12 the manifest's record of the
        # active file refuses the write until audit-repair records the gap.
        with pytest.raises(audit_module._ManifestUnavailable):
            AuditTrail(db).log("after", {})
        assert AuditTrail.repair_manifest(db).repaired
        AuditTrail(db).log("after", {})

        names = [f["filename"] for f in AuditTrail(db)._load_manifest()["files"]]
        assert orphan.name not in names
        result = AuditTrail.verify(db)
        assert result.valid is False
        assert "Unmanifested sealed audit file" in (result.error or ""), result.error

    def test_a_different_copy_under_a_manifested_week_name_stays_reported(self, tmp_path):
        """MED, L1, round 10, reproduced. A copy under the name of a week the
        manifest already lists was set aside unread. After a clock regression
        that copy can hold entries the listed one lacks, and ``verify()`` then
        returned valid=True with them missing.

        ⛔ MUTATION-CHECKED: set the copy aside without comparing digests and
        this fails — ``verify()`` is valid.
        """
        db, _, sealed = self._trail_with_a_sealed_week(tmp_path)
        other = tmp_path / "m.audit.1999-W01.jsonl"
        other.write_bytes(gzip.decompress(sealed.read_bytes()) + b'{"extra":1}\n')

        AuditTrail(db).log("after", {})

        assert other.exists(), "a different copy must stay on its name"
        assert _set_aside_copies(tmp_path, other.name, "dup") == []
        result = AuditTrail.verify(db)
        assert result.valid is False
        assert "Unmanifested sealed audit file" in (result.error or ""), result.error

    def test_a_rotation_landing_mid_pass_is_not_a_short_valid_verdict(self, tmp_path, monkeypatch):
        """MED, L2, round 10, reproduced. A whole rotation landed after
        ``verify()`` had read the manifest, the new active file was still
        empty when read, and the pass returned valid=True without the week
        it never walked.

        ⛔ MUTATION-CHECKED: drop the manifest signature check and this fails
        — valid, with the newly sealed week's entries missing from the count.
        """
        db, trail, _ = self._trail_with_a_sealed_week(tmp_path)
        for i in range(4):
            trail.log("seg", {"i": i})
        real_iter = audit_module._iter_lines
        fired = []

        def rotate_first(path):
            if path.name == "m.audit.jsonl" and not fired:
                fired.append(path)
                trail._last_week = "1999-W02"
                with trail._operation_span():
                    trail._rotate_if_needed()  # seals the week; nothing appended yet
                path.touch()  # the next append has opened the new active file
            return real_iter(path)

        monkeypatch.setattr(audit_module, "_iter_lines", rotate_first)
        result = AuditTrail.verify(db)

        assert fired, "the rotation never ran inside verify()"
        assert result.valid is True, result.error
        assert result.total_entries == 5 + 1 + 4  # sealed W01, "rot", the segment

    def test_rotation_never_overwrites_a_week_already_sealed(self, tmp_path, caplog):
        """MED, L2, round 10, reproduced. A clock stepped back across a week
        boundary sealed the same week twice: the replace overwrote the first
        copy and the duplicate manifest record made the manifest unreadable.

        ⛔ MUTATION-CHECKED: drop the existing-target refusal and this fails.
        """
        db, trail, sealed = self._trail_with_a_sealed_week(tmp_path)
        before = sealed.read_bytes()
        trail.log("later", {})
        trail._last_week = "1999-W01"  # the clock went back

        with caplog.at_level(logging.WARNING, logger="anneal-memory"):
            trail.log("again", {})
            trail.log("still", {})

        assert sealed.read_bytes() == before
        assert [f["filename"] for f in trail._load_manifest()["files"]] == [sealed.name]
        assert sum("already on disk" in r.getMessage() for r in caplog.records) == 1
        result = AuditTrail.verify(db)
        assert result.valid is True, result.error
        assert result.total_entries == 5 + 4  # sealed, then rot/later/again/still

    @pytest.mark.skipif(_RUNS_AS_ROOT, reason="root lists a mode-300 directory")
    @pytest.mark.skipif(
        sys.platform == "win32", reason="chmod 0o300 does not make a directory unlistable on Windows"
    )
    def test_a_directory_that_cannot_be_listed_refuses_writes(self, tmp_path):
        """Round 10 (L1) made writes in a writable but unlistable directory
        (mode 0o300) go through, because recovery's listing raised and every
        ``log()`` failed with a raw ``OSError``. Ruling A (Phill 2026-10-08:
        fail closed when the manifest cannot be checked) supersedes that: a
        directory that cannot be listed cannot rule out a quarantine marker,
        and KL-24 L3 r6 (codex 2, run) had an initialized writer append past a
        marker there. So the append is refused as ``_ManifestUnavailable`` (a
        counted drop, naming the listing), never a raw traceback, and nothing is
        written; once the directory is listable again, writes resume.
        """
        store = tmp_path / "store"
        store.mkdir()
        db = store / "m.db"
        trail = AuditTrail(db)
        trail.log("first", {})
        before = (store / "m.audit.jsonl").read_bytes()
        store.chmod(0o300)
        try:
            for writer in (AuditTrail(db), trail):  # a new and an initialized one
                with pytest.raises(audit_module._ManifestUnavailable, match="cannot be listed"):
                    writer.log("second", {})
        finally:
            store.chmod(0o700)

        assert (store / "m.audit.jsonl").read_bytes() == before
        trail.log("third", {})
        assert AuditTrail.verify(db).total_entries == 2

    @pytest.mark.skipif(_RUNS_AS_ROOT, reason="root lists a mode-300 directory")
    @pytest.mark.skipif(sys.platform == "win32", reason="chmod cannot make a directory unlistable on Windows")
    def test_an_unlistable_directory_cannot_hide_a_quarantine(self, tmp_path):
        """Rebase of the hybrid onto round 10b, reproduced by a probe first.
        With the manifest quarantined, the active file gone and the directory
        unlistable, the marker cannot be seen. Reading "cannot list" as "no
        marker" returned a fresh manifest and the next ``log()`` wrote seq 0
        from GENESIS past the quarantine: a forked chain.

        ⛔ MUTATION-CHECKED: swallow the listing error in ``_load_manifest`` as
        "no markers" and ``log()`` succeeds here, writing an active file.
        """
        store = tmp_path / "store"
        store.mkdir()
        db = store / "m.db"
        AuditTrail(db).log("first", {})
        (store / "m.audit.manifest.json").write_text("{not json")
        with pytest.raises(audit_module._ManifestQuarantined):
            _op_trail = AuditTrail(db)
            with _op_trail._operation_span():
                _op_trail._load_manifest()
        (store / "m.audit.jsonl").unlink()
        before = sorted(p.name for p in store.iterdir())

        store.chmod(0o300)
        try:
            with pytest.raises(audit_module._ManifestUnavailable):
                AuditTrail(db).log("second", {})
        finally:
            store.chmod(0o700)

        assert sorted(p.name for p in store.iterdir()) == before, "nothing written"


class TestRotationFsyncUsesAWritableHandle:
    """complement HIGH, L3 of round 10b (input 96866d6e049777cd). REASONED from
    documents, not run, because nothing here runs Windows: CPython's os.fsync
    is _commit there, the UCRT's _commit calls FlushFileBuffers, and
    FlushFileBuffers needs a handle with GENERIC_WRITE. Round 10b reopened the
    gzip temp read-only to fsync it. This test emulates that one requirement on
    POSIX: an fsync on a regular file opened read-only fails.

    ⛔ MUTATION-CHECKED against 397e4a3's read-only reopen: this fails there.
    """

    def test_rotation_fsyncs_the_temp_through_a_writable_handle(self, tmp_path, monkeypatch):
        import errno
        import stat

        fcntl = pytest.importorskip("fcntl")
        real_fsync = os.fsync
        modes: list[int] = []

        def windows_like_fsync(fd):
            if stat.S_ISREG(os.fstat(fd).st_mode):
                mode = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE
                modes.append(mode)
                if mode == os.O_RDONLY:
                    raise OSError(errno.EBADF, "FlushFileBuffers needs GENERIC_WRITE")
            return real_fsync(fd)

        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("pre", {"i": i})
        monkeypatch.setattr(os, "fsync", windows_like_fsync)
        trail._last_week = "1999-W01"
        trail.log("rot", {})

        assert (tmp_path / "m.audit.1999-W01.jsonl.gz").exists()
        assert modes and os.O_RDONLY not in modes


class TestRound10bL3Fixes:
    """L3 of round 10b (input 96866d6e049777cd): codex X1, X2 and X3 (X3 also
    complement). Each was reproduced on 397e4a3 before it was fixed."""

    def test_a_differing_orphan_copy_stays_on_its_name(self, tmp_path):
        """codex X1, reproduced: the ``.gz`` of an orphaned week held one more
        chained entry than its ``.jsonl``. Recovery adopted the ``.jsonl``, set
        the ``.gz`` aside, and ``verify()`` returned valid=True without it.

        ⛔ MUTATION-CHECKED: set aside every copy that was not adopted and this
        fails. Timed too: the left copy must not read as a rotation in flight.
        """
        import time

        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("pre", {"i": i})
        trail._last_week = "1999-W01"
        trail.log("rot0", {})
        for i in range(4):
            trail.log("seg", {"i": i})
        active = tmp_path / "m.audit.jsonl"
        lines = [l for l in active.read_text().splitlines() if l.strip()]
        last = json.loads(lines[-1])
        extra = json.dumps(
            dict(last, seq=last["seq"] + 1, event="only-in-gz",
                 prev_hash=AuditTrail._compute_hash(lines[-1])),
            separators=(",", ":"), sort_keys=True,
        )
        plain = tmp_path / "m.audit.1999-W02.jsonl"
        packed = tmp_path / "m.audit.1999-W02.jsonl.gz"
        plain.write_text("\n".join(lines) + "\n")
        packed_bytes = gzip.compress(("\n".join(lines + [extra]) + "\n").encode())
        packed.write_bytes(packed_bytes)
        active.unlink()  # the rotation had renamed it away

        AuditTrail(db).log("after", {})

        assert packed.read_bytes() == packed_bytes, "the differing copy stays on its name"
        assert not list(tmp_path.glob("*.dup-*"))
        started = time.monotonic()
        result = AuditTrail.verify(db)
        assert time.monotonic() - started < audit_module._ROTATION_SETTLE_MAX_SECONDS
        assert result.valid is False, "the extra entry must not vanish behind a valid verify"

    def test_a_first_rotation_between_listing_and_pass_is_not_a_short_valid_verdict(
        self, tmp_path, monkeypatch
    ):
        """codex X2, reproduced on 397e4a3 (the zero-byte active file is
        SIMULATED by truncation, standing in for the rollback of a failed first
        append): ``verify()`` listed the directory before the first manifest
        existed, a whole rotation landed, and the pass returned valid=True with
        0 entries while the sealed week held 3.

        ⛔ MUTATION-CHECKED: take the manifest signature after the listing and
        this fails with total_entries == 0.
        """
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("pre", {"i": i})
        real = AuditTrail.__dict__["_verify_listed"].__func__
        fired: list[bool] = []

        def racing(cls, *args, **kwargs):
            if not fired:
                fired.append(True)
                trail._last_week = "1999-W01"
                trail.log("rot", {})
                (tmp_path / "m.audit.jsonl").write_bytes(b"")
                _first_append_never_completed(db)
            return real(cls, *args, **kwargs)

        monkeypatch.setattr(AuditTrail, "_verify_listed", classmethod(racing))
        result = AuditTrail.verify(db)

        assert fired
        assert result.valid is True and result.total_entries == 3, result

    def test_a_collision_refusal_does_not_stop_later_rotations(self, tmp_path, monkeypatch):
        """codex X3 + complement, reproduced: after one refusal onto a sealed
        week, ``_last_week`` stayed on that week, so a long-lived process never
        rotated again, even weeks later.

        ⛔ MUTATION-CHECKED: leave ``_last_week`` unchanged on the refusal and
        this fails.
        """
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("pre", {"i": i})
        trail._last_week = "1999-W01"
        trail.log("rot", {})

        monkeypatch.setattr(audit_module, "_iso_week_now", lambda: "2099-W05")
        trail._last_week = "1999-W01"
        trail.log("clock-back", {})  # refused: 1999-W01 is already sealed
        assert not (tmp_path / "m.audit.2099-W05.jsonl.gz").exists()

        monkeypatch.setattr(audit_module, "_iso_week_now", lambda: "2099-W06")
        trail.log("next-week", {})

        assert (tmp_path / "m.audit.2099-W05.jsonl.gz").exists()
        assert AuditTrail.verify(db).valid is True

    def test_an_empty_listing_during_a_first_rotation_is_not_a_valid_verdict(
        self, tmp_path, monkeypatch
    ):
        """codex, L3 re-pass of round 10b (input 83b3b563fba06d97), reproduced
        with a SIMULATED listing: the pass is handed an empty listing, standing
        in for a directory enumeration that missed every name while a first
        rotation landed. The empty-trail return skipped the signature check and
        called the trail valid with 0 entries while the sealed week held 3.

        ⛔ MUTATION-CHECKED: drop the signature check before the empty-trail
        return and this fails with total_entries == 0.
        """
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("pre", {"i": i})
        real = AuditTrail.__dict__["_verify_listed"].__func__
        fired: list[bool] = []

        def racing(cls, db_path, names, manifest_signature):
            if not fired:
                fired.append(True)
                trail._last_week = "1999-W01"
                trail.log("rot", {})
                (tmp_path / "m.audit.jsonl").write_bytes(b"")
                _first_append_never_completed(db)
                names = set()
            return real(cls, db_path, names, manifest_signature)

        monkeypatch.setattr(AuditTrail, "_verify_listed", classmethod(racing))
        result = AuditTrail.verify(db)

        assert fired
        assert result.valid is True and result.total_entries == 3, result

    def test_deleting_the_sealed_and_active_files_is_not_a_valid_empty_trail(self, tmp_path):
        """complement, codex and glm, L3 re-pass of round 10b (input
        1bd0c678e89d3b87), reproduced on this branch and on main 2ed7579: with
        the manifest's sealed file and the active file both deleted, verify()
        returned valid=True with 0 entries.

        ⛔ MUTATION-CHECKED: check missing files after the empty-trail return
        and this fails.
        """
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("pre", {"i": i})
        trail._last_week = "1999-W01"
        trail.log("rot", {})
        (tmp_path / "m.audit.1999-W01.jsonl.gz").unlink()
        (tmp_path / "m.audit.jsonl").unlink()

        result = AuditTrail.verify(db)

        assert result.valid is False
        assert "Missing sealed files" in (result.error or "")

    def test_an_audit_file_the_listing_missed_is_not_a_valid_empty_trail(self, tmp_path):
        """codex, same re-pass, reproduced with a SIMULATED listing: a crashed
        first rotation left a sealed file and no manifest; a pass whose listing
        missed it called the trail valid and empty.

        ⛔ MUTATION-CHECKED: drop the fresh listing before the empty-trail
        return and this fails.
        """
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("pre", {"i": i})
        (tmp_path / "m.audit.jsonl").rename(tmp_path / "m.audit.1999-W01.jsonl")
        # No manifest: a release before 1003+12 wrote none until the first
        # rotation; this one saves it on the first append (``active_begun``).
        (tmp_path / "m.audit.manifest.json").unlink()

        result = AuditTrail._verify_listed(db, set(), None)

        assert result.valid is False and "appeared" in (result.error or "")


class TestHybridManifestQuarantine:
    """The hybrid manifest quarantine, ruled by Phill 2026-09-13 (via desk
    0913+31). Each case here was first run end to end against real
    subprocesses by 0913+35 on 2026-09-13; these pin what those runs showed.
    """

    @staticmethod
    def _two_sealed_weeks(tmp_path):
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("pre", {"i": i})
        trail._last_week = "1999-W01"
        trail.log("rot1", {})
        trail.log("mid", {})
        trail._last_week = "1999-W02"
        trail.log("rot2", {})
        return db

    @staticmethod
    def _sealed_names(tmp_path):
        return sorted(p.name for p in tmp_path.glob("m.audit.1999-*"))

    def test_an_invalid_manifest_is_quarantined_not_replaced(self, tmp_path):
        db = self._two_sealed_weeks(tmp_path)
        manifest = tmp_path / "m.audit.manifest.json"
        manifest.write_bytes(b"{not json")
        active = tmp_path / "m.audit.jsonl"
        before = active.read_bytes()

        # Ruling A (Phill 2026-10-08), superseding the 09-13 hybrid's "appending
        # continues": the append that discovers the invalid manifest is refused,
        # and so is every later one until audit-repair.
        for event in ("after", "again"):
            with pytest.raises(audit_module._ManifestQuarantined, match="audit-repair"):
                AuditTrail(db).log(event, {})

        markers = audit_module._quarantine_markers(tmp_path, "m")
        assert len(markers) == 1
        assert (tmp_path / markers[0]).read_bytes() == b"{not json"
        assert not manifest.exists(), "no fresh manifest may be written over the quarantine"
        assert active.read_bytes() == before, "nothing appended"
        result = AuditTrail.verify(db)
        assert result.valid is False and "quarantined" in (result.error or "")

        assert AuditTrail.repair_manifest(db).repaired is True
        AuditTrail(db).log("resumed", {})
        assert json.loads(active.read_text().splitlines()[-1])["event"] == "resumed"
        assert AuditTrail.verify(db).valid

    def test_rotation_and_retention_pause_while_quarantined(self, tmp_path):
        """Ruling A (Phill 2026-10-08): the append itself is refused while
        quarantined, superseding the 09-13 hybrid's "appending continues"; what
        this still pins is that nothing is sealed and retention deletes nothing."""
        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        trail = AuditTrail(db)
        # The append that discovers the invalid manifest quarantines it, and is
        # refused (ruling A).
        with pytest.raises(audit_module._ManifestQuarantined):
            trail.log("quarantines", {})
        assert audit_module._quarantine_markers(tmp_path, "m")
        sealed = self._sealed_names(tmp_path)
        before = (tmp_path / "m.audit.jsonl").read_bytes()

        trail._last_week = "1999-W03"
        with pytest.raises(audit_module._ManifestQuarantined, match="audit-repair"):
            trail.log("would-rotate", {})

        assert self._sealed_names(tmp_path) == sealed
        assert trail._last_week == "1999-W03", "left for a later log() to retry"
        assert (tmp_path / "m.audit.jsonl").read_bytes() == before, "nothing appended"
        trail._retention_days = 0
        with trail._operation_span():
            assert trail._cleanup() == 0
        assert self._sealed_names(tmp_path) == sealed

    def test_an_empty_active_file_seeds_from_the_newest_sealed_tail(self, tmp_path):
        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        (tmp_path / "m.audit.jsonl").unlink()
        raw = gzip.decompress((tmp_path / "m.audit.1999-W02.jsonl.gz").read_bytes())
        tail = [l for l in raw.splitlines() if l.strip()][-1].decode("utf-8")

        # Ruling A (Phill 2026-10-08): refused while quarantined, nothing written.
        with pytest.raises(audit_module._ManifestQuarantined, match="audit-repair"):
            AuditTrail(db).log("seeded", {})
        assert not (tmp_path / "m.audit.jsonl").exists()

        # The repair cannot know whether the deleted active file held entries, so
        # it records one possible gap, reported by the repair and by verify.
        repaired = AuditTrail.repair_manifest(db)
        assert repaired.repaired is True, repaired.error
        [gap] = repaired.set_aside
        assert "possible gap" in gap["cause"] and gap["set_aside_as"] == ""
        assert gap["filename"] == "m.audit.jsonl"
        # KL-24 L3 r6 (codex 10, run): marked explicitly and reported as a
        # POSSIBLE gap, never as entries that definitely went missing.
        assert gap["certainty"] == "possible"
        [line] = audit_module.set_aside_report_lines([gap], db)
        assert line.startswith("POSSIBLE GAP:") and "went missing" not in line
        assert AuditTrail.verify(db).set_aside == [gap]

        # With the gap on record, the next append seeds from the sealed tail.
        AuditTrail(db).log("seeded", {})

        first = json.loads((tmp_path / "m.audit.jsonl").read_text().splitlines()[0])
        assert first["event"] == "seeded" and first["seq"] == 0
        assert first["prev_hash"] == AuditTrail._compute_hash(tail)

    def test_seeding_refuses_without_a_sealed_tail(self, tmp_path):
        db = tmp_path / "m.db"
        AuditTrail(db).log("first", {})
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        (tmp_path / "m.audit.jsonl").unlink()

        with pytest.raises(audit_module._ManifestQuarantined):
            AuditTrail(db).log("second", {})

        assert not (tmp_path / "m.audit.jsonl").exists(), "no chain guessed from genesis"

    @pytest.mark.skipif(_RUNS_AS_ROOT, reason="root reads a mode-000 file")
    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="chmod on Windows/NTFS toggles only the read-only attribute, "
        "not POSIX-style access bits; a mode-000 file stays readable there, "
        "so this simulation never reaches the code path under test",
    )
    def test_a_transient_manifest_read_error_neither_quarantines_nor_overwrites(self, tmp_path):
        db = self._two_sealed_weeks(tmp_path)
        manifest = tmp_path / "m.audit.manifest.json"
        original = manifest.read_bytes()
        trail = AuditTrail(db)
        trail.log("init", {})
        manifest.chmod(0)
        try:
            with pytest.raises(audit_module._ManifestUnavailable) as caught:
                trail._load_manifest()
            assert not isinstance(caught.value, audit_module._ManifestQuarantined)
            trail._last_week = "1999-W03"
            trail.log("during", {})
        finally:
            manifest.chmod(0o600)

        assert audit_module._quarantine_markers(tmp_path, "m") == []
        assert manifest.read_bytes() == original
        assert not (tmp_path / "m.audit.1999-W03.jsonl.gz").exists()

    def test_repair_rebuilds_in_order_and_releases_the_marker(self, tmp_path):
        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        with pytest.raises(audit_module._ManifestQuarantined):  # ruling A: refused
            AuditTrail(db).log("after", {})
        [marker] = audit_module._quarantine_markers(tmp_path, "m")

        result = AuditTrail.repair_manifest(db)

        assert result.repaired is True and result.chain_anchor_recovered is False, result.error
        assert result.files == ["m.audit.1999-W01.jsonl.gz", "m.audit.1999-W02.jsonl.gz"]
        manifest = json.loads((tmp_path / "m.audit.manifest.json").read_text())
        assert [f["filename"] for f in manifest["files"]] == result.files
        assert all(f["sha256_file"] == "" for f in manifest["files"]), "never recomputed"
        assert audit_module._quarantine_markers(tmp_path, "m") == []
        assert (tmp_path / f"{marker}.repaired").read_bytes() == b"{not json"
        verdict = AuditTrail.verify(db)
        assert verdict.valid is True and verdict.anchor_trusted is True, verdict.error

    def test_repair_after_retention_reports_an_untrusted_anchor(self, tmp_path):
        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.1999-W01.jsonl.gz").unlink()  # the shape retention leaves
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")

        result = AuditTrail.repair_manifest(db)

        assert result.repaired is True and result.chain_anchor_recovered is True, result.error
        verdict = AuditTrail.verify(db)
        assert verdict.valid is True, verdict.error
        assert verdict.anchor_trusted is False

    def test_repair_refuses_a_corrupt_week_and_writes_nothing(self, tmp_path):
        db = self._two_sealed_weeks(tmp_path)
        week = tmp_path / "m.audit.1999-W01.jsonl.gz"
        week.write_bytes(week.read_bytes()[:25])
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        with pytest.raises(audit_module._ManifestQuarantined):  # ruling A: refused
            AuditTrail(db).log("after", {})
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

        result = AuditTrail.repair_manifest(db)

        assert result.repaired is False and "1999-W01" in (result.error or "")
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before

    def test_repair_refuses_weeks_that_do_not_chain(self, tmp_path):
        db = self._two_sealed_weeks(tmp_path)
        week = tmp_path / "m.audit.1999-W02.jsonl.gz"
        lines = gzip.decompress(week.read_bytes()).splitlines(keepends=True)
        # Re-link the rest of the week so it chains internally and only its
        # link to the week before is broken; otherwise the internal-chain check
        # (L3 of the hybrid) refuses first, with a different message.
        prev_hash = "sha256:" + "0" * 64
        relinked = []
        for raw in lines:
            if not raw.strip():
                continue
            entry = json.loads(raw)
            entry["prev_hash"] = prev_hash
            text = json.dumps(entry, separators=(",", ":"), sort_keys=True)
            relinked.append((text + "\n").encode())
            prev_hash = AuditTrail._compute_hash(text)
        week.write_bytes(gzip.compress(b"".join(relinked)))
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")

        result = AuditTrail.repair_manifest(db)

        assert result.repaired is False and "does not chain" in (result.error or "")
        assert not (tmp_path / "m.audit.manifest.json").exists()
        assert len(audit_module._quarantine_markers(tmp_path, "m")) == 1

    def test_repair_refuses_a_valid_manifest(self, tmp_path):
        db = self._two_sealed_weeks(tmp_path)
        manifest = tmp_path / "m.audit.manifest.json"
        original = manifest.read_bytes()

        result = AuditTrail.repair_manifest(db)

        assert result.repaired is False and "nothing to repair" in (result.error or "")
        assert manifest.read_bytes() == original


class TestHybridL3Fixes:
    """L3 of the hybrid (input 6e433954439ed92b: complement, codex, glm). Each
    was reproduced on the hybrid rebased onto 93073b6 before it was fixed; the
    second-listing failure only by injection in one process."""

    _two_sealed_weeks = staticmethod(TestHybridManifestQuarantine._two_sealed_weeks)

    def _quarantined(self, tmp_path):
        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        # Ruling A (Phill 2026-10-08): the append that quarantines is refused.
        with pytest.raises(audit_module._ManifestQuarantined):
            AuditTrail(db).log("quarantines", {})
        return db

    @pytest.mark.skipif(_RUNS_AS_ROOT, reason="root lists a mode-300 directory")
    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="chmod on Windows/NTFS does not restrict directory listing "
        "(no POSIX permission bits, and CI runs as an admin account that "
        "bypasses ACL restrictions anyway); the unlistable-directory "
        "condition never occurs",
    )
    def test_repair_in_an_unlistable_directory_refuses_instead_of_raising(self, tmp_path):
        """complement + codex: PermissionError out of repair_manifest.

        ⛔ MUTATION-CHECKED: drop the guard on the first marker listing and this raises.
        """
        db = self._quarantined(tmp_path)
        before = sorted(p.name for p in tmp_path.iterdir())
        tmp_path.chmod(0o300)
        try:
            result = AuditTrail.repair_manifest(db)
        finally:
            tmp_path.chmod(0o700)

        assert result.repaired is False and "Cannot list" in (result.error or "")
        assert sorted(p.name for p in tmp_path.iterdir()) == before

    def test_repair_that_cannot_save_keeps_the_marker(self, tmp_path, monkeypatch):
        """codex: a failed save escaped as a traceback."""
        db = self._quarantined(tmp_path)
        [marker] = audit_module._quarantine_markers(tmp_path, "m")

        def disk_full(self, *args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(AuditTrail, "_save_manifest", disk_full)
        result = AuditTrail.repair_manifest(db)

        assert result.repaired is False and "save" in (result.error or "")
        assert audit_module._quarantine_markers(tmp_path, "m") == [marker]

    def test_repair_does_not_relist_after_quarantining(self, tmp_path, monkeypatch):
        """codex MED (input a927e791ce5df4eb), reproduced by INJECTION: repair
        quarantined the manifest, then a failed listing made it report
        "nothing was written" with the marker already on disk. Listings: repair's
        own, the one inside _load_manifest, the one it repeats under the manifest
        lock before renaming (spore-1030), then the re-list this removes.
        """
        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        real = audit_module._quarantine_markers
        calls = []

        def fourth_listing_fails(audit_dir, stem):
            calls.append(stem)
            if len(calls) == 4:
                raise PermissionError(13, "fourth listing")
            return real(audit_dir, stem)

        monkeypatch.setattr(audit_module, "_quarantine_markers", fourth_listing_fails)
        result = AuditTrail.repair_manifest(db)

        assert result.repaired is True, result.error
        assert AuditTrail.verify(db).valid

    def test_verify_reads_markers_from_its_one_listing(self, tmp_path, monkeypatch):
        """complement + codex, reproduced by INJECTION: a second listing that
        failed inside the pass raised out of verify().

        ⛔ MUTATION-CHECKED: call _quarantine_markers in _verify_listed and this raises.
        """
        db = self._quarantined(tmp_path)

        def second_listing(*args, **kwargs):
            raise PermissionError(13, "second listing")

        monkeypatch.setattr(audit_module, "_quarantine_markers", second_listing)
        result = AuditTrail.verify(db)

        assert result.valid is False and "quarantined" in (result.error or "")

    def test_repair_refuses_a_week_that_breaks_internally(self, tmp_path):
        """codex: repair released the marker over a week verify() rejected.

        ⛔ MUTATION-CHECKED: never set chain_break_seq and this repairs.
        """
        db = self._two_sealed_weeks(tmp_path)
        week = tmp_path / "m.audit.1999-W01.jsonl.gz"
        lines = gzip.decompress(week.read_bytes()).splitlines(keepends=True)
        middle = json.loads(lines[1])
        middle["prev_hash"] = "sha256:" + "1" * 64
        lines[1] = (json.dumps(middle, separators=(",", ":"), sort_keys=True) + "\n").encode()
        week.write_bytes(gzip.compress(b"".join(lines)))
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")

        result = AuditTrail.repair_manifest(db)

        assert result.repaired is False and "hash-chain internally" in (result.error or "")
        assert not (tmp_path / "m.audit.manifest.json").exists()
        assert len(audit_module._quarantine_markers(tmp_path, "m")) == 1

    def test_repair_with_no_sealed_file_anchors_on_the_active_file(self, tmp_path):
        """glm: with every sealed file gone the rebuilt manifest anchored at
        genesis and verify() reported a hash mismatch at seq 0.

        ⛔ MUTATION-CHECKED: anchor at genesis when no record survives and this fails.
        """
        db = self._two_sealed_weeks(tmp_path)
        for sealed in tmp_path.glob("m.audit.1999-*"):
            sealed.unlink()
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")

        result = AuditTrail.repair_manifest(db)

        assert result.repaired is True and result.chain_anchor_recovered is True, result.error
        verdict = AuditTrail.verify(db)
        assert verdict.valid is True, verdict.error
        assert verdict.anchor_trusted is False

    def test_repair_lists_an_unreadable_copy_it_did_not_choose(self, tmp_path):
        """codex: a truncated .gz scanned before a readable .jsonl was dropped
        from ``untracked``.

        ⛔ MUTATION-CHECKED: leave unreadable copies out of ``untracked`` and this fails.
        """
        db = self._two_sealed_weeks(tmp_path)
        packed = tmp_path / "m.audit.1999-W02.jsonl.gz"
        (tmp_path / "m.audit.1999-W02.jsonl").write_bytes(gzip.decompress(packed.read_bytes()))
        packed.write_bytes(packed.read_bytes()[:25])
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")

        result = AuditTrail.repair_manifest(db)

        assert result.repaired is True, result.error
        assert "m.audit.1999-W02.jsonl" in result.files
        assert "m.audit.1999-W02.jsonl.gz" in result.untracked

    def test_anchor_trusted_survives_a_damaged_trail(self, tmp_path):
        """codex: after a recovered-anchor repair, the unmanifested and missing
        file verdicts reported anchor_trusted=True.

        ⛔ MUTATION-CHECKED: drop anchor_trusted from the unmanifested return and this fails.
        """
        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.1999-W01.jsonl.gz").unlink()
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        assert AuditTrail.repair_manifest(db).chain_anchor_recovered is True
        packed = tmp_path / "m.audit.1999-W02.jsonl.gz"
        stray = tmp_path / "m.audit.1999-W09.jsonl.gz"
        stray.write_bytes(packed.read_bytes())

        unmanifested = AuditTrail.verify(db)
        stray.unlink()
        packed.rename(tmp_path / "gone.bak")
        missing = AuditTrail.verify(db)

        assert unmanifested.valid is False and unmanifested.anchor_trusted is False
        assert missing.valid is False and missing.anchor_trusted is False

    def test_anchor_trusted_survives_the_empty_trail_returns(self, tmp_path, monkeypatch):
        """The rebase onto round 10b 01b2ed8 moved the empty-trail verdict below
        the missing-files check and added a signature re-check before it; H7's
        anchor_trusted had to be carried onto both. A recovered anchor with no
        file left reached the valid return reporting anchor_trusted=True.
        """
        manifest = {
            "version": 1, "db_path": "m.db", "active_file": "m.audit.jsonl",
            "active_last_hash": audit_module.GENESIS_HASH, "active_last_seq": 0,
            "files": [], "chain_anchor": "a" * 64, "chain_anchor_recovered": True,
        }
        (tmp_path / "m.audit.manifest.json").write_text(json.dumps(manifest))
        db = tmp_path / "m.db"

        empty = AuditTrail.verify(db)
        # A different signature on every stat: the one taken before the listing
        # never matches the re-check, so every pass sees a changed manifest.
        ticks = iter(range(1000))
        monkeypatch.setattr(audit_module, "_stat_signature", lambda path: (next(ticks), 0, 0))
        monkeypatch.setattr(audit_module, "_ROTATION_POLL_SECONDS", 0)
        changed = AuditTrail.verify(db)

        assert empty.valid is True and empty.anchor_trusted is False
        assert changed.valid is False and "changed" in (changed.error or "")
        assert changed.anchor_trusted is False

    def test_repair_releases_every_marker_the_quarantine_saw(self, tmp_path, monkeypatch):
        """glm HIGH (re-pass 598cd40ffcfcbc18), reproduced by INJECTION: two markers
        that appeared between repair's listing and _load_manifest's were passed
        on as one, so repair released only the newest and left the trail
        quarantined behind repaired=True.
        """
        db = self._two_sealed_weeks(tmp_path)
        manifest = tmp_path / "m.audit.manifest.json"
        manifest.write_bytes(b"{not json")
        real = audit_module._quarantine_markers
        calls = []

        def two_quarantines_land(audit_dir, stem):
            calls.append(stem)
            if len(calls) == 2:
                manifest.rename(tmp_path / "m.audit.manifest.json.corrupt-20260913T000000000001Z")
                (tmp_path / "m.audit.manifest.json.corrupt-20260913T000000000002Z").write_bytes(b"{not json")
            return real(audit_dir, stem)

        monkeypatch.setattr(audit_module, "_quarantine_markers", two_quarantines_land)
        result = AuditTrail.repair_manifest(db)
        monkeypatch.setattr(audit_module, "_quarantine_markers", real)

        assert result.repaired is True, result.error
        assert audit_module._quarantine_markers(tmp_path, "m") == []
        assert AuditTrail.verify(db).valid

    def test_repair_does_not_claim_success_over_a_new_quarantine(self, tmp_path, monkeypatch):
        """codex HIGH (re-pass c7c73130c1022f53), reproduced by INJECTION: a reader
        that parsed the old invalid bytes quarantined the manifest repair had just
        saved; repair released its snapshot of markers and returned repaired=True
        while verify() rejected the trail as quarantined."""
        db = self._two_sealed_weeks(tmp_path)
        manifest = tmp_path / "m.audit.manifest.json"
        manifest.write_bytes(b"{not json")
        real = AuditTrail._save_manifest

        def save_then_stale_reader_quarantines(self, m):
            real(self, m)
            manifest.rename(tmp_path / "m.audit.manifest.json.corrupt-20260914T000000000009Z")

        monkeypatch.setattr(AuditTrail, "_save_manifest", save_then_stale_reader_quarantines)
        result = AuditTrail.repair_manifest(db)
        monkeypatch.setattr(AuditTrail, "_save_manifest", real)

        assert result.repaired is False
        assert "quarantined again" in result.error
        assert not AuditTrail.verify(db).valid
        # Re-running repair, as the error says, clears it.
        assert AuditTrail.repair_manifest(db).repaired is True
        assert AuditTrail.verify(db).valid

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
    def test_a_fifo_named_like_a_sealed_file_is_reported_not_opened(self, tmp_path, monkeypatch):
        """codex MED (re-pass adde8c3bcfc957e5), reproduced: a FIFO named
        ``<stem>.audit.<week>.jsonl`` beside its manifested .gz was opened to compare
        bytes, and verify() and ``anneal-memory audit`` both blocked until killed."""
        db = self._two_sealed_weeks(tmp_path)
        fifo = tmp_path / "m.audit.1999-W01.jsonl"
        os.mkfifo(fifo)

        def must_not_open(a, b):
            raise AssertionError(f"opened {a.name} / {b.name} to compare bytes")

        monkeypatch.setattr(audit_module, "_same_uncompressed_bytes", must_not_open)
        result = AuditTrail.verify(db)

        assert result.valid is False
        assert fifo.name in (result.error or "")

    @pytest.mark.skipif(
        not hasattr(os, "mkfifo") or not hasattr(__import__("signal"), "SIGALRM"),
        reason="needs os.mkfifo and SIGALRM",
    )
    def test_a_file_swapped_for_a_fifo_after_it_was_checked_is_not_waited_on(self, tmp_path, monkeypatch):
        """codex MED (re-pass f0b24290a7232c06), reproduced by INJECTION: a leftover
        .jsonl passed the regular-file check, was swapped for a FIFO before the byte
        comparison opened it, and verify() blocked until a 15s alarm killed it."""
        import gzip
        import signal

        db = self._two_sealed_weeks(tmp_path)
        gz = tmp_path / "m.audit.1999-W01.jsonl.gz"
        leftover = tmp_path / "m.audit.1999-W01.jsonl"
        with gzip.open(gz, "rb") as src:
            leftover.write_bytes(src.read())
        real = audit_module._regular_or_gone

        def regular_then_swapped(path):
            out = real(path)
            if path == leftover and out:
                path.unlink()
                os.mkfifo(path)
            return out

        monkeypatch.setattr(audit_module, "_regular_or_gone", regular_then_swapped)

        class Hung(BaseException):
            """Not an OSError or an Exception: TimeoutError is an OSError, and the
            readers turn OSError into "unreadable", which swallowed the first
            alarm and let a retry block with no alarm left armed."""

        def hung(signum, frame):
            raise Hung("blocked opening the swapped-in FIFO")

        old = signal.signal(signal.SIGALRM, hung)
        signal.alarm(10)
        try:
            result = AuditTrail.verify(db)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

        assert result.valid is False
        assert leftover.name in (result.error or "")

    def test_a_failed_fdopen_surfaces_its_own_error_not_ebadf(self, tmp_path, monkeypatch):
        """glm MED (re-pass 191bdcdd254b37be), reproduced by INJECTION: ``os.fdopen``
        closes the descriptor itself when the reader cannot be built, and
        ``_open_regular`` closed it again, so ``OSError [Errno 9] Bad file
        descriptor`` replaced the real error (and could close an fd another thread
        had just been given the same number)."""
        path = tmp_path / "x.audit.jsonl"
        path.write_bytes(b"{}\n")

        def fdopen_closes_then_fails(fd, *args, **kwargs):
            os.close(fd)
            raise ValueError("reader construction failed")

        monkeypatch.setattr(os, "fdopen", fdopen_closes_then_fails)

        with pytest.raises(ValueError, match="reader construction failed"):
            audit_module._open_regular(path)

    def test_open_regular_passes_o_binary_to_os_open(self, tmp_path, monkeypatch):
        """Diogenes MEDIUM 2026-09-15: without ``O_BINARY`` a Windows descriptor
        is in CRT text mode and a sealed ``.gz`` reads as corrupt. This asserts
        the flag reaches ``os.open`` on every platform, including those without
        the constant: the platform value is supplied where the platform lacks
        one, and stripped before the real open so the read still runs. The real
        Windows read is exercised by the Windows CI job (e.g.
        ``test_multi_rotation_verify_and_recovery`` verifies a sealed ``.gz``)."""
        path = tmp_path / "x.audit.2026-W01.jsonl.gz"
        path.write_bytes(gzip.compress(b'{"a": 1}\r\n\x1a\n'))
        fake_o_binary = 0x40000000
        monkeypatch.setattr(os, "O_BINARY", fake_o_binary, raising=False)
        real_open = os.open
        flags_seen = []

        def recording_open(p, flags, *args, **kwargs):
            flags_seen.append(flags)
            return real_open(p, flags & ~fake_o_binary, *args, **kwargs)

        monkeypatch.setattr(os, "open", recording_open)
        with audit_module._open_regular(path) as f:
            assert gzip.decompress(f.read()) == b'{"a": 1}\r\n\x1a\n'

        assert flags_seen and all(flags & fake_o_binary for flags in flags_seen)

    def test_open_regular_round_trips_crlf_and_ctrl_z_bytes_on_a_real_file(self, tmp_path):
        """Real-file companion to test_open_regular_passes_o_binary_to_os_open:
        that test proves the flag REACHES ``os.open`` via a monkeypatched
        recorder; this one proves the actual byte-level round trip on real
        disk I/O, with no mocking of ``os.open`` or ``O_BINARY``.

        ``\\r\\n`` and ``\\x1a`` (Ctrl-Z) are exactly the two byte sequences a
        Windows CRT text-mode handle mangles without ``O_BINARY``: CRLF is
        rewritten to LF, and a read stops at the first ``\\x1a`` as if it were
        EOF. On POSIX this test passes unconditionally (``O_BINARY`` is 0
        there via ``getattr``); on Windows it is the real defect Diogenes
        found — this is the test that actually exercises it, not a recorder.

        ⛔ MUTATION-CHECKED ON WINDOWS: removing ``getattr(os, "O_BINARY", 0)``
        from the ``os.open`` flags in ``_open_regular`` turns this red on a
        real Windows runner (kept as a CI run URL, not reproduced locally —
        no non-POSIX host here).
        """
        path = tmp_path / "x.audit.2026-W01.jsonl"
        payload = b'{"a": 1}\r\n\x1a{"b": 2}\r\n'
        path.write_bytes(payload)
        assert audit_module._read_regular_bytes(path) == payload

    def test_a_refusal_after_quarantining_says_so(self, tmp_path, monkeypatch):
        """codex MED (re-pass 598cd40ffcfcbc18), reproduced by INJECTION: repair
        quarantined the manifest, the listing of sealed files then failed, and
        the refusal said "nothing was written". Listings of the directory:
        repair's marker check, _load_manifest's, its repeat under the manifest
        lock (spore-1030), then the sealed-file listing this fails."""
        from pathlib import Path

        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        real_iterdir = Path.iterdir
        calls = []

        def fourth_iterdir_fails(self):
            if self == tmp_path:
                calls.append(1)
                if len(calls) == 4:
                    raise PermissionError(13, "listing sealed files")
            return real_iterdir(self)

        monkeypatch.setattr(Path, "iterdir", fourth_iterdir_fails)
        result = AuditTrail.repair_manifest(db)
        monkeypatch.setattr(Path, "iterdir", real_iterdir)

        assert result.repaired is False
        assert "quarantined as" in (result.error or "")
        assert "nothing was written" not in (result.error or "")


class TestManifestLock:
    """spore-1030: one cross-process lock around manifest saves, quarantines and
    repair. Reproduced first with two real processes (a writer paused after
    reading the old invalid manifest; repair run to completion in another
    process): the writer then quarantined the rebuilt manifest, repair had
    returned repaired=True, and verify() reported the trail quarantined."""

    _two_sealed_weeks = staticmethod(TestHybridManifestQuarantine._two_sealed_weeks)

    @pytest.mark.skipif(
        audit_module.fcntl is None,
        reason="no manifest lock on this platform (documented: no audit lock on Windows), "
        "so a repair cannot wait for a reader's span",
    )
    def test_a_repair_cannot_land_inside_a_readers_span(self, tmp_path, monkeypatch):
        """The stale-reader race (spore-1030), under one span per operation
        (10-03): it was a repair landing between a reader's read of the old
        invalid bytes and its quarantine. A repair started at that point now
        waits for the reader's span; the reader quarantines what it read, and
        the repair then rebuilds."""
        import threading as threading_module

        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        real = audit_module._read_regular_bytes
        state: dict = {"fired": False, "repaired": None, "done_in_hook": None}

        def repair_elsewhere():
            state["repaired"] = AuditTrail.repair_manifest(db)

        repairer = threading_module.Thread(target=repair_elsewhere)

        def read_then_start_a_repair(path):
            raw = real(path)
            if Path(path).name == "m.audit.manifest.json" and not state["fired"]:
                state["fired"] = True
                repairer.start()  # its own trail, its own lock descriptor
                repairer.join(0.5)
                state["done_in_hook"] = not repairer.is_alive()
            return raw

        monkeypatch.setattr(audit_module, "_read_regular_bytes", read_then_start_a_repair)
        reader = AuditTrail(db)
        with pytest.raises(audit_module._ManifestQuarantined):
            with reader._operation_span():
                reader._load_manifest()
        repairer.join(10)
        monkeypatch.setattr(audit_module, "_read_regular_bytes", real)

        assert state["done_in_hook"] is False, "the repair ran inside the reader's span"
        assert state["repaired"].repaired is True, state["repaired"].error
        assert audit_module._quarantine_markers(tmp_path, "m") == []
        assert AuditTrail.verify(db).valid

    def test_a_marker_that_lands_after_the_unlocked_read_is_not_renamed_again(
        self, tmp_path, monkeypatch
    ):
        """⛔ MUTATION-CHECKED: drop the marker listing under the lock and this
        fails (the reader renames a second, unrelated generation)."""
        db = self._two_sealed_weeks(tmp_path)
        manifest_path = tmp_path / "m.audit.manifest.json"
        manifest_path.write_bytes(b"{not json")
        real = audit_module._read_regular_bytes
        marker = "m.audit.manifest.json.corrupt-20261003T000000000001Z"
        state = {"n": 0}

        def another_process_quarantines_then_saves(path):
            raw = real(path)
            if Path(path).name == "m.audit.manifest.json" and state["n"] == 0:
                state["n"] += 1
                manifest_path.rename(tmp_path / marker)
                manifest_path.write_bytes(b"{also not json")
            return raw

        monkeypatch.setattr(audit_module, "_read_regular_bytes", another_process_quarantines_then_saves)
        with pytest.raises(audit_module._ManifestQuarantined) as caught:
            _op_trail = AuditTrail(db)
            with _op_trail._operation_span():
                _op_trail._load_manifest()
        monkeypatch.setattr(audit_module, "_read_regular_bytes", real)

        assert caught.value.markers == [marker]
        assert audit_module._quarantine_markers(tmp_path, "m") == [marker]
        assert manifest_path.read_bytes() == b"{also not json"

    @pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
    def test_the_lock_excludes_another_process(self, tmp_path):
        """A real second process holding the lock blocks a save here until it
        lets go. ⛔ MUTATION-CHECKED: skip the ``flock`` and this fails."""
        import subprocess

        db = tmp_path / "m.db"
        AuditTrail(db).log("seed", {})
        held, release = tmp_path / "held", tmp_path / "release"
        child = subprocess.Popen([
            sys.executable, "-c",
            "import sys, time; from pathlib import Path\n"
            "from anneal_memory.audit import AuditTrail\n"
            f"t = AuditTrail({str(db)!r})\n"
            "with t._manifest_lock() as ok:\n"
            # tmp + rename: the parent polls for `held` to EXIST, and a plain
            # write_text creates the file before it writes the bytes, so the
            # parent could read it empty (CI 10-03, Linux py3.11 + py3.13).
            f"    Path({str(held) + '.tmp'!r}).write_text(str(ok))\n"
            f"    Path({str(held) + '.tmp'!r}).replace({str(held)!r})\n"
            f"    while not Path({str(release)!r}).exists(): time.sleep(0.01)\n"
            "    time.sleep(0.3)\n",
        ], cwd=str(Path(audit_module.__file__).parent.parent))
        try:
            deadline = datetime.now() + timedelta(seconds=20)
            while not held.exists():
                assert datetime.now() < deadline, "child never took the lock"
            assert held.read_text() == "True"
            trail = AuditTrail(db)
            release.write_text("x")
            start = datetime.now()
            with trail._operation_span():
                trail._save_manifest(trail._fresh_manifest())
            waited = (datetime.now() - start).total_seconds()
        finally:
            release.write_text("x")
            child.wait(timeout=20)
        assert waited >= 0.2, f"the save did not wait for the other process ({waited:.3f}s)"

    def test_the_lock_is_taken_once_per_operation_never_nested(self, tmp_path):
        """One span per operation (10-03): internals require the lock and do
        not take it, so a nested take is a programming error, refused loudly
        rather than deadlocking or silently reusing the descriptor."""
        trail = AuditTrail(tmp_path / "m.db")
        with trail._manifest_lock():
            trail._save_manifest(trail._fresh_manifest())
            with pytest.raises(RuntimeError):
                with trail._manifest_lock():
                    pass
            assert trail._lock_owner is not None
        assert trail._lock_owner is None and trail._lock_fd is None
        with pytest.raises(RuntimeError):
            trail._save_manifest(trail._fresh_manifest())  # no operation holds it

    def test_the_lock_file_is_outside_the_audit_name_set(self, tmp_path):
        """The CLI compares the ``<stem>.audit.*`` names before and after a read
        to detect a change in the trail; the lock file must not be one."""
        from anneal_memory.cli import _audit_file_names

        trail = AuditTrail(tmp_path / "m.db")
        trail.log("seed", {})
        with trail._manifest_lock():
            pass
        names = {p.name for p in tmp_path.iterdir()}
        if audit_module.fcntl is not None:
            assert "m.audit-manifest.lock" in names
        assert "m.audit-manifest.lock" not in _audit_file_names(tmp_path, "m")

    @pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
    def test_a_filesystem_without_locks_degrades_to_no_lock(self, tmp_path, monkeypatch):
        import errno as errno_module

        def no_locks(fd, op):
            raise OSError(errno_module.ENOLCK, "no locks")

        monkeypatch.setattr(audit_module.fcntl, "flock", no_locks)
        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        # No locks at all is not a lock failure: the refusal is the quarantine's
        # (ruling A), never _ManifestUnavailable.
        with pytest.raises(audit_module._ManifestQuarantined):
            AuditTrail(db).log("after", {})
        assert len(audit_module._quarantine_markers(tmp_path, "m")) == 1
        assert AuditTrail.repair_manifest(db).repaired is True
        assert AuditTrail.verify(db).valid

    @pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
    def test_a_lock_fault_refuses_instead_of_proceeding_unlocked(self, tmp_path, monkeypatch):
        """⛔ MUTATION-CHECKED: degrade on every flock error and this fails."""
        import errno as errno_module

        db = self._two_sealed_weeks(tmp_path)
        manifest_path = tmp_path / "m.audit.manifest.json"
        manifest_path.write_bytes(b"{not json")

        def faulty(fd, op):
            raise OSError(errno_module.EIO, "I/O error")

        monkeypatch.setattr(audit_module.fcntl, "flock", faulty)
        with pytest.raises(audit_module._ManifestUnavailable) as caught:
            _op_trail = AuditTrail(db)
            with _op_trail._operation_span():
                _op_trail._load_manifest()
        assert not isinstance(caught.value, audit_module._ManifestQuarantined)
        result = AuditTrail.repair_manifest(db)

        assert result.repaired is False
        assert "nothing was written" in (result.error or "")
        assert audit_module._quarantine_markers(tmp_path, "m") == []
        assert manifest_path.read_bytes() == b"{not json"

    @pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
    def test_repair_holds_the_lock_through_its_last_check(self, tmp_path, monkeypatch):
        """The spore's exact window: after repair's final signature check, a
        process holding the old bytes must not be able to take the lock. A real
        child process probes it, non-blocking, from inside that check.
        ⛔ MUTATION-CHECKED: run repair's body without the lock and this fails."""
        import subprocess

        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        lock_path = tmp_path.resolve() / "m.audit-manifest.lock"
        real = audit_module._stat_signature
        probes: list[str] = []

        def probe_from_another_process(path):
            sig = real(path)
            if Path(path).name == "m.audit.manifest.json":
                probes.append(subprocess.run([
                    sys.executable, "-c",
                    "import fcntl, os, sys\n"
                    f"fd = os.open({str(lock_path)!r}, os.O_RDWR | os.O_CREAT, 0o644)\n"
                    "try:\n"
                    "    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                    "    print('acquired')\n"
                    "except BlockingIOError:\n"
                    "    print('held')\n",
                ], capture_output=True, text=True, timeout=20).stdout.strip())
            return sig

        monkeypatch.setattr(audit_module, "_stat_signature", probe_from_another_process)
        result = AuditTrail.repair_manifest(db)
        monkeypatch.setattr(audit_module, "_stat_signature", real)

        assert result.repaired is True, result.error
        assert probes and set(probes) == {"held"}, probes


def _probe_lock_from_another_process(lock_path: Path) -> str:
    """'held' when another process holds ``lock_path``, else 'acquired'."""
    import subprocess

    return subprocess.run([
        sys.executable, "-c",
        "import fcntl, os\n"
        f"fd = os.open({str(lock_path)!r}, os.O_RDONLY | os.O_CREAT, 0o644)\n"
        "try:\n"
        "    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "    print('acquired')\n"
        "except BlockingIOError:\n"
        "    print('held')\n",
    ], capture_output=True, text=True, timeout=20).stdout.strip()


@pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
class TestManifestLockSpans:
    """L1 on spore-1030's first fix (reproduced): rotation, adoption and retention
    loaded the manifest unlocked and saved under the lock, so a manifest loaded
    before a repair overwrote the rebuilt one afterwards. Each span now holds the
    lock from its load to its save; a real child process probes it at the load.
    ⛔ MUTATION-CHECKED per span: take the lock only around the save and the
    matching test fails."""

    _two_sealed_weeks = staticmethod(TestHybridManifestQuarantine._two_sealed_weeks)

    def _probe_at_load(self, trail, monkeypatch):
        probes: list[str] = []
        real = AuditTrail._load_manifest
        lock_path = trail._db_path.parent / f"{trail._db_path.stem}.audit-manifest.lock"

        def load_then_probe(self_):
            m = real(self_)
            probes.append(_probe_lock_from_another_process(lock_path))
            return m

        monkeypatch.setattr(AuditTrail, "_load_manifest", load_then_probe)
        return probes

    def test_rotation_holds_the_lock_from_load_to_save(self, tmp_path, monkeypatch):
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        trail.log("pre", {})
        trail._last_week = "1999-W01"
        probes = self._probe_at_load(trail, monkeypatch)
        trail.log("rot", {})
        monkeypatch.undo()
        assert (tmp_path / "m.audit.1999-W01.jsonl.gz").exists()
        assert probes and set(probes) == {"held"}, probes

    def test_adoption_holds_the_lock_from_load_to_save(self, tmp_path, monkeypatch):
        db = self._two_sealed_weeks(tmp_path)
        manifest = json.loads((tmp_path / "m.audit.manifest.json").read_text())
        manifest["files"] = manifest["files"][:1]  # W02 becomes an orphan
        (tmp_path / "m.audit.manifest.json").write_text(json.dumps(manifest))
        trail = AuditTrail(db)
        probes = self._probe_at_load(trail, monkeypatch)
        with trail._operation_span():
            trail._adopt_orphaned_files()
        monkeypatch.undo()
        names = [f["filename"] for f in json.loads((tmp_path / "m.audit.manifest.json").read_text())["files"]]
        assert "m.audit.1999-W02.jsonl.gz" in names
        assert probes and set(probes) == {"held"}, probes

    def test_retention_holds_the_lock_from_load_to_save(self, tmp_path, monkeypatch):
        db = self._two_sealed_weeks(tmp_path)
        # Every week expired: its record and its entries (review of #90: the
        # newest entry counts too, so aging the record alone keeps the week).
        monkeypatch.setattr(
            audit_module, "retention_cutoff", lambda *a: "9999-01-01T00:00:00.000000Z"
        )
        trail = AuditTrail(db, retention_days=1)
        probes = self._probe_at_load(trail, monkeypatch)
        with trail._operation_span():
            removed = trail._cleanup()
        monkeypatch.undo()
        assert removed == 2
        assert probes and set(probes) == {"held"}, probes


@pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
class TestManifestLockFile:
    """L2 on spore-1030 (reproduced): what is planted at the lock path."""

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
    def test_a_fifo_at_the_lock_path_is_refused_not_degraded(self, tmp_path):
        """⛔ MUTATION-CHECKED: drop the regular-file check and this fails (flock
        on the FIFO reported ENOTSUP and the lock silently degraded)."""
        os.mkfifo(tmp_path / "m.audit-manifest.lock")
        trail = AuditTrail(tmp_path / "m.db")
        with pytest.raises(audit_module._AuditLockError):
            with trail._manifest_lock():
                pass
        assert trail._lock_owner is None and trail._lock_fd is None

    def test_a_symlink_at_the_lock_path_is_refused_not_followed(self, tmp_path):
        """⛔ MUTATION-CHECKED: drop O_NOFOLLOW and this fails."""
        target = tmp_path / "elsewhere"
        (tmp_path / "m.audit-manifest.lock").symlink_to(target)
        with pytest.raises(audit_module._AuditLockError):
            with AuditTrail(tmp_path / "m.db")._manifest_lock():
                pass
        assert not target.exists()

    def test_a_read_only_lock_file_still_locks(self, tmp_path):
        """A lock file another user created, or a 0444 one, must still lock.
        ⛔ MUTATION-CHECKED: open it O_RDWR and this fails."""
        lock = tmp_path / "m.audit-manifest.lock"
        lock.write_bytes(b"")
        lock.chmod(0o444)
        try:
            with AuditTrail(tmp_path / "m.db")._manifest_lock() as held:
                assert held is True
                assert _probe_lock_from_another_process(lock) == "held"
        finally:
            lock.chmod(0o644)

    def test_a_rotation_that_cannot_lock_refuses_before_sealing(self, tmp_path):
        """Locking before the rename: a lock fault leaves the active file in
        place and nothing sealed (L1: the save-only lock failed after sealing)."""
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        trail.log("pre", {})
        lock = tmp_path / "m.audit-manifest.lock"
        lock.unlink(missing_ok=True)
        lock.mkdir()
        trail._last_week = "1999-W01"
        before = (tmp_path / "m.audit.jsonl").read_bytes()
        # Ruling A (Phill 2026-10-08): the append fails closed without the lock,
        # superseding the 10-03 degrade; still nothing is sealed.
        with pytest.raises(audit_module._ManifestUnavailable, match="lock cannot be taken"):
            trail.log("not-rotated", {})
        assert not list(tmp_path.glob("m.audit.1999-W01*"))
        assert (tmp_path / "m.audit.jsonl").read_bytes() == before, "nothing appended"
        assert AuditTrail.verify(db).valid


@pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
class TestManifestLockL3:
    """L3 round 1 on spore-1030 (complement, codex, glm slot served by gpt-oss)."""

    _two_sealed_weeks = staticmethod(TestHybridManifestQuarantine._two_sealed_weeks)

    def test_enolck_is_retried_before_degrading(self, tmp_path, monkeypatch):
        """codex HIGH: ENOLCK is also a transient lock-table exhaustion. A lock
        that succeeds on a retry is held, not degraded.
        ⛔ MUTATION-CHECKED: no retry and this fails."""
        import errno as errno_module

        real = audit_module.fcntl.flock
        calls = {"n": 0}

        def flaky(fd, op):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise OSError(errno_module.ENOLCK, "no lock records")
            return real(fd, op)

        monkeypatch.setattr(audit_module.fcntl, "flock", flaky)
        with AuditTrail(tmp_path / "m.db")._manifest_lock() as held:
            assert held is True

    def test_a_manifest_save_leaves_another_writers_temp_file_alone(self, tmp_path):
        """L2 MED [run: two writers with no lock, 5-43 of 120 saves failed per
        run and one run of eight read 139 torn manifests]: every save used one
        fixed ``.json.tmp`` and unlinked it on failure. A save must write and
        clean up only its own temp file. ⛔ MUTATION-CHECKED: go back to the
        fixed name and this fails."""
        trail = AuditTrail(tmp_path / "m.db")
        theirs = tmp_path / "m.audit.manifest.json.tmp"
        theirs.write_text("another writer's in-flight save")
        with trail._operation_span():
            trail._save_manifest(trail._fresh_manifest())
        assert theirs.read_text() == "another writer's in-flight save"
        leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        assert leftovers == [theirs.name]

    def test_a_raising_log_handler_cannot_replace_an_adoption_skip(self, tmp_path):
        """L3 codex MED [run 10:2x: a directory at the lock path plus a log handler
        whose emit() raises made log() raise RuntimeError instead of skipping
        adoption]: diagnostics never change control flow."""
        import logging

        class Boom(logging.Handler):
            def emit(self, record):
                raise RuntimeError("handler exploded")

        log = logging.getLogger("anneal-memory")
        boom = Boom()
        log.addHandler(boom)
        try:
            lock = tmp_path / "m.audit-manifest.lock"
            lock.mkdir()
            trail = AuditTrail(tmp_path / "m.db")
            # Ruling A (Phill 2026-10-08): without the lock the append fails
            # closed, and the refusal is _ManifestUnavailable, never the
            # handler's RuntimeError, on the first log() and every later one.
            with pytest.raises(audit_module._ManifestUnavailable):
                trail.log("x", {"a": 1})
            # L3 on 81cc968 (run): a refused ROTATION with the same handler raised
            # on every later log(), because the refusal flag was set after the
            # warning. Every diagnostic now goes through a logger that cannot raise.
            trail._last_week = "1999-W01"
            for event in ("y", "z"):
                with pytest.raises(audit_module._ManifestUnavailable):
                    trail.log(event, {"b": 2})
            assert not (tmp_path / "m.audit.jsonl").exists(), "nothing appended"
            lock.rmdir()
            trail.log("after", {"c": 3})
            assert (tmp_path / "m.audit.jsonl").stat().st_size > 0
        finally:
            log.removeHandler(boom)

    def test_a_raising_logger_filter_cannot_replace_an_adoption_skip(self, tmp_path):
        """L3 10-03 on a83b6a9 (codex MED + complement, run): a filter on the
        audit logger runs in Logger.handle, before any handler, so guarding the
        handler calls alone let it raise out of log(). The whole emission is now
        one guarded call."""
        import logging

        class BoomFilter(logging.Filter):
            def filter(self, record):
                raise RuntimeError("filter exploded")

        log = logging.getLogger("anneal-memory.audit")
        boom = BoomFilter()
        log.addFilter(boom)
        try:
            lock = tmp_path / "m.audit-manifest.lock"
            lock.mkdir()
            trail = AuditTrail(tmp_path / "m.db")
            # Ruling A (Phill 2026-10-08): refused without the lock, as
            # _ManifestUnavailable, never the filter's RuntimeError.
            with pytest.raises(audit_module._ManifestUnavailable):
                trail.log("x", {"a": 1})
            assert not (tmp_path / "m.audit.jsonl").exists(), "nothing appended"
            lock.rmdir()
            trail.log("x", {"a": 1})
            assert (tmp_path / "m.audit.jsonl").stat().st_size > 0
        finally:
            log.removeFilter(boom)

    def test_an_application_logger_class_survives_import(self):
        """L3 10-03 on a83b6a9 (codex HIGH, run): re-classing the registered
        logger made `import anneal_memory` raise TypeError under an application's
        slotted logger class, and silently dropped the methods of an unslotted
        one. The registered logger is now left exactly as logging made it."""
        import subprocess
        import sys as _sys

        code = (
            "import logging\n"
            "class App(logging.Logger):\n"
            "    __slots__ = ('extra_field',)\n"
            "    def structured(self): return 'app'\n"
            "logging.setLoggerClass(App)\n"
            "import anneal_memory.audit\n"
            "lg = logging.getLogger('anneal-memory.audit')\n"
            "print(type(lg).__name__, lg.structured())\n"
        )
        result = subprocess.run(
            [_sys.executable, "-c", code], capture_output=True, text=True,
            stdin=subprocess.DEVNULL,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == ["App", "app"]

    def test_a_raising_handler_does_not_double_the_stderr_warning(
        self, tmp_path, monkeypatch, capsys
    ):
        """L3 10-03 on a83b6a9 (all three seats, LOW): with stderr=True and a
        raising handler, the fallback printed the warning and _emit_warning
        printed it again."""
        import errno as errno_module
        import logging

        class Boom(logging.Handler):
            def emit(self, record):
                raise RuntimeError("handler exploded")

        def no_locks(fd, op):
            raise OSError(errno_module.ENOLCK, "no locks")

        monkeypatch.setattr(audit_module.fcntl, "flock", no_locks)
        monkeypatch.setattr(audit_module, "_ENOLCK_RETRY_SECONDS", 0)
        log = logging.getLogger("anneal-memory")
        boom = Boom()
        log.addHandler(boom)
        try:
            with AuditTrail(tmp_path / "d.db")._manifest_lock() as held:
                assert held is False
        finally:
            log.removeHandler(boom)
        assert capsys.readouterr().err.count("lock is NOT held") == 1

    def test_a_degrade_warning_survives_a_stderr_write_that_fails_once(
        self, tmp_path, monkeypatch
    ):
        """L3 r2 10-03 on 1f888cd (codex MED, reproduced with a one-shot-failing
        stderr): a raising handler plus a failed fallback write made _log report
        "already on stderr", so _emit_warning skipped its copy and the ENOLCK
        degrade warned nowhere."""
        import errno as errno_module
        import io
        import logging

        class FlakyErr(io.StringIO):
            failed = False

            def write(self, text):
                if not FlakyErr.failed:
                    FlakyErr.failed = True
                    raise BlockingIOError(errno_module.EAGAIN, "try again")
                return super().write(text)

        class Boom(logging.Handler):
            def emit(self, record):
                raise RuntimeError("handler exploded")

        def no_locks(fd, op):
            raise OSError(errno_module.ENOLCK, "no locks")

        err = FlakyErr()
        monkeypatch.setattr(audit_module.sys, "stderr", err)
        monkeypatch.setattr(audit_module.fcntl, "flock", no_locks)
        monkeypatch.setattr(audit_module, "_ENOLCK_RETRY_SECONDS", 0)
        log = logging.getLogger("anneal-memory")
        boom = Boom()
        log.addHandler(boom)
        try:
            with AuditTrail(tmp_path / "f.db")._manifest_lock() as held:
                assert held is False
        finally:
            log.removeHandler(boom)
        assert FlakyErr.failed
        assert err.getvalue().count("lock is NOT held") == 1

    def test_a_long_stem_manifest_save_fits_the_name_limit(self, tmp_path):
        """L3 codex HIGH [run: a 220-character stem gave a 240-byte manifest name
        and a 261-byte temp name, and the save raised ENAMETOOLONG]: the temp
        basename must not grow with the stem."""
        trail = AuditTrail(tmp_path / ("s" * 220 + ".db"))
        with trail._operation_span():
            trail._save_manifest(trail._fresh_manifest())
        assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]

    def test_an_enolck_degrade_warns_on_stderr(self, tmp_path, monkeypatch, capsys):
        """L2 MED "silent degrade", ruled 10-03: degrade with a stderr warning.
        Reproduced first: an application logging to a file saw nothing on
        stderr, and a second store in the process was silent (once per
        process). ⛔ MUTATION-CHECKED: warn through the logger only and this
        fails."""
        import errno as errno_module

        def no_locks(fd, op):
            raise OSError(errno_module.ENOLCK, "no locks")

        monkeypatch.setattr(audit_module.fcntl, "flock", no_locks)
        monkeypatch.setattr(audit_module, "_ENOLCK_RETRY_SECONDS", 0)
        for name in ("a", "b"):
            with AuditTrail(tmp_path / f"{name}.db")._manifest_lock() as held:
                assert held is False
        err = capsys.readouterr().err
        for name in ("a", "b"):
            assert f"{tmp_path / name}.audit-manifest.lock" in err
        assert err.count("lock is NOT held") == 2

    def test_the_lock_opens_read_write_first(self, tmp_path, monkeypatch):
        """complement + codex MED: on Linux NFS an exclusive flock needs a
        descriptor open for writing. ⛔ MUTATION-CHECKED: open read-only first
        and this fails."""
        real = os.open
        flags_seen: list[int] = []

        def recording_open(path, flags, *a):
            if str(path).endswith(".audit-manifest.lock"):
                flags_seen.append(flags)
            return real(path, flags, *a)

        monkeypatch.setattr(audit_module.os, "open", recording_open)
        with AuditTrail(tmp_path / "m.db")._manifest_lock():
            pass
        assert flags_seen and flags_seen[0] & os.O_ACCMODE == os.O_RDWR

    def test_no_chain_start_from_the_manifest_after_a_skipped_adoption(self, tmp_path):
        """codex MED (reasoned, then run here): an orphaned sealed week, an empty
        active file and a lock that cannot be taken. Seeding from the manifest
        forked the chain past the orphan for good [run with the refusal removed:
        the locked-out write was accepted and verify() then reported W03
        unmanifested for good]. ⛔ MUTATION-CHECKED: drop the refusal and this
        fails."""
        db = self._two_sealed_weeks(tmp_path)
        t = AuditTrail(db)
        t.log("w3", {})
        mpath = tmp_path / "m.audit.manifest.json"
        before_rotation = mpath.read_bytes()
        t._last_week = "1999-W03"
        t.log("rot3", {})
        # A crash between rotation 3's rename and its save: the old manifest,
        # the sealed W03 as an orphan, and an empty active file.
        mpath.write_bytes(before_rotation)
        (tmp_path / "m.audit.jsonl").write_bytes(b"")
        lock = tmp_path / "m.audit-manifest.lock"
        lock.unlink(missing_ok=True)
        lock.mkdir()

        with pytest.raises(audit_module._ManifestUnavailable):
            AuditTrail(db).log("while-locked-out", {})
        assert (tmp_path / "m.audit.jsonl").read_bytes() == b""

        lock.rmdir()
        AuditTrail(db).log("after", {})
        assert AuditTrail.verify(db).valid

    @pytest.mark.skipif(_RUNS_AS_ROOT, reason="root lists a mode-300 directory")
    @pytest.mark.skipif(sys.platform == "win32", reason="chmod cannot make a directory unlistable on Windows")
    def test_no_chain_start_from_the_manifest_after_an_unlisted_adoption(self, tmp_path):
        """codex MED, L3 r2 [run before the fix]: the same crash shape as the test
        above, with the directory unlistable instead of the lock unavailable.
        Adoption returned before its scan yet reported success, the write was
        accepted from the manifest anchor, and verify() then reported W03
        unmanifested for good. ⛔ MUTATION-CHECKED: return True from
        ``_adopt_locked``'s unlistable branch and this fails."""
        db = self._two_sealed_weeks(tmp_path)
        t = AuditTrail(db)
        t.log("w3", {})
        mpath = tmp_path / "m.audit.manifest.json"
        before_rotation = mpath.read_bytes()
        t._last_week = "1999-W03"
        t.log("rot3", {})
        mpath.write_bytes(before_rotation)
        (tmp_path / "m.audit.jsonl").write_bytes(b"")

        tmp_path.chmod(0o300)
        try:
            with pytest.raises(audit_module._ManifestUnavailable):
                AuditTrail(db).log("while-unlistable", {})
        finally:
            tmp_path.chmod(0o700)
        assert (tmp_path / "m.audit.jsonl").read_bytes() == b""

        AuditTrail(db).log("after", {})
        assert AuditTrail.verify(db).valid


@pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
class TestOneSpanPerOperation:
    """Phill, 10-03, item 2: one manifest-lock span per public operation."""

    _two_sealed_weeks = staticmethod(TestHybridManifestQuarantine._two_sealed_weeks)

    def test_a_nested_call_from_a_refused_rotation_warning_is_refused(self, tmp_path):
        """L3 r1 10-03 (codex HIGH): a refused rotation (the sealed name already
        exists) advances _last_week before its warning, so a handler's nested
        log() needed no span, skipped the re-entry guard, and appended while the
        outer operation held the manifest lock (its on_event too). The guard
        now runs at the top of every log()."""
        import logging

        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        trail.log("a", {})
        trail._last_week = "1999-W01"
        (tmp_path / "m.audit.1999-W01.jsonl.gz").write_bytes(b"")  # sealed name taken
        inner: list[BaseException] = []

        class Reenter(logging.Handler):
            def emit(self, record):
                if not inner:
                    try:
                        trail.log("nested", {})
                    except BaseException as e:  # noqa: BLE001 - asserted below
                        inner.append(e)

        log = logging.getLogger("anneal-memory.audit")
        handler = Reenter()
        log.addHandler(handler)
        try:
            trail.log("outer", {})
        finally:
            log.removeHandler(handler)
        assert inner and isinstance(inner[0], RuntimeError), inner
        events = [json.loads(line)["event"] for line in
                  (tmp_path / "m.audit.jsonl").read_text().splitlines()]
        assert "nested" not in events and events[-1] == "outer", events

    def test_a_nested_call_cannot_erase_the_outer_lock_failure(self, tmp_path):
        """L2 10-03 (probe run on 951fefa): with the lock unavailable, a logging
        handler calling back into the trail opened a nested span whose exit
        popped the outer span's recorded error, so the outer log() raised
        RuntimeError instead of refusing with _ManifestUnavailable."""
        import logging

        db = tmp_path / "m.db"
        (tmp_path / "m.audit-manifest.lock").mkdir()  # the lock cannot be opened
        trail = AuditTrail(db)
        trail._manifest_path.write_text("{not json")  # invalid, no marker
        inner: list[BaseException] = []

        class Reenter(logging.Handler):
            def emit(self, record):
                if not inner:
                    try:
                        trail.log("inner", {})
                    except BaseException as e:  # noqa: BLE001 - recorded, asserted below
                        inner.append(e)

        log = logging.getLogger("anneal-memory.audit")
        handler = Reenter()
        log.addHandler(handler)
        try:
            with pytest.raises(audit_module._ManifestUnavailable):
                trail.log("outer", {})
        finally:
            log.removeHandler(handler)
        # Ruling A (Phill 2026-10-08): the outer log() now refuses before it logs
        # any diagnostic, so no handler runs inside its span and the reentry is
        # driven directly: a nested span inside the failed outer one is refused
        # as not reentrant, and the outer failure survives it.
        assert inner == []
        with trail._operation_span():
            with pytest.raises(RuntimeError, match="not reentrant"):
                with trail._operation_span():
                    pass
            with pytest.raises(audit_module._ManifestUnavailable):
                trail._refuse_without_manifest_lock()

    def test_a_repair_in_another_process_cannot_land_between_adoption_and_seed(
        self, tmp_path, monkeypatch
    ):
        """[run before the fix, with a real second process] Adoption saw a
        quarantined manifest and released its span; ``audit-repair`` in
        another process rebuilt the manifest in the gap; the seed then read
        the rebuilt manifest and refused this write on adoption's stale "did
        not complete", telling the operator to run the repair that had just
        succeeded. Under one span the repair waits for the whole ``log()``.
        ⛔ MUTATION-CHECKED (L1 10-03, run): split the span per step (release
        at the end of adoption, re-take before the seed) and this fails with
        the motivating "orphan adoption did not complete" refusal. Dropping
        the span entirely fails on a different error and proves nothing."""
        import subprocess
        import time

        db = self._two_sealed_weeks(tmp_path)
        (tmp_path / "m.audit.jsonl").write_bytes(b"")  # no usable active file
        (tmp_path / "m.audit.manifest.json").write_bytes(b"{not json")
        ready = tmp_path / "child-ready"
        repair = (
            "import sys, pathlib; from anneal_memory.audit import AuditTrail; "
            "pathlib.Path(sys.argv[2]).touch(); "
            "r = AuditTrail.repair_manifest(sys.argv[1]); print(r.repaired, r.error)"
        )
        real = AuditTrail._adopt_orphaned_files
        state: dict = {}

        def adopt_then_repair_in_another_process(self):
            adopted = real(self)
            state["proc"] = subprocess.Popen(
                [sys.executable, "-c", repair, str(db), str(ready)],
                stdout=subprocess.PIPE, text=True,
                env={**os.environ, "PYTHONPATH": str(Path(audit_module.__file__).parent.parent)},
            )
            # The 2s window starts once the child has imported and is about to
            # repair, so a slow start cannot pass for a blocked repair (L3 r1
            # 10-03, complement).
            deadline = time.monotonic() + 30
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready.exists(), "the repair child never started"
            try:
                state["proc"].wait(timeout=2.0)
                state["landed_in_gap"] = True
            except subprocess.TimeoutExpired:
                state["landed_in_gap"] = False
            return adopted

        monkeypatch.setattr(AuditTrail, "_adopt_orphaned_files", adopt_then_repair_in_another_process)
        # Ruling A (Phill 2026-10-08): this append found a quarantined manifest,
        # so it is refused as quarantined, never with adoption's stale "did not
        # complete" (the bug this pins). The quarantine check after the span can
        # also run after the waiting repair has finished, and then the append
        # goes ahead on the rebuilt manifest (run, lane C 10-08: verify valid, the
        # possible gap recorded); both are ruled outcomes, so either is accepted.
        try:
            AuditTrail(db).log("x", {})
        except audit_module._ManifestQuarantined:
            pass
        out = state["proc"].communicate(timeout=30)[0]
        monkeypatch.undo()

        assert state["landed_in_gap"] is False
        assert out.startswith("True"), out
        assert AuditTrail.verify(db).valid


class TestADeletedActiveFileIsNotASilentLoss:
    """Phill 2026-10-03 "3A" (W). [run] on main 393dcce before this: three
    entries logged, the active file deleted, a fresh trail, one append, and
    ``verify()`` said valid with 1 entry and no gap. The manifest's
    ``active_begun`` record is what a restart can read."""

    @staticmethod
    def _deleted(tmp_path):
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("ev", {"i": i})
        trail._active_path.unlink()
        return db

    def test_a_restart_refuses_then_repair_records_the_gap_and_writes_resume(self, tmp_path):
        from anneal_memory.audit import set_aside_report_lines

        db = self._deleted(tmp_path)
        with pytest.raises(audit_module._ManifestUnavailable, match="held entries"):
            AuditTrail(db).log("after", {})  # a new instance: nothing cached survives
        before = AuditTrail.verify(db)
        assert before.valid is False and "audit-repair" in (before.error or "")

        repair = AuditTrail.repair_manifest(db)
        assert repair.repaired, repair.error
        [record] = repair.set_aside
        assert record["set_aside_as"] == "" and record["filename"] == "m.audit.jsonl"

        AuditTrail(db).log("after", {})
        after = AuditTrail.verify(db)
        assert after.valid is True and after.total_entries == 1, after.error
        [line] = set_aside_report_lines(after.set_aside, db)
        assert line.startswith("GAP: the active audit file m.audit.jsonl")

    def test_a_second_deletion_in_the_same_week_is_refused_again(self, tmp_path):
        db = self._deleted(tmp_path)
        assert AuditTrail.repair_manifest(db).repaired
        trail = AuditTrail(db)
        trail.log("after", {})
        trail._active_path.unlink()
        with pytest.raises(audit_module._ManifestUnavailable, match="held entries"):
            AuditTrail(db).log("again", {})

    def test_an_active_file_that_never_had_an_entry_is_not_refused(self, tmp_path):
        # a fresh store, and a store whose active file was emptied before any
        # entry completed, have no record and write as before
        db = tmp_path / "m.db"
        AuditTrail(db).log("first", {})
        assert AuditTrail.verify(db).valid
        manifest = json.loads((tmp_path / "m.audit.manifest.json").read_text())
        assert manifest["active_begun"]["period"]

    def test_a_deletion_after_a_rotation_is_refused(self, tmp_path):
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        trail.log("w1", {})
        trail._last_week = "1999-W01"
        trail.log("w2", {})  # seals w1's file; w2 starts a new active file
        manifest = json.loads((tmp_path / "m.audit.manifest.json").read_text())
        assert manifest["active_begun"]["first_hash"] != ""
        assert [f["period"] for f in manifest["files"]] == ["1999-W01"]
        trail._active_path.unlink()  # w2's entry is lost: refused
        with pytest.raises(audit_module._ManifestUnavailable):
            AuditTrail(db).log("w3", {})


class TestWitnessL3Round1:
    """Each reproduced on 09429dc by 1003+12 before the fix (L3 r1 10-03)."""

    def test_a_deletion_under_a_live_trail_is_refused_and_the_record_kept(self, tmp_path):
        # codex + complement: the live append chained from the lost tip and
        # overwrote the record; verify broke and audit-repair saw nothing.
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("ev", {"i": i})
        mpath = tmp_path / "m.audit.manifest.json"
        recorded = json.loads(mpath.read_text())["active_begun"]
        trail._active_path.unlink()
        with pytest.raises(audit_module._ManifestUnavailable, match="is gone"):
            trail.log("after", {})
        assert json.loads(mpath.read_text())["active_begun"] == recorded
        with pytest.raises(audit_module._ManifestUnavailable):
            trail.log("again", {})  # re-initialised: refused through the manifest
        assert AuditTrail.repair_manifest(db).repaired
        trail.log("after_repair", {})
        assert AuditTrail.verify(db).valid

    def test_an_append_past_a_torn_fragment_records_the_file(self, tmp_path):
        # codex + glm: resume_at > 0, so the record was never saved
        db = tmp_path / "m.db"
        AuditTrail(db).log("ev", {})
        active = tmp_path / "m.audit.jsonl"
        active.write_text('{"v":1,"seq":0,"ts":"2026-')
        mpath = tmp_path / "m.audit.manifest.json"
        manifest = json.loads(mpath.read_text())
        manifest["active_begun"] = None  # as a real torn first append leaves it
        mpath.write_text(json.dumps(manifest))
        AuditTrail(db).log("after", {})
        assert json.loads(mpath.read_text())["active_begun"]
        active.unlink()
        with pytest.raises(audit_module._ManifestUnavailable):
            AuditTrail(db).log("x", {})

    def test_an_unrelated_corrupt_week_does_not_clear_the_record(self, tmp_path):
        # codex + glm: setting aside any corrupt week cleared it
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("ev", {"i": i})
        trail._active_path.unlink()
        (tmp_path / "m.audit.1999-W05.jsonl.gz").write_bytes(gzip.compress(b'{"x":1}\n')[:10])
        repair = AuditTrail.repair_manifest(db)
        assert repair.repaired
        assert sorted(r["set_aside_as"] == "" for r in repair.set_aside) == [False, True]

    def test_a_readable_crashed_rotation_orphan_is_left_for_adoption(self, tmp_path):
        # complement: repair recorded a false, permanent gap for entries on disk
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("ev", {"i": i})
        trail._active_path.rename(tmp_path / "m.audit.2026-W39.jsonl")
        repair = AuditTrail.repair_manifest(db)
        assert not repair.repaired and "nothing to repair" in (repair.error or "")
        AuditTrail(db).log("after", {})
        result = AuditTrail.verify(db)
        assert result.valid and result.total_entries == 4 and result.set_aside == []


def test_an_orphan_sharing_only_the_predecessor_hash_does_not_hide_a_loss(tmp_path):
    """L3 r2 10-03, codex HIGH, reproduced on b14418b: a readable sealed file
    whose first entry chained from the same hash as the deleted active file's,
    with different content, was taken for it; repair recorded nothing and
    verify was valid with the active file's entries gone. Identity is the first
    entry's own hash now."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db)
    for i in range(3):
        trail.log("ev", {"i": i})
    first = json.loads(trail._active_path.read_text().splitlines()[0])
    unrelated = dict(first, event="unrelated")
    (tmp_path / "m.audit.2026-W39.jsonl").write_text(
        json.dumps(unrelated, sort_keys=True, separators=(",", ":")) + "\n"
    )
    trail._active_path.unlink()
    repair = AuditTrail.repair_manifest(db)
    assert repair.repaired, repair.error
    assert [r["set_aside_as"] for r in repair.set_aside] == [""]


def test_a_gap_is_not_suppressed_for_an_orphan_adoption_will_reject(tmp_path):
    """L3 r3 10-03, codex MED, reproduced on 4d11bb6: the renamed active file
    and a second readable week chaining from the same tip. Adoption takes the
    earlier one and rejects the renamed file; repair, seeing the renamed file's
    first entry, recorded nothing, and every write refused with no way out.
    Now repair suppresses the gap only for the one readable week continuing the
    manifest's tip; here it records the gap, writes resume, and verify still
    reports the week adoption rejected."""
    db = tmp_path / "m.db"
    trail = AuditTrail(db)
    for i in range(3):
        trail.log("ev", {"i": i})
    first = json.loads(trail._active_path.read_text().splitlines()[0])
    trail._active_path.rename(tmp_path / "m.audit.2026-W39.jsonl")
    (tmp_path / "m.audit.2026-W38.jsonl").write_text(
        json.dumps(dict(first, event="fork"), sort_keys=True, separators=(",", ":")) + "\n"
    )
    repair = AuditTrail.repair_manifest(db)
    assert repair.repaired, repair.error
    AuditTrail(db).log("after", {})
    result = AuditTrail.verify(db)
    assert result.valid is False and "Unmanifested" in (result.error or "")


class TestKL24ConcurrentWriters:
    """KL-24 (run 2026-10-07): writer processes sharing one database broke the
    chain while every episode landed and ``status()`` reported 0 failures.
    Each append now holds the append lock and re-syncs the tip from disk."""

    def test_two_instances_taking_turns_stay_chained(self, tmp_path):
        """The deterministic shape of KL-24: no concurrency needed, only a
        cached tip. ⛔ MUTATION-CHECKED: make ``_resync_with_disk`` return at
        once and this reads valid=False."""
        db = tmp_path / "m.db"
        a, b = AuditTrail(db), AuditTrail(db)
        for i in range(5):
            a.log("ev", {"a": i})
            b.log("ev", {"b": i})
        result = AuditTrail.verify(db)
        assert result.valid, result.error
        assert result.total_entries == 10
        seqs = [json.loads(line)["seq"] for line in (tmp_path / "m.audit.jsonl").read_text().splitlines()]
        assert seqs == list(range(10))

    def test_a_peer_rotation_is_refused_once_then_followed_not_resealed(
        self, tmp_path, monkeypatch, caplog
    ):
        """A peer seals the week and writes into the new file. This instance's
        next append is refused once (ruled 10-08, option (b): a filename is not
        proof of a peer's seal, so every lost file is refused); the one after it
        re-initialises from the new file instead of chaining from the sealed tip
        or rotating again. The whole module's clock jumps a week, so entry
        timestamps and the week agree, as they do outside a test."""
        db = tmp_path / "m.db"
        a, b = AuditTrail(db), AuditTrail(db)
        a.log("ev", {"n": 0})
        b.log("ev", {"n": 1})
        real_datetime = audit_module.datetime

        class _NextWeek(real_datetime):
            @classmethod
            def now(cls, tz=None):
                return real_datetime.now(tz) + timedelta(days=7)

        monkeypatch.setattr(audit_module, "datetime", _NextWeek)
        b.log("ev", {"n": 2})  # b rotates and writes the first new-week entry
        with caplog.at_level(logging.WARNING, logger="anneal-memory.audit"):
            with pytest.raises(audit_module._ManifestUnavailable, match="is gone"):
                a.log("ev", {"n": 3})
            a.log("ev", {"n": 4})
        assert not [r for r in caplog.records if "Not rotating" in r.getMessage()]
        result = AuditTrail.verify(db)
        assert result.valid, result.error
        assert result.total_entries == 4
        assert len(list(tmp_path.glob("m.audit.*.jsonl.gz"))) == 1

    def test_stats_counts_a_peers_entries(self, tmp_path):
        db = tmp_path / "m.db"
        a, b = AuditTrail(db), AuditTrail(db)
        a.log("ev", {})
        assert a.stats()["entry_count"] == 1
        b.log("ev", {})
        b.log("ev", {})
        assert a.stats()["entry_count"] == 3

    def test_a_nested_log_inside_the_append_lock_is_refused_not_deadlocked(
        self, tmp_path, monkeypatch
    ):
        """A logging handler reaching back into the trail while the lock is held
        would open a second descriptor and wait on its own thread forever."""
        trail = AuditTrail(tmp_path / "m.db")
        trail.log("ev", {})
        seen: list[BaseException] = []
        real = AuditTrail._resync_with_disk

        def nested(self):
            try:
                self.log("nested", {})
            except RuntimeError as e:
                seen.append(e)
            real(self)

        monkeypatch.setattr(AuditTrail, "_resync_with_disk", nested)
        trail.log("outer", {})
        assert len(seen) == 1 and "not reentrant" in str(seen[0])
        assert AuditTrail.verify(tmp_path / "m.db").valid

    def test_on_event_may_still_log_after_the_lock_is_released(self, tmp_path):
        db = tmp_path / "m.db"
        calls: list[str] = []

        def on_event(entry):
            if entry["event"] == "first":
                calls.append("nested")
                trail.log("from_callback", {})

        trail = AuditTrail(db, on_event=on_event)
        trail.log("first", {})
        assert calls == ["nested"]
        result = AuditTrail.verify(db)
        assert result.valid and result.total_entries == 2

    @pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
    def test_writer_processes_at_once_keep_one_valid_chain(self, tmp_path):
        """The KL-24 run itself, smaller: real processes, each its own trail,
        appending at the same time. ⛔ MUTATION-CHECKED: take no lock in
        ``_append_lock`` (re-sync kept) and this reads valid=False."""
        import subprocess

        db = tmp_path / "m.db"
        go = tmp_path / "go"
        n_proc, n_each = 4, 150
        script = (
            "import sys, time; from pathlib import Path\n"
            "from anneal_memory.audit import AuditTrail\n"
            f"t = AuditTrail({str(db)!r})\n"
            f"while not Path({str(go)!r}).exists(): time.sleep(0.005)\n"
            f"for i in range({n_each}): t.log('ev', {{'w': sys.argv[1], 'i': i}})\n"
        )
        cwd = str(Path(audit_module.__file__).parent.parent)
        procs = [
            subprocess.Popen([sys.executable, "-c", script, str(w)], cwd=cwd)
            for w in range(n_proc)
        ]
        go.write_text("x")
        for p in procs:
            assert p.wait(timeout=120) == 0
        result = AuditTrail.verify(db)
        assert result.valid, result.error
        assert result.total_entries == n_proc * n_each

    def test_a_reused_inode_with_other_bytes_is_refused_once_not_read_on(
        self, tmp_path, monkeypatch
    ):
        """L2 r1 (run with a simulated inode): a rotation frees the inode and
        the new active file can get the same number (ext4, xfs). Simulated by
        handing the cached tip the new file's real inode, so this runs on
        every platform. KL-24 CI (run 37968093093, Linux): the file is a
        replaced one, so ruling (b) refuses the next append once, as
        ``test_a_peer_rotation_is_refused_once_then_followed_not_resealed``
        does without the simulation; it had re-derived quietly. Skip the
        tip's hash check and this reads valid=False."""
        db = tmp_path / "m.db"
        a, b = AuditTrail(db), AuditTrail(db)
        for i in range(3):
            a.log("ev", {"a": i})
        real_datetime = audit_module.datetime

        class _NextWeek(real_datetime):
            @classmethod
            def now(cls, tz=None):
                return real_datetime.now(tz) + timedelta(days=7)

        monkeypatch.setattr(audit_module, "datetime", _NextWeek)
        b.log("ev", {"pad": "y" * 900})  # rotates; the new file outgrows a's tip
        st = os.stat(tmp_path / "m.audit.jsonl")
        tip = a._tip
        assert st.st_size > tip.at + tip.length
        a._tip = tip._replace(dev=st.st_dev, ino=st.st_ino)
        with pytest.raises(audit_module._ManifestUnavailable, match="replaced"):
            a.log("ev", {"a": "refused"})
        a.log("ev", {"a": "after"})
        result = AuditTrail.verify(db)
        assert result.valid, result.error
        assert result.total_entries == 5

    def test_the_tip_after_a_torn_tail_points_at_the_entry_written(self, tmp_path, monkeypatch):
        """KL-24 CI-fix L3 r1 (codex MED, reasoned on Windows): the append
        opened the file in text mode, so on Windows the boundary ``\n``
        written after a torn tail landed as ``\r\n`` while the tip was
        recorded one byte past ``resume_at``. The tip then named the LF, the
        next re-sync read other bytes there and refused the write as a
        replaced file. Windows' text-mode translation is forced here (L3 r2
        LOW: on POSIX the test could not fail), so every platform checks that
        the append writes its own bytes."""
        real_open = open

        def _windows_text_open(file, mode="r", *a, **kw):
            if "b" not in mode and kw.get("newline") is None:
                kw["newline"] = "\r\n"
            return real_open(file, mode, *a, **kw)

        monkeypatch.setattr(audit_module, "open", _windows_text_open, raising=False)
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        trail.log("first", {})
        active = tmp_path / "m.audit.jsonl"
        with open(active, "ab") as f:
            f.write(b'{"v": 1, "seq": 1, "to')  # a torn tail, no newline
        trail.log("second", {})
        tip = trail._tip
        line = active.read_bytes()[tip.at : tip.at + tip.length]
        assert json.loads(line)["seq"] == 1, line
        trail.log("third", {})
        trail.log("fourth", {})

    def test_an_unlocked_writers_entry_after_this_append_is_still_read(
        self, tmp_path, monkeypatch
    ):
        """L2 r1 (run): the tip after an append comes from the append itself,
        so an entry an unlocked writer (an anneal from before the lock) lands
        right after it is read by the next re-sync, not skipped."""
        import contextlib

        db = tmp_path / "m.db"
        a, old = AuditTrail(db), AuditTrail(db)
        monkeypatch.setattr(old, "_append_lock", contextlib.nullcontext)
        a.log("a", {})
        old.log("o", {})
        real_fsync = os.fsync
        fired: list[int] = []

        def racing_fsync(fd):
            out = real_fsync(fd)
            if not fired:
                fired.append(1)
                old.log("o-race", {})
            return out

        monkeypatch.setattr(audit_module.os, "fsync", racing_fsync)
        a.log("a-racy", {})
        monkeypatch.setattr(audit_module.os, "fsync", real_fsync)
        a.log("a-next", {})
        result = AuditTrail.verify(db)
        assert fired and result.valid, result.error
        assert result.total_entries == 5

    def test_taking_turns_without_fcntl_stays_chained(self, tmp_path, monkeypatch):
        monkeypatch.setattr(audit_module, "fcntl", None)
        db = tmp_path / "m.db"
        a, b = AuditTrail(db), AuditTrail(db)
        for i in range(4):
            a.log("ev", {"a": i})
            b.log("ev", {"b": i})
        result = AuditTrail.verify(db)
        assert result.valid and result.total_entries == 8

    def test_a_lost_active_file_is_refused_even_without_the_manifest_record(
        self, tmp_path, monkeypatch
    ):
        """L1 r1 (run): the manifest's ``active_begun`` record is best-effort.
        Without it the re-derivation continued the chain over the deleted
        entries and counted nothing; the instance's own tip refuses once."""
        monkeypatch.setattr(AuditTrail, "_record_active_begun", lambda self, *a: None)
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("ev", {"i": i})
        (tmp_path / "m.audit.jsonl").unlink()
        with pytest.raises(audit_module._ManifestUnavailable, match="is gone"):
            trail.log("after", {})

    def test_a_stale_same_week_sealed_file_does_not_hide_a_deleted_active_file(
        self, tmp_path, monkeypatch
    ):
        """L3 r2 codex HIGH: a sealed-name file for the tip's week (a stale
        orphan or ``.gz.tmp``) was read as a peer's seal, and the deletion was
        followed silently. Every lost file is refused now (ruled 10-08 (b)).
        The manifest's best-effort ``active_begun`` record is off, as when its
        save failed, so only the instance's own refusal stands."""
        monkeypatch.setattr(AuditTrail, "_record_active_begun", lambda self, *a: None)
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        for i in range(3):
            trail.log("ev", {"i": i})
        week = trail._tip_week
        assert week
        sealed = tmp_path / audit_module._sealed_filename("m", week)
        Path(str(sealed.with_suffix(".jsonl.gz")) + ".tmp").write_bytes(b"stale")
        (tmp_path / "m.audit.jsonl").unlink()
        with pytest.raises(audit_module._ManifestUnavailable, match="is gone"):
            trail.log("after", {})

    @pytest.mark.parametrize("shape", ["recorded", "no_record", "bad_manifest"])
    def test_status_reports_a_lost_trail_as_unknown_not_zero(
        self, tmp_path, monkeypatch, shape
    ):
        """L3 r2 codex MED: a deleted active file read as a healthy 0 entries.
        L3 r3: also when the manifest's best-effort record was never saved
        (codex MED), and when the manifest is ``[]`` (a TypeError crashed the
        status call)."""
        from anneal_memory.store import Store
        from anneal_memory.types import EpisodeType

        if shape == "no_record":
            monkeypatch.setattr(AuditTrail, "_record_active_begun", lambda self, *a: None)
        store = Store(tmp_path / "m.db")
        try:
            store.record("an episode", EpisodeType.OBSERVATION)
            assert store.status().audit_entry_count
            (tmp_path / "m.audit.jsonl").unlink()
            if shape == "bad_manifest":
                (tmp_path / "m.audit.manifest.json").write_text("[]")
            assert store.status().audit_entry_count is None
        finally:
            store.close()

    def test_the_first_entry_record_is_written_ahead_and_repair_matches_seals(
        self, tmp_path, monkeypatch
    ):
        """L3 r4 codex HIGH (run): the first entry's manifest record was saved
        after the entry and best-effort, so a failed save left a deletion of the
        file followed from genesis with verify valid. It is now saved first, and
        a failed save refuses the append with nothing written. Codex MED (run):
        audit-repair recorded a false gap for an older release's stale record of
        a week that is sealed and manifested; it now matches the sealed file's
        first entry and clears the record."""
        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        real = AuditTrail._save_manifest
        failed = []

        def flaky(self, manifest):
            if not failed and manifest.get("active_begun"):
                failed.append(1)
                raise OSError(28, "No space left on device")
            return real(self, manifest)

        monkeypatch.setattr(AuditTrail, "_save_manifest", flaky)
        with pytest.raises(audit_module._ManifestUnavailable):
            trail.log("first", {})
        active = tmp_path / "m.audit.jsonl"
        assert not active.exists() or active.stat().st_size == 0
        trail.log("second", {})
        monkeypatch.setattr(AuditTrail, "_save_manifest", real)
        active.unlink()
        with pytest.raises(audit_module._ManifestUnavailable):
            trail.log("after", {})

        # An older release's seal: the sealed week's own record left set.
        db2 = tmp_path / "o" / "m.db"
        db2.parent.mkdir()
        t2 = AuditTrail(db2)
        t2.log("w0", {})
        manifest_path = db2.parent / "m.audit.manifest.json"
        begun = json.loads(manifest_path.read_text())["active_begun"]
        real_dt = audit_module.datetime

        class _NextWeek(real_dt):
            @classmethod
            def now(cls, tz=None):
                return real_dt.now(tz) + timedelta(days=7)

        monkeypatch.setattr(audit_module, "datetime", _NextWeek)
        t2.log("w1", {})
        m = json.loads(manifest_path.read_text())
        m["active_begun"] = begun
        manifest_path.write_text(json.dumps(m))
        (db2.parent / "m.audit.jsonl").write_text("")
        assert AuditTrail.repair_manifest(db2).repaired
        assert AuditTrail.verify(db2).set_aside == []

    @staticmethod
    def _crash_after_staging(db):
        """A child process appends the first entry of a fresh active file and
        dies between saving its record and renaming the staged temp in."""
        import subprocess

        code = (
            "import os, sys\n"
            "import anneal_memory.audit as am\n"
            "real = am.os.replace\n"
            "def die(src, dst, *a, **k):\n"
            "    if str(src).endswith('.first'): os._exit(9)\n"
            "    return real(src, dst, *a, **k)\n"
            "am.os.replace = die\n"
            "am.AuditTrail(sys.argv[1]).log('staged', {})\n"
        )
        env = {**os.environ, "PYTHONPATH": str(Path(audit_module.__file__).parent.parent)}
        assert subprocess.run([sys.executable, "-c", code, str(db)], env=env).returncode == 9
        assert (db.parent / "m.audit.jsonl.first").exists()

    def test_a_staged_first_entry_is_finished_or_set_aside_never_deleted(
        self, tmp_path, monkeypatch
    ):
        """KL-24 L3 r6, each run first on d3c408a. complement 1 + codex 1:
        audit-repair over a crash's staged entry recorded a permanent gap and
        the next append deleted the entry; repair now finishes it. codex 5 + glm
        1: with the manifest quarantined, the next append deleted the staged
        entry before refusing; it is kept, and repair sets it aside under the
        rebuild's possible gap. codex 8 + complement 2: a rename that failed with
        no active file left the temp and its record, and the retry committed
        the failed entry; the temp is set aside and the record withdrawn."""
        db = tmp_path / "a" / "m.db"
        db.parent.mkdir()
        self._crash_after_staging(db)
        result = AuditTrail.repair_manifest(db)
        assert result.repaired and result.set_aside == [], result.error
        assert result.staged_first_entry.startswith("finished")
        AuditTrail(db).log("next", {})
        events = [json.loads(line)["event"] for line in (db.parent / "m.audit.jsonl").read_text().splitlines()]
        assert events == ["staged", "next"]
        assert AuditTrail.verify(db).valid and AuditTrail.verify(db).set_aside == []

        db = tmp_path / "b" / "m.db"
        db.parent.mkdir()
        self._crash_after_staging(db)
        manifest = db.parent / "m.audit.manifest.json"
        manifest.rename(db.parent / "m.audit.manifest.json.corrupt-20261008T000000000000Z")
        with pytest.raises(audit_module._ManifestQuarantined):
            AuditTrail(db).log("next", {})
        assert (db.parent / "m.audit.jsonl.first").exists(), "kept while undecidable"
        result = AuditTrail.repair_manifest(db)
        assert result.repaired and result.staged_first_entry.startswith("set aside")
        [kept] = [p for p in db.parent.iterdir() if ".first.discarded-" in p.name]
        assert b'"event":"staged"' in kept.read_bytes()
        assert [r["certainty"] for r in result.set_aside] == ["possible"]

        db = tmp_path / "c" / "m.db"
        db.parent.mkdir()
        real = audit_module.os.replace

        def refuse_the_rename(src, dst, *a, **k):
            if str(src).endswith(".first"):
                raise PermissionError(13, "rename refused")
            return real(src, dst, *a, **k)

        monkeypatch.setattr(audit_module.os, "replace", refuse_the_rename)
        with pytest.raises(PermissionError):
            AuditTrail(db).log("failed", {})
        monkeypatch.setattr(audit_module.os, "replace", real)
        assert not (db.parent / "m.audit.jsonl.first").exists()
        assert [p for p in db.parent.iterdir() if ".first.discarded-" in p.name]
        assert json.loads((db.parent / "m.audit.manifest.json").read_text())["active_begun"] is None
        AuditTrail(db).log("retry", {})
        events = [json.loads(line)["event"] for line in (db.parent / "m.audit.jsonl").read_text().splitlines()]
        assert events == ["retry"]

    @pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
    def test_stats_waits_out_a_peers_staged_window(self, tmp_path):
        """KL-24 L3 r7, complement MED 1, each run first on 5de42b3: stats()
        (no lock) read "unknown" for the instant a peer's first append of the
        week held its staged file. It waits for the append lock now; a staged
        file with no holder stays unknown."""
        import threading

        db = tmp_path / "m.db"
        writer = AuditTrail(db)
        staged, go = threading.Event(), threading.Event()
        real = writer._record_active_begun

        def paused(*a, **k):
            real(*a, **k)
            staged.set()
            assert go.wait(10)

        writer._record_active_begun = paused
        t = threading.Thread(target=lambda: writer.log("first", {}))
        t.start()
        try:
            assert staged.wait(10)
            assert (tmp_path / "m.audit.jsonl.first").exists()
            threading.Timer(0.3, go.set).start()
            assert AuditTrail(db).stats()["entry_count"] == 1
        finally:
            go.set()
            t.join()
        # No holder, staged file left by a crash: still unknown.
        db2 = tmp_path / "x" / "m.db"
        db2.parent.mkdir()
        self._crash_after_staging(db2)
        with pytest.raises(OSError, match="staged first audit entry"):
            AuditTrail(db2).stats()

    @staticmethod
    def _rollback_crash(db, monkeypatch, frozen=False):
        """Inject the rollback crash: the staged file is set aside and the process
        stops before ``active_begun`` is withdrawn. ``frozen`` pins the clock so
        an identical retried event hashes the same."""
        real_replace, real_aside = audit_module.os.replace, audit_module._set_aside

        def refuse(src, dst, *a, **k):
            if str(src).endswith(".first"):
                raise PermissionError(13, "rename refused")
            return real_replace(src, dst, *a, **k)

        def aside_then_die(path, reason, *attempt):
            kept = real_aside(path, reason, *attempt)
            if str(path).endswith(".first"):
                raise KeyboardInterrupt
            return kept

        Frozen = _frozen_clock()

        with monkeypatch.context() as m:
            if frozen:
                m.setattr(audit_module, "datetime", Frozen)
                m.setattr(audit_module, "_iso_week_now", lambda: "2026-W41")
            m.setattr(audit_module.os, "replace", refuse)
            m.setattr(audit_module, "_set_aside", aside_then_die)
            with pytest.raises(KeyboardInterrupt):
                AuditTrail(db).log("same", {})

    def test_a_rollback_crash_window_is_a_possible_gap_naming_the_kept_files(
        self, tmp_path, monkeypatch
    ):
        """KL-24 L3 r9 (the hash reconcile is deleted). A stop between the
        rollback's set-aside and the withdrawal of ``active_begun`` refuses the
        next append (ruling A); ``audit-repair`` records a POSSIBLE gap naming the
        kept ``.first.discarded-*`` file, never a definite one; no file is renamed."""
        db = tmp_path / "m.db"
        self._rollback_crash(db, monkeypatch)
        before = sorted(p.name for p in db.parent.iterdir() if ".first.discarded-" in p.name)
        assert len(before) == 1
        with pytest.raises(audit_module._ManifestUnavailable):
            AuditTrail(db).log("retry", {})
        assert not AuditTrail.verify(db).valid
        result = AuditTrail.repair_manifest(db)
        assert result.repaired, result.error
        [rec] = result.set_aside
        assert rec["certainty"] == "possible" and rec["set_aside_as"] == ""
        assert rec["preserved_attempts"] == before
        assert sorted(p.name for p in db.parent.iterdir() if ".first.discarded-" in p.name) == before
        assert not [p for p in db.parent.iterdir() if "reconciled" in p.name]
        lines = audit_module.set_aside_report_lines(AuditTrail.verify(db).set_aside, db)
        assert lines and lines[0].startswith("POSSIBLE GAP") and before[0] in lines[0]
        AuditTrail(db).log("after", {})
        assert AuditTrail.verify(db).valid

    @pytest.mark.parametrize("copies", [0, 1])
    def test_a_stale_discarded_file_never_suppresses_a_real_loss(
        self, tmp_path, monkeypatch, copies
    ):
        """KL-24 L3 r8 + r9, each run first on 6c50aec (r9: two matching files,
        the append was accepted and verify read valid with no gap). Frozen clock:
        the retried event commits the same hash the discarded file holds; the
        active file is then deleted. The append refuses, verify reads invalid, and
        repair records a POSSIBLE gap (begun is not withdrawn: ruling (b))."""
        import shutil

        db = tmp_path / "m.db"
        self._rollback_crash(db, monkeypatch, frozen=True)
        [f] = [p for p in db.parent.iterdir() if ".first.discarded-" in p.name]
        for n in range(copies):
            shutil.copy(f, f.with_name(f.name + f"-{n + 1}"))
        with monkeypatch.context() as m:
            m.setattr(audit_module, "datetime", _frozen_clock())
            m.setattr(audit_module, "_iso_week_now", lambda: "2026-W41")
            with pytest.raises(audit_module._ManifestUnavailable):
                AuditTrail(db).log("same", {})  # refused: the record is still set
            result = AuditTrail.repair_manifest(db)
            assert result.repaired, result.error
            [first] = result.set_aside
            assert first["certainty"] == "possible"
            assert len(first["preserved_attempts"]) == 1 + copies
            AuditTrail(db).log("same", {})  # commits the same hash again
            (db.parent / "m.audit.jsonl").unlink()
            with pytest.raises(audit_module._ManifestUnavailable):
                AuditTrail(db).log("after", {})
            assert not AuditTrail.verify(db).valid
            result = AuditTrail.repair_manifest(db)
        assert result.repaired, result.error
        [rec] = result.set_aside
        assert rec["certainty"] == "possible" and len(rec["preserved_attempts"]) == 1 + copies
        assert AuditTrail.verify(db).set_aside, "manifest still loads"
        assert not [x for x in db.parent.iterdir() if "corrupt" in x.name]

    def test_begun_not_withdrawn_is_possible_naming_every_preserved_file(
        self, tmp_path, monkeypatch
    ):
        """KL-24 ruling (b), Phill 10-09. While ``active_begun`` is not withdrawn a
        vanished active file is POSSIBLE and ``preserved_attempts`` names EVERY
        ``.first.discarded-*`` regular file (stale, earlier-week, later-week, with
        or without a suffix); a directory under such a name is not named. Frozen
        clock. Run first on 5fd3cdd: DEFINITE, naming only an id-bound file."""
        db = tmp_path / "m.db"
        self._rollback_crash(db, monkeypatch, frozen=True)
        [own] = [p.name for p in tmp_path.iterdir() if ".first.discarded-" in p.name]
        extra = [
            "m.audit.jsonl.first.discarded-20200101T000000000000Z",
            "m.audit.jsonl.first.discarded-20261008T110000000000Z",
            "m.audit.jsonl.first.discarded-20261020T110000000000Z-2",
        ]
        for n in extra:
            (tmp_path / n).write_text("{}\n")
        (tmp_path / "m.audit.jsonl.first.discarded-20261008T110000000000Z-9x").write_text("{}\n")
        (tmp_path / "m.audit.jsonl.first.discarded-20261008T130000000000Z").mkdir()
        with pytest.raises(audit_module._ManifestUnavailable):
            AuditTrail(db).log("again", {})
        result = AuditTrail.repair_manifest(db)
        assert result.repaired, result.error
        [rec] = result.set_aside
        assert rec["certainty"] == "possible" and rec["set_aside_as"] == ""
        assert rec["preserved_attempts"] == sorted([own, *extra])

    def test_a_vanished_active_file_with_no_begun_record_records_no_possible_gap(
        self, tmp_path
    ):
        """KL-24 ruling (b): outside the window (no unwithdrawn begun record) the
        discarded files change nothing: repair finds nothing to record, so no
        POSSIBLE gap is invented from a directory listing. (Passes on 5fd3cdd too:
        it guards the over-reach, not the fix.)"""
        db = tmp_path / "m.db"
        AuditTrail(db).log("one", {})
        mpath = tmp_path / "m.audit.manifest.json"
        m = json.loads(mpath.read_text())
        m["active_begun"] = None
        mpath.write_text(json.dumps(m))
        (tmp_path / "m.audit.jsonl").unlink()
        (tmp_path / "m.audit.jsonl.first.discarded-20261008T110000000000Z").write_text("{}\n")
        result = AuditTrail.repair_manifest(db)
        assert not result.set_aside

    def test_a_rebuild_names_the_attempt_it_set_aside(self, tmp_path):
        """KL-24 L3 r7, codex MED, run first on b41635f: the rebuild's possible-gap
        record carried no ``preserved_attempts`` for the file it had just set aside."""
        db = tmp_path / "m.db"
        self._crash_after_staging(db)
        (tmp_path / "m.audit.manifest.json").rename(
            tmp_path / "m.audit.manifest.json.corrupt-20261008T000000000000Z"
        )
        result = AuditTrail.repair_manifest(db)
        assert result.repaired and result.staged_first_entry.startswith("set aside")
        [kept] = [p.name for p in tmp_path.iterdir() if ".first.discarded-" in p.name]
        [rec] = result.set_aside
        assert rec["certainty"] == "possible" and rec["preserved_attempts"] == [kept]
        assert AuditTrail.verify(db).set_aside[0]["preserved_attempts"] == [kept]


    def test_certainty_is_validated_in_the_manifest(self, tmp_path):
        """KL-24 L3 r7, codex LOW, each run first on 5de42b3: any ``certainty``
        value, on any record, parsed."""
        base = {
            "version": 1, "files": [],
            "set_aside": [{"filename": "m.audit.jsonl", "set_aside_as": "", "period": "2026-W41",
                           "cause": "c", "at": "t", "certainty": "possible"}],
        }
        audit_module._parse_manifest_bytes(json.dumps(base).encode(), "m")
        for bad in ({"certainty": "maybe"}, {"certainty": 1}, {"set_aside_as": "x.jsonl"}):
            m = json.loads(json.dumps(base))
            m["set_aside"][0].update(bad)
            with pytest.raises(audit_module._CORRUPT_MANIFEST):
                audit_module._parse_manifest_bytes(json.dumps(m).encode(), "m")
        for bad in ("x", ["a", 1], 5):
            m = json.loads(json.dumps(base))
            m["set_aside"][0]["preserved_attempts"] = bad
            with pytest.raises(audit_module._CORRUPT_MANIFEST):
                audit_module._parse_manifest_bytes(json.dumps(m).encode(), "m")
        m = json.loads(json.dumps(base))
        del m["set_aside"][0]["certainty"]
        m["set_aside"][0]["preserved_attempts"] = ["a"]
        with pytest.raises(audit_module._CORRUPT_MANIFEST):
            audit_module._parse_manifest_bytes(json.dumps(m).encode(), "m")
        m = json.loads(json.dumps(base))
        m["set_aside"][0]["preserved_attempts"] = [
            "m.audit.jsonl.first.discarded-20261008T120000000000Z",
            "m.audit.jsonl.first.discarded-20261008T120000000000Z-2",
        ]
        audit_module._parse_manifest_bytes(json.dumps(m).encode(), "m")
        for bad in (
            "m.audit.jsonl.first.discarded-x",
            "\ud800",
            "m.audit.jsonl.first.discarded-20261008T120000000000Z\nGAP: forged",
            "other.audit.jsonl.first.discarded-20261008T120000000000Z",
            "m.audit.jsonl.first.discarded-\u0662\u0660261008T120000000000Z",
        ):
            m["set_aside"][0]["preserved_attempts"] = [bad]
            with pytest.raises(audit_module._CORRUPT_MANIFEST):
                audit_module._parse_manifest_bytes(json.dumps(m).encode(), "m")
        m["set_aside"][0]["preserved_attempts"] = ["m.audit.jsonl.first.discarded-20261008T120000000000Z"]
        # r8: only the active file's own name.
        m = json.loads(json.dumps(base))
        m["set_aside"][0]["filename"] = "other.audit.jsonl"
        with pytest.raises(audit_module._CORRUPT_MANIFEST):
            audit_module._parse_manifest_bytes(json.dumps(m).encode(), "m")
        # Two possible-gap records (two repairs of a loss in one week) are valid.
        m = json.loads(json.dumps(base))
        m["set_aside"].append(dict(m["set_aside"][0]))
        audit_module._parse_manifest_bytes(json.dumps(m).encode(), "m")

    def test_an_oserror_deciding_a_staged_entry_is_a_manifest_refusal(
        self, tmp_path, monkeypatch
    ):
        """KL-24 L3 r7, complement LOW 2, each run first on 5de42b3: a failing
        rename in the staged-entry recovery escaped ``log()`` as a bare OSError."""
        db = tmp_path / "m.db"
        self._crash_after_staging(db)
        real = audit_module.os.replace

        def eio(src, dst, *a, **k):
            if str(src).endswith(".first"):
                raise OSError(5, "I/O error")
            return real(src, dst, *a, **k)

        monkeypatch.setattr(audit_module.os, "replace", eio)
        with pytest.raises(audit_module._ManifestUnavailable):
            AuditTrail(db).log("next", {})

    def test_a_staged_entry_finished_in_a_later_week_is_sealed_under_its_own(
        self, tmp_path, monkeypatch
    ):
        """KL-24 L3 r7, complement LOW 5, run on 5de42b3: NOT a defect. A staged
        entry finished after the week flipped is renamed in and then sealed by the
        rotation under its own week; the chain stays valid with both entries.
        Pinned so a period check is not added without a failing case."""
        db = tmp_path / "m.db"
        self._crash_after_staging(db)
        week = audit_module._iso_week_now()
        monkeypatch.setattr(
            audit_module, "_iso_week_now", lambda: f"{int(week[:4]) + 1}-W01"
        )
        AuditTrail(db).log("next", {})
        assert [p.name for p in db.parent.iterdir() if p.name.endswith(f"{week}.jsonl.gz")]
        result = AuditTrail.verify(db)
        assert result.valid and result.total_entries == 2

    @pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
    def test_every_append_preflights_the_lock_and_stages_portably(self, tmp_path, monkeypatch):
        """KL-24 L3 r6, each run first on d3c408a. codex 3: an initialized
        same-week writer appended with the manifest lock unopenable, never
        taking the lock. codex 4: without ``os.O_NOFOLLOW`` (Windows) every
        first-entry append raised ``AttributeError``. codex 7: a short
        ``os.write`` renamed half an entry in and reported success."""
        db = tmp_path / "a" / "m.db"
        db.parent.mkdir()
        trail = AuditTrail(db)
        trail.log("a", {})
        lock = db.parent / "m.audit-manifest.lock"
        lock.unlink()
        lock.mkdir()
        with pytest.raises(audit_module._ManifestUnavailable, match="lock cannot be taken"):
            trail.log("b", {})
        lock.rmdir()
        trail.log("c", {})
        assert AuditTrail.verify(db).total_entries == 2

        db = tmp_path / "b" / "m.db"
        db.parent.mkdir()
        monkeypatch.delattr(audit_module.os, "O_NOFOLLOW")
        monkeypatch.setattr(audit_module, "fcntl", None)
        AuditTrail(db).log("windows", {})
        monkeypatch.undo()
        assert AuditTrail.verify(db).total_entries == 1

        db = tmp_path / "c" / "m.db"
        db.parent.mkdir()
        real_write = audit_module.os.write
        monkeypatch.setattr(
            audit_module.os, "write",
            lambda fd, data: real_write(fd, data[: max(1, len(data) // 2)]),
        )
        AuditTrail(db).log("short", {"pad": "x" * 300})
        assert AuditTrail.verify(db).valid
        monkeypatch.setattr(audit_module.os, "write", lambda fd, data: 0)
        db = tmp_path / "d" / "m.db"
        db.parent.mkdir()
        with pytest.raises(OSError, match="no progress"):
            AuditTrail(db).log("stuck", {})
        monkeypatch.undo()
        assert not (db.parent / "m.audit.jsonl").exists()

    def test_stats_and_repair_refuse_what_they_cannot_rule_out(self, tmp_path):
        """KL-24 L3 r6, each run first on d3c408a. codex 6: ``stats()`` read an
        active file with entries beside a quarantine marker as a normal count,
        and a staged entry beside a manifest with no record as a healthy 0.
        codex 9: with the manifested sealed week the record names replaced by a
        directory, repair recorded a permanent gap instead of refusing."""
        db = tmp_path / "a" / "m.db"
        db.parent.mkdir()
        trail = AuditTrail(db)
        trail.log("a", {})
        manifest = db.parent / "m.audit.manifest.json"
        marker = db.parent / "m.audit.manifest.json.corrupt-20261008T000000000000Z"
        manifest.rename(marker)
        with pytest.raises(OSError, match="quarantined"):
            AuditTrail(db).stats()
        marker.rename(manifest)
        (db.parent / "m.audit.jsonl.first").write_text("{}\n")
        with pytest.raises(OSError, match="staged first audit entry"):
            AuditTrail(db).stats()

        db = tmp_path / "b" / "m.db"
        db.parent.mkdir()
        trail = AuditTrail(db)
        trail.log("pre", {})
        trail._last_week = "1999-W01"
        trail.log("rot", {})
        manifest = db.parent / "m.audit.manifest.json"
        m = json.loads(manifest.read_text())
        sealed = m["files"][-1]
        m["active_begun"] = {"period": sealed["period"], "first_hash": "f" * 64,
                             "first_prev_hash": GENESIS_HASH}
        manifest.write_text(json.dumps(m))
        (db.parent / "m.audit.jsonl").unlink()
        path = db.parent / sealed["filename"]
        path.unlink()
        path.mkdir()
        before = manifest.read_bytes()
        result = AuditTrail.repair_manifest(db)
        assert result.repaired is False and "not a regular file" in (result.error or "")
        assert manifest.read_bytes() == before

    def test_stats_from_inside_this_threads_append_answers_from_the_cache(
        self, tmp_path, monkeypatch
    ):
        trail = AuditTrail(tmp_path / "m.db")
        trail.log("ev", {})
        seen: list[int] = []
        real = AuditTrail._log_locked

        def with_nested_stats(self, *args):
            seen.append(self.stats()["entry_count"])
            return real(self, *args)

        monkeypatch.setattr(AuditTrail, "_log_locked", with_nested_stats)
        trail.log("ev", {})
        assert seen == [1]

    @pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
    def test_a_lock_path_that_cannot_be_opened_refuses_and_counts(self, tmp_path):
        """The append is refused, not appended unserialized; the store counts
        the drop and the episode stays committed."""
        from anneal_memory.store import Store
        from anneal_memory.types import EpisodeType

        (tmp_path / "m.audit-append.lock").mkdir()
        store = Store(tmp_path / "m.db")
        try:
            with pytest.warns(UserWarning, match="could not be written"):
                store.record("an episode", EpisodeType.OBSERVATION)
            assert store.status().audit_write_failures == 1
            assert len(store.recall(limit=10).episodes) == 1
        finally:
            store.close()


def _hold_append_lock(lock_path, held, release):
    """A subprocess that holds ``lock_path`` with ``flock`` until ``release``."""
    import subprocess

    return subprocess.Popen([
        sys.executable, "-c",
        "import fcntl, os, time; from pathlib import Path\n"
        f"fd = os.open({str(lock_path)!r}, os.O_RDWR | os.O_CREAT, 0o644)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        f"Path({str(held) + '.tmp'!r}).write_text('x')\n"
        f"Path({str(held) + '.tmp'!r}).replace({str(held)!r})\n"
        f"while not Path({str(release)!r}).exists(): time.sleep(0.01)\n",
    ])


@pytest.mark.skipif(audit_module.fcntl is None, reason="needs fcntl")
class TestKL24AppendLockHolders:
    """The append lock against a holder that does not let go (L1 + L2 r1)."""

    def _held(self, tmp_path):
        held, release = tmp_path / "held", tmp_path / "release"
        child = _hold_append_lock(tmp_path / "m.audit-append.lock", held, release)
        deadline = datetime.now() + timedelta(seconds=20)
        while not held.exists():
            assert datetime.now() < deadline, "the holder never took the lock"
        return child, release

    def test_a_stopped_holder_times_out_into_a_counted_drop(self, tmp_path, monkeypatch):
        from anneal_memory.store import Store
        from anneal_memory.types import EpisodeType

        monkeypatch.setattr(audit_module, "_APPEND_LOCK_TIMEOUT_SECONDS", 0.3)
        store = Store(tmp_path / "m.db")
        store.record("first", EpisodeType.OBSERVATION)
        child, release = self._held(tmp_path)
        try:
            start = datetime.now()
            with pytest.warns(UserWarning, match="timed out"):
                store.record("second", EpisodeType.OBSERVATION)
            waited = (datetime.now() - start).total_seconds()
        finally:
            release.write_text("x")
            child.wait(timeout=20)
        try:
            assert 0.25 <= waited < 5, waited
            assert store.status().audit_write_failures == 1
            store.record("third", EpisodeType.OBSERVATION)
        finally:
            store.close()
        assert AuditTrail.verify(tmp_path / "m.db").valid

    def test_stats_does_not_wait_for_the_append_lock(self, tmp_path):
        trail = AuditTrail(tmp_path / "m.db")
        trail.log("ev", {})
        child, release = self._held(tmp_path)
        try:
            start = datetime.now()
            assert trail.stats()["entry_count"] == 1
            took = (datetime.now() - start).total_seconds()
        finally:
            release.write_text("x")
            child.wait(timeout=20)
        assert took < 1.0, took

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
    def test_a_child_forked_while_the_lock_is_held_does_not_keep_it(
        self, tmp_path, monkeypatch
    ):
        """L2 r1 (run): ``flock`` belongs to the open file description, so a
        close alone left the lock with the forked child for its lifetime.
        ⛔ MUTATION-CHECKED: drop the ``LOCK_UN`` and the second writer waits."""
        import subprocess
        import time

        db = tmp_path / "m.db"
        trail = AuditTrail(db)
        trail.log("warm", {})
        real_fsync = os.fsync
        children: list[int] = []

        def forking_fsync(fd):
            if not children:
                pid = os.fork()
                if pid == 0:  # pragma: no cover - the child only sleeps
                    time.sleep(4)
                    os._exit(0)
                children.append(pid)
            return real_fsync(fd)

        monkeypatch.setattr(audit_module.os, "fsync", forking_fsync)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads
            trail.log("x", {})
        monkeypatch.setattr(audit_module.os, "fsync", real_fsync)
        try:
            start = time.monotonic()
            subprocess.run([
                sys.executable, "-c",
                "from anneal_memory.audit import AuditTrail\n"
                f"AuditTrail({str(db)!r}).log('y', {{}})\n",
            ], cwd=str(Path(audit_module.__file__).parent.parent), check=True, timeout=30)
            took = time.monotonic() - start
        finally:
            os.waitpid(children[0], 0)
        assert took < 3.0, f"the second writer waited {took:.2f}s on the child's copy"
        assert AuditTrail.verify(db).valid

    def test_writer_processes_across_a_week_rotation_keep_one_chain(self, tmp_path):
        """The cross-process rotation run, pinned (L1 r1: it was a hand run).
        Each process's whole clock jumps a week when FLAG exists, so entry
        timestamps and the week agree, as outside a test."""
        import subprocess
        import time

        db, go, flag = tmp_path / "m.db", tmp_path / "go", tmp_path / "FLAG"
        n_proc, n_each = 3, 100
        script = (
            "import os, sys, time\n"
            "from datetime import datetime as _dt, timedelta\n"
            "from pathlib import Path\n"
            "import anneal_memory.audit as A\n"
            "class C(_dt):\n"
            "    @classmethod\n"
            "    def now(cls, tz=None):\n"
            "        n = _dt.now(tz)\n"
            f"        return n + timedelta(days=7) if os.path.exists({str(flag)!r}) else n\n"
            "A.datetime = C\n"
            f"t = A.AuditTrail({str(db)!r})\n"
            f"Path({str(tmp_path)!r}, 'ready-' + sys.argv[1]).write_text('x')\n"
            f"while not Path({str(go)!r}).exists(): time.sleep(0.005)\n"
            "refused = 0\n"
            f"for i in range({n_each}):\n"
            "    try:\n"
            "        t.log('ev', {'w': sys.argv[1], 'i': i})\n"
            "    except A._ManifestUnavailable as e:\n"
            "        assert 'is gone' in str(e), e\n"
            "        refused += 1\n"
            "    if i == 0:\n"
            f"        Path({str(tmp_path)!r}, 'wrote-' + sys.argv[1]).write_text('x')\n"
            f"        while not Path({str(flag)!r}).exists(): time.sleep(0.005)\n"
            "    time.sleep(0.003)\n"
            f"Path({str(tmp_path)!r}, 'refused-' + sys.argv[1]).write_text(str(refused))\n"
        )
        cwd = str(Path(audit_module.__file__).parent.parent)
        procs = [subprocess.Popen([sys.executable, "-c", script, str(w)], cwd=cwd)
                 for w in range(n_proc)]
        def wait_for(prefix):
            deadline = time.monotonic() + 60
            while True:
                missing = [w for w in range(n_proc) if not (tmp_path / f"{prefix}-{w}").exists()]
                if not missing:
                    return
                # Re-check the marker after poll(): a child that exited can no
                # longer write it, but one that wrote it and exited between the
                # two reads above must not count as missing.
                dead = [w for w in missing if procs[w].poll() is not None
                        and not (tmp_path / f"{prefix}-{w}").exists()]
                if dead or time.monotonic() >= deadline:
                    raise AssertionError(f"writers {dead or missing} never reached {prefix!r}")
                time.sleep(0.01)

        # Two barriers, so the clock jump lands mid-run whatever the box's load:
        # the writers start only once every child has imported (an import takes
        # about as long as a fixed head start would, so a slow start put the
        # child past FLAG before its first write), and FLAG is set only once
        # every child has logged at least one entry before it.
        try:
            wait_for("ready")
            go.write_text("x")
            wait_for("wrote")
            flag.write_text("x")
            for p in procs:
                assert p.wait(timeout=120) == 0
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            for p in procs:
                p.wait(timeout=20)
        # Ruled 10-08 (option (b)): a peer whose tip sat in the sealed file is
        # refused once, loudly, and never followed silently. One rotation, so
        # at most one refusal per process other than the one that rotated.
        refused = sum(int((tmp_path / f"refused-{w}").read_text()) for w in range(n_proc))
        assert refused <= n_proc - 1
        result = AuditTrail.verify(db)
        assert result.valid, result.error
        assert result.total_entries == n_proc * n_each - refused
        sealed = list(tmp_path.glob("m.audit.*.jsonl.gz"))
        active = (tmp_path / "m.audit.jsonl").read_text().splitlines()
        # Both sides hold entries, so the rotation happened mid-run.
        assert len(sealed) == 1 and active
        assert len(active) < n_proc * n_each
