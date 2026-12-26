"""continuity_lock taken again by the thread that holds it raises StoreError at
once (F25): save_continuity and save_meta take the same non-reentrant lock, so the
old advice to wrap a read-modify-write in it hung forever. Another thread still
waits for the holder."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from anneal_memory import (
    Store, continuity_lock, prepare_wrap, validated_save_continuity,
)
from anneal_memory.store import StoreError

pytest.importorskip("fcntl")


def _in_thread(fn, timeout: float = 10.0):
    """Run ``fn`` in a daemon thread; return what it returned or raised, or
    "hung" when it is still running after ``timeout`` (the old behaviour)."""
    out: list = []

    def run():
        try:
            out.append(fn())
        except BaseException as exc:  # noqa: BLE001 - the result under test
            out.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return out[0] if out else "hung"


def test_a_nested_acquire_by_the_holding_thread_raises_at_once(tmp_path: Path):
    cp = tmp_path / "memory.continuity.md"

    def nested():
        with continuity_lock(cp):
            with continuity_lock(str(cp)):
                return "nested acquired"

    got = _in_thread(nested)
    assert isinstance(got, StoreError), got
    assert got.operation == "continuity_lock" and "already held by this thread" in str(got)


def test_save_continuity_inside_the_stores_lock_raises_instead_of_hanging(tmp_path: Path):
    def misuse():
        with Store(tmp_path / "memory.db") as s:
            with s.continuity_lock():
                s.save_continuity("# T\n\n## State\nx\n")

    got = _in_thread(misuse)
    assert isinstance(got, StoreError), got
    assert got.operation == "save_continuity" and "Nothing was saved" in str(got)
    with Store(tmp_path / "memory.db") as s:  # the lock was released on the way out
        s.save_continuity("# T\n\n## State\ny\n")
        assert "y" in s.load_continuity()


def test_save_meta_inside_the_stores_lock_raises_instead_of_hanging(tmp_path: Path):
    def misuse():
        with Store(tmp_path / "memory.db") as s:
            with s.continuity_lock():
                s.save_meta({"version": 1})

    got = _in_thread(misuse)
    assert isinstance(got, StoreError) and got.operation == "continuity_lock", got


def test_the_lock_is_free_again_after_a_refused_nested_acquire(tmp_path: Path):
    cp = tmp_path / "memory.continuity.md"
    with continuity_lock(cp) as held:
        assert held
        with pytest.raises(StoreError):
            with continuity_lock(cp):
                pass
    assert _in_thread(lambda: continuity_lock(cp).__enter__() and "taken") == "taken"


def test_another_thread_still_waits_for_the_holder(tmp_path: Path):
    cp = tmp_path / "memory.continuity.md"
    got: list = []

    def waiter():
        with continuity_lock(cp) as held:
            got.append(held)

    with continuity_lock(cp):
        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        time.sleep(0.5)
        assert got == [] and t.is_alive()  # waiting, not refused
    t.join(10)
    assert got == [True]


def test_two_different_continuity_files_nest(tmp_path: Path):
    with continuity_lock(tmp_path / "a.continuity.md"):
        with continuity_lock(tmp_path / "b.continuity.md") as held:
            assert held


def test_a_direct_edit_of_the_file_is_set_aside_on_the_next_open(tmp_path: Path):
    """What both docstrings now tell an external editor: under generation 3 a text
    written straight to the file, lock or not, is filed as .diverged."""
    with Store(tmp_path / "memory.db") as s:
        s.save_continuity("# T\n\n## State\nfrom the database\n")
        path = Path(s.continuity_path)
        with s.continuity_lock():
            path.write_text("# T\n\n## State\nedited directly\n", encoding="utf-8")
    with pytest.warns(UserWarning):
        with Store(tmp_path / "memory.db") as s:
            assert "from the database" in s.load_continuity()
    assert "from the database" in path.read_text(encoding="utf-8")
    kept = list(tmp_path.glob(path.name + ".diverged-*"))
    assert len(kept) == 1 and "edited directly" in kept[0].read_text(encoding="utf-8")


def test_a_wrap_save_inside_the_lock_is_refused_before_anything_is_committed(tmp_path: Path):
    def misuse():
        with Store(tmp_path / "memory.db") as s:
            s.record("an episode", "observation")
            token = prepare_wrap(s)["wrap_token"]
            try:
                with s.continuity_lock():
                    validated_save_continuity(s, "# T\n\n## State\nx\n", wrap_token=token)
            except StoreError as exc:
                return exc, s.get_wrap_started_at()

    got = _in_thread(misuse)
    assert isinstance(got, tuple), got  # None: it committed, then only warned
    assert "Nothing was saved" in str(got[0]) and got[1] is not None  # the wrap stays open


def test_where_the_lock_is_a_no_op_nesting_is_not_refused(tmp_path, monkeypatch):
    """Without fcntl (Windows) a second acquire never hung, so refusing it would be a
    new failure for code that worked."""
    from anneal_memory import Store
    from anneal_memory import store as store_mod

    monkeypatch.setattr(store_mod, "fcntl", None)
    with Store(tmp_path / "m.db") as s:
        with s.continuity_lock():
            with s.continuity_lock():
                s.save_continuity("# Memory\n\nsaved inside\n")
        assert "saved inside" in s.load_continuity()
