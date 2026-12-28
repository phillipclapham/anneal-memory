"""Day review 1217: each test is a failure reproduced on fa1ac08, the reviewed commit, or on
the commit its comment names, except those marked as keeping a behaviour in place."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

from anneal_memory import Store, prepare_wrap, sessions, validated_save_continuity
from anneal_memory.continuity import _baton_claim_how, _session_id_flag
from anneal_memory.retrieval import search_episodes
from anneal_memory.server import Server
from anneal_memory.store import _usual_temp_dirs


@pytest.mark.skipif(sys.platform == "win32",
                    reason="a plain Win32 path collapses .. by text (abspath, CreateFile): "
                    "notes.txt\\..\\memory.db is memory.db there")
def test_a_path_through_a_file_does_not_open_the_store_beyond_it(tmp_path):
    # notes.txt/../memory.db was collapsed by realpath into tmp_path/memory.db, an
    # existing store, where the open had failed before.
    with Store(tmp_path / "memory.db") as other:
        other.record("the other store's episode", "observation")
    (tmp_path / "notes.txt").write_text("not a directory")
    with pytest.raises(Exception):
        with Store(str(tmp_path / "notes.txt" / ".." / "memory.db")) as wrong:
            wrong.record("written to the wrong store", "observation")
    with Store(tmp_path / "memory.db") as other:
        assert [e.content for e in other.episodes_since_wrap()] == ["the other store's episode"]


def test_a_missing_directory_is_still_made_through_a_directory_link(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "current").symlink_to("a")
    with Store(tmp_path / "current" / "new" / "memory.db") as store:
        assert store._path == tmp_path.resolve() / "a" / "new" / "memory.db"


def test_an_in_memory_store_never_puts_its_side_files_in_the_current_directory(
        tmp_path, monkeypatch):
    # With no usual temporary directory, tempfile falls back to the current one.
    monkeypatch.chdir(tmp_path)
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with Store(":memory:") as store:
        store.record("kept in memory", "observation")
        assert Path(os.devnull) in store.continuity_path.parents
    assert os.listdir(tmp_path) == []


def _no_temporary_directory_named(monkeypatch):
    if not any(os.path.isdir(d) and os.access(d, os.W_OK) for d in _usual_temp_dirs()):
        pytest.skip("no usual temporary directory is writable here")
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tempfile, "tempdir", None)  # tempfile looks again


def test_an_in_memory_store_opened_from_the_system_temporary_directory_has_side_files(
        monkeypatch):
    # On feae810, cwd /tmp with TMPDIR unset was taken for tempfile's fallback to the
    # current directory.
    _no_temporary_directory_named(monkeypatch)
    usual = tempfile.gettempdir()
    monkeypatch.chdir(usual)
    with Store(":memory:") as store:
        private = store.continuity_path.parent
        assert private.parent == Path(usual).resolve() and private.is_dir()
        sessions.claim_baton(store.continuity_path, "a")
    assert not private.exists()


@pytest.mark.skipif(sys.platform == "win32",
                    reason="Windows does not remove a process's current directory")
def test_an_in_memory_store_opened_from_a_removed_directory_has_side_files(
        tmp_path, monkeypatch):
    # On feae810 the guard read the current directory first, and that failed.
    _no_temporary_directory_named(monkeypatch)
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    with Store(":memory:") as store:
        assert store.continuity_path.parent.is_dir()


@pytest.mark.skipif(sys.platform == "win32",
                    reason="Windows does not remove a process's current directory")
def test_a_named_temporary_directory_is_used_from_a_removed_directory(tmp_path, monkeypatch):
    # Keeps a behaviour in place: the named directory is asked before the current one is read.
    _no_temporary_directory_named(monkeypatch)
    named, gone = tmp_path / "named", tmp_path / "gone"
    named.mkdir()
    gone.mkdir()
    monkeypatch.setenv("TMPDIR", str(named))
    monkeypatch.chdir(gone)
    gone.rmdir()
    with Store(":memory:") as store:
        assert store.continuity_path.parent.parent == named.resolve()
    assert os.listdir(named) == []


def test_a_named_temporary_directory_that_is_not_there_does_not_allow_the_current_one(
        tmp_path, monkeypatch):
    # On feae810 a TMPDIR left naming a missing directory let the fallback through.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "missing"))
    for name in ("TEMP", "TMP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with Store(":memory:", audit=False) as store:
        assert Path(os.devnull) in store.continuity_path.parents
    assert os.listdir(tmp_path) == []


@pytest.mark.skipif(sys.platform == "win32" or getattr(os, "geteuid", lambda: 0)() == 0,
                    reason="needs a directory mode that stops this user")
def test_a_named_temporary_directory_that_takes_no_file_does_not_allow_the_current_one(
        tmp_path, monkeypatch):
    # On 2526fe8 os.access called this TMPDIR writable; tempfile, which tries a file
    # there, had passed it over for the current directory.
    named, here = tmp_path / "named", tmp_path / "here"
    named.mkdir()
    here.mkdir()
    monkeypatch.chdir(here)
    _no_temporary_directory_named(monkeypatch)
    monkeypatch.setenv("TMPDIR", str(named))
    monkeypatch.setattr(tempfile, "_candidate_tempdir_list", lambda: [str(named), str(here)])
    named.chmod(0o200)  # writable, but not searchable
    try:
        assert os.access(named, os.W_OK)
        assert tempfile.gettempdir() == str(here)
        with Store(":memory:", audit=False) as store:
            assert Path(os.devnull) in store.continuity_path.parents
    finally:
        named.chmod(0o700)
    assert os.listdir(here) == os.listdir(named) == []


@pytest.mark.parametrize("fails", ["close", "unlink"])
def test_a_named_directory_that_fails_the_probe_late_leaves_the_next_one_in_use(
        tmp_path, monkeypatch, fails):
    # On 560d09b the probe's own cleanup error escaped, and the store lost its side files
    # though TEMP was usable. A full disk may be reported only at close.
    named, good = tmp_path / "named", tmp_path / "good"
    named.mkdir()
    good.mkdir()
    for name, value in (("TMPDIR", named), ("TEMP", good), ("TMP", good)):
        monkeypatch.setenv(name, str(value))
    monkeypatch.setattr(tempfile, "tempdir", str(good))
    real_open, real_close, real_unlink = os.open, os.close, os.unlink
    probes = set()

    def open_(path, *a, **kw):
        fd = real_open(path, *a, **kw)
        if os.path.dirname(os.fspath(path)) == str(named):
            probes.add(fd)
        return fd

    def close(fd):
        real_close(fd)
        if fd in probes:
            probes.discard(fd)
            if fails == "close":
                raise OSError(28, "No space left on device")

    def unlink(path, *a, **kw):
        if fails == "unlink" and os.path.dirname(os.fspath(path)) == str(named):
            raise PermissionError(13, "Permission denied")
        real_unlink(path, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(os, "open", open_)
        m.setattr(os, "close", close)
        m.setattr(os, "unlink", unlink)
        store = Store(":memory:", audit=False)
    with store:
        assert store.continuity_path.parent.parent == good.resolve()
    if fails == "close":
        assert os.listdir(named) == []


def test_a_temporary_directory_the_program_sets_is_used_beside_a_named_one(
        tmp_path, monkeypatch):
    # Keeps a behaviour in place: it passes on feae810 as well.
    named = tmp_path / "named"
    named.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", str(named))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with Store(":memory:") as store:
        assert store.continuity_path.parent.parent == tmp_path.resolve()


def test_a_temporary_directory_the_operator_names_is_used_even_when_it_is_the_current_one(
        tmp_path, monkeypatch):
    # Keeps a behaviour in place: it passes on feae810 as well.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with Store(":memory:") as store:
        assert store.continuity_path.parent.parent == tmp_path.resolve()


def test_a_keyed_retry_is_replayed_when_the_baton_lock_fails_after_its_first_call_committed(
        tmp_path, monkeypatch):
    import anneal_memory.continuity as continuity
    with Store(tmp_path / "m.db", project_name="T",
               consolidate_requires_baton_on_create=True) as store:
        store.record("a note", "observation", timestamp="2026-03-01T12:00:00.000000Z")
        sessions.claim_baton(store.continuity_path, "a")
        first = prepare_wrap(store, tz="UTC", session_id="a")
        kw = dict(wrap_token=first["wrap_token"], prepare_id=first["prepare_id"],
                  idempotency_key="s", session_id="a")
        real = continuity._check_save_authority

        def no_lock(path):
            raise OSError(24, "Too many open files")

        def raced(*a):
            monkeypatch.setattr(continuity, "_check_save_authority", real)
            with Store(tmp_path / "m.db", project_name="T") as other:
                validated_save_continuity(other, "memory", **kw)
            monkeypatch.setattr(sessions, "_baton_lock", no_lock)
            return real(*a)

        monkeypatch.setattr(continuity, "_check_save_authority", raced)
        assert validated_save_continuity(store, "memory", **kw)["replayed"] is True
        assert len(store.get_wrap_history()) == 1


def test_a_sessionless_in_memory_server_names_no_claim_a_restart_would_lose():
    with Store(":memory:", consolidate_requires_baton_on_create=True) as store:
        store.record("one thing", "observation")
        line = Server(store)._baton_status_line(1)
        assert "claim_baton" not in line
        assert str(store.continuity_path) not in line
        assert "a restart begins empty" in line


def test_a_session_id_that_starts_with_a_dash_prints_as_a_value(tmp_path):
    import shlex
    from anneal_memory.cli import build_parser
    with Store(tmp_path / "m.db") as store:
        claim = _baton_claim_how(store, "-desk", " --take")
    argv = shlex.split(claim)[1:]
    args = build_parser().parse_args(argv)
    assert args.name == "-desk" and args.take
    flag = shlex.split(_session_id_flag("-desk"))
    args = build_parser().parse_args(
        ["--db", "m.db", "save-continuity", *flag, "--wrap-token", "ab" * 16, "f.md"])
    assert args.session_id == "-desk"
    assert _session_id_flag("desk") == " --session-id desk"


def test_a_word_repeated_in_capitals_keeps_matching_inside_longer_words(tmp_path):
    with Store(tmp_path / "m.db") as store:
        store.record("We moved to PostgreSQL last spring", "observation")
        for query in ("SQL sql", "sql SQL"):
            assert search_episodes(store, query), query


def test_the_claim_an_in_memory_server_printed_refuses_once_its_store_is_gone():
    # Worker, ran it: run after the store closed, the printed claim made the deleted
    # folder again, wrote a baton nobody reads, and returned as a success.
    import re
    with Store(":memory:", consolidate_requires_baton_on_create=True) as store:
        store.record("one thing", "observation")
        line = Server(store, session_id="desk")._baton_status_line(1)
        folder = store.continuity_path.parent
    [path] = re.findall(r"sessions\.claim_baton\('([^']+)'", line)
    assert not folder.exists()
    with pytest.raises(FileNotFoundError):
        sessions.claim_baton(path, "desk")
    assert not folder.exists()


def test_no_baton_lock_or_write_makes_a_gone_stores_directory(tmp_path):
    # Codex on 1ca0f0f: a store closed between the claim's check and its lock or write
    # had its directory made again by either.
    from anneal_memory.sessions import _atomic_write_json, _baton_lock
    gone = tmp_path / "gone"
    if sys.platform != "win32":  # no fcntl on Windows: the lock is a no-op and opens nothing
        with pytest.raises(FileNotFoundError):
            with _baton_lock(gone / "memory.continuity.md"):
                pass
    with pytest.raises(FileNotFoundError):
        _atomic_write_json(gone / "memory.continuity.md.baton", {"session_id": "x"},
                           make_parent=False)
    assert not gone.exists()


def test_a_late_heartbeat_does_not_bring_back_a_closed_in_memory_store(tmp_path):
    with Store(":memory:") as store:
        continuity = store.continuity_path
    try:
        sessions.heartbeat(continuity, "worker")
    except OSError:
        pass
    assert not continuity.parent.exists()
    with pytest.raises(FileNotFoundError):
        sessions.claim_baton(continuity, "desk")
    assert not continuity.parent.exists()


def test_a_claim_under_a_file_keeps_its_own_error(tmp_path):
    # Windows reports a path under a file as not found: the error is still the OS's own
    # type. Since anneal-memory#71 it carries the claim's refusal for a directory that is
    # not a directory, never the one for a directory that does not exist.
    (tmp_path / "f").write_text("")
    expected = FileNotFoundError if sys.platform == "win32" else NotADirectoryError
    with pytest.raises(expected) as raised:
        sessions.claim_baton(tmp_path / "f" / "memory.continuity.md", "desk")
    assert "directory is not a directory" in str(raised.value)
    assert "does not exist" not in str(raised.value)
