"""In-memory stores: side files of their own, and no command line that names ``:memory:``."""

from __future__ import annotations

import errno
import gc
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from anneal_memory import (
    AuditTrail,
    Store,
    WrapInProgressError,
    prepare_wrap,
    sessions,
    validated_save_continuity,
)
from anneal_memory.server import Server

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _empty_cwd(tmp_path, monkeypatch):
    """Each test runs in an empty directory, and leaves it empty."""
    monkeypatch.chdir(tmp_path)
    yield
    assert os.listdir(tmp_path) == []


def _cli(*argv: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "anneal_memory.cli", *argv], input=stdin,
                          capture_output=True, text=True, env=env, encoding="utf-8")


def _protected() -> Store:
    store = Store(":memory:", consolidate_requires_baton_on_create=True)
    store.record("one thing", "observation")
    return store


def test_two_in_memory_stores_share_no_baton():
    with _protected() as one, _protected() as two:
        sessions.claim_baton(one.continuity_path, "desk")
        assert prepare_wrap(two, session_id="desk")["status"] == "downgraded"
        assert prepare_wrap(one, session_id="desk")["status"] == "ready"


def test_two_in_memory_stores_share_no_side_file():
    with Store(":memory:") as one, Store(":memory:") as two:
        one.record("only in one", "observation")
        one.save_continuity("one's memory\n")
        one.save_meta({"sessions_produced": 7})
        Server(one)._tool_spore_add({"type": "task", "text": "only in one"})
        assert two.load_continuity() is None and two.load_meta()["sessions_produced"] == 0
        assert "no open" in Server(two)._tool_spore_surface({})["content"][0]["text"]
        assert not two.continuity_path.exists()
        verified = AuditTrail.verify(one.continuity_path.parent / "memory.db")
        assert verified.valid and verified.total_entries > 0
        assert two.status().audit_entry_count == 0


def test_an_in_memory_stores_side_files_stay_where_they_are_after_a_chdir(tmp_path, monkeypatch):
    with Store(":memory:") as store:
        before = store.continuity_path
        assert before.is_absolute() and str(store.path) == ":memory:"
        store.record("one", "observation")
        monkeypatch.chdir(Path(os.sep))
        store.record("two", "observation")
        assert store.continuity_path == before and before.parent.is_dir()
        assert AuditTrail.verify(before.parent / "memory.db").valid


def test_an_in_memory_stores_directory_goes_when_it_closes():
    store = Store(":memory:")
    store.record("one", "observation")
    store.save_continuity("text\n")
    private = store.continuity_path.parent
    assert private.is_dir()
    store.close()
    assert not private.exists()
    store.close()  # still idempotent


def test_an_in_memory_stores_directory_goes_when_it_is_collected():
    store = Store(":memory:")
    store.record("one", "observation")
    private = store.continuity_path.parent
    del store
    gc.collect()
    assert not private.exists()


def test_an_in_memory_stores_directory_goes_at_exit():
    r = subprocess.run(
        [sys.executable, "-c",
         "from anneal_memory import Store\n"
         "s = Store(':memory:'); s.record('one', 'observation'); print(s.continuity_path.parent)"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() and not Path(r.stdout.strip()).exists()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_leaves_its_parents_side_files():
    code = (
        "import os\n"
        "from anneal_memory import Store\n"
        "s = Store(':memory:')\n"
        "s.record('one', 'observation')\n"
        "pid = os.fork()\n"
        "if pid:\n"
        "    os.waitpid(pid, 0)\n"
        "    print(s.continuity_path.parent.is_dir())\n"
    )  # the child exits as a program does, through its exit handlers
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True,
                       text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0 and r.stdout == "True\n", r.stderr


def test_an_in_memory_store_opens_with_no_temporary_directory(tmp_path, monkeypatch):
    from anneal_memory import store as store_mod

    def none_usable(**kw):
        raise FileNotFoundError(2, "No usable temporary directory found")

    monkeypatch.setattr(store_mod.tempfile, "mkdtemp", none_usable)
    with Store(":memory:", audit=False) as store:
        store.record("one", "observation")
        assert store.status().total_episodes == 1 and store.recall(keyword="one").episodes
        store.save_continuity("private\n")  # kept in the database, in no shared place
        assert store.load_continuity() == "private\n"
        with pytest.raises(OSError):
            sessions.claim_baton(store.continuity_path, "desk")
        assert not store.continuity_path.parent.exists()


@pytest.fixture
def no_temporary_directory(monkeypatch):
    from anneal_memory import store as store_mod

    def none_usable(**kw):
        raise FileNotFoundError(2, "No usable temporary directory found")

    monkeypatch.setattr(store_mod.tempfile, "mkdtemp", none_usable)


@pytest.mark.parametrize("session_id", ["desk", None])
@pytest.mark.parametrize("episodes", [0, 1])
def test_a_store_with_no_temporary_directory_says_no_baton_can_be_claimed(
        no_temporary_directory, episodes, session_id):
    """With no private directory there is no place for a baton: the downgrade and the
    MCP status say so, rather than raise on the meta or name a claim that cannot work.
    Where no session id was given, they say a new store needs one as well."""
    with Store(":memory:", audit=False, consolidate_requires_baton_on_create=True) as store:
        for _ in range(episodes):
            store.record("one thing", "observation")
        prep = prepare_wrap(store, session_id=session_id)
        assert prep["status"] == "downgraded", prep
        line = Server(store, session_id=session_id)._baton_status_line(episodes)
        for text in (prep["message"], line):
            assert "no session can consolidate" in text, text
            assert "no temporary directory" in text, text
            assert ("--session-id NAME" in text) == (session_id is None), text
            assert "claim_baton" not in text and os.devnull not in text, text


@pytest.mark.filterwarnings("ignore:anneal-memory:UserWarning")
def test_a_store_with_no_temporary_directory_is_wrapped_in_its_database(
        no_temporary_directory):
    """Without baton protection, a wrap that names no session needs no side file."""
    text = ("# m \u2014 Memory (v1)\n\n## State\nx\n\n## Patterns\nnone\n\n"
            "## Decisions\nnone\n\n## Context\nx\n")
    with Store(":memory:", audit=False) as store:
        assert store.load_continuity() is None
        store.record("one thing", "observation")
        refused = prepare_wrap(store, session_id="desk")
        assert "no wrap that names a session can consolidate" in refused["message"]
        # Red on 2526fe8: it named only a new, empty store, not the call made next here.
        assert "prepare_wrap without a session_id" in refused["message"]
        assert "begins empty" not in refused["message"], refused["message"]
        prep = prepare_wrap(store)
        assert prep["status"] == "ready", prep
        validated_save_continuity(store, text, wrap_token=prep["wrap_token"])
        assert store.load_continuity() == text.strip()
        assert store.status().total_wraps == 1
        assert store.status().episodes_since_wrap == 0


def test_a_store_with_no_temporary_directory_names_no_file_it_saved(no_temporary_directory):
    """Codex on feae810, ran it: the save warned its files would be re-projected at the
    next open, and the MCP reply named a file below /dev/null. Red on da4ed88."""
    import warnings
    text = ("# m \u2014 Memory (v1)\n\n## State\nx\n\n## Patterns\nnone\n\n"
            "## Decisions\nnone\n\n## Context\nx\n")
    with Store(":memory:", audit=False) as store:
        store.record("one thing", "observation")
        prep = prepare_wrap(store)
        # Recorded, not raised: a warning after a commit is logged when a filter
        # would raise it.
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            validated_save_continuity(store, text, wrap_token=prep["wrap_token"])
            assert store.load_continuity() == text.strip()
            store.record("another thing", "observation")
            prep = prepare_wrap(store)
            saved = Server(store)._tool_save_continuity(
                {"text": text, "wrap_token": prep["wrap_token"],
                 "prepare_id": prep["prepare_id"]})
        assert [str(w.message) for w in said] == []
        reply = saved["content"][0]["text"]
        assert not saved.get("isError"), reply
        assert os.devnull not in reply and "database only" in reply, reply


@pytest.mark.parametrize("error, number", [(FileNotFoundError, errno.ENOENT),
                                           (PermissionError, errno.EACCES)],
                         ids=["missing", "unwritable"])
def test_a_session_store_with_no_writable_temporary_directory_prints_no_claim_line(
        monkeypatch, error, number):
    """anneal-memory#65 (1224-13): an in-memory store with a session id, opened where no
    temporary directory can be written, prints no ``sessions.claim_baton(...)`` line on
    any surface. That line names a path below os.devnull, and running it raised
    NotADirectoryError, not the refusal its text promised. Each surface runs in every
    combination, on a fresh store, and each one that prints a claim is named.

    Regression coverage: the gate that stops the line is ee68071 (on main since 12-18).
    Removing that gate from the status line turns this test red on the status surfaces."""
    from anneal_memory import store as store_mod

    def unusable(**kw):
        raise error(number, "no writable temporary directory")

    monkeypatch.setattr(store_mod.tempfile, "mkdtemp", unusable)

    def reply_text(result):
        assert not result.get("isError"), result
        return result["content"][0]["text"]

    def text_of(surface, policy, session_id, episodes):
        with Store(":memory:", audit=False,
                   consolidate_requires_baton_on_create=policy) as store:
            for _ in range(episodes):
                store.record("one thing", "observation")
            server = Server(store, session_id=session_id)
            if surface == "prepare_wrap":
                return prepare_wrap(store, session_id=session_id)["message"]
            if surface == "status_line":
                return server._baton_status_line(episodes)
            if surface == "tool_status":
                return reply_text(server._tool_status({}))
            return reply_text(server._tool_prepare_wrap({}))

    found = []
    for surface in ("prepare_wrap", "status_line", "tool_status", "tool_prepare_wrap"):
        for policy in (True, False):
            for session_id in ("desk", None):
                for episodes in (0, 1):
                    text = text_of(surface, policy, session_id, episodes)
                    if any(s in text for s in ("claim_baton(", "baton claim", os.devnull)):
                        found.append(f"{surface} policy={policy} session={session_id!r} "
                                     f"episodes={episodes}: {text}")
    assert not found, "\n\n".join(found)


def test_a_directory_that_cannot_be_removed_at_close_is_removed_later(monkeypatch):
    from anneal_memory import store as store_mod
    rmtree = store_mod.shutil.rmtree
    store = Store(":memory:")
    private = store.continuity_path.parent
    monkeypatch.setattr(store_mod.shutil, "rmtree", lambda *a, **k: None)  # held open
    store.close()
    assert private.is_dir()
    monkeypatch.setattr(store_mod.shutil, "rmtree", rmtree)
    del store
    gc.collect()
    assert not private.exists()


def test_the_claim_a_running_server_prints_works_from_another_process():
    with _protected() as store:
        server = Server(store, session_id="desk")
        [call] = re.findall(r"`(sessions\.claim_baton\(.*?\))`", server._baton_status_line(1))
        r = subprocess.run(
            [sys.executable, "-c", f"from anneal_memory import sessions; {call}"],
            capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
        assert r.returncode == 0, r.stderr
        assert prepare_wrap(store, session_id="desk")["status"] == "ready"
        assert "a restart begins empty" in Server(store)._baton_status_line(1)


def test_a_whole_wrap_runs_in_an_in_memory_store():
    with Store(":memory:") as store:
        store.record("the sky was clear", "observation")
        prep = prepare_wrap(store)
        result = validated_save_continuity(
            store, "# Memory\n\nThe sky was clear.\n", wrap_token=prep["wrap_token"],
            prepare_id=prep["prepare_id"])
        assert Path(result["path"]).read_text(encoding="utf-8") == store.load_continuity()


# -- what the messages print --

def _no_command(text: str) -> None:
    assert ":memory:" not in text, text
    for cmd in re.findall(r"anneal-memory --db (.{12})", text):
        assert cmd == "<this store>", text


def test_the_refusals_of_an_in_memory_store_name_the_librarys_calls():
    token, other, pid = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex

    def refused(wrap: dict, **save) -> str:
        with Store(":memory:") as store:
            episode = store.record("one thing", "observation")
            store.wrap_started(token=token, episode_ids=[episode.id], prepare_id=pid, **wrap)
            if save.pop("erase", False):
                store.delete(episode.id)
            with pytest.raises(Exception) as err:
                validated_save_continuity(store, "a reply", **save)
        return str(err.value)

    stale = refused({}, wrap_token=other, prepare_id=pid)
    gated = refused({"gated_session_id": "desk"}, wrap_token=token, prepare_id=pid)
    erased = refused({}, wrap_token=token, prepare_id=pid, erase=True)
    for text in (stale, gated, erased):
        _no_command(text)
        assert "anneal-memory --db" not in text, text
        assert "`store.wrap_cancelled(expect_token=" in text, text
    assert "`store.wrap_status_snapshot()`" in stale
    assert f"prepare_id='{pid}'" in gated and f"prepare_id='{pid}'" in erased


def test_the_call_an_erased_episodes_refusal_names_cancels_that_wrap():
    with Store(":memory:") as store:
        episode = store.record("one thing", "observation")
        prep = prepare_wrap(store)
        store.delete(episode.id)
        with pytest.raises(ValueError, match="deleted or pruned") as err:
            validated_save_continuity(store, "a reply", wrap_token=prep["wrap_token"],
                                      prepare_id=prep["prepare_id"])
        [call] = re.findall(r"`(store\.wrap_cancelled\(.*?\))`", str(err.value))
        eval(call, {"store": store})
        assert store.wrap_status_snapshot().started_at is None


def test_an_open_wraps_refusal_names_a_library_call_for_each_step():
    with Store(":memory:") as store:
        store.record("one thing", "observation")
        store.wrap_started(token=uuid.uuid4().hex, episode_ids=[])
        with pytest.raises(WrapInProgressError) as err:
            store.wrap_started(token=uuid.uuid4().hex, episode_ids=[])
    _no_command(str(err.value))
    assert "`store.wrap_status_snapshot()`" in str(err.value)


def test_the_mcp_server_of_an_in_memory_store_prints_no_command():
    with Store(":memory:") as store:
        store.record("one thing", "observation")
        server = Server(store)
        prep = prepare_wrap(store)
        refused = server._tool_wrap_cancel(
            {"wrap_token": uuid.uuid4().hex, "prepare_id": prep["prepare_id"]})
        text = refused["content"][0]["text"]
        assert refused["isError"] and "`store.wrap_status_snapshot()`" in text, text
        _no_command(text)


# -- the command line --

@pytest.mark.parametrize("spelling", [":memory:", "./:memory:"])
@pytest.mark.parametrize("argv", [
    ("init",), ("status",), ("record", "a note"), ("wrap-status",), ("wrap-cancel",),
    ("prepare-wrap",), ("baton", "claim", "desk"), ("export",), ("audit",), ("verify",),
    ("spore", "list"), ("migrate", "ack"), ("serve", "--verify-audit"),
], ids=lambda a: "-".join(a))
def test_a_command_refuses_an_in_memory_database(argv, spelling):
    r = _cli("--db", spelling, *argv)
    assert r.returncode == 1 and r.stdout == "", r.stdout
    assert "is an in-memory database" in r.stderr and "Traceback" not in r.stderr, r.stderr
    _no_command(r.stderr.replace("':memory:'", ""))


def test_an_empty_import_is_refused_and_a_command_of_another_file_is_not(tmp_path_factory):
    d = tmp_path_factory.mktemp("files")
    (d / "e.json").write_text('{"anneal_memory_export": "1", "episodes": []}', encoding="utf-8")
    (d / "m.spores.json").write_text('{"schema_version": 1, "spores": []}', encoding="utf-8")
    r = _cli("--db", ":memory:", "import", str(d / "e.json"))
    assert r.returncode == 1 and "is an in-memory database" in r.stderr, r.stdout
    r = _cli("--db", ":memory:", "intention", "migrate-key", "--file", str(d / "m.spores.json"))
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("argv", [("serve",), ()], ids=["serve", "bare"])
def test_the_server_still_runs_on_an_in_memory_database(argv):
    call = ('{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"record",'
            '"arguments":{"content":"a note","episode_type":"observation"}}}\n')
    r = _cli("--db", ":memory:", *argv, stdin=call)
    assert r.returncode == 0 and '"isError": false' in r.stdout and "Recorded" in r.stdout, (
        r.stdout + r.stderr)


@pytest.mark.parametrize("spelling", ["file::memory:", "file:x?mode=memory"])
def test_sqlites_other_in_memory_spellings_are_refused(spelling):
    with pytest.raises(ValueError, match="SQLite URI"):
        Store(spelling)
    r = _cli("--db", spelling, "init")
    assert r.returncode == 1 and "SQLite URI" in r.stderr, r.stderr
