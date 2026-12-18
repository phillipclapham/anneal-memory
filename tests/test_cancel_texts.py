"""anneal-memory#52: a refusal that tells the caller to cancel names the wrap's prepare
id, so the cancel it prints refuses a wrap that has replaced the one it describes.
Each test runs the printed command as printed (placeholders filled from what
the text says to take them from) and sees it end the wrap the refusal named, or,
when the wrap was replaced before it ran, sees it refused and the replacement kept."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

from anneal_memory import Store, continuity, prepare_wrap, sessions, validated_save_continuity
from anneal_memory.continuity import _shell_arg
from anneal_memory.store import (
    IdempotencyConflictError,
    SaveAuthorityError,
    WrapInProgressError,
)


def _split(cmd: str, nt: bool = os.name == "nt") -> list[str]:
    # As the printing platform's shell splits it: _shell_arg prints a Windows path with
    # list2cmdline (bare backslashes), which a POSIX split eats; a non-POSIX split keeps
    # the quotes of a quoted path (as tests/test_wrap_cancel_gated.py does).
    if nt:
        return [a.strip('"') for a in shlex.split(cmd, posix=False)]
    return shlex.split(cmd)


_ROOT = Path(__file__).resolve().parent.parent


def _python(*args: str) -> subprocess.CompletedProcess:
    # This checkout first on the child's path: a child started in another directory
    # (a test that changed directory) would otherwise import an installed release.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_ROOT), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
    return subprocess.run([sys.executable, *args], capture_output=True, text=True,
                          timeout=60, env=env)


def _run(cmd: str) -> subprocess.CompletedProcess:
    argv = _split(cmd)
    assert argv[0] == "anneal-memory"
    return _python("-m", "anneal_memory", *argv[1:])


def _commands(text: str, sub: str) -> list[str]:
    return [c for c in re.findall(r"`([^`]*)`", text) if sub in c]


def _status(db) -> dict:
    r = _run(f"anneal-memory --db {_shell_arg(str(db))} wrap-status --json")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _ends(store: Store, cmd: str, token: str, prepare_id: str) -> None:
    assert f"--prepare-id {prepare_id}" in cmd, cmd
    r = _run(cmd)
    assert r.returncode == 0, r.stderr + r.stdout
    assert token in r.stdout  # the receipt names the wrap it ended
    assert store.load_wrap_snapshot() is None


def _refused(store: Store, cmd: str, survivor: str) -> None:
    # The printed cancel run after its wrap was replaced: refused, the replacement kept.
    r = _run(cmd)
    assert r.returncode != 0, r.stdout
    assert store._wrap_prepare_id() == survivor
    assert store.load_wrap_snapshot() is not None


@pytest.fixture(params=["", "a b"], ids=["plain", "spaced"])
def store(tmp_path, request):
    folder = tmp_path / request.param if request.param else tmp_path
    folder.mkdir(exist_ok=True)
    s = Store(folder / "m.db", project_name="T")
    s.record("a note", "observation", timestamp="2026-03-01T12:00:00.000000Z")
    yield s
    s.close()


def test_the_open_wrap_refusal_prints_a_cancel_that_ends_that_wrap(store):
    first = prepare_wrap(store, tz="UTC")
    with pytest.raises(WrapInProgressError) as err:
        prepare_wrap(store, tz="UTC")
    [cmd] = _commands(str(err.value), "wrap-cancel")
    assert "Python: `store.wrap_cancelled(expect_token=<that token>, prepare_id=<that " \
           "prepare id>)`" in str(err.value).replace("\n", "")
    cmd = (cmd.replace("<this store>", _shell_arg(str(store.path)))
              .replace("<that token>", first["wrap_token"])
              .replace("<that prepare id>", first["prepare_id"]))
    _ends(store, cmd, first["wrap_token"], first["prepare_id"])


def test_the_old_key_refusal_prints_a_cancel_by_the_token_and_id_status_shows(store):
    first = prepare_wrap(store, tz="UTC", idempotency_key="legacy")
    store._conn.execute(  # a key row written before 4.0.7: no fingerprint version
        "UPDATE idempotency_keys SET result_json = ? WHERE key = ?",
        (json.dumps({"wrap_token": first["wrap_token"], "package_sha256": "0" * 64,
                     "chunk": 0, "chunks": 1}), "legacy"))
    store._conn.commit()
    with pytest.raises(IdempotencyConflictError) as err:
        prepare_wrap(store, tz="UTC", idempotency_key="legacy")
    [status_cmd] = _commands(str(err.value), "wrap-status")
    shown = json.loads(_run(status_cmd + " --json").stdout)
    [cmd] = _commands(str(err.value), "wrap-cancel")
    cmd = (cmd.replace("<that wrap's token>", shown["wrap_token"])
              .replace("<its prepare id>", shown["wrap_prepare_id"]))
    _ends(store, cmd, first["wrap_token"], first["prepare_id"])


@pytest.mark.parametrize("session", [None, "other"])
def test_the_save_gate_refusal_names_the_gated_wraps_prepare_id(store, session):
    token, pid = "a" * 32, "0123456789abcdef" * 2
    e = store.record("x" * 90, "observation")
    store.wrap_started(token=token, episode_ids=[e.id], gated_session_id="holder",
                       prepare_id=pid)
    if session is not None:  # the baton holder, who is still not the preparer
        sessions.claim_baton(store.continuity_path, session, take=True)
    with pytest.raises(SaveAuthorityError) as err:
        validated_save_continuity(store, "a reply", wrap_token=token, session_id=session)
    text = str(err.value)
    assert "session 'holder''s prepare_wrap returned" in text
    [cmd] = _commands(text, "wrap-cancel")
    # The token is the holder's; the status the operator checks shows it.
    cmd = cmd.replace("<this wrap's token>", _status(store.path)["wrap_token"])
    _ends(store, cmd, token, pid)


def test_the_save_gate_refusal_of_a_wrap_with_no_prepare_id_says_token_alone(store):
    e = store.record("x" * 90, "observation")
    store.wrap_started(token="a" * 32, episode_ids=[e.id], gated_session_id="holder")
    with pytest.raises(SaveAuthorityError) as err:
        validated_save_continuity(store, "a reply", wrap_token="a" * 32)
    text = str(err.value)
    assert "has no prepare id, so it is cancelled by its token alone" in text
    assert "--prepare-id" not in text
    [cmd] = _commands(text, "wrap-cancel")
    r = _run(cmd.replace("<this wrap's token>", _status(store.path)["wrap_token"]))
    assert r.returncode == 0, r.stderr + r.stdout
    assert "a" * 32 in r.stdout  # the receipt names the wrap it ended
    assert store.load_wrap_snapshot() is None


def test_the_save_gate_refusals_cancel_refuses_a_wrap_prepared_again_under_its_token(store):
    token, pid = "a" * 32, "0123456789abcdef" * 2
    e = store.record("x" * 90, "observation")
    store.wrap_started(token=token, episode_ids=[e.id], gated_session_id="holder",
                       prepare_id=pid)
    with pytest.raises(SaveAuthorityError) as err:
        validated_save_continuity(store, "a reply", wrap_token=token)
    [cmd] = _commands(str(err.value), "wrap-cancel")
    cmd = cmd.replace("<this wrap's token>", token)
    # Before the printed cancel runs, the wrap is cancelled and prepared again under the
    # same token and session (as a process before 4.0.7 can: it records no token it
    # used, emulated by deleting that record): only the prepare id tells the two apart.
    store.wrap_cancelled(expect_token=token, prepare_id=pid)
    store._conn.execute("DELETE FROM metadata WHERE key LIKE 'wrap_token_used:%'")
    store._conn.commit()
    store.wrap_started(token=token, episode_ids=[e.id], gated_session_id="holder",
                       prepare_id="f" * 32)
    _refused(store, cmd, "f" * 32)


@pytest.mark.parametrize("first_id", ["0123456789abcdef" * 2, None])
def test_the_save_gate_refusal_describes_one_wrap_when_it_is_replaced_mid_save(
        store, monkeypatch, first_id):
    # codex a20928d MED 1: the gated session was read after the snapshot, so a wrap
    # replaced between them lent the refusal its session (and, with no first id, its
    # lack of one): the caller was told to use bob's token with holder's wrap.
    e = store.record("x" * 90, "observation")
    store.wrap_started(token="a" * 32, episode_ids=[e.id], gated_session_id="holder",
                       prepare_id=first_id)
    real = continuity._check_save_authority

    def peer_first(*args, **kwargs):  # runs after the save's snapshot
        store.wrap_cancelled(expect_token="a" * 32, prepare_id=first_id)
        store.wrap_started(token="b" * 32, episode_ids=[e.id], gated_session_id="bob",
                           prepare_id="f" * 32)
        return real(*args, **kwargs)

    monkeypatch.setattr(continuity, "_check_save_authority", peer_first)
    with pytest.raises(SaveAuthorityError) as err:
        validated_save_continuity(store, "a reply", wrap_token="a" * 32)
    text = str(err.value)
    assert "'holder'" in text and "'bob'" not in text, text
    assert "f" * 32 not in text, text
    if first_id is None:
        assert "has no prepare id, so it is cancelled by its token alone" in text
    else:
        assert f"--prepare-id {first_id}" in text
    # Its cancel, filled with the token of the wrap it describes, leaves bob's wrap.
    [cmd] = _commands(text, "wrap-cancel")
    _refused(store, cmd.replace("<this wrap's token>", "a" * 32), "f" * 32)


def test_the_frozen_episode_refusal_prints_a_cancel_of_this_wrap(store):
    store.record("another", "observation", timestamp="2026-03-01T13:00:00.000000Z")
    prep = prepare_wrap(store, tz="UTC")
    frozen = store.load_wrap_snapshot()["episode_ids"]
    assert store.delete(frozen[0]) is True
    with pytest.raises(ValueError, match="deleted or pruned") as err:
        validated_save_continuity(store, "a reply", wrap_token=prep["wrap_token"],
                                  prepare_id=prep["prepare_id"])
    text = str(err.value)
    assert f"MCP: wrap_cancel with that wrap_token and prepare_id {prep['prepare_id']}" in text
    [cmd] = _commands(text, "wrap-cancel")
    _ends(store, cmd, prep["wrap_token"], prep["prepare_id"])


def test_a_printed_windows_command_splits_to_its_path(monkeypatch):
    # codex a20928d MED 2: a POSIX split of a Windows command ate the backslashes of an
    # unquoted path. Shown here by printing as on Windows and splitting as on Windows.
    from types import SimpleNamespace
    monkeypatch.setattr(continuity, "os", SimpleNamespace(name="nt"))
    for path in (r"C:\Users\runneradmin\AppData\Local\Temp\pytest-0\m.db",
                 r"C:\Users\Jo Smith\memory.db"):
        cmd = f"anneal-memory --db {_shell_arg(path)} wrap-cancel --wrap-token {'a' * 32}"
        assert _split(cmd, nt=True) == ["anneal-memory", "--db", path, "wrap-cancel",
                                        "--wrap-token", "a" * 32]


_UUID = "3f2504e0-4f89-41d3-9a0c-0305e82c3301"  # a prepare id the library accepts


def _library_cancel(store: Store, text: str, token: str) -> None:
    # codex a20928d LOW 4: the command line and MCP take only a 32-hex prepare id, so a
    # refusal printing theirs for this one gave a cancel both refuse (cli.py's
    # wrap-status makes the same check). The library call is printed; run it.
    assert "--prepare-id" not in text and "prepare_id " + _UUID not in text, text
    [call] = _commands(text, "store.wrap_cancelled(")
    assert f"prepare_id={_UUID!r}" in call, call
    receipt = eval(call.replace("<this wrap's token>", repr(token)), {"store": store})
    assert receipt.token == token
    assert store.load_wrap_snapshot() is None


def test_the_save_gate_refusal_of_a_library_prepare_id_prints_the_library_cancel(store):
    e = store.record("x" * 90, "observation")
    store.wrap_started(token="a" * 32, episode_ids=[e.id], gated_session_id="holder",
                       prepare_id=_UUID)
    with pytest.raises(SaveAuthorityError) as err:
        validated_save_continuity(store, "a reply", wrap_token="a" * 32)
    _library_cancel(store, str(err.value), "a" * 32)


def test_the_frozen_episode_refusal_of_a_library_prepare_id_prints_the_library_cancel(store):
    e = store.record("x" * 90, "observation")
    store.wrap_started(token="a" * 32, episode_ids=[e.id], prepare_id=_UUID)
    assert store.delete(e.id) is True
    with pytest.raises(ValueError, match="deleted or pruned") as err:
        validated_save_continuity(store, "a reply", wrap_token="a" * 32, prepare_id=_UUID)
    _library_cancel(store, str(err.value), "a" * 32)


@pytest.mark.parametrize("raiser", ["prepare_wrap", "wrap_started"])
def test_the_preparing_session_is_told_the_exact_cancel(store, raiser):
    """A wrap interrupted halfway: the session that prepared it was told only that it was
    "its preparer's to finish or cancel", with no way out named (the stranger test of
    4.2.1). Its own retry now names the cancel of that wrap; every other caller is told
    what it was before."""
    sessions.claim_baton(store.continuity_path, session_id="me")
    first = prepare_wrap(store, session_id="me")
    store.record("second", "observation", timestamp="2026-03-02T12:00:00.000000Z")

    def again(session_id):
        with pytest.raises(WrapInProgressError) as err:
            if raiser == "prepare_wrap":
                prepare_wrap(store, session_id=session_id)
            else:
                store.wrap_started(token="1" * 32, episode_ids=[], gated_session_id=session_id)
        return err.value

    own = again("me")
    assert own.held == "gated" and own.started_at == store.get_wrap_started_at()
    text = str(own)
    assert str(pickle.loads(pickle.dumps(own))) == text
    for other in ([None] if raiser == "prepare_wrap" else [None, "you"]):
        said = str(again(other))
        assert "its preparer's to finish or cancel, or the operator's to end" in said.replace(
            "\n", " "), said
        assert first["wrap_token"] not in said and "wrap-cancel" not in said, said

    [cmd] = _commands(text, "wrap-cancel")
    _ends(store, cmd, first["wrap_token"], first["prepare_id"])
    assert prepare_wrap(store, session_id="me")["episode_count"] >= 1


def test_the_preparing_sessions_cancel_spares_a_wrap_that_replaced_its_own(store):
    sessions.claim_baton(store.continuity_path, session_id="me")
    prepare_wrap(store, session_id="me")
    with pytest.raises(WrapInProgressError) as err:
        prepare_wrap(store, session_id="me")
    [cmd] = _commands(str(err.value), "wrap-cancel")
    store.wrap_cancelled(session_id="me")
    _refused(store, cmd, prepare_wrap(store, session_id="me")["prepare_id"])


@pytest.mark.parametrize("kind", ["bound", "no-prepare-id"])
def test_a_wrap_its_session_cannot_safely_cancel_names_no_cancel(store, kind):
    """Opened with a token its preparer holds, its session id alone does not cancel it;
    with no prepare id, a cancel by token can end a wrap prepared again under it."""
    sessions.claim_baton(store.continuity_path, session_id="me")
    if kind == "bound":
        prepare_wrap(store, session_id="me", wrap_token="a" * 32)
    else:
        store.wrap_started(token="a" * 32, episode_ids=[], gated_session_id="me")
        assert store._wrap_prepare_id() is None
    with pytest.raises(WrapInProgressError) as err:
        prepare_wrap(store, session_id="me")
    assert "wrap-cancel" not in str(err.value) and "a" * 32 not in str(err.value)


def test_an_in_memory_store_names_no_command_line():
    with Store(":memory:", project_name="T", audit=False) as s:
        s.wrap_started(token="a" * 32, episode_ids=[], gated_session_id="me",
                       prepare_id="b" * 32)
        with pytest.raises(WrapInProgressError) as err:
            s.wrap_started(token="1" * 32, episode_ids=[], gated_session_id="me")
        assert "--db" not in str(err.value) and "b" * 32 in str(err.value)


def test_a_leased_wrap_names_no_cancel_to_its_session(store):
    """Its cancel can need the lease token, which the text cannot know."""
    sessions.claim_baton(store.continuity_path, session_id="me")
    lease = store.lease_acquire("me", ttl_seconds=60).token
    prepare_wrap(store, session_id="me", lease_token=lease)
    with pytest.raises(WrapInProgressError) as err:
        prepare_wrap(store, session_id="me", lease_token=lease)
    assert "wrap-cancel" not in str(err.value) and err.value.held == "gated"


def test_an_mcp_prepare_over_an_open_wrap_logs_one_line(tmp_path, caplog):
    """The refusal is expected, and the server logged a full traceback for it."""
    from anneal_memory.server import Server

    with Store(tmp_path / "m.db", project_name="T") as s:
        s.record("a note", "observation")
        server = Server(s)
        call = {"name": "prepare_wrap", "arguments": {}}
        assert not server._handle_tools_call(call).get("isError")
        caplog.clear()
        refused = server._handle_tools_call(call)
        assert refused["isError"] and "already in progress" in refused["content"][0]["text"]
        [line] = caplog.records
        assert line.exc_info is None and "\n" not in line.getMessage()


def _windows_argv(cmd: str) -> list[str]:
    # The printed command as cmd.exe would split it: single quotes are no quoting there.
    return _split(cmd, nt=True)


def test_wrap_status_prints_its_complete_line_for_the_windows_shell(store, monkeypatch, capsys):
    # The --db and --session-id of wrap-status's complete: line were POSIX-quoted on every
    # platform: on cmd.exe '/a b/m.db' and 'seat a' split at the space.
    from types import SimpleNamespace
    from anneal_memory import cli
    store.wrap_started(token="ab" * 16, episode_ids=[e.id for e in store.episodes_since_wrap()],
                       gated_session_id="seat a", prepare_id="cd" * 16)
    monkeypatch.setattr(continuity, "os", SimpleNamespace(name="nt"))
    cli.cmd_wrap_status(cli.build_parser().parse_args(["--db", str(store.path), "wrap-status"]))
    out = capsys.readouterr().out
    assert "save-continuity --session-id \"seat a\")" in out, out
    line = next(x for x in out.splitlines() if "complete:" in x)
    argv = _windows_argv(line.split("complete: ", 1)[1])
    assert argv[:3] == ["anneal-memory", "--db", str(store.path.resolve())], argv
    assert argv[argv.index("--session-id") + 1] == "seat a", argv


def test_the_frozen_episode_refusal_prints_its_session_for_the_windows_shell(store, monkeypatch):
    from types import SimpleNamespace
    store.wrap_started(token="ab" * 16, episode_ids=[e.id for e in store.episodes_since_wrap()],
                       gated_session_id="seat a", prepare_id="cd" * 16)
    assert store.delete(store.load_wrap_snapshot()["episode_ids"][0]) is True
    sessions.claim_baton(store.continuity_path, session_id="seat a")
    monkeypatch.setattr(continuity, "os", SimpleNamespace(name="nt"))
    with pytest.raises(ValueError, match="deleted or pruned") as err:
        validated_save_continuity(store, "a reply", wrap_token="ab" * 16,
                                  prepare_id="cd" * 16, session_id="seat a")
    [cmd] = _commands(str(err.value), "wrap-cancel")
    argv = _windows_argv(cmd)
    assert argv[argv.index("--session-id") + 1] == "seat a", argv


@pytest.mark.parametrize("nt", [False, True])
def test_every_baton_claim_names_the_store_by_its_absolute_path(tmp_path, monkeypatch, capsys, nt):
    # A claim printed with a relative --db, pasted in another project's directory, moved
    # that project's baton; and MCP status quoted for a POSIX shell on Windows.
    from types import SimpleNamespace
    from anneal_memory import cli
    from anneal_memory.server import Server
    here = tmp_path / "project a"
    here.mkdir()
    monkeypatch.chdir(here)
    if nt:
        monkeypatch.setattr(continuity, "os", SimpleNamespace(name="nt"))

    def run(*argv: str) -> str:
        args = cli.build_parser().parse_args(["--db", "memory.db", *argv])
        args.func(args)
        return capsys.readouterr().out

    said = {"init": run("init")}
    store = Store("memory.db")
    store.record("one thing", "observation")
    said["status"] = run("status")
    said["baton status"] = run("baton", "status")
    said["MCP status"] = Server(store, session_id="desk a")._baton_status_line(1)
    # The message itself: str() of the whole result would show a Windows path with its
    # backslashes doubled, as a repr does.
    said["prepare_wrap"] = prepare_wrap(store, session_id="desk a")["message"]
    store.close()
    for where, text in said.items():
        [cmd] = re.findall(
            r"anneal-memory --db .*? baton claim (?:NAME|'desk a'|\"desk a\")(?: --take)?",
            text) or [None]
        assert cmd is not None, (where, text)
        argv = _split(cmd, nt=nt)
        assert argv[:3] == ["anneal-memory", "--db", str(here / "memory.db")], (where, cmd)
        assert argv[3:5] == ["baton", "claim"], (where, cmd)
        assert argv[5] in ("NAME", "desk a"), (where, cmd)


@pytest.mark.parametrize("case", ["status", "audit-repair", "migrate ack", "migrate-key"])
def test_a_printed_maintenance_command_acts_on_this_store_from_another_directory(
        tmp_path, monkeypatch, case):
    # These named no store, so pasted as printed they read or repaired the default one.
    home, here, away = tmp_path / "home", tmp_path / "project a", tmp_path / "away"
    for d in (home, here, away):
        d.mkdir()
    monkeypatch.setenv("ANNEAL_MEMORY_DB", str(home / "default.db"))
    monkeypatch.chdir(here)
    with Store("memory.db") as store:
        store.record("one thing", "observation")

    def printed(argv: str, pattern: str) -> str:
        r = _run(f"anneal-memory --db memory.db {argv}")
        [cmd] = re.findall(pattern, r.stdout + r.stderr) or [None]
        assert cmd is not None, r.stdout + r.stderr
        monkeypatch.chdir(away)
        return cmd

    if case == "status":
        r = _run(printed("status", r"`(anneal-memory .*? verify)`"))
        assert r.returncode == 0 and "1 " in r.stdout, r.stdout + r.stderr
    elif case == "audit-repair":
        (here / "memory.audit.manifest.json").write_text("not json", encoding="utf-8")
        with Store("memory.db") as store, pytest.warns(UserWarning):
            store.record("two", "observation")  # refused by the trail, which is quarantined
        r = _run(printed("verify", r"`(anneal-memory .*? audit-repair)`"))
        assert r.returncode == 0, r.stdout + r.stderr
        assert (here / "memory.audit.manifest.json").exists()
    elif case == "migrate ack":
        from anneal_memory.migration import marker_path_for, read_marker
        r = _run(printed("migrate check", r"(anneal-memory --db .*? migrate ack)"))
        assert r.returncode == 0, r.stdout + r.stderr
        assert read_marker(marker_path_for(here / "memory.db")) is not None
    else:
        (here / "memory.spores.json").write_text(
            json.dumps({"schema_version": 1, "spores": []}), encoding="utf-8")
        r = _run(printed("spore list", r"(anneal-memory intention migrate-key --file .*)"))
        assert r.returncode == 0, r.stdout + r.stderr
        assert "intentions" in json.loads((here / "memory.spores.json").read_text("utf-8"))
    assert list(home.iterdir()) == []


def _claim_command(text: str) -> str:
    [cmd] = re.findall(r"anneal-memory --db .*? baton claim \S+(?: --take)?", text)
    return cmd


def test_the_printed_claim_moves_the_baton_the_gate_reads_through_a_symlinked_db(tmp_path):
    # alias.db -> real.db, each name with its own holder. The gate reads the baton beside
    # the name the store was opened by; the printed claim must move that one.
    (tmp_path / "real.db").touch()
    (tmp_path / "alias.db").symlink_to(tmp_path / "real.db")
    store = Store(tmp_path / "alias.db", consolidate_requires_baton_on_create=True)
    try:
        store.set_consolidate_requires_baton(True)
        store.record("one thing", "observation")
        assert store.continuity_path == tmp_path / "alias.continuity.md"
        sessions.claim_baton(store.continuity_path, "alias holder")
        sessions.claim_baton(tmp_path / "real.continuity.md", "real holder")
        first = prepare_wrap(store, session_id="desk")
        assert first["status"] == "downgraded", first
        cmd = _claim_command(first["message"])
        assert _split(cmd)[2] == str(tmp_path / "alias.db"), cmd
        r = _run(cmd)
        assert r.returncode == 0, r.stderr + r.stdout
        assert sessions.baton_holder(tmp_path / "alias.continuity.md") == "desk"
        assert sessions.baton_holder(tmp_path / "real.continuity.md") == "real holder"
        assert prepare_wrap(store, session_id="desk")["status"] == "ready"
    finally:
        store.close()


def test_a_store_keeps_its_directory_when_the_caller_changes_directory(tmp_path, monkeypatch):
    # Opened by a relative name in project a, used after a chdir to project b, whose own
    # baton names this session: the gate and the printed claim stay with project a.
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    sessions.claim_baton(b / "memory.continuity.md", "desk")
    monkeypatch.chdir(a)
    store = Store("memory.db", consolidate_requires_baton_on_create=True)
    try:
        store.record("one thing", "observation")
        monkeypatch.chdir(b)
        assert store.continuity_path == a / "memory.continuity.md"
        assert store.meta_path == a / "memory.continuity.meta.json"
        first = prepare_wrap(store, session_id="desk")
        assert first["status"] == "downgraded", first
        cmd = _claim_command(first["message"])
        assert _split(cmd)[2] == str(a / "memory.db"), cmd
        r = _run(cmd)
        assert r.returncode == 0, r.stderr + r.stdout
        assert sessions.baton_holder(a / "memory.continuity.md") == "desk"
        assert prepare_wrap(store, session_id="desk")["status"] == "ready"
        assert not (b / "memory.continuity.md").exists()
    finally:
        store.close()


def test_an_in_memory_store_prints_the_librarys_claim_not_a_command(tmp_path, monkeypatch):
    from anneal_memory.server import Server
    monkeypatch.chdir(tmp_path)
    store = Store(":memory:", consolidate_requires_baton_on_create=True)
    path = str(store.continuity_path)
    try:
        store.record("one thing", "observation")
        texts = [prepare_wrap(store, session_id="desk")["message"],
                 prepare_wrap(store)["message"],
                 Server(store, session_id="desk")._baton_status_line(1),
                 Server(store)._baton_status_line(1)]
    finally:
        store.close()
    for text in texts:
        assert "--db" not in text and "anneal-memory " not in text, text
    # A server with no session id names no claim: its store ends with it.
    for text in texts[:3]:
        assert f"sessions.claim_baton({path!r}, " in text, text


@pytest.mark.parametrize("form", ["relative", "absolute", "symlink"])
def test_an_existing_store_keeps_finding_its_sidecars_by_their_old_names(tmp_path, monkeypatch, form):
    # The anchor taken at open changes no file name: a store opened by a relative name,
    # an absolute one, or through a symlinked file finds the sidecars it had before.
    monkeypatch.chdir(tmp_path)
    stem = "alias" if form == "symlink" else "memory"
    if form == "symlink":
        (tmp_path / "real.db").touch()
        (tmp_path / "alias.db").symlink_to(tmp_path / "real.db")
    arg = {"relative": "memory.db", "absolute": str(tmp_path / "memory.db"),
           "symlink": "alias.db"}[form]
    (tmp_path / f"{stem}.continuity.md").write_bytes(b"kept\n")  # no platform line end
    sessions.claim_baton(tmp_path / f"{stem}.continuity.md", "desk")
    with Store(arg) as store:
        store.record("one thing", "observation")
        assert store.continuity_path == tmp_path / f"{stem}.continuity.md"
        assert store.meta_path == tmp_path / f"{stem}.continuity.meta.json"
        assert store.load_continuity() == "kept\n"
        assert sessions.baton_holder(store.continuity_path) == "desk"
        assert str(store.path) == arg  # the public path is still the one given
    assert (tmp_path / f"{stem}.audit.jsonl").exists()


def test_a_store_opened_through_a_symlinked_directory_stays_with_the_directory_it_opened(tmp_path):
    # current -> a when the store opens; the link then moves to b, whose own baton has a
    # holder. The printed claim, run after the move, must move a's baton, and the open
    # store must keep reading a's, not follow the link to b's.
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    Store(b / "memory.db").close()
    current = tmp_path / "current"
    current.symlink_to(a)
    sessions.claim_baton(a / "memory.continuity.md", "a holder")
    sessions.claim_baton(b / "memory.continuity.md", "b holder")
    store = Store(current / "memory.db", consolidate_requires_baton_on_create=True)
    try:
        store.record("one thing", "observation")
        assert str(store.path) == str(current / "memory.db")  # the public path as given
        first = prepare_wrap(store, session_id="desk")
        assert first["status"] == "downgraded", first
        cmd = _claim_command(first["message"])
        current.unlink()
        current.symlink_to(b)
        r = _run(cmd)
        assert r.returncode == 0, r.stderr + r.stdout
        assert sessions.baton_holder(b / "memory.continuity.md") == "b holder"
        assert sessions.baton_holder(a / "memory.continuity.md") == "desk"
        assert store.continuity_path == a / "memory.continuity.md"
        assert prepare_wrap(store, session_id="desk")["status"] == "ready"
    finally:
        store.close()


@pytest.mark.parametrize("arg, where", [
    ("memory.db", ""),                    # relative
    ("new/deeper/memory.db", "new/deeper"),  # a missing parent directory is made
    ("~/memory.db", "~"),                 # the library expands no ~: a folder named ~
    ("memory.db/", ""),                   # a trailing slash names the file
])
def test_a_store_path_form_opens_where_it_always_did(tmp_path, monkeypatch, arg, where):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / where if where else tmp_path
    with Store(arg) as store:
        store.record("one thing", "observation")
        assert store.path == Path(arg)  # the public path is still the one given
        assert store.continuity_path == folder / "memory.continuity.md"
        assert store.meta_path == folder / "memory.continuity.meta.json"
    assert (folder / "memory.db").is_file()
    assert (folder / "memory.audit.jsonl").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="a junction exists on Windows only")
def test_a_store_opened_through_a_junction_stays_with_the_directory_it_opened(tmp_path):
    # A junction is the directory link a Windows user makes without special rights.
    import _winapi
    a, b, current = tmp_path / "a", tmp_path / "b", tmp_path / "current"
    a.mkdir()
    b.mkdir()
    _winapi.CreateJunction(str(a), str(current))
    sessions.claim_baton(b / "memory.continuity.md", "b holder")
    with Store(current / "memory.db") as store:
        store.record("one thing", "observation")
        os.rmdir(current)
        _winapi.CreateJunction(str(b), str(current))
        assert store.continuity_path == a / "memory.continuity.md"
        assert sessions.baton_holder(store.continuity_path) is None
        assert _split(_shell_arg(str(store._path))) == [str(a / "memory.db")]
        store.record("another", "observation")
    assert not (b / "memory.db").exists() and not (b / "memory.audit.jsonl").exists()


@pytest.mark.parametrize("text", ["one\ntwo\n", "one\r\ntwo\r\n"])
def test_the_continuity_file_keeps_its_line_ends_on_every_platform(tmp_path, text):
    # What is on disk is what was saved, and what is read is what is on disk: no platform
    # turns a line end into its own.
    path = tmp_path / "memory.continuity.md"
    with Store(tmp_path / "memory.db") as store:
        store.save_continuity(text)
        assert path.read_bytes() == text.encode()
        assert store.load_continuity() == text
    with Store(tmp_path / "memory.db") as store:
        assert store.load_continuity() == text


def test_a_path_no_link_can_be_read_in_keeps_its_absolute_spelling(tmp_path, monkeypatch):
    # realpath raises on a Windows volume whose driver cannot answer: the store still
    # opens, by the absolute path.
    from anneal_memory import store as store_mod

    def refuse(path, **kw):
        raise OSError(1, "Incorrect function")

    monkeypatch.setattr(store_mod.os.path, "realpath", refuse)
    assert store_mod._anchored_path(str(tmp_path / "m.db")) == str(tmp_path / "m.db")


def test_a_windows_store_path_is_collapsed_by_text_first(monkeypatch):
    # Windows resolves ``link\\..`` by its text (Win32 normalisation), so the links are
    # followed in abspath's spelling, drive-relative forms included. (Off Windows,
    # ntpath.realpath reads no link; the two link tests above run on both systems.)
    import ntpath
    from types import SimpleNamespace
    from anneal_memory import store as store_mod
    fake = SimpleNamespace(name="nt", path=ntpath, getcwd=lambda: "C:\\work")
    monkeypatch.setattr(store_mod, "os", fake)
    for given in ("Q:\\data\\memory.db", "Q:\\data\\link\\..\\memory.db"):
        assert store_mod._anchored_path(given) == "Q:\\data\\memory.db"


def test_a_printed_command_runs_this_checkout_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = _python("-c", "import anneal_memory; print(anneal_memory.__file__)")
    assert r.returncode == 0, r.stderr
    assert Path(r.stdout.strip()) == _ROOT / "anneal_memory" / "__init__.py", r.stdout
