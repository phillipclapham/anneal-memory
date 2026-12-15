"""A tokenless wrap-cancel may not end a wrap prepared under the consolidate gate
by another session (spore-699 bound). Reproduced on 0.9.21 before the fix: a
tokenless ``wrap-cancel`` from a session with no claim cleared the holder's wrap.
"""

from __future__ import annotations

import json
import pickle

import pytest

from anneal_memory import Store, WrapCancelGatedError, WrapOwnershipError
from anneal_memory.continuity import _shell_arg
from anneal_memory.server import Server


def _gated(store: Store, token: str, session: str | None = "holder") -> None:
    e = store.record("x" * 90 + token, "observation")
    store.wrap_started(token=token, episode_ids=[e.id], gated_session_id=session)


def test_gated_wrap_needs_its_session_token_or_force(tmp_path):
    store = Store(tmp_path / "m.db")
    _gated(store, "a" * 32)
    for kw in ({}, {"session_id": "other"}, {"force": 1}):
        with pytest.raises(WrapCancelGatedError) as exc:
            store.wrap_cancelled(**kw)
        assert exc.value.gated_session == "holder"
        assert store.wrap_gated_session() == "holder"  # nothing changed
    err = pickle.loads(pickle.dumps(exc.value))
    assert err.gated_session == "holder"

    assert store.wrap_cancelled(session_id="holder").token == "a" * 32
    _gated(store, "b" * 32)
    assert store.wrap_cancelled(force=True).token == "b" * 32
    _gated(store, "c" * 32)
    assert store.wrap_cancelled(expect_token="c" * 32, session_id="other").token == "c" * 32
    _gated(store, "d" * 32, session=None)  # ungated: tokenless cancel unchanged
    assert store.wrap_cancelled().token == "d" * 32

    # The MCP surface carries the same bound.
    _gated(store, "e" * 32)
    server = Server.__new__(Server)
    server._store = store
    refused = server._tool_wrap_cancel({"session_id": "other"})
    text = refused["content"][0]["text"]
    # the refusal carries no recipe: its reader is the caller the bound stops
    assert refused["isError"] and "holder" not in text and "force" not in text
    assert store.wrap_gated_session() == "holder"
    assert not server._tool_wrap_cancel({"session_id": "holder"}).get("isError")
    assert store.wrap_gated_session() is None



def test_empty_window_recovery_never_clears_a_wrap_started_mid_call(tmp_path):
    # Reproduced on the branch before the fix (2026-10-02): prepare_wrap observed
    # PARTIAL state with an empty window; before its tokenless cancel ran, a peer
    # cleared the partial state and started a healthy UNGATED wrap, and the cancel
    # destroyed it. The cancel is now a compare-and-swap on "still partial".
    from anneal_memory import prepare_wrap

    path = tmp_path / "m.db"
    a = Store(path)
    a._conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES "
                    "('wrap_started_at', '2026-09-25T00:00:00Z')")
    a._conn.commit()
    real = a.wrap_cancelled

    def peer_then_cancel(**kw):
        b = Store(path)
        b.wrap_cancelled()  # the peer clears the partial state...
        e = b.record("y" * 90, "observation")
        b.wrap_started(token="b" * 32, episode_ids=[e.id])  # ...and starts its own wrap
        b.close()
        return real(**kw)

    a.wrap_cancelled = peer_then_cancel  # type: ignore[method-assign]
    result = prepare_wrap(a)
    assert result["status"] != "ready" and "replaced" in result["message"]
    assert Store(path).load_wrap_snapshot()["token"] == "b" * 32  # the peer's wrap survives
    with pytest.raises(ValueError):
        real(expect_partial=True, expect_token="b" * 32)


def test_a_mismatch_refusal_never_offers_an_override_the_gate_refuses(tmp_path):
    """Diogenes 10-03 (edd780d2e03e): a wrong-token cancel of a gated wrap told the
    caller to cancel again without a token, which WrapCancelGatedError then refused.
    Reproduced on 636558f through the MCP handler and the CLI. Each surface's
    advice is followed here, not just read."""
    import subprocess
    import sys

    from anneal_memory import WrapInProgressError

    db = tmp_path / "m.db"
    store = Store(db)
    _gated(store, "a" * 32)
    wrong = "0" * 32

    with pytest.raises(WrapOwnershipError) as exc:
        store.wrap_cancelled(expect_token=wrong)
    assert exc.value.gated_session == "holder"
    assert "without expect_token" not in str(exc.value)
    # The library holder gets the override, as MCP and CLI do (L2, 1003+16).
    with pytest.raises(WrapOwnershipError) as own:
        store.wrap_cancelled(expect_token=wrong, session_id="holder")
    # Day-close review 1212: the override is the actual token, never a tokenless retry.
    assert f"wrap_cancelled(expect_token={'a' * 32!r}, session_id='holder')" in str(own.value)
    assert "Do not call without expect_token" in str(own.value)
    assert "another session" not in str(own.value)
    clone = pickle.loads(pickle.dumps(own.value))
    assert (clone.session_id, clone.gated_session, str(clone)) == ("holder", "holder", str(own.value))

    with pytest.raises(WrapInProgressError) as wip:
        store.wrap_started(token="1" * 32, episode_ids=[])
    # Diogenes b368b17b15aa: a gated wrap's refusal says whose it is, no recipe.
    assert "operator's to end" in str(wip.value) and "wrap-status" not in str(wip.value)
    with pytest.raises(WrapCancelGatedError):  # true for the holder's own plain cancel too
        store.wrap_cancelled()

    server = Server(store)
    text = server._tool_wrap_cancel({"wrap_token": wrong})["content"][0]["text"]
    assert "WITHOUT wrap_token" not in text and "operator's decision" in text
    # The holder's own mismatch still gets the override, and it works for the holder.
    held = server._tool_wrap_cancel({"wrap_token": wrong, "session_id": "holder"})
    held_text = held["content"][0]["text"]
    # codex 1211e: the recovery is a re-inspection and the inspected token, never a
    # tokenless retry (it ended a wrap opened after this refusal).
    assert "WITHOUT wrap_token" not in held_text
    assert "wrap_cancel again with THAT wrap_token and prepare_id, keeping session_id" in held_text
    assert f"--db {_shell_arg(str(db.resolve()))} wrap-status" in held_text
    assert "another session's" not in held_text
    store.close()

    import os
    from pathlib import Path

    import anneal_memory

    # The subprocess must import THIS tree, not a site-packages copy in the venv.
    env = {**os.environ, "PYTHONPATH": str(Path(anneal_memory.__file__).parent.parent)}

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(cli + list(args), capture_output=True, text=True, env=env)

    cli = [sys.executable, "-m", "anneal_memory.cli", "--db", str(db), "wrap-cancel"]
    out = run("--wrap-token", wrong)
    assert out.returncode == 1
    assert "without --wrap-token" not in out.stderr and "operator's decision" in out.stderr
    out = run("--wrap-token", wrong, "--session-id", "holder")
    assert "re-run without --wrap-token, keeping" not in out.stderr
    assert (f"--db {_shell_arg(str(db.resolve()))} wrap-cancel --wrap-token <that token> --prepare-id <that prepare id>`"
            in out.stderr)
    out = run("--session-id", "holder")
    assert out.returncode == 0, out.stderr
    after = Store(db)
    assert after.wrap_gated_session() is None
    after.close()


def test_partial_state_recovery_is_the_partial_only_clear(tmp_path):
    """L3 r1 glm / r2 codex / r3 complement+codex+glm (1003+16, each run): a partial
    wrap's recovery advice was first false ("no usable token"), then a plain cancel
    that ends a healthy wrap a peer starts before the retry, then a token retry
    that fails for a non-canonical token or a replacement reusing the token. The
    advice is now expect_partial / partial=true / --partial, followed here."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import anneal_memory

    def make_partial(st: Store, token: str) -> None:
        e = st.record("x" * 90 + token, "observation")
        # A peer reusing a token is a pre-4.0.7 writer here (4.0.7 refuses the reuse):
        # forget the tokens recorded as used.
        st._conn.execute("DELETE FROM metadata WHERE key LIKE 'wrap_token_used:%'")
        st._conn.commit()
        st.wrap_started(token=token, episode_ids=[e.id], gated_session_id="holder")
        st._conn.execute("UPDATE metadata SET value='' WHERE key='wrap_episode_ids'")
        st._conn.commit()

    db = tmp_path / "m.db"
    store = Store(db)
    make_partial(store, "Legacy-Token")  # a token no transport accepts
    with pytest.raises(WrapOwnershipError) as exc:
        store.wrap_cancelled(expect_token="0" * 32)
    assert exc.value.partial_state and "expect_partial=True" in str(exc.value)
    assert "no usable token" not in str(exc.value)
    server = Server(store)
    text = server._tool_wrap_cancel({"wrap_token": "0" * 32})["content"][0]["text"]
    assert "partial=true" in text and "WITHOUT wrap_token" not in text
    both = server._tool_wrap_cancel({"wrap_token": "0" * 32, "partial": True})
    assert both["isError"] and "cannot be combined" in both["content"][0]["text"]
    assert server._tool_wrap_cancel({"partial": True})["isError"] is False  # advice works
    assert not store.status().wrap_in_progress

    # The race: a peer clears the partial state and starts a healthy wrap, here
    # REUSING the token (allow_restart), before the retry. partial=true refuses.
    make_partial(store, "a" * 32)
    peer = Store(db)
    peer.wrap_cancelled(expect_partial=True)
    e2 = peer.record("y" * 90, "observation")
    peer._conn.execute("DELETE FROM metadata WHERE key LIKE 'wrap_token_used:%'")
    peer._conn.commit()
    peer.wrap_started(token="a" * 32, episode_ids=[e2.id])
    late = server._tool_wrap_cancel({"partial": True})
    assert late["isError"] and "not touched" in late["content"][0]["text"]
    with pytest.raises(WrapOwnershipError) as lib:
        store.wrap_cancelled(expect_partial=True)
    assert lib.value.expect_partial and "no longer holds partial" in str(lib.value)
    clone = pickle.loads(pickle.dumps(lib.value))
    assert clone.expect_partial and str(clone) == str(lib.value)
    # L3 r4 codex (run): a token that happens to equal the old marker string is an
    # ordinary mismatch, not a partial-only refusal.
    with pytest.raises(WrapOwnershipError) as odd:
        store.wrap_cancelled(expect_token="(partial state)")
    assert not odd.value.expect_partial
    assert "expect_partial" not in str(odd.value) and "no longer holds" not in str(odd.value)
    assert peer.wrap_cancelled(expect_token="a" * 32).token == "a" * 32  # B survived
    idle = server._tool_wrap_cancel({"partial": True})["content"][0]["text"]
    assert "no wrap is in progress" in idle

    # CLI parity, following its own advice.
    make_partial(store, "a" * 32)
    peer.close()
    store.close()
    env = {**os.environ, "PYTHONPATH": str(Path(anneal_memory.__file__).parent.parent)}
    cli = [sys.executable, "-m", "anneal_memory.cli", "--db", str(db), "wrap-cancel"]
    out = subprocess.run(cli + ["--wrap-token", "0" * 32], capture_output=True, text=True, env=env)
    assert out.returncode == 1 and "--partial" in out.stderr
    out = subprocess.run(
        cli + ["--wrap-token", "0" * 32, "--partial"], capture_output=True, text=True, env=env
    )
    assert out.returncode == 1 and "cannot be combined" in out.stderr
    out = subprocess.run(cli + ["--partial"], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    out = subprocess.run(cli + ["--partial"], capture_output=True, text=True, env=env)
    assert out.returncode == 1 and "no longer holds partial" in out.stderr
    after = Store(db)
    assert not after.status().wrap_in_progress
    after.close()


def test_force_with_a_stale_token_says_force_was_ignored(tmp_path):
    """L3 codex (1003+16, run): force=True with a stale token is a deliberate
    operator act, and the refusal said only "the operator's decision"."""
    import copy


    store = Store(tmp_path / "m.db")
    _gated(store, "a" * 32)
    with pytest.raises(WrapOwnershipError) as exc:
        store.wrap_cancelled(expect_token="0" * 32, force=True)
    assert exc.value.force and "force is ignored" in str(exc.value)
    for clone in (pickle.loads(pickle.dumps(exc.value)), copy.deepcopy(exc.value)):
        assert (clone.force, clone.session_id, str(clone)) == (True, None, str(exc.value))
    text = Server(store)._tool_wrap_cancel({"wrap_token": "0" * 32, "force": True})
    assert "force is ignored" in text["content"][0]["text"]
    assert store.wrap_gated_session() == "holder"  # nothing changed
    assert store.wrap_cancelled(force=True).token == "a" * 32


@pytest.mark.parametrize("folder", ["", "my store"], ids=["bare", "spaced"])
def test_the_printed_own_session_cancel_runs_and_ends_the_callers_gated_wrap(
        tmp_path, capsys, folder):
    # Codex round 2 (1212): the recovery printed --session-id, which no shell quoting
    # makes safe on cmd.exe (R&D splits on &). The token alone ends the caller's own
    # gated wrap, so the printed command carries no --session-id; run it as printed.
    # "spaced": a path with a space is printed quoted, and must split back whole.
    import os
    import shlex
    from argparse import Namespace

    from anneal_memory.cli import cmd_wrap_cancel

    (tmp_path / folder).mkdir(exist_ok=True)
    db = tmp_path / folder / "m.db"
    store = Store(db)
    _gated(store, "a" * 32, session="R&D")
    store.close()
    with pytest.raises(SystemExit):
        cmd_wrap_cancel(Namespace(db=str(db), project_name=None, json=False,
                                  wrap_token="0" * 32, session_id="R&D"))
    err = capsys.readouterr().err
    printed = err.split("then `", 1)[1].split("`", 1)[0]
    # Split the way the printing platform's shell does: _shell_arg prints a Windows
    # path with list2cmdline (bare backslashes), which a POSIX split eats (Windows CI
    # on 457febb: `...ion_c0\m.db` came back as `...ion_c0m.db`).
    # This wrap has no prepare id (opened by wrap_started directly), so, as the text
    # says, it is cancelled by its token alone: the --prepare-id pair is left off.
    assert printed.endswith(" --prepare-id <that prepare id>"), printed
    printed = printed[: -len(" --prepare-id <that prepare id>")]
    argv = shlex.split(printed.replace("<that token>", "a" * 32), posix=os.name != "nt")
    argv = [a.strip('"') for a in argv]  # a non-POSIX split keeps the quotes of a quoted path
    if folder:
        assert _shell_arg(str(db.resolve())) != str(db.resolve()), printed  # printed quoted
    assert argv[:3] == ["anneal-memory", "--db", str(db.resolve())]
    assert argv[3:] == ["wrap-cancel", "--wrap-token", "a" * 32], printed
    cmd_wrap_cancel(Namespace(db=argv[2], project_name=None, json=False,
                              wrap_token=argv[5], session_id=None))
    store = Store(db)
    assert store.get_wrap_started_at() is None  # the caller's own gated wrap ended


def test_partial_state_recovery_names_the_store_it_inspected(tmp_path, capsys):
    # Day-close review 1212, finding 8: bare, the printed recovery cleared the default
    # store and left the inspected one stuck.
    from argparse import Namespace

    from anneal_memory.cli import cmd_wrap_status, cmd_wrap_token_current

    db = tmp_path / "m.db"
    store = Store(db)
    store._conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES "
                        "('wrap_started_at', '2026-09-25T00:00:00Z')")
    store._conn.commit()
    store.close()
    for cmd, as_json in ((cmd_wrap_status, False), (cmd_wrap_status, True), (cmd_wrap_token_current, False)):
        with pytest.raises(SystemExit):
            cmd(Namespace(db=str(db), project_name=None, json=as_json))
        out = capsys.readouterr()
        said = out.err + (json.loads(out.out)["recovery"] if as_json else "")
        assert f"`anneal-memory --db {_shell_arg(str(db.resolve()))} wrap-cancel --partial`" in said
        # The shared exception text printed beside it cannot know the path: it says to name it.
        shown = out.err + out.out
        assert shown.count("`anneal-memory --db <this store> wrap-cancel --partial`") == 1
        assert "`anneal-memory wrap-cancel" not in shown


def test_a_held_wrap_in_progress_refusal_carries_no_token_cancel_recipe(tmp_path):
    """Diogenes b368b17b15aa: a second prepare was told to look the open wrap's token
    up with wrap-status and cancel with it, which ends a gated or bound wrap (reproduced
    on dcb8f5b). A plain wrap keeps that way out; a held one is told only whose it is."""
    from anneal_memory import WrapInProgressError, prepare_wrap

    recipe = ("wrap-status", "wrap-cancel", "expect_token", "wrap_token")
    for kind, opts in (("plain", {}), ("gated", {"gated_session_id": "holder"}),
                       ("bound", {"token_bound": True})):
        store = Store(tmp_path / f"{kind}.db")
        e = store.record("first " + "x" * 90, "observation")
        store.wrap_started(token="a" * 32, episode_ids=[e.id], **opts)
        store.record("second " + "x" * 90, "observation")
        with pytest.raises(WrapInProgressError) as lib:  # the library prepare path
            prepare_wrap(store)
        with pytest.raises(WrapInProgressError) as low:  # the store's own guard
            store.wrap_started(token="1" * 32, episode_ids=[])
        for exc in (lib.value, low.value, pickle.loads(pickle.dumps(lib.value))):
            text = str(exc)
            if kind == "plain":
                assert exc.held is None and all(r in text for r in recipe[:2]), text
            else:
                assert exc.held == kind, text
                assert "preparer's to finish or cancel, or the operator's to end" in text
                assert not any(r in text for r in recipe), text
        store.close()


def test_a_mistyped_token_on_your_own_gated_wrap_is_told_it_does_not_match(
        tmp_path, capsys):
    """Diogenes 0b62cd855823 / 1b033f771870: a mistyped token on the caller's own gated
    wrap was told the open wrap was "a different wrap" (CLI and MCP)."""
    from argparse import Namespace

    from anneal_memory.cli import cmd_wrap_cancel

    db = tmp_path / "m.db"
    store = Store(db)
    _gated(store, "a" * 32)
    said = Server(store)._tool_wrap_cancel(
        {"wrap_token": "0" * 32, "session_id": "holder"})["content"][0]["text"]
    store.close()
    with pytest.raises(SystemExit):
        cmd_wrap_cancel(Namespace(db=str(db), project_name=None, json=False,
                                  wrap_token="0" * 32, session_id="holder"))
    for text in (said, capsys.readouterr().err):
        assert text.startswith("Refused: the token given does not match the wrap in "
                               "progress, which was prepared under your own session."), text
        assert "different wrap" not in text


@pytest.mark.parametrize("kind, session, force, which", [
    ("bound", "holder", False, "which was opened with a token its preparer holds."),
    ("bound", "holder", True, "which was opened with a token its preparer holds."),
    ("gated", "other", False, "which another session prepared under the consolidate gate."),
    ("gated", "other", True, "which another session prepared under the consolidate gate."),
])
def test_a_mistyped_token_on_a_held_wrap_is_told_it_does_not_match(
        tmp_path, capsys, kind, session, force, which):
    """A caller who prepared with both session_id and its own token, then mistyped the
    token, was told the open wrap was "NOT the one you named" (CLI and MCP): the wrap
    never changed. Likewise for another session's gated wrap. Still no recipe."""
    from argparse import Namespace

    from anneal_memory.cli import cmd_wrap_cancel

    db = tmp_path / "m.db"
    store = Store(db)
    e = store.record("x" * 90, "observation")
    store.wrap_started(token="a" * 32, episode_ids=[e.id], gated_session_id="holder",
                       token_bound=(kind == "bound"))
    mistyped = "a" * 31 + "b"
    said = Server(store)._tool_wrap_cancel(
        {"wrap_token": mistyped, "session_id": session, "force": force})["content"][0]["text"]
    lib = pytest.raises(WrapOwnershipError, store.wrap_cancelled, expect_token=mistyped,
                        session_id=session, force=force)
    store.close()
    with pytest.raises(SystemExit):
        cmd_wrap_cancel(Namespace(db=str(db), project_name=None, json=False,
                                  wrap_token=mistyped, session_id=session, force=force))
    for text in (said, capsys.readouterr().err):
        assert text.startswith("Refused: the token given does not match the wrap in "
                               "progress, " + which), text
        assert "NOT the one you named" not in text and "wrap-token <" not in text, text
    assert "different wrap" not in str(lib.value)
    with Store(db) as after:
        assert after.load_wrap_snapshot()["token"] == "a" * 32  # nothing changed


@pytest.mark.parametrize("opts", [{}, {"gated_session_id": "holder"}, {"token_bound": True},
                                  {"gated_session_id": "holder", "token_bound": True}])
def test_a_partial_wrap_in_progress_is_refused_as_partial_not_as_held(tmp_path, opts):
    """With wrap_episode_ids cleared (the partial fixture's corruption), a second prepare
    of a gated or bound wrap was told it was its preparer's to finish or cancel; a save
    of it is refused, so that was a dead end. It names wrap-status and the partial-only
    clear, never the healthy wrap's token recipe."""
    from anneal_memory import WrapInProgressError, prepare_wrap

    store = Store(tmp_path / "m.db")
    e = store.record("first " + "x" * 90, "observation")
    store.wrap_started(token="a" * 32, episode_ids=[e.id], **opts)
    store._conn.execute("UPDATE metadata SET value='' WHERE key='wrap_episode_ids'")
    store._conn.commit()
    store.record("second " + "x" * 90, "observation")
    with pytest.raises(WrapInProgressError) as lib:  # the library prepare path
        prepare_wrap(store)
    with pytest.raises(WrapInProgressError) as low:  # the store's own guard
        store.wrap_started(token="1" * 32, episode_ids=[])
    for exc in (lib.value, low.value, pickle.loads(pickle.dumps(lib.value))):
        text = str(exc)
        assert exc.held == "partial", text
        assert "PARTIAL" in text and "wrap-status" in text, text
        assert "wrap-cancel --partial" in text and "expect_partial=True" in text, text
        assert "--wrap-token" not in text and "expect_token" not in text, text
        assert "preparer's to finish" not in text, text
    store.close()


@pytest.mark.parametrize("ids", [b"\xff\xfe not utf8", b"1" * 5000, b"[" * 200_000])
def test_unreadable_episode_ids_are_partial_at_every_guard(tmp_path, ids):
    """json.loads raises UnicodeDecodeError, ValueError or RecursionError on these, not
    JSONDecodeError: wrap_status_snapshot, prepare_wrap and wrap_started each raised it
    raw, while wrap_cancelled(expect_partial=True) already called the state partial."""
    from anneal_memory import WrapInProgressError, prepare_wrap

    with Store(tmp_path / "m.db") as store:
        e = store.record("first " + "x" * 90, "observation")
        store.wrap_started(token="a" * 32, episode_ids=[e.id])
        store._conn.execute("UPDATE metadata SET value=? WHERE key='wrap_episode_ids'", (ids,))
        store._conn.commit()
        store.record("second " + "x" * 90, "observation")
        assert store.wrap_status_snapshot().partial_error is not None
        with pytest.raises(WrapInProgressError) as lib:
            prepare_wrap(store)
        with pytest.raises(WrapInProgressError) as low:
            store.wrap_started(token="1" * 32, episode_ids=[])
        assert lib.value.held == low.value.held == "partial"
        assert store.wrap_cancelled(expect_partial=True).partial_state
        assert prepare_wrap(store)["status"] == "ready"


@pytest.mark.parametrize("bad", [b"\xff\xfe not utf8", b"1" * 5000, b"[" * 200_000])
def test_the_same_unreadable_json_elsewhere_is_handled_as_malformed_json_is(tmp_path, capsys, bad):
    """One such metadata value made every read of its episode raise raw; a spores file
    holding one raised past SporeError."""
    from anneal_memory.spores import SporeError, SporeStore

    with Store(tmp_path / "m.db") as store:
        e = store.record("kept " + "x" * 90, "observation", metadata={"a": 1})
        store._conn.execute("UPDATE episodes SET metadata=? WHERE id=?", (bad, e.id))
        store._conn.commit()
        assert [x.id for x in store.recall().episodes] == [e.id]
    assert "corrupt metadata JSON" in capsys.readouterr().err
    path = tmp_path / "spores.json"
    path.write_bytes(bad)
    with pytest.raises(SporeError):
        SporeStore(path)._load()


@pytest.mark.parametrize("raiser", ["prepare_wrap", "wrap_started"])
def test_a_wrap_replaced_between_the_guards_reads_lends_it_no_kind(tmp_path, raiser):
    """The unlocked guards read started_at, then gated, then bound, each on its own. A
    peer that cancelled a bound wrap and opened a gated one between the gated and the
    bound read made the refusal a plain wrap's, with its token recipe, though neither
    wrap was plain. The reads now share one snapshot: the refusal is the bound wrap's."""
    from anneal_memory import WrapInProgressError, prepare_wrap

    db = tmp_path / "m.db"
    peer = Store(db)
    e = peer.record("first " + "x" * 90, "observation")
    peer.wrap_started(token="b" * 32, episode_ids=[e.id], token_bound=True)
    peer.record("second " + "x" * 90, "observation")
    store = Store(db)
    real, calls = store.wrap_bound_token, []
    fire_on = 2 if raiser == "prepare_wrap" else 1  # prepare_wrap's first read observes

    def replaced_meanwhile():
        calls.append(1)
        if len(calls) == fire_on:
            peer.wrap_cancelled(expect_token="b" * 32)
            peer.wrap_started(token="c" * 32, episode_ids=[e.id], gated_session_id="holder")
        return real()

    store.wrap_bound_token = replaced_meanwhile
    with pytest.raises(WrapInProgressError) as exc:
        if raiser == "prepare_wrap":
            prepare_wrap(store)
        else:
            store.wrap_started(token="1" * 32, episode_ids=[])
    assert len(calls) >= fire_on  # the peer did act between the reads
    assert peer.wrap_gated_session() == "holder"
    assert exc.value.held == "bound", str(exc.value)
    assert "wrap-cancel --wrap-token" not in str(exc.value)
    peer.close()
    store.close()
