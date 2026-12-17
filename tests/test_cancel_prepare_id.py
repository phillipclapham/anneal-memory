"""A cancel that names the prepare id (anneal-memory#49): ``wrap_cancelled(prepare_id=...)``,
``wrap-cancel --prepare-id`` and MCP ``wrap_cancel`` with ``prepare_id`` end a wrap only
if it is the one that prepare returned, and wrap-status shows the open wrap's id.

The wrap the token alone cannot tell apart: wrap A is prepared under a caller's token,
then a process before 4.0.7 cancels it and prepares B under the SAME token. A's caller,
cancelling "its" wrap by token, ended B. The older writer is the real second process of
``tests/test_prepare_id.py``.
"""

from __future__ import annotations

import copy
import json
import pickle
import shlex
from contextlib import contextmanager

import pytest

from anneal_memory import Store
from anneal_memory.continuity import prepare_wrap
from anneal_memory.server import Server
from anneal_memory.store import WrapOwnershipError
from tests.test_prepare_id import TOKEN, _cli, _older_writer_prepares_again


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "m.db", project_name="T")
    s.record("a note", "observation", timestamp="2026-03-01T12:00:00.000000Z")
    yield s
    s.close()


def _assert_b_open(store: Store, token: str = TOKEN) -> None:
    snap = store.load_wrap_snapshot()
    assert snap is not None and snap["token"] == token and len(snap["episode_ids"]) == 2


def test_library_a_stale_cancel_with_its_id_is_refused_and_nothing_changes(store):
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    _older_writer_prepares_again(store.path)
    with pytest.raises(WrapOwnershipError) as exc:
        store.wrap_cancelled(expect_token=TOKEN, prepare_id=prep["prepare_id"])
    err = exc.value
    assert err.actual == err.expected == TOKEN
    assert err.prepare_id == prep["prepare_id"] and err.actual_prepare_id is None
    text = str(err)
    assert "has no prepare id" in text and "Nothing was changed" in text
    assert "treat your cancel as already done" in text
    assert f"wrap_cancelled(expect_token={TOKEN!r})" in text  # B has no id to name
    assert str(pickle.loads(pickle.dumps(err))) == text
    _assert_b_open(store)


def test_library_the_open_wraps_own_id_ends_it(store):
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    receipt = store.wrap_cancelled(expect_token=TOKEN, prepare_id=prep["prepare_id"])
    assert receipt.token == TOKEN and store.load_wrap_snapshot() is None


def test_the_old_call_is_unchanged_and_still_ends_the_wrap_prepared_again(store):
    """The limit the CHANGELOG states: without the id (or with None) the cancel checks
    the token alone, as in 4.x, and ends B. Pinned so the text stays true."""
    prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    _older_writer_prepares_again(store.path)
    receipt = store.wrap_cancelled(expect_token=TOKEN, prepare_id=None)
    assert receipt.token == TOKEN and len(receipt.episode_ids or []) == 2
    assert store.load_wrap_snapshot() is None
    prepare_wrap(store, tz="UTC")
    assert store.wrap_cancelled().token  # and the bare cancel still ends whatever is open


def test_a_prepare_id_needs_the_token_and_must_be_a_str(store):
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    with pytest.raises(ValueError, match="prepare_id needs expect_token"):
        store.wrap_cancelled(prepare_id=prep["prepare_id"])
    with pytest.raises(ValueError, match="prepare_id must be None or a non-empty str"):
        store.wrap_cancelled(expect_token=TOKEN, prepare_id="")
    assert store._wrap_prepare_id() == prep["prepare_id"]


def test_a_refusal_for_another_token_offers_the_open_wraps_id(store):
    prep = prepare_wrap(store, tz="UTC")  # a minted token: the refusal offers a recipe
    token = prep["wrap_token"]
    with pytest.raises(WrapOwnershipError) as exc:
        store.wrap_cancelled(expect_token="cd" * 16)
    assert exc.value.actual_prepare_id == prep["prepare_id"]
    assert (f"wrap_cancelled(expect_token={token!r}, prepare_id={prep['prepare_id']!r})"
            in str(exc.value))


def test_cli_a_stale_cancel_with_its_id_is_refused_and_nothing_changes(store):
    r = _cli(store.path, "prepare-wrap", "--tz", "UTC", "--json")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    token, pid = out["wrap_token"], out["prepare_id"]
    _older_writer_prepares_again(store.path, token)
    r = _cli(store.path, "wrap-cancel", "--wrap-token", token, "--prepare-id", pid)
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert "is not that of the wrap open under that token: it has no prepare id" in r.stderr
    assert "treat your cancel as already done" in r.stderr
    assert "--prepare-id <that prepare id>" in r.stderr
    _assert_b_open(store, token)
    r = _cli(store.path, "wrap-cancel", "--wrap-token", token, "--prepare-id", "nothex")
    assert r.returncode == 1 and "--prepare-id must be 32" in r.stderr
    r = _cli(store.path, "wrap-cancel", "--prepare-id", pid)
    assert r.returncode == 1 and "--prepare-id needs --wrap-token" in r.stderr
    _assert_b_open(store, token)
    r = _cli(store.path, "wrap-cancel", "--wrap-token", token)  # the old call
    assert r.returncode == 0, r.stderr
    assert store.load_wrap_snapshot() is None


def test_mcp_a_stale_cancel_with_its_id_is_refused_and_nothing_changes(store):
    server = Server(store)
    prep = server._handle_tools_call({"name": "prepare_wrap", "arguments": {"tz": "UTC"}})
    text = prep["content"][0]["text"]
    token = text.split("Wrap token: ")[1].split()[0]
    pid = text.split("Prepare id: ")[1].split()[0]
    _older_writer_prepares_again(store.path, token)

    def cancel(**arguments):
        return server._handle_tools_call({"name": "wrap_cancel", "arguments": arguments})

    refused = cancel(wrap_token=token, prepare_id=pid)
    assert refused.get("isError")
    said = refused["content"][0]["text"]
    assert "is not that of the wrap open under that token: it has no prepare id" in said
    assert "treat your cancel as already done" in said
    _assert_b_open(store, token)
    bad = cancel(wrap_token=token, prepare_id=7)
    assert bad.get("isError") and "prepare_id must be the 32-char" in bad["content"][0]["text"]
    alone = cancel(prepare_id=pid)
    assert alone.get("isError") and "prepare_id needs wrap_token" in alone["content"][0]["text"]
    _assert_b_open(store, token)
    done = cancel(wrap_token=token, prepare_id=None)  # null: the old call
    assert not done.get("isError"), done
    assert store.load_wrap_snapshot() is None


def _peer_acts_as_the_cancel_takes_the_lock(store, monkeypatch, peer):
    """Run ``peer`` once, just before wrap_cancelled opens its write transaction: after
    the argument checks, before the compare."""
    real = store._db_boundary
    state = {"raced": False}

    @contextmanager
    def boundary(operation):
        if operation == "wrap_cancelled" and not state["raced"]:
            state["raced"] = True
            peer()
        with real(operation):
            yield

    monkeypatch.setattr(store, "_db_boundary", boundary)
    return state


def test_two_processes_a_cancel_and_prepare_again_during_the_cancel_is_refused(
    store, monkeypatch,
):
    """The older writer's process cancels and prepares again under the same token while
    the cancel is on its way to the lock: compared under the lock, refused, B open."""
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    state = _peer_acts_as_the_cancel_takes_the_lock(
        store, monkeypatch, lambda: _older_writer_prepares_again(store.path))
    with pytest.raises(WrapOwnershipError) as exc:
        store.wrap_cancelled(expect_token=TOKEN, prepare_id=prep["prepare_id"])
    assert state["raced"] and exc.value.actual == TOKEN
    _assert_b_open(store)


def test_a_wrap_prepared_again_in_the_same_clock_tick_during_the_cancel_is_refused(
    store, monkeypatch,
):
    """Token and start time equal: only the prepare id tells the wrap opened during the
    cancel from the one it names, and it is compared under the lock."""
    monkeypatch.setattr("anneal_memory.store._now_utc", lambda: "2026-03-02T00:00:00.000000Z")
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    started = store.get_wrap_started_at()
    peer_id = {}

    def peer():
        with Store(store.path, project_name="T") as other:
            other.wrap_cancelled(expect_token=TOKEN)
            other._conn.execute("DELETE FROM metadata WHERE key LIKE 'wrap_token_used:%'")
            other._conn.commit()
            again = prepare_wrap(other, tz="UTC", wrap_token=TOKEN)
            assert again["status"] == "ready"
            peer_id["id"] = again["prepare_id"]

    _peer_acts_as_the_cancel_takes_the_lock(store, monkeypatch, peer)
    with pytest.raises(WrapOwnershipError) as exc:
        store.wrap_cancelled(expect_token=TOKEN, prepare_id=prep["prepare_id"])
    assert exc.value.actual_prepare_id == peer_id["id"] != prep["prepare_id"]
    assert store.get_wrap_started_at() == started
    assert store._wrap_prepare_id() == peer_id["id"]


def test_status_shows_the_open_wraps_prepare_id(store, tmp_path):
    prep = prepare_wrap(store, tz="UTC")  # a minted token, so wrap-status prints abandon:
    pid, token = prep["prepare_id"], prep["wrap_token"]
    status = store.wrap_status_snapshot()
    assert status.prepare_id == pid
    started_at, snapshot, partial_error, gated, bound = status  # 4.1 code unpacks five
    assert snapshot["token"] == token and started_at == status.started_at
    assert copy.copy(status).prepare_id == pid
    r = _cli(store.path, "wrap-status", "--json")
    assert json.loads(r.stdout)["wrap_prepare_id"] == pid
    r = _cli(store.path, "wrap-status")
    assert f"  prepare id: {pid}" in r.stdout
    assert f"--wrap-token {token} --prepare-id {pid} <file>" in r.stdout
    server = Server(store)
    said = server._handle_tools_call({"name": "status", "arguments": {}})["content"][0]["text"]
    assert f"Prepare id: {pid}" in said
    # The printed abandon command, run as printed, ends this wrap and only this one.
    abandon = [ln for ln in r.stdout.splitlines() if ln.strip().startswith("abandon:")]
    argv = shlex.split(abandon[0].split("abandon:", 1)[1])
    assert argv[-2:] == ["--prepare-id", pid]
    done = _cli(store.path, *argv[3:])
    assert done.returncode == 0, done.stderr
    assert store.load_wrap_snapshot() is None
    assert json.loads(_cli(store.path, "wrap-status", "--json").stdout)["wrap_prepare_id"] is None


def test_the_snapshots_replace_and_repr_keep_the_prepare_id(store):
    # None means "no prepare id: cancel by the token alone", so a copy that lost
    # the id would send its reader to the unprotected cancel.
    pid = prepare_wrap(store, tz="UTC")["prepare_id"]
    status = store.wrap_status_snapshot()
    replaced = status._replace(bound_token=None)
    assert type(replaced) is type(status) and replaced.bound_token is None
    assert replaced.prepare_id == pid
    if hasattr(copy, "replace"):  # Python 3.13
        assert copy.replace(status, bound_token=None).prepare_id == pid
    assert repr(status).endswith(f", prepare_id={pid!r})")
    assert list(status._asdict()) == ["started_at", "snapshot", "partial_error",
                                      "gated_session", "bound_token"]
    assert pickle.loads(pickle.dumps(status)).prepare_id == pid


def test_status_says_plainly_when_the_open_wrap_has_no_prepare_id(store):
    prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    _older_writer_prepares_again(store.path)  # a process before 4.2.0 opened B
    assert store.wrap_status_snapshot().prepare_id is None
    r = _cli(store.path, "wrap-status", "--json")
    assert json.loads(r.stdout)["wrap_prepare_id"] is None
    r = _cli(store.path, "wrap-status")
    assert "prepare id: none (a process before 4.2.0 prepared it" in r.stdout
    assert "--prepare-id" not in r.stdout
    said = Server(store)._handle_tools_call(
        {"name": "status", "arguments": {}})["content"][0]["text"]
    assert "Prepare id: none (a process before 4.2.0 prepared this wrap" in said


def test_a_wrong_id_on_the_callers_own_open_wrap_is_not_called_already_done_outright(store):
    prep = prepare_wrap(store, tz="UTC")
    token = prep["wrap_token"]
    with pytest.raises(WrapOwnershipError) as exc:
        store.wrap_cancelled(expect_token=token, prepare_id=token)  # the token, twice
    r = _cli(store.path, "wrap-cancel", "--wrap-token", token, "--prepare-id", token)
    said = Server(store)._handle_tools_call({"name": "wrap_cancel", "arguments": {
        "wrap_token": token, "prepare_id": token}})["content"][0]["text"]
    for text in (str(exc.value), r.stderr, said):
        assert "came from one prepare" in text and "If not, cancel again with the id" in text
    assert store._wrap_prepare_id() == prep["prepare_id"]


def test_a_lease_refusal_keeps_the_prepare_id_in_the_retry_it_suggests(store, tmp_path):
    prep = prepare_wrap(store, tz="UTC")
    token, pid = prep["wrap_token"], prep["prepare_id"]
    store.save_continuity("a hand edit while the step ran")  # the save is fenced: version_moved
    reply = tmp_path / "reply.md"
    reply.write_text("the reply", encoding="utf-8")
    r = _cli(store.path, "save-continuity", str(reply), "--wrap-token", token, "--prepare-id", pid)
    assert r.returncode == 1
    assert f"wrap-cancel --wrap-token {token} --prepare-id {pid}`" in r.stderr, r.stderr
    said = Server(store)._handle_tools_call({"name": "save_continuity", "arguments": {
        "text": "the reply", "wrap_token": token, "prepare_id": pid}})["content"][0]["text"]
    assert f"wrap_cancel with wrap_token {token} and prepare_id {pid}," in said
    store.wrap_cancelled(expect_token=token, prepare_id=pid)

    grant = store.lease_acquire("A", ttl_seconds=600)
    prep = prepare_wrap(store, tz="UTC", lease_token=grant.token)
    token, pid = prep["wrap_token"], prep["prepare_id"]
    r = _cli(store.path, "wrap-cancel", "--wrap-token", token, "--prepare-id", pid)
    said = Server(store)._handle_tools_call({"name": "wrap_cancel", "arguments": {
        "wrap_token": token, "prepare_id": pid}})["content"][0]["text"]
    for text in (r.stderr, said):
        assert (f"wrap_cancelled(expect_token={token!r}, prepare_id={pid!r}, lease_token=...)"
                in text), text
    assert store._wrap_prepare_id() == pid


def test_mcp_status_reads_the_wrap_once_and_names_a_damaged_one(store, monkeypatch):
    server = Server(store)
    prepare_wrap(store, tz="UTC")

    def said():
        return server._handle_tools_call(
            {"name": "status", "arguments": {}})["content"][0]["text"]

    real = store.status

    def status_then_a_peer_cancels():
        out = real()
        store.wrap_cancelled()
        return out

    with monkeypatch.context() as m:
        m.setattr(store, "status", status_then_a_peer_cancels)
        text = said()
    assert "Wrap in progress" not in text and "Prepare id" not in text
    prepare_wrap(store, tz="UTC")
    store._conn.execute("UPDATE metadata SET value = '' WHERE key = 'wrap_token'")
    store._conn.commit()
    text = said()
    assert "Wrap in progress" in text and "partial: true clears it" in text
    assert "Prepare id" not in text


def test_wrap_status_prints_no_unprotected_command_for_an_id_the_cli_cannot_take(store):
    pid = "3f2504e0-4f89-41d3-9a0c-0305e82c3301"
    ids = [ep.id for ep in store.episodes_since_wrap()]
    store.wrap_started(token=TOKEN, episode_ids=ids, prepare_id=pid)
    r = _cli(store.path, "wrap-status")
    assert f"prepare id: {pid}" in r.stdout and "no command is printed" in r.stdout
    assert "--wrap-token" not in r.stdout


def test_a_refused_partial_cancel_carries_the_open_wraps_prepare_id(store):
    prep = prepare_wrap(store, tz="UTC")
    with pytest.raises(WrapOwnershipError) as exc:
        store.wrap_cancelled(expect_partial=True)
    assert exc.value.actual_prepare_id == prep["prepare_id"]
