"""The prepare id (anneal-memory#47): ``prepare_wrap`` returns an id new for every wrap,
whatever its token, and a save given it refuses a reply to any other wrap.

The stale reply it closes: wrap A is prepared under a caller's token, cancelled, and wrap B
is prepared under the SAME token by a process before 4.0.7 (it records no token it used,
so it does not refuse the reuse). A's reply then matches B by token. The other party here
is a real second process playing that older writer: it cancels, prepares again under the
same token, and leaves the ``wrap_prepare_id`` key alone, as a binary that predates the key
does.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from anneal_memory import Store, rolling, sessions
from anneal_memory.continuity import (
    _shell_arg,
    format_wrap_package_text,
    prepare_wrap,
    validated_save_continuity,
)
from anneal_memory.server import Server
from anneal_memory.store import IdempotencyConflictError, SaveAuthorityError

TOKEN = "ab" * 16

# An older writer (before 4.0.7, so before 4.2.0 too) in its own process: it cancels the
# wrap, a second episode arrives, and it prepares again under the same token. Such a process
# neither reads nor writes the used-token rows or wrap_prepare_id: this code refuses a used
# token, so the rows are set aside for the prepare and put back.
_OLDER_WRITER = r"""
import sys
from anneal_memory import Store
db, token = sys.argv[1], sys.argv[2]
s = Store(db, project_name="T")
left = s._get_metadata("wrap_prepare_id") or ""
s.wrap_cancelled(expect_token=token)
s.record("a second note", "observation", timestamp="2026-03-01T13:00:00.000000Z")
used = [tuple(r) for r in s._conn.execute(
    "SELECT key, value FROM metadata WHERE key LIKE 'wrap_token_used:%'")]
s._conn.execute("DELETE FROM metadata WHERE key LIKE 'wrap_token_used:%'")
s._conn.commit()
ids = [e.id for e in s.episodes_since_wrap()]
s.wrap_started(token=token, episode_ids=ids, token_bound=True)
s._conn.execute(
    "INSERT OR REPLACE INTO metadata (key, value) VALUES ('wrap_prepare_id', ?)", (left,))
s._conn.executemany("INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)", used)
s._conn.commit()
s.close()
print(len(ids))
"""


def _older_writer_prepares_again(db, token: str = TOKEN) -> None:
    r = subprocess.run([sys.executable, "-c", _OLDER_WRITER, str(db), token],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "2"  # wrap B froze both episodes


def _cli(db, *args):
    return subprocess.run(
        [sys.executable, "-m", "anneal_memory.cli", "--db", str(db), *args],
        capture_output=True, text=True, timeout=60,
    )


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "m.db", project_name="T")
    s.record("a note", "observation", timestamp="2026-03-01T12:00:00.000000Z")
    yield s
    s.close()


def _assert_b_open_and_nothing_written(store: Store, token: str = TOKEN) -> None:
    snap = store.load_wrap_snapshot()
    assert snap is not None and snap["token"] == token and len(snap["episode_ids"]) == 2
    assert store.last_wrap_id() == 0 and store.get_wrap_history() == []
    assert store.load_continuity() in (None, "")


def test_prepare_returns_a_new_id_for_every_wrap_and_the_package_says_to_send_it(store):
    first = prepare_wrap(store, tz="UTC")
    assert first["status"] == "ready" and len(first["prepare_id"] or "") == 32
    text = format_wrap_package_text(first)
    assert f"Prepare id: {first['prepare_id']}" in text
    assert "--prepare-id" in text and "prepare_id" in text
    store.wrap_cancelled(expect_token=first["wrap_token"])
    second = prepare_wrap(store, tz="UTC")
    assert second["prepare_id"] != first["prepare_id"]
    assert store._wrap_prepare_id() == second["prepare_id"]
    store.wrap_cancelled(expect_token=second["wrap_token"])
    assert store._wrap_prepare_id() is None
    assert prepare_wrap(store, tz="UTC", wrap_token=None)["status"] == "ready"


def test_the_old_call_without_the_id_still_saves(store):
    prep = prepare_wrap(store, tz="UTC")
    out = validated_save_continuity(store, "memory", wrap_token=prep["wrap_token"])
    assert out["episodes_compressed"] == 1 and store.load_continuity() == "memory"


def test_the_save_with_the_id_saves_the_open_wrap(store):
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    out = validated_save_continuity(
        store, "memory", wrap_token=TOKEN, prepare_id=prep["prepare_id"])
    assert out["episodes_compressed"] == 1 and store.load_continuity() == "memory"


def test_library_a_stale_reply_with_its_id_is_refused_and_nothing_is_written(store):
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    _older_writer_prepares_again(store.path)
    with pytest.raises(ValueError, match="prepare_id '.{8}…' is not the open wrap's"):
        validated_save_continuity(
            store, "a reply to wrap A", wrap_token=TOKEN, prepare_id=prep["prepare_id"])
    _assert_b_open_and_nothing_written(store)


def test_without_the_id_the_stale_reply_still_saves_the_named_limit(store):
    """The limit the CHANGELOG states: a caller on the 4.x call (no prepare_id) is not
    protected from an older process reusing its token. Pinned so the text stays true."""
    prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    _older_writer_prepares_again(store.path)
    out = validated_save_continuity(store, "a reply to wrap A", wrap_token=TOKEN)
    assert out["episodes_compressed"] == 2


def test_a_wrap_an_older_process_opened_has_no_id_and_a_save_naming_one_is_refused(store):
    store.wrap_started(token=TOKEN, episode_ids=[e.id for e in store.episodes_since_wrap()])
    assert store._wrap_prepare_id() is None
    with pytest.raises(ValueError, match="is not the open wrap's"):
        validated_save_continuity(store, "memory", wrap_token=TOKEN, prepare_id="0" * 32)
    validated_save_continuity(store, "memory", wrap_token=TOKEN)


def test_cli_a_stale_reply_with_its_id_is_refused_and_nothing_is_written(store, tmp_path):
    r = _cli(store.path, "prepare-wrap", "--tz", "UTC", "--json")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    token, pid = out["wrap_token"], out["prepare_id"]
    assert len(pid) == 32
    plain = format_wrap_package_text(out)
    assert f"Prepare id: {pid}" in plain
    # The CLI minted the token; the older writer reuses that one.
    _older_writer_prepares_again(store.path, token)
    reply = tmp_path / "reply.md"
    reply.write_text("a reply to wrap A", encoding="utf-8")
    r = _cli(store.path, "save-continuity", str(reply),
             "--wrap-token", token, "--prepare-id", pid)
    assert r.returncode == 1 and "is not the open wrap's" in r.stderr
    assert "Traceback" not in r.stderr
    _assert_b_open_and_nothing_written(store, token)
    r = _cli(store.path, "save-continuity", str(reply),
             "--wrap-token", token, "--prepare-id", "nothex")
    assert r.returncode == 1 and "--prepare-id must be 32" in r.stderr


def test_mcp_a_stale_reply_with_its_id_is_refused_and_nothing_is_written(store):
    server = Server(store)
    prep = server._handle_tools_call({"name": "prepare_wrap", "arguments": {"tz": "UTC"}})
    text = prep["content"][0]["text"]
    token = text.split("Wrap token: ")[1].split()[0]
    pid = text.split("Prepare id: ")[1].split()[0]
    _older_writer_prepares_again(store.path, token)
    refused = server._handle_tools_call({"name": "save_continuity", "arguments": {
        "text": "a reply to wrap A", "wrap_token": token, "prepare_id": pid}})
    assert refused.get("isError")
    assert "is not the open wrap's" in refused["content"][0]["text"]
    _assert_b_open_and_nothing_written(store, token)
    bad = server._handle_tools_call({"name": "save_continuity", "arguments": {
        "text": "x", "wrap_token": token, "prepare_id": 7}})
    assert bad.get("isError") and "prepare_id must be" in bad["content"][0]["text"]


def test_two_processes_a_cancel_and_prepare_again_during_the_save_is_refused(
    store, monkeypatch,
):
    """The older writer's process cancels and prepares again under the same token while
    the save is between its unlocked read and its write batch: refused under the lock,
    nothing written, wrap B left open."""
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    real = rolling.check_reply
    state = {"raced": False}

    def race_after_the_check(text, limit):
        body = real(text, limit)
        if not state["raced"]:
            state["raced"] = True
            _older_writer_prepares_again(store.path)
        return body

    monkeypatch.setattr(rolling, "check_reply", race_after_the_check)
    with pytest.raises(ValueError, match="now names a different wrap"):
        validated_save_continuity(
            store, "a reply to wrap A", wrap_token=TOKEN, prepare_id=prep["prepare_id"])
    assert state["raced"]
    _assert_b_open_and_nothing_written(store)


def test_a_wrap_prepared_again_in_the_same_clock_tick_during_the_save_is_refused(
    store, monkeypatch,
):
    """Token, episodes, limit and start time all equal: only the prepare id tells the wrap
    opened during the save from the one it checked, and it is compared under the lock."""
    monkeypatch.setattr("anneal_memory.store._now_utc", lambda: "2026-03-02T00:00:00.000000Z")
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    before = store.load_wrap_snapshot()
    real = rolling.check_reply

    def race_after_the_check(text, limit):
        with Store(store.path, project_name="T") as peer:
            peer.wrap_cancelled(expect_token=TOKEN)
            peer._conn.execute("DELETE FROM metadata WHERE key LIKE 'wrap_token_used:%'")
            peer._conn.commit()
            assert prepare_wrap(peer, tz="UTC", wrap_token=TOKEN)["status"] == "ready"
        return real(text, limit)

    monkeypatch.setattr(rolling, "check_reply", race_after_the_check)
    with pytest.raises(ValueError, match="now names a different wrap"):
        validated_save_continuity(
            store, "a reply to wrap A", wrap_token=TOKEN, prepare_id=prep["prepare_id"])
    assert store.load_wrap_snapshot() == before and store.last_wrap_id() == 0


def test_a_keyed_retry_returns_the_same_id_and_refuses_a_wrap_prepared_again(store):
    first = prepare_wrap(store, tz="UTC", wrap_token=TOKEN, idempotency_key="k-1")
    again = prepare_wrap(store, tz="UTC", wrap_token=TOKEN, idempotency_key="k-1")
    assert again["prepare_id"] == first["prepare_id"] and again["step"] == first["step"]
    _older_writer_prepares_again(store.path)
    with pytest.raises(IdempotencyConflictError) as exc:
        prepare_wrap(store, tz="UTC", wrap_token=TOKEN, idempotency_key="k-1")
    assert exc.value.reason == "wrap_closed"


def test_an_unreadable_or_stale_record_names_no_wrap(store):
    prep = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    for value in ("{not json", json.dumps([1]), json.dumps({
            "id": prep["prepare_id"], "token": TOKEN, "started_at": "2000-01-01T00:00:00Z"})):
        store._conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES ('wrap_prepare_id', ?)",
            (value,))
        store._conn.commit()
        assert store._wrap_prepare_id() is None


# -- day review 1215: the paths that acted on a wrap without its id --------------------


def _retry_refusal(store, key):
    with pytest.raises(IdempotencyConflictError) as err:
        prepare_wrap(store, tz="UTC", wrap_token=TOKEN, idempotency_key=key)
    assert err.value.reason == "sources_moved"
    return str(err.value)


def test_a_retry_of_a_key_without_an_id_does_not_send_the_caller_to_save(store, tmp_path):
    # A key written by 4.0.7 to 4.1.0 has a fingerprint and no prepare id. "Save it from
    # the first prompt" then kept A's reply against B, whose second episode it never saw.
    prepare_wrap(store, tz="UTC", wrap_token=TOKEN, idempotency_key="k")
    row = json.loads(store._conn.execute(
        "SELECT result_json FROM idempotency_keys WHERE key = 'k'").fetchone()[0])
    del row["prepare_id"]
    store._conn.execute("UPDATE idempotency_keys SET result_json = ?", (json.dumps(row),))
    store._conn.commit()
    _older_writer_prepares_again(tmp_path / "m.db")
    text = _retry_refusal(store, "k")
    assert "Do not save from the first prompt" in text
    assert "--prepare-id <its prepare id>" in text


def test_a_retry_of_a_key_whose_id_is_the_open_wraps_may_save_its_first_reply(store):
    first = prepare_wrap(store, tz="UTC", wrap_token=TOKEN, idempotency_key="k")
    store._conn.execute("UPDATE episodes SET content = 'changed'")
    store._conn.commit()
    text = _retry_refusal(store, "k")
    assert "Save the reply to the first prompt with its own token and prepare id" in text
    assert "--prepare-id <its prepare id>" in text
    done = validated_save_continuity(store, "memory", wrap_token=TOKEN, prepare_id=first["prepare_id"])
    assert done["episodes_compressed"] == 1


def test_a_retry_after_a_frozen_episode_is_deleted_names_the_cancel_by_id(store):
    prepare_wrap(store, tz="UTC", wrap_token=TOKEN, idempotency_key="k")
    store.record("stays", "observation", timestamp="2026-03-02T12:00:00.000000Z")
    store.delete(store.load_wrap_snapshot()["episode_ids"][0])
    text = _retry_refusal(store, "k")
    assert "deleted or pruned" in text and "--prepare-id <its prepare id>" in text


def test_the_empty_window_cleanup_leaves_a_wrap_prepared_again_under_its_token(
        store, tmp_path, monkeypatch):
    # The cleanup cancelled by the token alone: B, prepared under A's token after this
    # call read an empty window, was ended by it.
    prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    for e in store.episodes_since_wrap():
        store.delete(e.id)
    real = store.wrap_cancelled

    def raced(**kw):
        monkeypatch.setattr(store, "wrap_cancelled", real)
        with Store(tmp_path / "m.db", project_name="T") as other:
            other.record("a note", "observation", timestamp="2026-03-01T12:00:00.000000Z")
        _older_writer_prepares_again(tmp_path / "m.db")
        return real(**kw)

    monkeypatch.setattr(store, "wrap_cancelled", raced)
    result = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    assert result["status"] == "downgraded" and "replaced" in result["message"]
    _assert_b_open_and_nothing_written(store)


def test_a_stale_save_is_told_it_is_stale_before_whose_gate_holds_the_open_wrap(store):
    # The gate refusal offered a cancel of the open wrap to the caller whose own wrap was gone.
    first = prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    store._conn.execute("UPDATE metadata SET value = 'bob' WHERE key = 'wrap_gated_session'")
    store._conn.execute("UPDATE metadata SET value = '' WHERE key = 'wrap_prepare_id'")
    store._conn.commit()
    with pytest.raises(ValueError, match="is not the open wrap's") as err:
        validated_save_continuity(store, "memory", wrap_token=TOKEN, prepare_id=first["prepare_id"])
    assert "bob" not in str(err.value)


def test_a_keyed_save_retry_that_loses_the_race_returns_the_committed_save(
        store, tmp_path, monkeypatch):
    first = prepare_wrap(store, tz="UTC")
    kw = dict(wrap_token=first["wrap_token"], prepare_id=first["prepare_id"], idempotency_key="s")
    real = store._idempotency_replay

    def raced(*a):
        monkeypatch.setattr(store, "_idempotency_replay", real)
        seen = real(*a)
        with Store(tmp_path / "m.db", project_name="T") as other:
            validated_save_continuity(other, "memory", **kw)
        return seen

    monkeypatch.setattr(store, "_idempotency_replay", raced)
    assert validated_save_continuity(store, "memory", **kw)["replayed"] is True
    assert len(store.get_wrap_history()) == 1


def test_wrap_status_prints_a_save_a_gated_wrap_accepts(store, tmp_path):
    store.wrap_started(token=TOKEN, episode_ids=[e.id for e in store.episodes_since_wrap()],
                       gated_session_id="seat a", prepare_id="cd" * 16)
    out = _cli(tmp_path / "m.db", "wrap-status").stdout
    line = next(x for x in out.splitlines() if "complete:" in x)
    assert f"--session-id {_shell_arg('seat a')}" in line and f"--prepare-id {'cd' * 16}" in line


def test_a_stale_token_and_id_are_told_they_are_stale_before_the_gate_speaks(store):
    prepare_wrap(store, tz="UTC", wrap_token=TOKEN)
    store._conn.execute("UPDATE metadata SET value = 'bob' WHERE key = 'wrap_gated_session'")
    store._conn.commit()
    with pytest.raises(ValueError, match="wrap_token mismatch") as err:
        validated_save_continuity(store, "memory", wrap_token="ef" * 16, prepare_id="ef" * 16)
    assert "bob" not in str(err.value)


def test_a_keyed_save_retry_keeps_its_limit_when_the_first_call_commits_after_its_read(
        store, tmp_path, monkeypatch):
    # The limit was read after the wrap: the first call's commit cleared it, and the
    # retry refused its own max_chars over a committed save.
    first = prepare_wrap(store, tz="UTC", max_chars=12000)
    kw = dict(wrap_token=first["wrap_token"], prepare_id=first["prepare_id"],
              idempotency_key="s", max_chars=12000)
    import anneal_memory.continuity as continuity
    real = continuity._check_save_authority

    def raced(*a):
        monkeypatch.setattr(continuity, "_check_save_authority", real)
        with Store(tmp_path / "m.db", project_name="T") as other:
            validated_save_continuity(other, "memory", **kw)
        return real(*a)

    monkeypatch.setattr(continuity, "_check_save_authority", raced)
    assert validated_save_continuity(store, "memory", **kw)["replayed"] is True
    assert len(store.get_wrap_history()) == 1


def test_a_keyed_save_retry_returns_the_committed_save_when_the_baton_passed_on(
        store, tmp_path, monkeypatch):
    # The first call commits after the retry read the open wrap, and another session then
    # takes the baton: the retry was told "Nothing was written".
    import anneal_memory.continuity as continuity
    sessions.claim_baton(store.continuity_path, "a")
    first = prepare_wrap(store, tz="UTC", session_id="a")
    kw = dict(wrap_token=first["wrap_token"], prepare_id=first["prepare_id"],
              idempotency_key="s", session_id="a")
    real = continuity._check_save_authority

    def raced(*a):
        monkeypatch.setattr(continuity, "_check_save_authority", real)
        with Store(tmp_path / "m.db", project_name="T") as other:
            validated_save_continuity(other, "memory", **kw)
        sessions.claim_baton(store.continuity_path, "b", take=True)
        return real(*a)

    monkeypatch.setattr(continuity, "_check_save_authority", raced)
    assert validated_save_continuity(store, "memory", **kw)["replayed"] is True
    assert len(store.get_wrap_history()) == 1
    store.record("later", "observation", timestamp="2026-03-02T12:00:00.000000Z")
    prepared = prepare_wrap(store, tz="UTC", session_id="b")
    with pytest.raises(SaveAuthorityError):  # another key has committed nothing
        validated_save_continuity(store, "memory", session_id="a", idempotency_key="other",
                                  wrap_token=prepared["wrap_token"])
