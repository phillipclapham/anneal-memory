"""anneal-memory#52: a refusal that tells the caller to cancel names the wrap's prepare
id, so the cancel it prints refuses a wrap that has replaced the one it describes.
Each test runs the printed command as printed (placeholders filled from what
the text says to take them from) and sees it end the wrap the refusal named."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys

import pytest

from anneal_memory import Store, prepare_wrap, sessions, validated_save_continuity
from anneal_memory.store import (
    IdempotencyConflictError,
    SaveAuthorityError,
    WrapInProgressError,
)


def _run(cmd: str) -> subprocess.CompletedProcess:
    argv = shlex.split(cmd)
    assert argv[0] == "anneal-memory"
    return subprocess.run([sys.executable, "-m", "anneal_memory", *argv[1:]],
                          capture_output=True, text=True, timeout=60)


def _commands(text: str, sub: str) -> list[str]:
    return [c for c in re.findall(r"`([^`]*)`", text) if sub in c]


def _status(db) -> dict:
    r = _run(f"anneal-memory --db {shlex.quote(str(db))} wrap-status --json")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _ends(store: Store, cmd: str, token: str, prepare_id: str) -> None:
    assert f"--prepare-id {prepare_id}" in cmd, cmd
    r = _run(cmd)
    assert r.returncode == 0, r.stderr + r.stdout
    assert token in r.stdout  # the receipt names the wrap it ended
    assert store.load_wrap_snapshot() is None


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "m.db", project_name="T")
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
    cmd = (cmd.replace("<this store>", shlex.quote(str(store.path)))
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
