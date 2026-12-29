"""Generation 3, design B3: idempotency keys bound to the whole request, and the
fenced consolidation lease (holder, epoch, expiry and identity version in one
predicate). The runs behind these tests are in
project_memory/seat_1023_28/b3_repro.txt.
"""

from __future__ import annotations

import json
import time
import warnings
from unittest import mock

import pytest

from anneal_memory import (
    IdempotencyConflictError,
    LeaseFencedError,
    SaveContinuityReplayResult,
    Store,
    prepare_wrap,
    validated_save_continuity,
)
from anneal_memory.types import EpisodeType

_TEXT = (
    "# T — Memory (v1)\n\n"
    "## State\nActive.\n\n"
    "## Patterns\nNone yet.\n\n"
    "## Decisions\nNone.\n\n"
    "## Context\nFirst session.\n"
)


def _count(store: Store, table: str) -> int:
    return store._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_t4_an_idempotency_key_reused_for_another_request_is_refused(tmp_path):
    s = Store(str(tmp_path / "idem.db"), project_name="T")
    first = s.record("idem one", EpisodeType.OBSERVATION, idempotency_key="req-1")
    # The lost-response retry: same key, same request, the same episode, no write.
    assert s.record("idem one", EpisodeType.OBSERVATION, idempotency_key="req-1").id == first.id
    with pytest.raises(IdempotencyConflictError):
        s.record("idem two", EpisodeType.OBSERVATION, idempotency_key="req-1")
    with pytest.raises(IdempotencyConflictError):  # an argument the old key compared not at all
        s.record("idem one", EpisodeType.OBSERVATION, metadata={"x": 1}, idempotency_key="req-1")
    assert _count(s, "episodes") == 1
    # B3 L3 r1 U3: ids derive from content and timestamp, so a deleted episode
    # recreated with another type reuses the id; the keyed retry is refused.
    # Pin the first two days independently of today and the local time zone.
    ts = "2001-10-23T01:00:00.000000Z"
    gone = s.record("aba", EpisodeType.OBSERVATION, timestamp=ts, idempotency_key="req-aba")
    s.delete(gone.id)
    assert s.record("aba", EpisodeType.DECISION, timestamp=ts).id == gone.id
    with pytest.raises(IdempotencyConflictError) as erased:
        s.record("aba", EpisodeType.OBSERVATION, timestamp=ts, idempotency_key="req-aba")
    assert erased.value.reason == "effect_erased"
    # B3 L3 r2 V2: set_trust after a keyed record is not an erasure; the retry
    # replays the same episode.
    later = "2001-10-25T01:00:00.000000Z"
    trusted = s.record("trust moves", EpisodeType.OBSERVATION, timestamp=later, idempotency_key="req-trust")
    s.set_trust(trusted.id, "external")
    assert s.record("trust moves", EpisodeType.OBSERVATION, timestamp=later,
                    idempotency_key="req-trust").id == trusted.id

    # The save: a keyed retry gets its result where an unkeyed one is a phantom
    # re-save, and the same key with other text changes nothing.
    p = prepare_wrap(s, idempotency_key="prep-1")
    assert "aba" in p["step"]["user"] and "trust moves" not in p["step"]["user"]
    assert prepare_wrap(s, idempotency_key="prep-1") == p  # rebuilt from the open snapshot
    # r1 T4: the key row keeps the wrap token, never the package's episode text.
    row = s._conn.execute("SELECT result_json FROM idempotency_keys WHERE key = 'prep-1'").fetchone()
    assert "idem one" not in row[0] and p["wrap_token"] in row[0]
    # r1 T3: a retry whose early read raced its first call is a replay at every
    # later wrap-in-progress check, prepare_wrap's own and wrap_started's.
    with mock.patch.object(Store, "_idempotency_replay", side_effect=[(False, None), (True, row[0])]):
        assert prepare_wrap(s, idempotency_key="prep-1")["wrap_token"] == p["wrap_token"]
    # prepare_wrap's own read (the first) sees no wrap; wrap_started's guards read for real.
    real_state, reads = Store._open_wrap_state, []

    def first_read_idle(self, *args):
        reads.append(1)
        return (None, None) if len(reads) == 1 else real_state(self, *args)

    with mock.patch.object(Store, "_idempotency_replay", return_value=(False, None)), \
            mock.patch.object(Store, "_open_wrap_state", first_read_idle):
        assert prepare_wrap(s, idempotency_key="prep-1")["wrap_token"] == p["wrap_token"]
    saved = validated_save_continuity(
        s, _TEXT, wrap_token=p["wrap_token"], idempotency_key="save-1")
    again = validated_save_continuity(
        s, _TEXT, wrap_token=p["wrap_token"], idempotency_key="save-1")
    assert again["wrap_id"] == saved["wrap_result"]["wrap_id"] and again["replayed"] is True
    # B3 L3 r2 V3: the replay is the allowlist, nothing more.
    assert set(again) == set(SaveContinuityReplayResult.__annotations__)
    with pytest.raises(IdempotencyConflictError):
        validated_save_continuity(
            s, _TEXT.replace("Active.", "Other."), wrap_token=p["wrap_token"],
            idempotency_key="save-1")
    assert (_count(s, "wraps"), _count(s, "identity_versions")) == (1, 1)
    assert s.load_continuity() == _TEXT.strip()
    with pytest.raises(IdempotencyConflictError) as closed:  # r1 T4: never a stale package
        prepare_wrap(s, idempotency_key="prep-1")
    assert closed.value.reason == "wrap_closed"
    # B3 L3 r1 U4: a replay that would rebuild another package is refused.
    s.record("idem three", EpisodeType.OBSERVATION)
    p2 = prepare_wrap(s, idempotency_key="prep-2")
    assert any(line.startswith("[relayed: external;") and "trust moves" in line
               for line in p2["step"]["user"].splitlines())
    s.save_continuity(_TEXT.replace("Active.", "Moved."))
    with pytest.raises(IdempotencyConflictError) as moved:
        prepare_wrap(s, idempotency_key="prep-2")
    assert moved.value.reason == "sources_moved"
    s.close()


def test_a_keyed_retry_whose_first_call_commits_inside_wrap_started_is_a_replay(tmp_path):
    """wrap_started's unlocked guard read the key, then the open wrap: a first call that
    committed between the two was refused to its own retry as a wrap in progress."""
    path = str(tmp_path / "idem.db")
    with Store(path, project_name="T") as peer, Store(path, project_name="T") as s:
        s.record("idem one", EpisodeType.OBSERVATION)
        real_key, seen, first = s._wrap_started_idempotency, [], []
        real_state = s._open_wrap_state

        def commit_first():
            if not first:
                first.append(prepare_wrap(peer, idempotency_key="prep-1"))

        def state(*args):  # the second read is wrap_started's unlocked guard
            got = real_state(*args)
            seen.append(args)
            if len(seen) == 2:
                commit_first()
            return got

        def key(idempotency):  # under the old order this read came first
            try:
                return real_key(idempotency)
            finally:
                commit_first()

        with mock.patch.object(s, "_open_wrap_state", state), \
                mock.patch.object(s, "_wrap_started_idempotency", key):
            again = prepare_wrap(s, idempotency_key="prep-1")
        assert again["wrap_token"] == first[0]["wrap_token"]


def test_t5_a_save_prepared_under_an_expired_lease_is_fenced(tmp_path):
    path = str(tmp_path / "lease.db")
    a = Store(path, project_name="T")
    b = Store(path, project_name="T")  # another process on the same store
    a.record("obs", EpisodeType.OBSERVATION)
    ga = a.lease_acquire("A", ttl_seconds=0.6)
    assert ga.epoch == 1 and ga.token not in repr(ga)
    with pytest.raises(LeaseFencedError) as tokenless:  # B3 L3 r1 U1
        prepare_wrap(b)
    assert tokenless.value.reason == "lease_held"
    pa = prepare_wrap(a, lease_token=ga.token)
    assert a.wrap_lease_fence() == {"holder": "A", "epoch": 1, "identity_version": None}

    def save(store, token, text=_TEXT, wrap=pa["wrap_token"]):
        return validated_save_continuity(
            store, text, wrap_token=wrap, lease_token=token)

    # r1 T1: with A's lease live, another writer presenting no token or the wrong
    # one cannot commit A's wrap (draft 1 checked it as the preparer and let B in).
    for token in (None, "0" * 32):
        with pytest.raises(LeaseFencedError) as fenced:
            save(b, token, text=_TEXT.replace("Active.", "B's text."))
        assert fenced.value.reason == "token_mismatch"
    with pytest.raises(LeaseFencedError):  # one holder name is not one tenure
        b.lease_acquire("A", ttl_seconds=60)
    # r1 T2: every identity commit on a leased store presents the token.
    with pytest.raises(LeaseFencedError) as raw:
        b.save_continuity(_TEXT.replace("Active.", "raw."))
    assert raw.value.reason == "lease_held"
    assert _count(a, "identity_versions") == 0
    time.sleep(0.7)

    # Expired with no one taking over: refused all the same (draft 2 checked the
    # epoch only, and let this commit).
    with pytest.raises(LeaseFencedError):
        save(a, ga.token)
    gb = b.lease_acquire("B", ttl_seconds=60)
    assert gb.epoch == 2
    with pytest.raises(LeaseFencedError):
        save(a, ga.token)
    with pytest.raises(LeaseFencedError):  # the wrap token is not ownership
        save(b, gb.token, text=_TEXT.replace("Active.", "B's text."))
    with pytest.raises(LeaseFencedError):
        validated_save_continuity(b, _TEXT, wrap_token=pa["wrap_token"])
    assert (_count(a, "wraps"), _count(a, "identity_versions")) == (0, 0)
    with pytest.raises(LeaseFencedError):
        a.lease_acquire("A", ttl_seconds=60)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Integration L3 I4: a leased wrap under a live lease is cancelled only
        # by a token that owns it (here the live holder's).
        with pytest.raises(LeaseFencedError) as uncancelled:
            b.wrap_cancelled(force=True)
        assert uncancelled.value.reason == "token_mismatch"
        b.wrap_cancelled(lease_token=gb.token)
    pb = prepare_wrap(b, lease_token=gb.token)
    assert save(b, gb.token, wrap=pb["wrap_token"])["wrap_result"]["wrap_id"] == 1
    assert (_count(a, "wraps"), _count(a, "identity_versions")) == (1, 1)
    # B3 L3 r1 U1: every save carries the identity version it was prepared on,
    # leased or not, so an unleased wrap never overwrites a later version.
    assert b.lease_release(gb.token)
    a.record("obs 2", EpisodeType.OBSERVATION)
    pu = prepare_wrap(a)
    b.save_continuity(_TEXT.replace("Active.", "C1 by B."))
    with pytest.raises(LeaseFencedError) as stale:
        save(a, None, text=_TEXT.replace("Active.", "A's text."), wrap=pu["wrap_token"])
    assert stale.value.reason == "version_moved"
    assert "C1 by B." in a.load_continuity() and _count(a, "identity_versions") == 2
    a.close()
    b.close()


def test_a_lease_record_a_3x_wrap_left_with_a_crystal_hash_is_ignored(tmp_path):
    s = Store(str(tmp_path / "lease3x.db"), project_name="T")
    s.record("obs", EpisodeType.OBSERVATION)
    g = s.lease_acquire("A", ttl_seconds=60)
    p = prepare_wrap(s, lease_token=g.token)
    row = s._conn.execute("SELECT value FROM metadata WHERE key = 'wrap_lease'").fetchone()
    fence = json.loads(row[0])
    assert "crystal_hash" not in fence  # 4.0 writes none
    fence["crystal_hash"] = "0" * 64  # what a wrap opened on 3.x carries
    s._conn.execute("UPDATE metadata SET value = ? WHERE key = 'wrap_lease'", (json.dumps(fence),))
    s._conn.commit()
    done = validated_save_continuity(
        s, _TEXT, wrap_token=p["wrap_token"], lease_token=g.token)
    assert done["wrap_result"]["wrap_id"] == 1
    s.close()
