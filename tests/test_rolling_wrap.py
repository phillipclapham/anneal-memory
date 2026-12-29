"""The 4.0 rolling wrap: the mechanisable part, and nothing more.

The model's side of a wrap (is the memory file any good) is read by a person, not
asserted here. These tests pin what code decides: which episodes make a step, what a
save refuses, that a save answers the step prepare opened, that every version is kept,
that an old store opens, and which MCP tools exist.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from datetime import timezone

import pytest

from anneal_memory import Store, register_writer_schema, rolling
from anneal_memory.continuity import _shell_arg, prepare_wrap, validated_save_continuity
from anneal_memory.integrity import TOOLS
from anneal_memory.server import Server


def _record_days(store: Store, days: list[str], per_day: int = 2) -> None:
    for d in days:
        for i in range(per_day):
            store.record(
                f"note {i} of {d}", "observation", timestamp=f"{d}T12:0{i}:00.000000Z"
            )


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "m.db", project_name="T")
    yield s
    s.close()


def test_the_prompt_is_the_measured_prompt():
    """The prompt text is the product: a change to it is a change to the method."""
    system, user = rolling.build_prompt("MEM", rolling.Step("2026-01-02", ["a"], "LOG", 0, 1))
    assert hashlib.sha256(system.encode()).hexdigest() == (
        "83f6a3fe3dde1e057a732b12412a71947c3cde30f52d811fa5dcfb3596821465"
    )
    assert hashlib.sha256(user.encode()).hexdigest() == (
        "af2b9b511e7e091a3506cf33a2f8c26e541f4adb53cfc6a90ce059580433806d"
    )
    assert user.endswith(
        "(The current memory file is 3 characters. Aim for about 20,000 characters; "
        "the hard limit is 26,000.)"
    )


def test_a_pruning_store_does_not_promise_recall_of_every_decision(tmp_path):
    with Store(tmp_path / "m.db", retention_days=30) as s:
        _record_days(s, ["2026-12-01"])
        system = prepare_wrap(s)["step"]["system"]
    assert rolling.RECALL_PROMISE not in system and rolling.PRUNING_PROMISE in system


def test_a_catch_up_is_one_step_per_day_never_one_merged_log(store):
    _record_days(store, ["2026-03-01", "2026-03-02", "2026-03-04"])
    seen = []
    for expect_after in (2, 1, 0):
        prep = prepare_wrap(store, tz="UTC")
        step = prep["step"]
        assert prep["status"] == "ready" and step["steps_remaining"] == expect_after
        seen.append(step["day"])
        # only this day's log is in the prompt, never an earlier or later one
        assert step["day"] in step["user"]
        # the log line is as the method was measured: (observation), never EpisodeType.OBSERVATION
        assert ") note 0 of" in step["user"] and "(observation) note 0 of" in step["user"]
        assert "EpisodeType" not in step["user"]
        others = [d for d in ("2026-03-01", "2026-03-02", "2026-03-04") if d != step["day"]]
        assert not any(f"note 0 of {d}" in step["user"] for d in others)
        validated_save_continuity(
            store, f"memory after {step['day']}", wrap_token=prep["wrap_token"]
        )
    assert seen == ["2026-03-01", "2026-03-02", "2026-03-04"]
    # the second step starts from the file the first one saved
    assert prepare_wrap(store, tz="UTC")["status"] == "empty"
    # a day is cut at the zone's midnight, and a long day is sliced
    rows = [("a", "2026-03-01T23:30:00Z", "observation", "x" * 50),
            ("b", "2026-03-02T00:30:00Z", "observation", "y" * 50)]
    assert [s.day for s in rolling.plan_steps(rows, tz=timezone.utc)] == ["2026-03-01", "2026-03-02"]
    assert [s.day for s in rolling.plan_steps(rows, tz=rolling.resolve_tz("Asia/Tokyo"))] == ["2026-03-02"]
    long_day = [(f"e{i}", f"2026-03-01T10:00:{i:02d}Z", "observation", "z" * 100) for i in range(5)]
    sliced = rolling.plan_steps(long_day, tz=timezone.utc, chunk_max=300)
    assert [len(s.episode_ids) for s in sliced] == [2, 2, 1] and sliced[0].chunks == 3


def test_a_save_refuses_empty_and_over_the_limit_and_keeps_the_step_open(store):
    _record_days(store, ["2026-03-01"])
    prep = prepare_wrap(store, tz="UTC", max_chars=1_000)
    token = prep["wrap_token"]
    for bad in ("", "   \n ", "x" * 1_001):
        with pytest.raises(ValueError):
            validated_save_continuity(store, bad, wrap_token=token, max_chars=1_000)
    # nothing was written and the step is still open: the retry lands
    assert store.get_wrap_history() == []
    out = validated_save_continuity(store, "y" * 1_000, wrap_token=token, max_chars=1_000)
    # the stored file is exactly the checked text, so "at most 1,000" is true of it
    assert out["chars"] == 1_000
    assert store.load_continuity() == "y" * 1_000
    with pytest.raises(ValueError, match="at least 1000"):
        prepare_wrap(store, max_chars=10)


def test_a_save_must_answer_the_step_prepare_opened(store):
    _record_days(store, ["2026-03-01", "2026-03-02"])
    with pytest.raises(ValueError, match="No wrap in progress"):
        validated_save_continuity(store, "memory")
    prep = prepare_wrap(store, tz="UTC")
    with pytest.raises(ValueError, match="mismatch"):
        validated_save_continuity(store, "memory", wrap_token="0" * 32)
    validated_save_continuity(store, "memory one", wrap_token=prep["wrap_token"])
    # the token is spent: the same reply cannot be saved twice
    with pytest.raises(ValueError, match="No wrap in progress"):
        validated_save_continuity(store, "memory one", wrap_token=prep["wrap_token"])
    # only the step's own episodes were wrapped; the next day is still owed
    assert store.count_episodes_since_wrap() == 2


def test_every_version_is_kept_and_a_dropped_fact_is_recoverable(store):
    _record_days(store, ["2026-03-01", "2026-03-02"])
    texts = ["fact A and fact B", "fact B only"]
    for text in texts:
        prep = prepare_wrap(store, tz="UTC")
        validated_save_continuity(store, text, wrap_token=prep["wrap_token"])
    rows = sqlite3.connect(store.path).execute(
        "SELECT text FROM identity_versions WHERE source = 'wrap' ORDER BY version"
    ).fetchall()
    assert [r[0].strip() for r in rows] == texts
    assert len(store.get_wrap_history()) == 2
    assert store.load_continuity().strip() == "fact B only"


def test_an_old_store_opens_and_its_file_seeds_the_first_rolling_wrap(tmp_path):
    db = tmp_path / "old.db"
    old = Store(db, project_name="T")
    old.record("before the upgrade", "observation", timestamp="2026-03-01T12:00:00.000000Z")
    old.save_continuity("# T — Memory (v1)\n\n## Patterns\nsome_pattern | 3x\n")
    old.close()
    conn = sqlite3.connect(db)
    register_writer_schema(conn)
    conn.execute(
        "INSERT INTO pattern_history (pattern_name, max_level_reached, last_seen_at) "
        "VALUES ('some_pattern', 3, '2026-03-01')"
    )
    conn.commit()
    conn.close()
    store = Store(db, project_name="T")
    try:
        prep = prepare_wrap(store, tz="UTC")
        assert "some_pattern | 3x" in prep["step"]["user"]  # the old file is the seed
        validated_save_continuity(store, "rolled", wrap_token=prep["wrap_token"])
    finally:
        store.close()
    # no table was dropped and no row lost
    kept = sqlite3.connect(db).execute("SELECT pattern_name FROM pattern_history").fetchall()
    assert kept == [("some_pattern",)]


def test_the_mcp_tools_are_capture_recall_read_wrap_and_prospective_memory(store):
    names = {t["name"] for t in TOOLS}
    assert {"record", "recall", "read_continuity", "prepare_wrap", "save_continuity",
            "wrap_cancel", "status"} <= names
    assert not {n for n in names if n.startswith("crystal")}
    server = Server(store)
    listed = {t["name"] for t in server._handle_tools_list({})["tools"]}
    assert listed == names
    _record_days(store, ["2026-03-01"])
    prep = server._handle_tools_call({"name": "prepare_wrap", "arguments": {"tz": "UTC"}})
    text = prep["content"][0]["text"]
    token = text.split("Wrap token: ")[1].split()[0]
    assert "=== SYSTEM ===" in text and not prep.get("isError")
    saved = server._handle_tools_call(
        {"name": "save_continuity", "arguments": {"text": "remembered", "wrap_token": token}})
    assert not saved.get("isError")
    read = server._handle_tools_call({"name": "read_continuity", "arguments": {}})
    assert "remembered" in read["content"][0]["text"]
    json.dumps(TOOLS)  # the manifest stays serialisable


def test_a_wrap_left_open_by_3x_with_its_old_keys_cancels_and_a_new_prepare_opens(store):
    """3.x wrote ``wrap_section_schema`` and ``wrap_derive_roots`` with an open wrap; 4.0
    never writes them, but a cancel must still clear them so the wrap does not stick."""
    _record_days(store, ["2026-03-01"])
    assert prepare_wrap(store, tz="UTC")["status"] == "ready"
    for key, value in (("wrap_section_schema", '[{"heading": "State", "role": "live-state"}]'),
                       ("wrap_derive_roots", '{"a": "b"}')):
        store._conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)", (key, value))
    store._conn.commit()
    store.wrap_cancelled()
    for key in ("wrap_section_schema", "wrap_derive_roots", "wrap_started_at", "wrap_token"):
        assert store._get_metadata(key) in ("", None), key
    assert prepare_wrap(store, tz="UTC")["status"] == "ready"


def _cli(db, *args):
    return subprocess.run(
        [sys.executable, "-m", "anneal_memory.cli", "--db", str(db), *args],
        capture_output=True, text=True,
    )


def test_a_memory_file_that_mentions_the_placeholders_is_not_rewritten():
    """The prompt is filled in one pass: a memory file that contains the text
    ``{day}`` or ``{episodes}`` reaches the model as written."""
    memory = "The template uses {episodes} and {day} and {current_memory} placeholders."
    system, user = rolling.build_prompt(memory, rolling.Step("2026-01-02", ["a"], "LOG LINE", 0, 1))
    assert memory in user
    assert user.count("LOG LINE") == 1 and "## WORK LOG FOR 2026-01-02:\nLOG LINE\n" in user


def test_a_save_needs_the_steps_token_on_every_path(store, tmp_path):
    _record_days(store, ["2026-03-01"])
    prep = prepare_wrap(store, tz="UTC")
    with pytest.raises(ValueError, match="pass the wrap_token that prepare_wrap returned"):
        validated_save_continuity(store, "a stale reply")
    assert store.status().wrap_in_progress and store.get_wrap_history() == []
    # MCP: required in the schema, and refused when missing
    save_tool = next(t for t in TOOLS if t["name"] == "save_continuity")
    assert "wrap_token" in save_tool["inputSchema"]["required"]
    refused = Server(store)._handle_tools_call(
        {"name": "save_continuity", "arguments": {"text": "a stale reply"}})
    assert refused.get("isError") and "wrap_token" in refused["content"][0]["text"]
    assert store.status().wrap_in_progress
    # CLI: refused before the store is opened
    reply = tmp_path / "reply.md"
    reply.write_text("a stale reply", encoding="utf-8")
    r = _cli(store.path, "save-continuity", str(reply))
    assert r.returncode == 1 and "--wrap-token is required" in r.stderr and "Traceback" not in r.stderr
    assert store.status().wrap_in_progress
    validated_save_continuity(store, "the real reply", wrap_token=prep["wrap_token"])


def test_the_cap_is_bound_to_the_step(store):
    _record_days(store, ["2026-03-01", "2026-03-02", "2026-03-03"])
    prep = prepare_wrap(store, tz="UTC", max_chars=1_000)
    token = prep["wrap_token"]
    assert store.wrap_max_chars() == 1_000
    # a bare save enforces the cap the prompt stated, not the default
    with pytest.raises(ValueError, match="over the 1,000 limit"):
        validated_save_continuity(store, "z" * 1_500, wrap_token=token)
    # an explicit cap must equal the step's, and the refusal names both
    with pytest.raises(ValueError, match=r"1,500.*1,000"):
        validated_save_continuity(store, "z" * 10, wrap_token=token, max_chars=1_500)
    validated_save_continuity(store, "z" * 1_000, wrap_token=token, max_chars=1_000)
    assert store.wrap_max_chars() is None  # cleared with the wrap
    # a higher cap on prepare is honoured by the bare save
    prep = prepare_wrap(store, tz="UTC", max_chars=40_000)
    out = validated_save_continuity(store, "y" * 30_000, wrap_token=prep["wrap_token"])
    assert out["chars"] == 30_000
    # the next prompt's size line is the stored file's size, exactly
    nxt = prepare_wrap(store, tz="UTC")
    assert "The current memory file is 30,000 characters" in nxt["step"]["user"]
    # a wrap opened before the key existed falls back to the default
    store._conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES ('wrap_max_chars', '')")
    store._conn.commit()
    assert store.wrap_max_chars() is None
    with pytest.raises(ValueError, match="over the 26,000 limit"):
        validated_save_continuity(store, "w" * 26_001, wrap_token=nxt["wrap_token"])
    validated_save_continuity(store, "w" * 26_000, wrap_token=nxt["wrap_token"])


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs time.tzset (POSIX)")
def test_the_default_zone_is_asked_per_instant_so_a_dst_change_is_honoured(monkeypatch):
    monkeypatch.setenv("TZ", "EST5EDT,M3.2.0,M11.1.0")  # a POSIX rule: no zone database needed
    time.tzset()
    try:
        zone = rolling.resolve_tz(None)
        assert zone is None  # the machine's zone, never one offset fixed at call time
        # 04:30Z is 00:30 in summer (EDT) and 23:30 the day before in winter (EST)
        assert rolling.episode_day("2026-07-01T04:30:00Z", zone) == "2026-07-01"
        assert rolling.episode_day("2026-01-01T04:30:00Z", zone) == "2025-12-31"
        rows = [("a", "2026-07-01T04:30:00Z", "observation", "x"),
                ("b", "2026-01-01T04:30:00Z", "observation", "y")]
        assert [st.day for st in rolling.plan_steps(rows, tz=zone)] == ["2025-12-31", "2026-07-01"]
    finally:
        monkeypatch.undo()
        time.tzset()


def test_an_unreadable_timestamp_never_blocks_a_wrap(store):
    rows = [
        ("a", "yesterday", "observation", "no date at all"),
        ("b", "2026-03-01 garbage", "observation", "a date prefix"),
        ("c", "2026-03-01T10:00:00+05:00", "observation", "05:00Z"),
        ("d", "2026-03-01T06:00:00Z", "observation", "06:00Z"),
    ]
    steps = {st.day: st for st in rolling.plan_steps(rows, tz=timezone.utc)}
    assert set(steps) == {"0000-00-00", "2026-03-01"}
    assert steps["0000-00-00"].episode_ids == ["a"] and steps["0000-00-00"].unreadable == 1
    # within a day: by the parsed instant (05:00Z before 06:00Z, though the text says otherwise),
    # and the line whose time cannot be read goes last
    assert steps["2026-03-01"].episode_ids == ["c", "d", "b"]
    assert steps["2026-03-01"].unreadable == 1
    # through prepare: it opens, and the message names the count
    # record refuses such a timestamp now (F24); a row an earlier version stored stays
    odd = store.record("odd one", "observation")
    store._conn.execute("UPDATE episodes SET timestamp = 'yesterday' WHERE id = ?", (odd.id,))
    store._conn.commit()
    prep = prepare_wrap(store, tz="UTC")
    assert prep["status"] == "ready" and prep["step"]["day"] == "0000-00-00"
    assert "1 episode(s) have a timestamp that could not be read" in prep["message"]
    validated_save_continuity(store, "kept", wrap_token=prep["wrap_token"])


def test_utc_needs_no_zone_database_and_a_missing_zone_names_tzdata():
    assert rolling.resolve_tz("UTC") is timezone.utc and rolling.resolve_tz("utc") is timezone.utc
    with pytest.raises(ValueError, match="tzdata"):
        rolling.resolve_tz("Not/AZone")


def test_diff_shows_a_wrap_against_the_version_just_before_it(tmp_path):
    db = tmp_path / "d.db"
    s = Store(db, project_name="T")
    s.save_continuity("seed line one\nseed line two\n")  # the file a 3.x store holds
    s.record("work", "observation", timestamp="2026-03-01T12:00:00.000000Z")
    prep = prepare_wrap(s, tz="UTC")
    validated_save_continuity(s, "new memory", wrap_token=prep["wrap_token"])
    assert s.wrap_identity_before_texts([1]) == {1: "seed line one\nseed line two\n"}
    s.close()
    out = _cli(db, "diff", "--json")
    assert out.returncode == 0, out.stderr
    wrap = json.loads(out.stdout)["wraps"][-1]
    # The unlabelled seed adds a notice and a blank separator before the prose.
    assert (wrap["lines_added"], wrap["lines_removed"]) == (3, 2)
    assert "+[anneal: UNVERIFIED REWRITE | rewrite history includes: unknown |" in wrap["text_diff"]
    assert "-seed line one" in wrap["text_diff"] and "+new memory" in wrap["text_diff"]
    zero = _cli(db, "diff", "--wraps", "0")
    assert zero.returncode == 1 and "at least 1" in zero.stderr


def test_a_fenced_save_or_cancel_says_what_to_do_and_prints_no_traceback(store, tmp_path):
    _record_days(store, ["2026-03-01"])
    prep = prepare_wrap(store, tz="UTC")
    token = prep["wrap_token"]
    store.save_continuity("a hand edit while the step ran")  # another identity version
    with pytest.raises(Exception) as fenced:
        validated_save_continuity(store, "the reply", wrap_token=token)
    assert type(fenced.value).__name__ == "LeaseFencedError"
    reply = tmp_path / "reply.md"
    reply.write_text("the reply", encoding="utf-8")
    r = _cli(store.path, "save-continuity", str(reply), "--wrap-token", token)
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert "Nothing was written" in r.stderr and f"wrap-cancel --wrap-token {token}" in r.stderr
    mcp = Server(store)._tool_save_continuity({"text": "the reply", "wrap_token": token})
    assert mcp.get("isError") and f"wrap_cancel with wrap_token {token}" in mcp["content"][0]["text"]
    # the advice works: cancel, then prepare again
    assert _cli(store.path, "wrap-cancel", "--wrap-token", token).returncode == 0
    assert prepare_wrap(store, tz="UTC")["status"] == "ready"


def test_a_cancel_under_a_live_lease_is_a_clean_refusal_not_a_traceback(store):
    _record_days(store, ["2026-03-01"])
    grant = store.lease_acquire("holder", 300)
    prepare_wrap(store, tz="UTC", lease_token=grant.token)
    r = _cli(store.path, "wrap-cancel")
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert "lease" in r.stderr and "Nothing was changed" in r.stderr
    mcp = Server(store)._tool_wrap_cancel({})
    assert mcp.get("isError") and "lease" in mcp["content"][0]["text"]
    assert "wrap_cancelled(lease_token=...)" in r.stderr
    # A cancel that named its wrap, or partial state only, keeps that condition in the
    # library call: the lease token alone ends any wrap of the lease, a replacement too.
    token = store.load_wrap_snapshot()["token"]
    for flags, args, named in (
        (["--wrap-token", token], {"wrap_token": token}, f"expect_token='{token}', "),
        (["--partial"], {"partial": True}, "expect_partial=True, "),
    ):
        if "partial" in args:
            store._conn.execute("UPDATE metadata SET value='' WHERE key='wrap_episode_ids'")
            store._conn.commit()
        for said in (_cli(store.path, "wrap-cancel", *flags).stderr,
                     Server(store)._tool_wrap_cancel(args)["content"][0]["text"]):
            assert f"Store.wrap_cancelled({named}lease_token=...)" in said, said
    # the library path with the token works
    assert store.wrap_cancelled(expect_partial=True, lease_token=grant.token).partial_state


def test_the_declared_result_keys_exist_in_a_real_result(store):
    from anneal_memory.types import PrepareWrapResult, SaveContinuityResult, WrapStepDict

    _record_days(store, ["2026-03-01"])
    prep = prepare_wrap(store, tz="UTC")
    assert set(prep) == set(PrepareWrapResult.__annotations__)
    assert set(prep["step"]) == set(WrapStepDict.__annotations__)
    saved = validated_save_continuity(store, "kept", wrap_token=prep["wrap_token"])
    assert set(saved) == set(SaveContinuityResult.__annotations__)


def test_a_batch_holds_the_write_lock_from_its_first_statement(store):
    """``validated_save_continuity`` reads the idempotency key inside ``_batch``; that is
    safe only because the batch opens ``BEGIN IMMEDIATE``, not at its first write."""
    with store._batch():
        other = sqlite3.connect(store.path, timeout=0)
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("BEGIN IMMEDIATE")
        finally:
            other.close()


def test_the_prepare_text_puts_the_operator_note_before_the_system_marker(store):
    _record_days(store, ["2026-03-01"])
    text = Server(store)._tool_prepare_wrap({"tz": "UTC"})["content"][0]["text"]
    note, marker, prompt = text.partition("=== SYSTEM ===")
    assert marker and "Wrap token:" in note and "run only that" in note
    assert "Wrap token:" not in prompt and "run only that" not in prompt


# -- L3 r1 fixes -----------------------------------------------------------------------


def test_a_keyed_save_replay_carries_the_pending_count_it_has_now(store):
    _record_days(store, ["2026-03-01", "2026-03-02"], per_day=1)
    prep = prepare_wrap(store, tz="UTC")
    first = validated_save_continuity(
        store, "day one", wrap_token=prep["wrap_token"], idempotency_key="save-day-1")
    assert first["pending_count"] == 1
    again = validated_save_continuity(
        store, "day one", wrap_token=prep["wrap_token"], idempotency_key="save-day-1")
    assert again["replayed"] is True and again["pending_count"] == 1


def test_a_keyed_save_replay_survives_a_failed_count_and_reports_a_day_owed(store, monkeypatch):
    from anneal_memory import StoreError

    _record_days(store, ["2026-03-01"], per_day=1)
    prep = prepare_wrap(store, tz="UTC")
    validated_save_continuity(
        store, "day one", wrap_token=prep["wrap_token"], idempotency_key="save-1")

    def broken():
        raise StoreError("read failed", operation="count_episodes_since_wrap", path="x")

    monkeypatch.setattr(store, "count_episodes_since_wrap", broken)
    again = validated_save_continuity(
        store, "day one", wrap_token=prep["wrap_token"], idempotency_key="save-1")
    assert again["replayed"] is True and again["pending_count"] == 1


def test_a_first_save_whose_count_fails_reports_a_day_owed_not_zero(store, monkeypatch):
    from anneal_memory import StoreError

    _record_days(store, ["2026-03-01", "2026-03-02"], per_day=1)
    prep = prepare_wrap(store, tz="UTC")

    def broken():
        raise StoreError("read failed", operation="count_episodes_since_wrap", path="x")

    monkeypatch.setattr(store, "count_episodes_since_wrap", broken)
    saved = validated_save_continuity(store, "day one", wrap_token=prep["wrap_token"])
    assert saved["pending_count"] == 1


def test_every_retired_migration_name_is_a_real_manifest_feature():
    from anneal_memory.migration import MIGRATION_MANIFEST, RETIRING_FEATURES

    features = {e["feature"] for e in MIGRATION_MANIFEST}
    for retirer, names in RETIRING_FEATURES.items():
        assert retirer in features
        assert names <= features, sorted(names - features)


def test_a_replayed_prepare_meets_the_baton_gate_again(store):
    from anneal_memory import sessions
    _record_days(store, ["2026-03-01"])
    path = store.continuity_path
    sessions.register_session(path, "s1")
    sessions.claim_baton(path, "s1")
    first = prepare_wrap(store, tz="UTC", session_id="s1", idempotency_key="prep-1")
    assert first["status"] == "ready"
    sessions.register_session(path, "s2")
    sessions.claim_baton(path, "s2", take=True)
    again = prepare_wrap(store, tz="UTC", session_id="s1", idempotency_key="prep-1")
    assert again["status"] == "downgraded" and again["step"] is None
    assert again["wrap_token"] is None


def test_tz_must_be_a_name_or_a_tzinfo_and_one_zone_is_one_request(store):
    with pytest.raises(TypeError, match="tz"):
        rolling.resolve_tz(5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="tz"):
        prepare_wrap(store, tz=5)  # type: ignore[arg-type]
    _record_days(store, ["2026-03-01"])
    first = prepare_wrap(store, tz="utc", idempotency_key="prep-tz")
    again = prepare_wrap(store, tz="UTC", idempotency_key="prep-tz")
    assert again["wrap_token"] == first["wrap_token"]


def test_a_replayed_prepare_refuses_a_step_whose_episode_is_gone(store):
    from anneal_memory.store import IdempotencyConflictError
    _record_days(store, ["2026-03-01"])
    first = prepare_wrap(store, tz="UTC", idempotency_key="prep-gone")
    assert first["status"] == "ready"
    frozen = store.load_wrap_snapshot()["episode_ids"]
    assert store.delete(frozen[0]) is True
    with pytest.raises(IdempotencyConflictError, match="episodes changed") as err:
        prepare_wrap(store, tz="UTC", idempotency_key="prep-gone")
    assert err.value.reason == "sources_moved"


def test_a_store_pruned_by_another_process_does_not_promise_recall(tmp_path):
    with Store(tmp_path / "m.db") as s:
        _record_days(s, ["2026-01-01"])
        assert s.prune(older_than_days=30) == 2
    with Store(tmp_path / "m.db") as s:
        _record_days(s, ["2026-12-01"])
        system = prepare_wrap(s)["step"]["system"]
    assert rolling.RECALL_PROMISE not in system and rolling.PRUNING_PROMISE in system


def test_a_keyed_prepare_retry_after_a_prune_returns_no_other_prompt(store):
    from anneal_memory.store import IdempotencyConflictError
    _record_days(store, ["2026-01-01"])
    old = prepare_wrap(store, tz="UTC")
    validated_save_continuity(store, "memory", wrap_token=old["wrap_token"])
    _record_days(store, ["2099-01-01"])
    first = prepare_wrap(store, tz="UTC", idempotency_key="prep-prune")
    assert rolling.RECALL_PROMISE in first["step"]["system"]
    assert store.prune(older_than_days=30) == 2  # wrapped episodes, not the step's
    with pytest.raises(IdempotencyConflictError) as err:
        prepare_wrap(store, tz="UTC", idempotency_key="prep-prune")
    assert err.value.reason == "sources_moved"


def test_a_token_mismatch_does_not_send_the_caller_to_prepare_over_an_open_wrap(store):
    from anneal_memory import WrapInProgressError
    _record_days(store, ["2026-03-01"])
    first = prepare_wrap(store, tz="UTC")
    store.wrap_cancelled(expect_token=first["wrap_token"])
    prepare_wrap(store, tz="UTC")  # the wrap open now is a different one
    with pytest.raises(ValueError, match="mismatch") as err:
        validated_save_continuity(store, "memory", wrap_token=first["wrap_token"])
    assert "Re-run prepare_wrap" not in str(err.value)
    _assert_names_the_store_and_the_token(store, str(err.value))
    assert "packaged with that prompt" in str(err.value)  # the reply may be right
    with pytest.raises(WrapInProgressError):
        prepare_wrap(store, tz="UTC")


def _assert_names_the_store_and_the_token(store, text):
    # codex 1211 #2: a bare wrap-cancel run after a check can end whatever replaced the
    # wrap checked; the cancel offered names the store and that wrap's token.
    assert "(wrap-cancel, or MCP wrap_cancel;" not in text
    assert (f"anneal-memory --db {_shell_arg(str(store.path.resolve()))} wrap-cancel "
            "--wrap-token <that wrap's token>") in text


def test_the_recovery_commands_name_a_relatively_opened_store_absolutely(tmp_path, monkeypatch):
    # codex 1211e MED: a store opened as "memory.db" printed `--db memory.db`, which run
    # from another project acts on that project's memory.db.
    monkeypatch.chdir(tmp_path)
    with Store("memory.db", project_name="T") as s:
        _record_days(s, ["2026-03-01"])
        prepare_wrap(s, tz="UTC")
        with pytest.raises(ValueError, match="mismatch") as err:
            validated_save_continuity(s, "memory", wrap_token="0" * 32)
    assert "--db memory.db" not in str(err.value)
    assert f"--db {_shell_arg(str(tmp_path.resolve() / 'memory.db'))} wrap-status" in str(err.value)


def test_a_save_raced_by_a_prepare_again_does_not_send_the_caller_to_prepare(store, tmp_path):
    # The cancel and prepare again land after the save's unlocked read and before its
    # batch, so the refusal is the in-batch "now names a different wrap" one.
    from anneal_memory import WrapInProgressError
    _record_days(store, ["2026-03-01"])
    first = prepare_wrap(store, tz="UTC")
    batch = store._batch

    def racing_batch(*a, **k):
        with Store(tmp_path / "m.db", project_name="T") as other:
            other.wrap_cancelled(expect_token=first["wrap_token"])
            prepare_wrap(other, tz="UTC")
        store._batch = batch
        return batch(*a, **k)

    store._batch = racing_batch
    with pytest.raises(ValueError, match="now names a different wrap") as err:
        validated_save_continuity(store, "memory", wrap_token=first["wrap_token"])
    assert "Re-run prepare_wrap" not in str(err.value)
    assert "discard this reply" in str(err.value)
    _assert_names_the_store_and_the_token(store, str(err.value))
    with pytest.raises(WrapInProgressError):
        prepare_wrap(store, tz="UTC")


def _keyed_retry_reason(store, key, **kw):
    from anneal_memory.store import IdempotencyConflictError
    try:
        prepare_wrap(store, idempotency_key=key, **kw)
    except IdempotencyConflictError as exc:
        return exc.reason
    return "replayed"


def test_a_key_row_from_before_the_fingerprint_version_refuses_its_retry(tmp_path):
    # codex 1211 #3: 4.0.6 prepared on a retention_days=30 store (the pruning sentence);
    # the retry on a default store matched its fingerprint and returned the recall
    # promise. A row without the version cannot say which sentence it returned.
    db = tmp_path / "m.db"
    with Store(db, project_name="T", retention_days=30) as s:
        _record_days(s, ["2099-01-01"])
        first = prepare_wrap(s, tz="UTC", idempotency_key="legacy")
        assert rolling.PRUNING_PROMISE in first["step"]["system"]
        ids = s.load_wrap_snapshot()["episode_ids"]
        legacy = hashlib.sha256(json.dumps({  # the 4.0.6 fingerprint and row
            "episode_ids": sorted(ids),
            "memory_sha256": hashlib.sha256(b"").hexdigest(),
            "max_chars": rolling.DEFAULT_MAX_CHARS,
        }, sort_keys=True).encode("utf-8")).hexdigest()
        s._conn.execute(
            "UPDATE idempotency_keys SET result_json = ? WHERE key = ?",
            (json.dumps({"wrap_token": first["wrap_token"], "package_sha256": legacy,
                         "chunk": 0, "chunks": 1}), "legacy"))
        s._conn.commit()
    with Store(db, project_name="T") as s:
        assert _keyed_retry_reason(s, "legacy", tz="UTC") == "sources_moved"
        assert s.load_wrap_snapshot()["token"] == first["wrap_token"]  # still open


def test_a_legacy_key_refusal_does_not_send_the_caller_to_save_from_its_first_prompt(store):
    # codex 1211e HIGH: a 4.0.6 writer reopened a wrap under the legacy key's token; the
    # refusal said "Save it from the first prompt", and that save marked an episode the
    # first prompt never showed as handled. A token cannot prove which prepare is open.
    from anneal_memory.store import IdempotencyConflictError
    _record_days(store, ["2026-03-01"])
    first = prepare_wrap(store, tz="UTC", idempotency_key="legacy")
    store._conn.execute(
        "UPDATE idempotency_keys SET result_json = ? WHERE key = ?",
        (json.dumps({"wrap_token": first["wrap_token"], "package_sha256": "0" * 64,
                     "chunk": 0, "chunks": 1}), "legacy"))
    store._conn.commit()
    with pytest.raises(IdempotencyConflictError) as err:
        prepare_wrap(store, tz="UTC", idempotency_key="legacy")
    text = str(err.value)
    assert "Save it from the first prompt" not in text
    assert "Do not save from the first prompt" in text
    db = _shell_arg(str(store.path.resolve()))
    assert f"anneal-memory --db {db} wrap-status" in text
    assert (f"anneal-memory --db {db} wrap-cancel --wrap-token <that wrap's token> "
            "--prepare-id <its prepare id>") in text


def test_a_keyed_retry_replays_only_the_day_and_text_it_first_returned(tmp_path, monkeypatch):
    # codex 1211 #4: the default zone moved (00:30Z is Dec 10 in UTC, Dec 9 in New
    # York), and a frozen episode gained the team import's stale mark; both replayed
    # the changed prompt under the first call's token.
    if not hasattr(time, "tzset"):
        pytest.skip("needs time.tzset")
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    try:
        with Store(tmp_path / "a.db", project_name="T") as s:
            s.record("late", "observation", timestamp="2026-12-10T00:30:00.000000Z")
            assert prepare_wrap(s, idempotency_key="tz")["step"]["day"] == "2026-12-10"
            assert _keyed_retry_reason(s, "tz") == "replayed"
            monkeypatch.setenv("TZ", "EST5EDT,M3.2.0,M11.1.0")
            time.tzset()
            assert _keyed_retry_reason(s, "tz") == "sources_moved"
    finally:
        monkeypatch.undo()
        time.tzset()
    with Store(tmp_path / "b.db", project_name="T") as s:
        ep = s.record("ledger entry", "observation", timestamp="2026-12-10T12:00:00.000000Z")
        prepare_wrap(s, tz="UTC", idempotency_key="mark")
        assert _keyed_retry_reason(s, "mark", tz="UTC") == "replayed"
        with s._batch():  # the update a team snapshot import makes to a stale twin
            s._flag_stale_twin({"ep": ep.id})
        assert _keyed_retry_reason(s, "mark", tz="UTC") == "sources_moved"


def test_a_memory_save_during_the_save_is_version_moved_not_a_different_wrap(store, tmp_path):
    # codex 1211 #5: only the memory version moved during the save, and the first
    # refusal said the token "now names a different wrap" (wait for that wrap's reply),
    # while the same wrap was still open; a second save then got version_moved.
    from anneal_memory import LeaseFencedError
    _record_days(store, ["2026-03-01"])
    tok = prepare_wrap(store, tz="UTC")["wrap_token"]
    batch = store._batch

    def racing_batch(*a, **k):
        with Store(tmp_path / "m.db", project_name="T") as other:
            other.save_continuity("a memory file written during the save")
        store._batch = batch
        return batch(*a, **k)

    store._batch = racing_batch
    for _ in range(2):  # the save that was raced, then one started after the write
        with pytest.raises(LeaseFencedError) as err:
            validated_save_continuity(store, "memory", wrap_token=tok)
        assert err.value.reason == "version_moved"
    assert store.load_wrap_snapshot()["token"] == tok
    store.wrap_cancelled(expect_token=tok)  # the advice the refusal gives
    again = prepare_wrap(store, tz="UTC")
    assert validated_save_continuity(store, "memory", wrap_token=again["wrap_token"])[
        "episodes_compressed"] == 2


def test_a_metadata_only_version_is_not_described_as_the_memory_file_moving(store):
    # codex 1211e LOW: save_meta writes an identity version with the same text, and the
    # save's version_moved refusal said the memory file was no longer the current one.
    _record_days(store, ["2026-03-01"])
    first = prepare_wrap(store, tz="UTC")["wrap_token"]
    validated_save_continuity(store, "memory", wrap_token=first)
    _record_days(store, ["2026-03-02"])
    tok = prepare_wrap(store, tz="UTC")["wrap_token"]
    text = store.load_continuity()
    store.save_meta({"note": "x"})
    assert store.load_continuity() == text
    out = Server(store)._tool_save_continuity({"text": "memory", "wrap_token": tok})
    said = out["content"][0]["text"]
    assert out["isError"] and "another identity version was written" in said, said
    assert "the memory file it answers is no longer the current one" not in said
    assert "or of its metadata alone with the text unchanged" in said


def test_a_printed_db_path_is_quoted_for_the_shell_it_prints_on(monkeypatch):
    # PR #7 Windows CI: shlex.quote printed 'C:\...\m.db', and cmd.exe/PowerShell copy
    # the single quotes into the path. On Windows the path is double-quoted, and only
    # when it needs quoting.
    import os
    plain = r"C:\Users\runneradmin\AppData\Local\Temp\pytest-0\m.db"
    spaced = r"C:\Users\Jo Smith\memory.db"
    monkeypatch.setattr(os, "name", "nt")
    assert _shell_arg(plain) == plain
    assert f"--db {_shell_arg(plain)} wrap-status" == rf"--db {plain} wrap-status"
    assert _shell_arg(spaced) == '"' + spaced + '"'
    for bare in (r"C:\R&D\m.db", r"C:\a(1)\m.db"):  # no space: list2cmdline leaves it bare
        assert _shell_arg(bare) == '"' + bare + '"'
    assert _shell_arg(r"C:\R&D team\m.db") == r'"C:\R&D team\m.db"'  # quoted once
    monkeypatch.setattr(os, "name", "posix")
    assert _shell_arg(plain) == "'" + plain + "'"
    assert _shell_arg("/tmp/x/memory.db") == "/tmp/x/memory.db"


def test_a_fenced_save_on_the_cli_names_the_store_in_its_cancel(store, tmp_path):
    # Day-close review 1212: lease_refusal_text printed a bare `anneal-memory
    # wrap-cancel`, which acts on $ANNEAL_MEMORY_DB or the default store, not the one
    # the refused `save-continuity --db X` used.
    _record_days(store, ["2026-03-01"])
    token = prepare_wrap(store, tz="UTC")["wrap_token"]
    store.save_continuity("a hand edit while the step ran")  # version_moved
    reply = tmp_path / "reply.md"
    reply.write_text("the reply", encoding="utf-8")
    r = _cli(store.path, "save-continuity", str(reply), "--wrap-token", token)
    assert r.returncode == 1, r.stderr
    db = _shell_arg(str(store.path.resolve()))
    assert f"anneal-memory --db {db} wrap-cancel --wrap-token {token}" in r.stderr, r.stderr
