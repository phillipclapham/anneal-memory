"""recall's since/until and record's timestamp are read as instants (F24): each is
put in the stored form (UTC, microseconds, Z) so the string comparison SQL makes
is the instant comparison. A date alone keeps its meaning (the start of that UTC
day); a value that does not parse raises ValueError. Stored rows are not
rewritten, and an export still re-imports without duplicates or new errors."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from anneal_memory import Store
from anneal_memory import store as store_mod
from anneal_memory.server import Server


@pytest.fixture
def store(tmp_path: Path):
    with Store(tmp_path / "memory.db") as s:
        s.record("before midnight", "observation", timestamp="2026-12-25T23:30:00.000000Z")
        s.record("half past", "observation", timestamp="2026-12-26T00:30:00.000000Z")
        s.record("on the hour", "observation", timestamp="2026-12-26T10:00:00.000000Z")
        yield s


def _got(result) -> list[str]:
    return sorted(e.content for e in result.episodes)


def test_an_until_with_an_offset_is_the_instant_it_names(store):
    # 20:00 at -05:00 is 01:00 UTC: both earlier episodes are before it.
    assert _got(store.recall(until="2026-12-25T20:00:00-05:00")) == [
        "before midnight", "half past"]


def test_a_since_with_an_offset_is_the_instant_it_names(store):
    assert _got(store.recall(since="2026-12-26T01:00:00+01:00")) == ["half past", "on the hour"]
    assert _got(store.recall(since="2026-12-25T20:00:00-05:00")) == ["on the hour"]


def test_a_whole_second_z_since_takes_the_episode_at_that_second(store):
    assert _got(store.recall(since="2026-12-26T10:00:00Z")) == ["on the hour"]
    assert _got(store.recall(until="2026-12-26T10:00:00Z", since="2026-12-26T00:30Z")) == [
        "half past", "on the hour"]


def test_a_time_with_no_zone_is_utc_as_before(store):
    assert _got(store.recall(since="2026-12-26T00:00:00")) == ["half past", "on the hour"]
    assert _got(store.recall(until="2026-12-26 00:30:00")) == ["before midnight", "half past"]


def test_a_date_alone_keeps_its_meaning(store):
    assert _got(store.recall(since="2026-12-26")) == ["half past", "on the hour"]
    assert _got(store.recall(until="2026-12-26")) == ["before midnight"]


@pytest.mark.parametrize("bad", ["yesterday", "2026-13-45", "26/12/2026", "now", 5])
def test_a_cutoff_that_does_not_parse_is_refused(store, bad):
    with pytest.raises(ValueError, match="since"):
        store.recall(since=bad)
    with pytest.raises(ValueError, match="until"):
        store.recall(until=bad)
    with pytest.raises(ValueError, match="until"):
        store.keyword_candidates(["half"], limit_per_keyword=5, until=bad)
    with pytest.raises(ValueError, match="until"):
        store.redirectable_ids(["x"], until=bad)


def test_the_mcp_recall_tool_answers_a_bad_cutoff_with_an_error(store):
    reply = Server(store)._handle_tools_call(
        {"name": "recall", "arguments": {"until": "yesterday"}})
    reply = reply.get("result", reply)
    assert reply["isError"] and "until" in reply["content"][0]["text"]


def test_keyword_candidates_take_the_instant(store):
    _eps, freq, corpus = store.keyword_candidates(
        ["half", "midnight"], limit_per_keyword=5, until="2026-12-25T20:00:00-05:00")
    assert freq == {"half": 1, "midnight": 1} and corpus == 2


def test_record_stores_an_offset_timestamp_in_utc(tmp_path: Path):
    with Store(tmp_path / "memory.db") as s:
        ep = s.record("x", "observation", timestamp="2026-12-25T20:00:00-05:00")
        assert ep.timestamp == "2026-12-26T01:00:00.000000Z"
        assert s.get(ep.id).timestamp == "2026-12-26T01:00:00.000000Z"
        assert s.record("d", "observation", timestamp="2026-12-25").timestamp == \
            "2026-12-25T00:00:00.000000Z"
        assert s.record("n", "observation", timestamp="2026-12-25T10:00").timestamp == \
            "2026-12-25T10:00:00.000000Z"
        before = s.recall().total_matching
        for bad in ("yesterday", "2026-12-25T25:00:00Z"):
            with pytest.raises(ValueError, match="timestamp"):
                s.record("y", "observation", timestamp=bad)
        assert s.recall().total_matching == before


def test_a_canonical_year_before_1000_keeps_four_digits():
    assert store_mod._canonical_utc("0999-01-01T00:00:00Z") == "0999-01-01T00:00:00.000000Z"


def _cli(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "anneal_memory.cli", *argv],
                          capture_output=True, text=True)


def test_an_export_with_old_offset_and_unparseable_timestamps_reimports_cleanly(tmp_path: Path):
    src = tmp_path / "src.db"
    with Store(src) as s:
        offset = s.record("offset row", "observation")
        junk = s.record("junk row", "observation")
        s.record("plain row", "observation", timestamp="2026-12-25T10:00:00.000000Z")
    # Rows an earlier version stored as given.
    conn = store_mod.connect(src)
    conn.execute("UPDATE episodes SET timestamp = '2026-12-25T20:00:00-05:00' WHERE id = ?",
                 (offset.id,))
    conn.execute("UPDATE episodes SET timestamp = 'yesterday' WHERE id = ?", (junk.id,))
    conn.commit()
    conn.close()
    export = tmp_path / "export.json"
    done = _cli("--db", str(src), "export", "--format", "json", "-o", str(export))
    assert done.returncode == 0, done.stderr
    assert {e["timestamp"] for e in json.loads(export.read_text())["episodes"]} >= {
        "2026-12-25T20:00:00-05:00", "yesterday"}

    # Into its own store: everything exists already.
    done = _cli("--db", str(src), "import", str(export))
    assert done.returncode == 0 and "0 imported, 3 skipped (already exist)" in done.stdout, done.stdout + done.stderr

    # Into a new store: imported, no errors; a second import skips all three.
    dst = tmp_path / "dst.db"
    Store(dst).close()
    done = _cli("--db", str(dst), "import", str(export))
    assert done.returncode == 0 and "3 imported, 0 skipped (already exist), 0 errors" in done.stdout, \
        done.stdout + done.stderr
    with Store(dst) as d:
        assert d.get(offset.id).timestamp == "2026-12-26T01:00:00.000000Z"
        assert d.get(junk.id).timestamp == "yesterday"
        d.delete(offset.id)
    done = _cli("--db", str(dst), "import", str(export))
    assert "1 imported, 2 skipped (already exist), 0 errors" in done.stdout, done.stdout + done.stderr
    done = _cli("--db", str(dst), "import", str(export))
    assert "0 imported, 3 skipped (already exist), 0 errors" in done.stdout, done.stdout + done.stderr
    with Store(dst) as d:
        assert d.recall(limit=10).total_matching == 3
        assert d.get(offset.id) is not None  # the delete's tombstone gave the id back


@pytest.mark.parametrize("old_form", ["{}Z", "{}.000Z", "{}+00:00"])
def test_rows_an_earlier_release_stored_in_another_form_keep_their_answers(old_form, tmp_path: Path):
    """An upgrade (codex, 12-26): releases before F24 kept the caller's own form, and as
    text "…00Z" sorts after the cutoff "…00.000000Z", so `until` at that instant served
    the replaced fact again."""
    with Store(tmp_path / "m.db") as s:
        paris = s.record("I live in Paris now", "observation", timestamp="2026-01-01T12:00:00Z")
        london = s.record("I live in London now", "observation",
                          timestamp="2026-01-02T12:00:00Z", supersedes=[paris.id])
        for ep, at in ((paris, "2026-01-01T12:00:00"), (london, "2026-01-02T12:00:00")):
            s._conn.execute("UPDATE episodes SET timestamp = ? WHERE id = ?",
                            (old_form.format(at), ep.id))
        s._conn.commit()
        cutoff = "2026-01-02T12:00:00Z"
        assert _got(s.recall(until=cutoff)) == ["I live in London now"]
        assert _got(s.recall(since=cutoff)) == ["I live in London now"]
        assert s.redirectable_ids([paris.id], until=cutoff)[paris.id].id == london.id
        # and a replacement at the very instant of the row it replaces is still taken
        s.record("I live in Oslo now", "observation", timestamp=cutoff, supersedes=[london.id])
        assert _got(s.recall(until=cutoff)) == ["I live in Oslo now"]


@pytest.mark.parametrize("bad", ["2026-12-25T20:00:00+25:00", "2026-12-25T20:00:00-05:60"])
def test_an_offset_out_of_range_is_not_a_timestamp(bad, store):
    """It was carried into the next hour or day and stored as that (codex, 12-26)."""
    with pytest.raises(ValueError):
        store.record("x", "observation", timestamp=bad)
    with pytest.raises(ValueError):
        store.recall(since=bad)


def test_a_new_record_finer_than_a_microsecond_is_refused(tmp_path: Path):
    """Cut, it ties with another instant; kept as given, it sorts as text out of order.
    Zeros past the microsecond say nothing and are taken (codex rounds 1 and 2)."""
    with Store(tmp_path / "m.db") as s:
        with pytest.raises(ValueError):
            s.record("x", "observation", timestamp="2026-01-01T12:00:00.123456900Z")
        ep = s.record("y", "observation", timestamp="2026-01-01T12:00:00.123456000Z")
        assert ep.timestamp == "2026-01-01T12:00:00.123456Z"


@pytest.mark.parametrize("sep", ["t", " "])
def test_a_stored_row_with_another_separator_is_compared_as_its_instant(sep, tmp_path: Path):
    """It is 27 characters with "." and "Z" in place, and was taken as already in the
    stored form (codex round 2, 12-26)."""
    with Store(tmp_path / "m.db") as s:
        ep = s.record("I live in London now", "observation")
        s._conn.execute("UPDATE episodes SET timestamp = ? WHERE id = ?",
                        (f"2026-01-02{sep}12:00:00.000000Z", ep.id))
        s._conn.commit()
        for cutoff in ({"since": "2026-01-02T12:00:00Z"}, {"until": "2026-01-02T12:00:00Z"}):
            assert _got(s.recall(**cutoff)) == ["I live in London now"], cutoff


def test_a_lower_case_t_does_not_skip_the_offset_check(store):
    with pytest.raises(ValueError):
        store.record("x", "observation", timestamp="2026-12-25t20:00:00-05:60")
    with pytest.raises(ValueError):
        store.recall(since="2026-12-25t20:00:00-05:60")


def test_an_older_row_stored_with_an_offset_cannot_replace_a_newer_one(tmp_path: Path):
    """The order check is by instant too: as text "10:00-05:00" looked older than 12:00Z."""
    with Store(tmp_path / "m.db") as s:
        old = s.record("I live in Boston now", "observation")
        s._conn.execute("UPDATE episodes SET timestamp = '2026-01-02T10:00:00-05:00' "
                        "WHERE id = ?", (old.id,))
        s._conn.commit()
        with pytest.raises(store_mod.SupersessionError):
            s.record("I live in Paris now", "observation",
                     timestamp="2026-01-02T12:00:00Z", supersedes=[old.id])


def test_prune_reads_an_older_row_as_the_instant_it_names(tmp_path: Path):
    """As text, a row an earlier release stored with an offset was pruned up to that
    offset early (or late), and the dry run counted it the same way."""
    now = datetime.now(timezone.utc)
    west, east = timezone(timedelta(hours=-5)), timezone(timedelta(hours=9))
    rows = {"29 days, west": (now - timedelta(days=30) + timedelta(hours=3)).astimezone(west),
            "30 days, east": (now - timedelta(days=30) - timedelta(hours=3)).astimezone(east)}
    with Store(tmp_path / "m.db") as s:
        for content, when in rows.items():
            ep = s.record(content, "observation")
            s._conn.execute("UPDATE episodes SET timestamp = ? WHERE id = ?",
                            (when.isoformat(), ep.id))
        s._conn.commit()
        assert s._count_prunable(30) == 1
        assert s.prune(older_than_days=30) == 1
        assert _got(s.recall()) == ["29 days, west"]


def test_audit_since_with_an_offset_is_the_instant_it_names(tmp_path: Path, capsys, monkeypatch):
    from anneal_memory import cli
    with Store(tmp_path / "m.db") as s:
        s.record("one", "observation")
    hour_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).astimezone(
        timezone(timedelta(hours=9))).isoformat()
    monkeypatch.setattr(sys, "argv", ["anneal-memory", "--db", str(tmp_path / "m.db"),
                                      "audit", "--json", "--since", hour_ago])
    cli.main()
    assert json.loads(capsys.readouterr().out)["total"] >= 1
