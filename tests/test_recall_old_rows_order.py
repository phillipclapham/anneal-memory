"""anneal-memory#69: a store an earlier release wrote can hold timestamps with an
offset, with whole seconds, or with a date alone. Recall, keyword_candidates and
redirectable_ids order by the instant each row names, not by its text, and
recall(since=<midnight>) keeps a date-only row of that day. No row is rewritten."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from anneal_memory import Store
from anneal_memory import store as store_mod

# What releases before 4.2.3 stored as given, beside the form 4.3.0 stores.
ROWS = {
    "stored 03:00": "2026-01-02T03:00:00.000000Z",
    "west 00:00 (05:00Z)": "2026-01-02T00:00:00-05:00",   # newest, sorts low as text
    "whole 02:00:00Z": "2026-01-02T02:00:00Z",           # sorts after 02:00:00.5 as text
    "stored 02:00:00.5": "2026-01-02T02:00:00.500000Z",
    "east 09:30 (00:30Z)": "2026-01-02T09:30:00+09:00",  # sorts high as text
    "date 01-02": "2026-01-02",
    "stored 01-01 23:00": "2026-01-01T23:00:00.000000Z",
}
NEWEST_FIRST = ["west 00:00 (05:00Z)", "stored 03:00", "stored 02:00:00.5",
                "whole 02:00:00Z", "east 09:30 (00:30Z)", "date 01-02",
                "stored 01-01 23:00"]


def _plant(s: Store, rows: dict[str, str]) -> dict[str, str]:
    """Rows as an earlier release left them: written as given, never rewritten."""
    ids = {}
    for content, ts in rows.items():
        ep = s.record(content, "observation")
        s._conn.execute("UPDATE episodes SET timestamp = ? WHERE id = ?", (ts, ep.id))
        ids[content] = ep.id
    s._conn.commit()
    return ids


@pytest.fixture
def store(tmp_path: Path):
    with Store(tmp_path / "memory.db") as s:
        _plant(s, ROWS)
        yield s


def _order(result) -> list[str]:
    return [e.content for e in result.episodes]


def test_recall_limit_one_is_the_newest_by_instant(store):
    assert _order(store.recall(limit=1)) == ["west 00:00 (05:00Z)"]


def test_every_page_is_in_instant_order(store):
    assert _order(store.recall()) == NEWEST_FIRST
    assert _order(store.recall(limit=-1, offset=2)) == NEWEST_FIRST[2:]
    assert store.recall(limit=0).episodes == []
    for limit in (1, 2, 3):
        pages = []
        for offset in range(0, len(ROWS), limit):
            r = store.recall(limit=limit, offset=offset)
            assert r.total_matching == len(ROWS)
            pages += _order(r)
        assert pages == NEWEST_FIRST, limit


def test_filters_keep_the_instant_order(store):
    assert _order(store.recall(limit=2, until="2026-01-02T02:30:00Z")) == [
        "stored 02:00:00.5", "whole 02:00:00Z"]
    assert _order(store.recall(limit=1, episode_type="observation")) == [
        "west 00:00 (05:00Z)"]


def test_the_rows_are_not_rewritten(store):
    store.recall(limit=1)
    stored = {r[0] for r in store._conn.execute("SELECT timestamp FROM episodes")}
    assert stored == set(ROWS.values())


def test_since_midnight_keeps_a_date_only_row_of_that_day(store):
    got = _order(store.recall(since="2026-01-02T00:00:00Z"))
    assert "date 01-02" in got and "stored 01-01 23:00" not in got
    assert "date 01-02" in _order(store.recall(since="2026-01-02"))
    assert "date 01-02" not in _order(store.recall(since="2026-01-02T00:00:00.000001Z"))


def test_keyword_candidates_keep_the_newest_by_instant(tmp_path: Path):
    with Store(tmp_path / "m.db") as s:
        _plant(s, {"tea at three": "2026-01-02T03:00:00.000000Z",
                   "tea at five": "2026-01-02T00:00:00-05:00",
                   "tea at two": "2026-01-02T02:00:00Z",
                   "tea at half two": "2026-01-02T02:30:00.000000Z"})
        eps, freq, n = s.keyword_candidates(["tea"], limit_per_keyword=2)
        assert [e.content for e in eps.values()] == ["tea at five", "tea at three"]
        assert freq == {"tea": 4} and n == 4
        eps, _f, _n = s.keyword_candidates(["tea"], limit_per_keyword=4)
        assert [e.content for e in eps.values()] == [
            "tea at five", "tea at three", "tea at half two", "tea at two"]


def test_redirectable_ids_head_is_the_newest_by_instant(tmp_path: Path):
    with Store(tmp_path / "m.db") as s:
        ids = _plant(s, {"old": "2026-01-01T00:00:00.000000Z",
                         "stored 03:00": "2026-01-02T03:00:00.000000Z",
                         "west 00:00 (05:00Z)": "2026-01-02T00:00:00-05:00"})
        s._conn.executemany(
            "INSERT INTO supersessions (old_id, new_id) VALUES (?, ?)",
            [(ids["old"], ids["stored 03:00"]), (ids["old"], ids["west 00:00 (05:00Z)"])])
        s._conn.commit()
        assert s.redirectable_ids([ids["old"]])[ids["old"]].content == "west 00:00 (05:00Z)"
        assert s.superseded_by_map([ids["old"]]) == {ids["old"]: ids["west 00:00 (05:00Z)"]}


def test_odd_rows_mixed_with_many_stored_ones(tmp_path: Path):
    """Random old forms among stored rows: every page equals a sort by instant."""
    rng = random.Random(69)
    base = datetime(2026, 3, 1, tzinfo=timezone.utc)
    rows = {}
    for i in range(300):
        at = base + timedelta(minutes=rng.randrange(0, 60 * 24 * 10), seconds=rng.randrange(60))
        kind = rng.random()
        if kind < 0.7:
            ts = store_mod._stored_form(at)
        elif kind < 0.8:
            ts = at.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif kind < 0.9:
            ts = at.astimezone(timezone(timedelta(hours=rng.choice([-11, -5, 5, 13])))).isoformat()
        elif kind < 0.95:
            ts = at.strftime("%Y-%m-%d")
        else:
            ts = at.astimezone(timezone(timedelta(hours=-3))).strftime("%G-W%V-%uT%H:%M%z")
        rows[f"row {i}"] = ts
    with Store(tmp_path / "m.db") as s:
        _plant(s, rows)
        want = sorted(rows, key=lambda c: store_mod._stored_instant(rows[c]), reverse=True)
        whole = _order(s.recall(limit=1000))
        assert [store_mod._stored_instant(rows[c]) for c in whole] == [
            store_mod._stored_instant(rows[c]) for c in want]
        for limit, offset in ((1, 0), (10, 0), (10, 37), (25, 250), (7, 296)):
            got = _order(s.recall(limit=limit, offset=offset))
            assert got == whole[offset:offset + limit], (limit, offset)


def test_an_unfiltered_recall_walks_the_timestamp_index(store):
    """The page is served by the index in the stored form, and the odd rows are read
    from a range of it; no sort of every row."""
    for i in range(12):
        store.record(f"new {i}", "observation", timestamp=f"2026-02-01T00:00:{i:02d}Z")
    plans = []
    real = store._conn

    class Spy:
        def __getattr__(self, name):
            return getattr(real, name)

        def execute(self, sql, params=()):
            if sql.lstrip().upper().startswith(("SELECT *", "SELECT TIMESTAMP")):
                plans.append(" | ".join(r[3] for r in real.execute(
                    "EXPLAIN QUERY PLAN " + sql, params)))
            return real.execute(sql, params)

    store._conn = Spy()  # type: ignore[assignment]
    try:
        assert _order(store.recall(limit=10)) == [f"new {i}" for i in range(11, 1, -1)]
    finally:
        store._conn = real
    assert len(plans) == 3 and all("idx_episodes_timestamp" in p for p in plans), plans
    assert sum("(timestamp>?)" in p for p in plans) == 1, plans
    assert not any("TEMP B-TREE" in p for p in plans), plans


FORMS = [
    "{d}T{t}Z", "{d}T{t}", "{d} {t}", "{d}t{t}z", "{d}T{t}+23:59", "{d}T{t}-23:59",
    "{d}T{t}.5-05:00", "{d}T{t},123456789+01", "{d}T{h}", "{d}T{h}:{m}+0530", "{d}",
    "{dc}T{h}{m}{s}Z", "{dc}T{h}{m}-1000", "{dc}", "{w}", "{w}T{h}:{m}-10:00",
    "{wc}T{h}{m}+1400", "{d}T{t}+05:00:30", "{d}T24:00:00-23:59", "{d} 24:00+23:59",
]


@pytest.mark.parametrize("form", FORMS)
def test_an_odd_row_is_never_below_the_floor_of_its_own_instant(form):
    """The odd rows a page could hold are read from ``_odd_floor`` up: that holds only
    when no odd form's text sorts below the floor of the instant it names."""
    rng = random.Random(form)
    for _ in range(400):
        at = datetime(rng.choice([1999, 2025, 2026, 2027]), 1, 1) + timedelta(
            days=rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 180, 360, 361, 362, 363, 364, 365]),
            seconds=rng.randrange(86400))
        iso = at.isocalendar()
        ts = form.format(
            d=at.strftime("%Y-%m-%d"), dc=at.strftime("%Y%m%d"),
            t=at.strftime("%H:%M:%S"), h=at.strftime("%H"), m=at.strftime("%M"),
            s=at.strftime("%S"),
            w=f"{iso[0]:04d}-W{iso[1]:02d}-{iso[2]}", wc=f"{iso[0]:04d}W{iso[1]:02d}{iso[2]}")
        inst = store_mod._stored_instant(ts)
        if not store_mod._STORED_FORM.fullmatch(inst):
            continue  # compared as its own text: test_the_floor_never_passes_its_instant
        assert ts >= store_mod._odd_floor(inst), (ts, inst)


def test_the_floor_never_passes_its_instant():
    rng = random.Random(1)
    for _ in range(2000):
        at = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(
            seconds=rng.randrange(-86400 * 400, 86400 * 400))
        t = store_mod._stored_form(at)
        assert store_mod._odd_floor(t) <= t
        later = store_mod._stored_form(at + timedelta(seconds=rng.randrange(86400 * 30)))
        assert store_mod._odd_floor(t) <= store_mod._odd_floor(later)
