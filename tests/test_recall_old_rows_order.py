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


def _reads_week_dates() -> bool:
    try:
        datetime.fromisoformat("2026-W01-1")
    except ValueError:  # Python 3.10
        return False
    return True


def test_odd_rows_mixed_with_many_stored_ones(tmp_path: Path):
    """Random old forms among stored rows: every page equals a sort by instant, to
    the microsecond, equal instants the later written first. The check knows each
    row's instant from how it was made, not from the store's own parser. A form this
    Python cannot read (a week date before 3.11) is not a time: it sorts as its own
    text."""
    rng = random.Random(69)
    base = datetime(2026, 3, 1, tzinfo=timezone.utc)
    weeks = _reads_week_dates()
    rows, key = {}, {}
    for i in range(300):
        at = base + timedelta(minutes=rng.randrange(0, 60 * 24 * 10), seconds=rng.randrange(60))
        kind, true = rng.random(), at
        if kind < 0.65:
            ts = store_mod._stored_form(at)
        elif kind < 0.75:
            ts = at.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif kind < 0.85:
            ts = at.astimezone(timezone(timedelta(hours=rng.choice([-11, -5, 5, 13])))).isoformat()
        elif kind < 0.9:
            ts = at.strftime("%Y-%m-%d")
            true = at.replace(hour=0, minute=0, second=0)
        elif kind < 0.95:
            ts = at.astimezone(timezone(timedelta(hours=-3))).strftime("%G-W%V-%uT%H:%M%z")
            true = at.replace(second=0) if weeks else None
        else:  # an import keeps digits past the microsecond: two in one microsecond tie
            for twin, frac in (("", 123456900), (" twin", 123456100)):
                name = f"row {i}{twin}"
                rows[name] = at.strftime("%Y-%m-%dT%H:%M:%S") + f".{frac:09d}Z"
                key[name] = (store_mod._stored_form(at.replace(microsecond=frac // 1000)),
                             len(key))
            continue
        rows[f"row {i}"] = ts
        key[f"row {i}"] = (store_mod._stored_form(true) if true else ts, len(key))
    with Store(tmp_path / "m.db") as s:
        _plant(s, rows)
        whole = _order(s.recall(limit=1000))
        assert whole == sorted(rows, key=key.__getitem__, reverse=True)
        for limit, offset in ((1, 0), (10, 0), (10, 37), (25, 250), (7, len(rows) - 4)):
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
            if sql.lstrip().upper().startswith(("SELECT *", "SELECT TIMESTAMP", "SELECT ROWID")):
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


# Round 2 (codex on 8c52ae9).

TIES = {
    "stored 01:00": "2026-01-02T01:00:00.000000Z",
    "whole 00:00": "2026-01-02T00:00:00Z",
    "date 01-02": "2026-01-02",
    "stored 00:00": "2026-01-02T00:00:00.000000Z",
    "west 00:00 (19:00-05)": "2026-01-01T19:00:00-05:00",
    "stored 23:00": "2026-01-01T23:00:00.000000Z",
    "stored 22:00 a": "2026-01-01T22:00:00.000000Z",
    "stored 22:00 b": "2026-01-01T22:00:00.000000Z",
}


def test_pages_with_equal_instants_agree_with_the_whole_list(tmp_path: Path):
    """Item 1: rows naming one instant page in one fixed order, whether the odd rows
    come by the index (a floor) or by a scan (past the last stored row)."""
    with Store(tmp_path / "m.db") as s:
        _plant(s, TIES)
        whole = _order(s.recall(limit=-1))
        assert sorted(whole) == sorted(TIES)
        for limit in (1, 2, 3):
            pages: list[str] = []
            for offset in range(0, len(TIES), limit):
                pages += _order(s.recall(limit=limit, offset=offset))
            assert pages == whole, limit
    with Store(tmp_path / "three.db") as s:  # the codex case
        _plant(s, {"whole": "2026-01-02T00:00:00Z", "date": "2026-01-02",
                   "stored": "2026-01-01T23:00:00.000000Z"})
        pages = [_order(s.recall(limit=1, offset=o))[0] for o in range(3)]
        assert sorted(pages) == ["date", "stored", "whole"]


def test_equal_stored_rows_keep_the_order_the_index_gave():
    """Item 1: among rows in the stored form with one text, the later written comes
    first, as the base's index walk gave."""
    import tempfile
    with tempfile.TemporaryDirectory() as d, Store(Path(d) / "m.db") as s:
        _plant(s, {"first": "2026-01-02T00:00:00.000000Z",
                   "second": "2026-01-02T00:00:00.000000Z",
                   "odd": "2026-01-01"})
        assert _order(s.recall()) == ["second", "first", "odd"]
        assert [_order(s.recall(limit=1, offset=o))[0] for o in range(3)] == [
            "second", "first", "odd"]


def _import(s: Store, content: str, ts: str, supersedes: list[str] | None = None) -> str:
    return s._import_record(None, content=content, episode_type="observation",
                            timestamp=ts, supersedes=supersedes).id


TEA_A, TEA_B = "2026-01-02T03:00:00.123456Z", "2026-01-02T03:00:00.123456900Z"


def _teas(s: Store) -> None:
    _import(s, "tea A", TEA_A)
    _import(s, "tea B", TEA_B)  # an import keeps the digits as given


def test_one_microsecond_is_one_instant_for_cutoffs_and_order(tmp_path: Path):
    """The store's time has six digits everywhere: until=.123456Z keeps both teas, and
    they tie, the later written first; a page of one is inside the cutoff."""
    with Store(tmp_path / "m.db") as s:
        _teas(s)
        assert _order(s.recall(until=TEA_A)) == ["tea B", "tea A"]
        assert _order(s.recall(until=TEA_A, limit=1)) == ["tea B"]
        assert _order(s.recall(since=TEA_B)) == ["tea B", "tea A"]
        assert _order(s.recall()) == ["tea B", "tea A"]


def test_the_wrap_prompt_lists_ties_as_episodes_since_wrap(tmp_path: Path):
    """The prepared prompt's log keeps the order episodes_since_wrap gives equal
    instants (written order), whatever their text. Python 3.10's fromisoformat, the
    wrap's reader, takes no ninth digit: there tea B is no time and goes last."""
    from anneal_memory import rolling
    from anneal_memory.continuity import prepare_wrap
    with Store(tmp_path / "m.db") as s:
        _teas(s)
        _plant(s, {"whole Z": "2026-01-02T04:00:00Z",
                   "stored": "2026-01-02T04:00:00.000000Z"})
        window = [e.content for e in s.episodes_since_wrap()]
        assert window == ["tea A", "tea B", "whole Z", "stored"]
        prompt = prepare_wrap(s, tz="UTC")["step"]["prompt"]
        if rolling._instant(TEA_B) is None:
            window = ["tea A", "whole Z", "stored", "tea B"]
        assert sorted(window, key=prompt.index) == window


def test_a_page_with_no_floor_does_not_load_every_odd_row(tmp_path: Path):
    """Item 3: with too few stored rows for a floor, the odd rows are picked by id and
    timestamp; only the page's rows are read whole."""
    import tracemalloc
    body = "x" * 4096
    with Store(tmp_path / "m.db") as s:
        s._conn.executemany(
            "INSERT INTO episodes (id, timestamp, type, content, source) VALUES (?,?,?,?,?)",
            [(f"m{i:06d}", f"2026-01-{1 + i % 28:02d}T00:00:{i % 60:02d}Z", "observation",
              body, "agent") for i in range(2048)])
        s._conn.commit()
        s.recall(limit=1)
        tracemalloc.start()
        try:
            got = s.recall(limit=1)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert len(got.episodes) == 1
        assert peak < 1_000_000, peak


def test_replaced_matches_rank_heads_and_olds_by_instant(tmp_path: Path):
    """Item 4: five heads at 00:00 to 04:00 UTC and one at 00:00-05:00 (05:00 UTC,
    the newest): max_heads=5 keeps the newest; a head's olds are newest first."""
    with Store(tmp_path / "m.db") as s:
        heads = {f"head {h}": f"2026-01-02T0{h}:00:00.000000Z" for h in range(5)}
        heads["head west"] = "2026-01-02T00:00:00-05:00"
        olds = {f"tea for {h}": "2026-01-01T00:00:00.000000Z" for h in heads}
        olds["tea for head west (2)"] = "2025-12-31T23:30:00-05:00"   # 04:30Z, newest
        olds["tea for head west (3)"] = "2026-01-01T03:00:00.000000Z"
        ids = _plant(s, {**heads, **olds})
        s._conn.executemany(
            "INSERT INTO supersessions (old_id, new_id) VALUES (?, ?)",
            [(ids[o], ids[o[len("tea for "):].split(" (")[0]]) for o in olds])
        s._conn.commit()
        got = s.replaced_matches("tea", max_heads=5, max_olds=1)
        assert ids["head west"] in got.heads, sorted(e.content for e in got.heads.values())
        assert "head 0" not in [e.content for e in got.heads.values()]
        west = [e.content for e in got.episodes if e.superseded_by == ids["head west"]]
        assert west == ["tea for head west (2)"]


def test_the_word_fallback_lists_newest_by_instant(tmp_path: Path):
    """Item 4: the MCP recall's word-by-word fallback, asked newest first."""
    from anneal_memory.server import Server
    with Store(tmp_path / "m.db") as s:
        _plant(s, {"tea at three": "2026-01-02T03:00:00.000000Z",
                   "tea at five": "2026-01-02T00:00:00-05:00"})
        text = Server(s)._tool_recall({"keyword": "tea cakes", "order": "newest"})[
            "content"][0]["text"]
        assert text.index("tea at five") < text.index("tea at three"), text


def test_a_huge_limit_with_an_offset_and_odd_rows(store):
    """Item 5: limit=sys.maxsize with an offset is clamped to the total."""
    import sys
    assert _order(store.recall(limit=sys.maxsize, offset=1)) == NEWEST_FIRST[1:]
    assert _order(store.recall(limit=sys.maxsize, offset=sys.maxsize)) == []


def test_episodes_since_wrap_reads_by_instant(store):
    """Item 4, the other callers: the wrap window lists oldest instant first."""
    assert [e.content for e in store.episodes_since_wrap()] == NEWEST_FIRST[::-1]


def test_the_cli_word_search_lists_newest_by_instant(tmp_path: Path, capsys):
    """Item 4, the other callers: `search --order newest` falling back to words."""
    from anneal_memory import cli
    with Store(tmp_path / "m.db") as s:
        _plant(s, {"tea at three": "2026-01-02T03:00:00.000000Z",
                   "tea at five": "2026-01-02T00:00:00-05:00"})
    args = cli.build_parser().parse_args(
        ["--db", str(tmp_path / "m.db"), "search", "tea cakes", "--order", "newest"])
    capsys.readouterr()
    cli.cmd_search(args)
    out = capsys.readouterr().out
    assert out.index("tea at five") < out.index("tea at three"), out


def test_equal_scores_rank_the_newer_instant_first(tmp_path: Path):
    """Item 4, the other callers: retrieval breaks a score tie by instant."""
    from anneal_memory import retrieval
    with Store(tmp_path / "m.db") as s:
        ids = _plant(s, {"tea cakes on the lawn at three": "2026-01-02T03:00:00.000000Z",
                         "tea cakes on the lawn at fives": "2026-01-02T00:00:00-05:00"})
        eps = {i: s.get(i) for i in ids.values()}
    got = retrieval._score_candidate_episodes(
        eps, ["tea", "cakes"], {"tea": 1.0, "cakes": 1.0}, score_threshold=0.0, min_len=0)
    assert got[0].score == got[1].score
    assert got[0].id == ids["tea cakes on the lawn at fives"]


def test_a_ranked_recall_takes_a_limit_or_offset_past_sqlite_integers(store):
    """Item 5 (codex): 2**63 does not fit SQLite's integer; both orders clamp it."""
    for order in ("relevance", "newest"):
        got = _order(store.recall(keyword="0", order=order, limit=2**63))
        assert sorted(got) == sorted(c for c in ROWS if "0" in c)
        assert _order(store.recall(keyword="0", order=order, offset=2**63)) == []
        assert _order(store.recall(keyword="0", order=order, limit=2**63, offset=2**63)) == []


def test_the_cli_prints_a_time_with_an_offset_in_utc():
    """Item 4 (codex): "00:00-05:00" is 05:00 UTC; a time with no zone is UTC."""
    from anneal_memory.cli import _format_timestamp
    assert _format_timestamp("2026-01-02T00:00:00-05:00").endswith("(2026-01-02 05:00 UTC)")
    assert _format_timestamp("2026-01-02T00:00:00").endswith("(2026-01-02 00:00 UTC)")
    assert _format_timestamp("2999-01-02T00:00:00+09:00") == "in the future (2999-01-01 15:00 UTC)"
