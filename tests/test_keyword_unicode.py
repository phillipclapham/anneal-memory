"""A keyword with a non-ASCII character matches content whatever its case (F21):
Python lowers the keyword, so the content it is compared with is lowered by
Python too. A pure-ASCII keyword keeps SQLite's LOWER, as before."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from anneal_memory import Store
from anneal_memory import store as store_mod
from anneal_memory.server import Server


@pytest.fixture
def store(tmp_path: Path):
    with Store(tmp_path / "memory.db") as s:
        yield s


def _contents(result) -> list[str]:
    return sorted(e.content for e in result.episodes)


@pytest.mark.parametrize("kw", ["Москва", "москва", "МОСКВА"])
def test_a_cyrillic_keyword_finds_its_word_in_any_case(store, kw):
    store.record("Москва office opened", "observation")
    store.record("Paris office opened", "observation")
    assert _contents(store.recall(keyword=kw)) == ["Москва office opened"]
    assert _contents(store.recall(keyword=kw, order="relevance")) == ["Москва office opened"]
    assert store.recall(keyword=kw).total_matching == 1


@pytest.mark.parametrize("kw,content", [("Öl", "öl price rose"), ("ÖL", "Öl price rose"),
                                        ("École", "école reopened"), ("Δ", "δ moved")])
def test_a_capitalised_or_lower_non_ascii_keyword_matches_either_case(store, kw, content):
    store.record(content, "observation")
    assert _contents(store.recall(keyword=kw)) == [content]


def test_relevance_counts_a_non_ascii_keyword_in_any_case(store):
    one = store.record("Москва " + "filler " * 40, "observation")
    three = store.record("МОСКВА москва Москва " + "filler " * 38, "observation")
    got = store.recall(keyword="москва", order="relevance").episodes
    assert [e.id for e in got] == [three.id, one.id]


def test_keyword_candidates_count_a_non_ascii_keyword_in_any_case(store):
    store.record("Москва office opened", "observation")
    store.record("в москве", "observation")
    eps, doc_freq, corpus_n = store.keyword_candidates(
        ["Москва", "МОСКВ", "office"], limit_per_keyword=5)
    assert doc_freq == {"Москва": 1, "МОСКВ": 2, "office": 1}
    assert corpus_n == 2 and len(eps) == 2


def test_replaced_matches_and_the_mcp_replaced_block_find_a_non_ascii_phrase(store):
    old = store.record("Office Москва is on Tverskaya street", "decision")
    new = store.record("Office Москва moved to Arbat street", "decision", supersedes=[old.id])
    found = store.replaced_matches("москва", max_heads=5)
    assert [e.id for e in found.episodes] == [old.id] and found.episodes[0].superseded_by == new.id
    text = Server(store)._tool_recall({"keyword": "МОСКВА is on"})["content"][0]["text"]
    assert "Replaced since" in text and f"({new.id})" in text and f"({old.id})" in text


def test_an_ascii_keyword_keeps_sqlites_lower():
    assert store_mod._keyword_like_sql("Office") == store_mod._KEYWORD_LIKE_SQL
    sql, _ = store_mod._keyword_rank_sql("Office")
    assert store_mod._LOWER_FUNCTION not in sql and "LOWER(content)" in sql
    assert store_mod._LOWER_FUNCTION in store_mod._keyword_like_sql("Öl")
    assert store_mod._LOWER_FUNCTION in store_mod._keyword_rank_sql("Öl")[0]


def test_the_lower_function_passes_null_and_does_not_raise_on_bytes_that_do_not_decode(store):
    conn = store._conn
    assert conn.execute("SELECT anneal_lower(NULL, CAST('{' AS BLOB))").fetchone()[0] is None
    got = conn.execute("SELECT anneal_lower(x'4dc3d0ff', CAST('{' AS BLOB))"
                       ).fetchone()[0]
    assert got.startswith("m") and "�" in got


def test_a_row_that_is_not_utf8_fails_no_non_ascii_search(tmp_path: Path):
    db = tmp_path / "memory.db"
    with Store(db) as s:
        s.record("Москва office", "observation")
        bad = s.record("seed", "observation")
    conn = store_mod.connect(db)
    conn.execute("UPDATE episodes SET content = CAST(x'4dc3d0ff6f6666696365' AS TEXT) "
                 "WHERE id = ?", (bad.id,))
    conn.commit()
    conn.close()
    with Store(db) as s:
        assert _contents(s.recall(keyword="москва")) == ["Москва office"]
        assert _contents(s.recall(keyword="москва", order="relevance")) == ["Москва office"]
        assert s.keyword_candidates(["москва", "ö"], limit_per_keyword=5)[1] == {
            "москва": 1, "ö": 0}


@pytest.mark.parametrize("encoding", ["UTF-16le", "UTF-16be"])
def test_a_utf16_database_matches_a_non_ascii_keyword(tmp_path: Path, encoding):
    db = tmp_path / "memory.db"
    raw = sqlite3.connect(db)
    raw.execute(f"PRAGMA encoding = '{encoding}'")
    raw.execute("CREATE TABLE host_table (x)")
    raw.commit()
    raw.close()
    with Store(db) as s:
        assert s._conn.execute("PRAGMA encoding").fetchone()[0] == encoding
        s.record("Москва office opened", "observation")
        assert _contents(s.recall(keyword="МОСКВА")) == ["Москва office opened"]
        assert s.keyword_candidates(["москва"], limit_per_keyword=5)[1] == {"москва": 1}


def test_a_greek_keyword_cut_from_a_word_finds_it(store):
    """Python lowers a word-final capital sigma to "ς", the same letter inside a
    word to "σ" (codex, 12-26)."""
    store.record("ΟΣΛΟ office opened", "observation")
    for kw in ("ΟΣ", "οσ", "ος"):
        assert store.recall(keyword=kw).total_matching == 1, kw
        assert _contents(store.recall(keyword=kw, order="relevance")) == ["ΟΣΛΟ office opened"]
    assert store.keyword_candidates(["ος"], limit_per_keyword=5)[1]["ος"] == 1
