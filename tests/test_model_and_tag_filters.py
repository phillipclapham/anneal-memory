"""The model label on an episode, and the tag and model filters on every recall surface."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
from collections import UserList
from pathlib import Path

import pytest

from anneal_memory import Store, search_episodes
from anneal_memory import server as server_module
from anneal_memory.server import Server
from anneal_memory.store import register_writer_schema

_REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def db(tmp_path):
    return tmp_path / "m.db"


@pytest.fixture
def store(db):
    s = Store(db)
    yield s
    s.close()


def _cli(db, *argv, model=None):
    env = {k: v for k, v in os.environ.items() if k != "ANNEAL_MEMORY_MODEL"}
    env["PYTHONPATH"] = str(_REPO)
    if model is not None:
        env["ANNEAL_MEMORY_MODEL"] = model
    done = subprocess.run([sys.executable, "-m", "anneal_memory.cli", "--db", str(db), *argv],
                          capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 0, done.stderr
    return done.stdout


def _recall_reply(store, **args) -> dict:
    return Server(store)._tool_recall(args)


def _recall(store, **args) -> str:
    return _recall_reply(store, **args)["content"][0]["text"]


def _newer_noise(store, n=30, word="kettle"):
    """Newer episodes that match the same word and carry neither label nor tag."""
    for i in range(n):
        store.record(f"{word} note {i}", "observation", timestamp=f"2026-12-01T00:00:{i:02d}Z")


# -- recording --

def test_a_model_the_episode_is_about_is_not_its_writer(store):
    camera = store.record("The camera arrived", "outcome", metadata={"model": "D750"})
    assert camera.model is None and store.recall(model="D750").total_matching == 0
    assert "[model:" not in _recall(store, keyword="camera")
    Server(store, model="model-a")._tool_record(
        {"content": "It works", "episode_type": "outcome", "metadata": {"model": "D750"}})
    (ep,) = store.recall(model="model-a").episodes
    assert ep.metadata == {"model": "D750", "writer_model": "model-a"}


def test_the_library_stores_the_given_model_and_nothing_when_none_is_given(store, monkeypatch):
    monkeypatch.setenv("ANNEAL_MEMORY_MODEL", "from-the-environment")
    kept = {"tags": ["x"]}
    labelled = store.record("a", "decision", metadata=kept, model=" model-a ")
    assert labelled.model == "model-a" and store.get(labelled.id).model == "model-a"
    assert store.get(labelled.id).metadata == {"tags": ["x"], "writer_model": "model-a"}
    assert kept == {"tags": ["x"]}                       # the caller's dict is not written to
    for silent in (None, "", "  "):
        ep = store.get(store.record(f"b {silent!r}", "decision", model=silent).id)
        assert ep.model is None and ep.metadata is None


def test_a_label_that_contradicts_the_metadata_is_refused(store):
    with pytest.raises(ValueError, match="differ"):
        store.record("a", "decision", metadata={"writer_model": "model-b"}, model="model-a")
    with pytest.raises(ValueError, match="object"):
        store.record("a", "decision", metadata=["x"], model="model-a")
    with pytest.raises(ValueError, match="string"):
        store.record("a", "decision", model=5)
    with pytest.raises(ValueError, match="UTF-8"):
        store.record("a", "decision", model="model \ud83d")
    assert store.recall().total_matching == 0
    # The same label given both ways, spaced alike, is one label.
    assert store.record("a", "decision", metadata={"writer_model": " model-a "},
                        model=" model-a ").model == "model-a"


def test_mcp_refuses_a_writer_model_that_is_not_utf8(store):
    reply = Server(store, model="model-a")._tool_record(
        {"content": "a", "episode_type": "decision", "metadata": {"writer_model": "bad \ud83d"}})
    assert reply["isError"] and "UTF-8" in reply["content"][0]["text"], reply
    assert store.recall().total_matching == 0


@pytest.mark.parametrize("model", ["model-a", None])
def test_mcp_takes_metadata_that_is_not_an_object_whatever_its_label(store, model):
    """The server's label does not decide whether a write is taken."""
    for meta in (["x"], "note"):
        reply = Server(store, model=model)._tool_record(
            {"content": "a", "episode_type": "decision", "metadata": meta})
        assert not reply.get("isError"), reply
    assert [e.model for e in store.recall().episodes] == [None, None]


def test_the_cli_takes_the_flag_then_the_variable_then_nothing(db):
    _cli(db, "init")
    said = json.loads(_cli(db, "record", "flag", "--model", "model-a", "--json", model="model-b"))
    assert said["model"] == "model-a"
    _cli(db, "record", "variable", "--tags", "x", model="model-b")
    _cli(db, "record", "neither")
    _cli(db, "record", "cleared", "--model", "", model="model-b")
    with Store(db, read_only=True) as s:
        got = {ep.content: ep.metadata for ep in s.recall().episodes}
    assert got == {"flag": {"writer_model": "model-a"},
                   "variable": {"tags": ["x"], "writer_model": "model-b"},
                   "neither": None, "cleared": None}


def test_the_mcp_server_labels_records_from_its_environment(db, monkeypatch):
    monkeypatch.setenv("ANNEAL_MEMORY_MODEL", "model-a")
    calls = [{"content": "plain"}, {"content": "own", "metadata": {"writer_model": "model-b"}},
             {"content": "tagged", "metadata": {"tags": ["x"]}}]
    lines = [json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {
        "name": "record", "arguments": {"episode_type": "decision", **c}}})
        for i, c in enumerate(calls)]
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO("\n".join(lines).encode())))
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO()))
    server_module.start_server(db_path=str(db), project_name="t", skip_integrity=True)
    with Store(db, read_only=True) as s:
        assert {ep.content: ep.model for ep in s.recall().episodes} == {
            "plain": "model-a", "own": "model-b", "tagged": "model-a"}


# -- filtering --

def test_the_filters_apply_before_the_limit(store):
    old = store.record("kettle is blue", "decision", metadata={"tags": ["home", "red"]},
                       model="model-a", timestamp="2026-01-01T00:00:00Z")
    _newer_noise(store)
    for order in ("newest", "relevance"):
        for f in ({"tags": "home"}, {"tags": ["home", "red"]}, {"model": "model-a"},
                  {"tags": ["red"], "model": "model-a"}):
            got = store.recall(keyword="kettle", limit=1, order=order, **f)
            assert [e.id for e in got.episodes] == [old.id] and got.total_matching == 1
    for none in ({"tags": ["home", "absent"]}, {"tags": "hom"}, {"tags": "HOME"},
                 {"model": "model"}, {"model": "model-b"}):
        assert store.recall(**none).total_matching == 0
    assert store.recall(tags=[], model="").total_matching == 31      # blank is no filter
    hits = search_episodes(store, "kettle whistles", limit=1, tags="home", model="model-a")
    assert [m.episode.id for m in hits] == [old.id] and hits[0].episode.model == "model-a"
    assert store.recall(tags=UserList(["home", "red"])).total_matching == 1
    for bad in ({"home": 1}, b"home", 3):
        with pytest.raises(ValueError, match="tags"):
            store.recall(tags=bad)


def test_metadata_of_any_shape_is_read_past(store, db):
    wanted = store.record("w", "decision", metadata={"tags": "home, red", "writer_model": "model-a"})
    for i, meta in enumerate(({"tags": 3, "writer_model": 4}, {"tags": [None, {"a": 1}]}, ["home"],
                              {"tags": ["half \ud83d"], "writer_model": "half \ud83d"},
                              {"n": float("nan"), "tags": ["other"]})):
        store.record(f"e{i}", "decision", metadata=meta)
    broken = [store.record(f"broken {i}", "decision").id for i in range(3)]
    conn = sqlite3.connect(db)
    register_writer_schema(conn)
    for ep_id, raw in zip(broken, ("{not json", "[" * 100_000, b"\xff\xfe\xff")):
        conn.execute("UPDATE episodes SET metadata = CAST(? AS TEXT) WHERE id = ?", (raw, ep_id))
    conn.commit()
    conn.close()
    assert [e.id for e in store.recall(tags="red").episodes] == [wanted.id]
    assert [e.id for e in store.recall(model="model-a").episodes] == [wanted.id]


def test_the_filters_match_only_metadata_the_episode_reads(store, db):
    """Text with a byte-order mark does not parse as an episode's metadata, so no filter
    matches it; the same JSON as a BLOB parses both ways."""
    as_text, as_blob = (store.record(f"r{i}", "decision").id for i in range(2))
    raw = '{"writer_model": "old", "tags": ["green"]}'
    conn = sqlite3.connect(db)
    register_writer_schema(conn)
    conn.execute("UPDATE episodes SET metadata = ? WHERE id = ?", ("\ufeff" + raw, as_text))
    conn.execute("UPDATE episodes SET metadata = ? WHERE id = ?", (raw.encode(), as_blob))
    conn.commit()
    conn.close()
    for found in (store.recall(model="old"), store.recall(tags="green")):
        assert [(e.id, e.model) for e in found.episodes] == [(as_blob, "old")]


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_the_filters_read_metadata_in_the_databases_own_encoding(db, encoding):
    conn = sqlite3.connect(db)
    conn.execute(f"PRAGMA encoding = '{encoding}'")
    conn.execute("CREATE TABLE t (x)")
    conn.execute("DROP TABLE t")
    conn.commit()
    conn.close()
    with Store(db) as s:
        wanted, marked = (s.record("kettle", "decision", metadata={"tags": ["café"]},
                                   model="model-a").id for _ in range(2))
        conn = sqlite3.connect(db)
        register_writer_schema(conn)
        assert conn.execute("PRAGMA encoding").fetchone()[0] == encoding
        conn.execute("UPDATE episodes SET metadata = char(65279) || metadata WHERE id = ?",
                     (marked,))
        conn.commit()
        conn.close()
        for found in (s.recall(tags="café"), s.recall(model="model-a")):
            assert [e.id for e in found.episodes] == [wanted]


@pytest.mark.parametrize("tag", ["red", "café"])
def test_utf16_bytes_stored_as_text_in_a_utf8_database_match_nothing(db, tag):
    with Store(db) as s:
        eid = s.record("kettle", "decision").id
        conn = sqlite3.connect(db)
        register_writer_schema(conn)
        conn.execute("UPDATE episodes SET metadata = CAST(? AS TEXT) WHERE id = ?",
                     (json.dumps({"tags": [tag]}, ensure_ascii=False).encode("utf-16-le"), eid))
        conn.commit()
        conn.close()
        found = s.recall(tags=tag)
        assert (found.episodes, found.total_matching) == ([], 0)


@pytest.mark.skipif(sys.platform == "win32", reason="arguments are text on Windows")
@pytest.mark.parametrize("flag", [b"--tag", b"--tags", b"--model"])
def test_the_cli_refuses_a_filter_that_is_not_utf8(db, flag):
    _cli(db, "init")
    for verb in ([b"search", b"kettle"], [b"recall", b"kettle"], [b"episodes"]):
        done = subprocess.run(
            [sys.executable, "-m", "anneal_memory.cli", "--db", str(db), *verb, flag, b"caf\xe9"],
            capture_output=True, env={**os.environ, "PYTHONPATH": str(_REPO)})
        assert done.returncode == 1 and done.stderr.startswith(b"Error: "), done


def test_a_tag_that_is_not_utf8_is_refused(store):
    with pytest.raises(ValueError, match="UTF-8"):
        store.recall(tags=["bad \ud83d"])
    reply = _recall_reply(store, tags=["bad \ud83d"])
    assert reply["isError"] and "UTF-8" in reply["content"][0]["text"], reply


def test_cli_search_recall_and_episodes_filter_before_the_limit_and_show_the_model(db):
    with Store(db) as s:
        old = s.record("kettle is blue", "decision", metadata={"tags": ["home", "red"]},
                       model="model-a", timestamp="2026-01-01T00:00:00Z")
        _newer_noise(s)
    for verb in (("search", "kettle"), ("recall", "kettle"), ("episodes",),
                 ("search", "blue whistling kettle")):            # the last: word by word
        for f in (("--tag", "home"), ("--tag", "home", "--tag", "red"), ("--tags", "home,red"),
                  ("--model", "model-a")):
            out = _cli(db, *verb, "--limit", "1", *f)
            assert old.id in out and "model: model-a" in out, (verb, f, out)
        assert old.id not in _cli(db, *verb, "--tags", "home,absent")
        assert old.id not in _cli(db, *verb, "--tags", "absent", "--tags", "home")  # every one
        assert old.id in _cli(db, *verb, "--tags", "home", "--tags", "red", "--tag", "home")
        assert old.id not in _cli(db, *verb, "--tag", "home,red")     # --tag is one tag
    assert "model:" not in _cli(db, "episodes", "--keyword", "note 3")
    data = json.loads(_cli(db, "search", "kettle", "--model", "model-a", "--json"))
    assert data["total_matching"] == 1 and data["episodes"][0]["metadata"]["writer_model"] == "model-a"
    # The variable labels what is written; it never narrows a search.
    assert "Found 31 " in _cli(db, "search", "kettle", model="model-a")


def test_mcp_recall_filters_before_the_limit_and_shows_the_model(store):
    old = store.record("kettle is blue", "decision", metadata={"tags": ["home", "red"]},
                       model="model-a", timestamp="2026-01-01T00:00:00Z")
    _newer_noise(store)
    for f in ({"tags": ["home"]}, {"tags": "home"}, {"model": "model-a"}):
        for kw in ({"keyword": "kettle"}, {}, {"keyword": "blue whistling kettle"}):
            text = _recall(store, limit=1, **f, **kw)
            assert f"({old.id})" in text and "[model: model-a]" in text, (f, kw, text)
            assert "Hint:" not in text                    # the newer matches are filtered out
    assert "No matching" in _recall(store, keyword="kettle", tags=["home", "absent"])
    assert "[model:" not in _recall(store, keyword="note 3")
    # Null and empty are a client's way to leave a field out.
    assert "Found 31" in _recall(store, limit=1, tags=None, model=None)
    assert "Found 31" in _recall(store, limit=1, tags=[], model="")
    for bad in ({"tags": 3}, {"tags": [3]}, {"model": 3}):
        assert Server(store)._tool_recall(bad)["isError"]


def test_a_filtered_mcp_recall_lists_no_replacement_from_outside_the_filter(store):
    was = store.record("kettle is blue", "decision")
    store.record("kettle is green", "decision", supersedes=[was.id])
    store.record("kettle is loud", "decision", model="model-a")
    assert "Replaced since" in _recall(store, keyword="kettle is")
    assert "Replaced since" not in _recall(store, keyword="kettle is", model="model-a")


def test_a_replacement_names_its_model(store):
    was = store.record("the kettle is blue", "decision")
    store.record("the kettle is green", "decision", supersedes=[was.id], model="model-a")
    assert "[model: model-a] replaces" in _recall(store, keyword="blue")


# -- round trip --

def test_export_then_import_keeps_the_label_and_adds_none(db, tmp_path):
    _cli(db, "init")
    _cli(db, "record", "labelled", "--model", "model-a", "--tags", "home")
    _cli(db, "record", "unlabelled")
    out, other = tmp_path / "out.json", tmp_path / "other.db"
    _cli(db, "export", "--format", "json", "-o", str(out))
    assert "Model: model-a" in _cli(db, "export", "--format", "markdown")
    _cli(other, "init")
    _cli(other, "import", str(out), model="model-b")      # the importer wrote none of these
    with Store(other, read_only=True) as s:
        assert {e.content: e.metadata for e in s.recall().episodes} == {
            "labelled": {"tags": ["home"], "writer_model": "model-a"}, "unlabelled": None}
