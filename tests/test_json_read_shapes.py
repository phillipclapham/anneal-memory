"""A file or line that parses badly (deep nesting, a huge integer, a wrong
shape) is a clean refusal at each reader, never an escaping exception
(Diogenes 12-04: the json.loads sibling sites 5221312 left unaudited)."""

from __future__ import annotations

import io
import json
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest

from anneal_memory import Store
from anneal_memory.cli import cmd_import
from anneal_memory.migration import read_marker
from anneal_memory.server import Server

DEEP = "[" * 200_000
_LIMIT = getattr(sys, "get_int_max_str_digits", lambda: 0)()
# one digit past the interpreter's own limit; without a limit the case cannot fail
HUGE_INT = '{"a": ' + "9" * (_LIMIT + 1) + "}"
needs_limit = pytest.mark.skipif(_LIMIT == 0, reason="no int digit limit on this Python")


@pytest.mark.parametrize("body", [DEEP, pytest.param(HUGE_INT, marks=needs_limit), '"x"', "[]"], ids=["deep", "huge-int", "string", "list"])
def test_read_marker_never_raises(tmp_path: Path, body: str) -> None:
    m = tmp_path / "memory.migrate.json"
    m.write_text(body)
    assert read_marker(m) is None


@pytest.mark.parametrize("body", [DEEP, pytest.param(HUGE_INT, marks=needs_limit), "[1, 2]"], ids=["deep", "huge-int", "list"])
def test_meta_sidecar_reader_refuses_cleanly(tmp_path: Path, body: str) -> None:
    p = tmp_path / "x.continuity.meta.json"
    p.write_text(body)
    assert Store._read_meta_file_json(p) is None


@pytest.mark.parametrize(
    "payload", [b"[1, 2]", b"\xff\xfe", DEEP.encode(), pytest.param(HUGE_INT.encode(), marks=needs_limit)],
    ids=["list", "non-utf8", "deep", "huge-int"],
)
def test_cli_import_wrong_shape_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], payload: bytes
) -> None:
    f = tmp_path / "in.json"
    f.write_bytes(payload)
    db = str(tmp_path / "m.db")
    Store(db).close()
    args = Namespace(db=db, project_name="Agent", json=False, path=str(f))
    with pytest.raises(SystemExit) as exc:
        cmd_import(args)
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("Error:"), err


def test_stdio_non_object_line_is_invalid_request_not_parse_error(tmp_path: Path) -> None:
    server = Server(Store(str(tmp_path / "s.db")))
    ping = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
    out = io.StringIO()
    with patch("sys.stdin", io.StringIO("[1, 2]\n42\n" + DEEP + "\n" + ping + "\n")), patch(
        "sys.stdout", out
    ):
        server.run()
    lines = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [ln["error"]["code"] for ln in lines[:3]] == [-32600, -32600, -32700]
    assert lines[3]["id"] == 1


@pytest.mark.parametrize("method", ["[]", "{}"])
def test_stdio_unhashable_method_does_not_end_the_server(tmp_path: Path, method: str) -> None:
    server = Server(Store(str(tmp_path / "s.db")))
    bad = '{"jsonrpc": "2.0", "id": 7, "method": ' + method + "}"
    ping = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
    out = io.StringIO()
    with patch("sys.stdin", io.StringIO(bad + "\n" + ping + "\n")), patch("sys.stdout", out):
        server.run()
    lines = [json.loads(x) for x in out.getvalue().splitlines()]
    assert lines[0]["id"] == 7 and lines[0]["error"]["code"] == -32600
    assert lines[1]["id"] == 1 and "result" in lines[1]


@pytest.mark.parametrize("body", [DEEP, pytest.param(HUGE_INT, marks=needs_limit)], ids=["deep", "huge-int"])
def test_load_meta_sidecar_odd_json_reads_as_defaults(tmp_path: Path, body: str) -> None:
    store = Store(str(tmp_path / "m.db"))
    store.meta_path.write_text(body)
    fresh = Store(str(tmp_path / "fresh.db"))
    assert store.load_meta() == fresh.load_meta()  # the defaults, not a raise
    fresh.close()
    store.close()


@pytest.mark.parametrize(
    "doc",
    [
        {"anneal_memory_export": True, "format_version": "2"},
        {"anneal_memory_export": True, "episodes": 5},
        {"anneal_memory_export": True, "episodes": [1, "ab"]},
        {"anneal_memory_export": True, "episodes": [{"content": "x", "type": "observation"}, 7]},
    ],
    ids=["version-str", "episodes-int", "episodes-non-dict", "good-then-bad"],
)
def test_cli_import_nested_wrong_shape_has_no_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], doc: dict
) -> None:
    f = tmp_path / "in.json"
    f.write_text(json.dumps(doc))
    db = str(tmp_path / "m.db")
    Store(db).close()
    args = Namespace(db=db, project_name="Agent", json=False, path=str(f))
    with pytest.raises(SystemExit) as exc:
        cmd_import(args)
    assert exc.value.code == 1
    assert capsys.readouterr().err.startswith("Error:")


def test_cli_import_a_directory_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = str(tmp_path / "m.db")
    Store(db).close()
    args = Namespace(db=db, project_name="Agent", json=False, path=str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        cmd_import(args)
    assert exc.value.code == 1
    assert capsys.readouterr().err.startswith("Error:")


def test_stdio_unhashable_method_without_id_is_still_answered(tmp_path: Path) -> None:
    server = Server(Store(str(tmp_path / "s.db")))
    out = io.StringIO()
    with patch("sys.stdin", io.StringIO('{"jsonrpc": "2.0", "method": []}\n')), patch("sys.stdout", out):
        server.run()
    reply = json.loads(out.getvalue())
    assert reply["id"] is None and reply["error"]["code"] == -32600


@pytest.mark.parametrize("version", ["\u00b2", "9" * 4400])
def test_migration_version_parse_survives_odd_digits(version: str) -> None:
    from anneal_memory.migration import _version_tuple  # noqa: PLC0415

    _version_tuple(version)  # does not raise
