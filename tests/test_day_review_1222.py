"""Day review 1222: each test is a failure reproduced on 82c0486, the reviewed commit,
but the last, which covers one that bf1f4d5 brought in."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from anneal_memory import Store

_REPO = Path(__file__).resolve().parent.parent


def _cli(db, *argv):
    env = {k: v for k, v in os.environ.items() if k != "ANNEAL_MEMORY_MODEL"}
    env["PYTHONPATH"] = str(_REPO)
    return subprocess.run(
        [sys.executable, "-m", "anneal_memory.cli", "--db", str(db), *argv],
        capture_output=True, timeout=120, env=env)


def _tags(db):
    done = _cli(db, "episodes", "--json")
    assert done.returncode == 0, done.stderr
    return [e["metadata"].get("tags") if e["metadata"] else None
            for e in json.loads(done.stdout)["episodes"]]


def test_a_repeated_record_tags_keeps_every_tag(tmp_path):
    db = tmp_path / "m.db"
    assert _cli(db, "init").returncode == 0
    done = _cli(db, "record", "kettle one", "--tags", "alpha", "--tags", "beta,gamma")
    assert done.returncode == 0, done.stderr
    assert _tags(db) == [["alpha", "beta", "gamma"]]
    found = _cli(db, "search", "kettle", "--tag", "alpha")
    assert b"kettle one" in found.stdout, found


@pytest.mark.skipif(sys.platform == "win32", reason="arguments are text on Windows")
@pytest.mark.parametrize("argv", [
    [b"search", b"caf\xe9"],
    [b"recall", b"caf\xe9"],
    [b"search", b"kettle", b"--source", b"caf\xe9"],
    [b"episodes", b"--keyword", b"caf\xe9"],
    [b"episodes", b"--source", b"caf\xe9"],
])
def test_search_and_episodes_refuse_text_that_is_not_utf8(tmp_path, argv):
    db = tmp_path / "m.db"
    assert _cli(db, "init").returncode == 0
    done = _cli(db, *argv)
    assert done.returncode == 1 and done.stderr.startswith(b"Error: "), done
    assert b"Traceback" not in done.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="arguments are text on Windows")
def test_record_refuses_a_tag_that_is_not_utf8(tmp_path):
    db = tmp_path / "m.db"
    assert _cli(db, "init").returncode == 0
    done = _cli(db, "record", "kettle two", "--type", "decision", "--tags", b"ok,caf\xe9")
    assert done.returncode == 1 and done.stderr.startswith(b"Error: "), done
    assert b"Nothing was recorded" in done.stderr
    assert _tags(db) == []


@pytest.mark.skipif(sys.platform == "win32",
                    reason="Windows does not remove a process's current directory")
def test_a_tempdir_the_program_set_is_used_from_a_removed_directory(tmp_path, monkeypatch):
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.delenv(name, raising=False)
    chosen, gone = tmp_path / "chosen", tmp_path / "gone"
    chosen.mkdir()
    gone.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(chosen))
    monkeypatch.chdir(gone)
    gone.rmdir()
    with Store(":memory:") as store:
        assert store.continuity_path.parent.parent == chosen.resolve()
    assert os.listdir(chosen) == []


@pytest.mark.skipif(sys.platform == "win32",
                    reason="tempfile's fallback to the current directory is tested on POSIX")
def test_a_current_directory_whose_name_cannot_be_read_is_still_refused(tmp_path, monkeypatch):
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.delenv(name, raising=False)
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    monkeypatch.setattr(tempfile, "tempdir", str(here))

    def unreadable():
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "getcwd", unreadable)
    with Store(":memory:") as store:
        assert here.resolve() not in store.continuity_path.resolve().parents
    assert os.listdir(here) == []
