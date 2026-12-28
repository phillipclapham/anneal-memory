"""anneal-memory#71: ``claim_baton`` refuses a memory file whose directory is not a
directory as plainly as one whose directory is gone, and keeps the OS's own error type and
errno for each."""

from __future__ import annotations

import errno
import os
import sys
from pathlib import Path

import pytest

from anneal_memory import sessions

_UNDER_A_FILE_TYPE = FileNotFoundError if sys.platform == "win32" else NotADirectoryError
_UNDER_A_FILE_ERRNO = errno.ENOENT if sys.platform == "win32" else errno.ENOTDIR


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.mark.parametrize("take", [False, True])
@pytest.mark.parametrize("parts", [("f",), ("f", "sub")],
                         ids=["directory-is-a-file", "directory-below-a-file"])
def test_a_memory_file_under_a_file_is_refused_plainly(tmp_path, parts, take):
    # Before: the bare "[Errno 20] Not a directory" of the lock file or of the folder check.
    (tmp_path / "f").write_text("")
    before = _tree(tmp_path)
    path = tmp_path.joinpath(*parts, "memory.continuity.md")
    with pytest.raises(_UNDER_A_FILE_TYPE) as raised:
        sessions.claim_baton(path, "desk", take=take)
    message = str(raised.value)
    assert raised.value.errno == _UNDER_A_FILE_ERRNO
    assert "claim_baton: the memory file's directory is not a directory" in message, message
    assert "so no store is there to claim the baton for" in message, message
    assert "does not exist" not in message, message
    assert _tree(tmp_path) == before
    assert (tmp_path / "f").read_text() == ""


@pytest.mark.skipif(sys.platform == "win32", reason="os.devnull is NUL, not a file path")
def test_a_memory_file_below_os_devnull_is_refused_plainly():
    # An in-memory store with no temporary directory has its side files below os.devnull.
    path = Path(os.devnull) / "no-temporary-directory" / "memory.continuity.md"
    with pytest.raises(NotADirectoryError) as raised:
        sessions.claim_baton(path, "desk")
    assert raised.value.errno == errno.ENOTDIR
    assert "the memory file's directory is not a directory" in str(raised.value)


def test_a_missing_directory_is_refused_as_before(tmp_path):
    before = _tree(tmp_path)
    with pytest.raises(FileNotFoundError) as raised:
        sessions.claim_baton(tmp_path / "gone" / "memory.continuity.md", "desk")
    assert raised.value.errno == errno.ENOENT
    assert raised.value.strerror == (
        "claim_baton: the memory file's directory does not exist, so no store is there "
        "to claim the baton for (an in-memory store's folder is removed when it closes; "
        "a new one prints its own claim)")
    assert raised.value.filename == str((tmp_path / "gone").resolve())
    assert _tree(tmp_path) == before
