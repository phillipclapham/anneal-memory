"""token-add / token-revoke rewrite the token file: the new file (and the lock file
beside it) keeps the old file's mode capped at owner rw + group r, and run as root
its owner and group, so a server reading it as another user keeps access (F20)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from anneal_memory import remote

posix = pytest.mark.skipif(os.name != "posix", reason="POSIX modes")


@posix
@pytest.mark.parametrize("token_mode,want", [(0o600, 0o600), (0o640, 0o640),
                                             (0o644, 0o640), (0o666, 0o640),
                                             (0o400, 0o600)])
def test_add_and_revoke_keep_the_token_files_mode_capped_at_group_read(
        tmp_path: Path, token_mode, want):
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    tokens.chmod(token_mode)
    remote.token_add(tokens, "second")
    assert tokens.stat().st_mode & 0o777 == want
    remote.token_revoke(tokens, "first")
    assert tokens.stat().st_mode & 0o777 == want
    assert set(remote.load_tokens(tokens)) == {"second"}


@posix
def test_a_new_token_file_and_its_lock_are_still_owner_only(tmp_path: Path):
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    assert tokens.stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "tokens.lock").stat().st_mode & 0o777 == 0o600


@posix
def test_a_lock_file_made_beside_a_group_readable_token_file_takes_its_mode(tmp_path: Path):
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    tokens.chmod(0o640)
    (tmp_path / "tokens.lock").unlink()
    remote.token_add(tokens, "second")
    assert (tmp_path / "tokens.lock").stat().st_mode & 0o777 == 0o640


def test_run_as_root_the_new_file_and_the_lock_go_to_the_token_files_owner(
        tmp_path: Path, monkeypatch):
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    (tmp_path / "tokens.lock").unlink()
    st = tokens.stat()
    chowned = []
    monkeypatch.setattr(remote.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(remote.os, "fchown",
                        lambda fd, uid, gid: chowned.append((os.fstat(fd).st_ino, uid, gid)),
                        raising=False)
    remote.token_add(tokens, "second")
    lock_ino = (tmp_path / "tokens.lock").stat().st_ino
    assert sorted(chowned) == sorted([(lock_ino, st.st_uid, st.st_gid),
                                      (tokens.stat().st_ino, st.st_uid, st.st_gid)])
    chowned.clear()
    remote.token_revoke(tokens, "first")
    assert (tokens.stat().st_ino, st.st_uid, st.st_gid) in chowned
    chowned.clear()
    monkeypatch.setattr(remote.os, "geteuid", lambda: 1000, raising=False)
    remote.token_add(tokens, "third")
    assert chowned == []  # not root: no chown


def test_run_as_root_the_first_token_file_is_not_handed_to_anyone(tmp_path: Path, monkeypatch):
    chowned = []
    monkeypatch.setattr(remote.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(remote.os, "fchown", lambda fd, uid, gid: chowned.append((uid, gid)),
                        raising=False)
    remote.token_add(tmp_path / "tokens", "first")
    assert chowned == []  # no old file: no owner to keep


def test_without_geteuid_fchown_or_fchmod_a_token_is_still_added(tmp_path: Path, monkeypatch):
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    for name in ("geteuid", "fchown", "fchmod"):
        monkeypatch.delattr(remote.os, name, raising=False)
    remote.token_add(tokens, "second")
    assert set(remote.load_tokens(tokens)) == {"first", "second"}


def _old_with(path: Path, *, gid: int) -> os.stat_result:
    fields = list(os.stat(path))
    fields[5] = gid  # st_gid
    return os.stat_result(fields)


@posix
def test_an_editor_in_the_token_files_group_keeps_that_group(tmp_path: Path, capsys):
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    others = [g for g in os.getgroups() if g != tokens.stat().st_gid]
    if not others:
        pytest.skip("needs a second group")
    os.chown(tokens, -1, others[0])
    tokens.chmod(0o640)
    remote.token_add(tokens, "second")
    assert (tokens.stat().st_gid, tokens.stat().st_mode & 0o777) == (others[0], 0o640)
    assert capsys.readouterr().err == ""


@posix
def test_a_group_the_editor_cannot_keep_gets_no_read_and_is_said(
        tmp_path: Path, monkeypatch, capsys):
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    tokens.chmod(0o640)
    old = _old_with(tokens, gid=tokens.stat().st_gid + 1)
    real_stat = os.stat
    monkeypatch.setattr(remote.os, "stat",
                        lambda p, *a, **k: old if Path(p) == tokens else real_stat(p, *a, **k))

    def refused(fd, uid, gid):
        raise PermissionError("not a member")

    monkeypatch.setattr(remote.os, "fchown", refused)
    remote.token_add(tokens, "second")
    monkeypatch.undo()
    # Group read on the editor's own group would be a new reader, not the server.
    assert tokens.stat().st_mode & 0o777 == 0o600
    assert "may no longer be able to read" in capsys.readouterr().err


@posix
def test_run_as_root_a_symlinked_lock_file_is_not_followed(tmp_path: Path, monkeypatch):
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    victim = tmp_path / "victim"
    victim.write_text("x")
    (tmp_path / "tokens.lock").unlink()
    (tmp_path / "tokens.lock").symlink_to(victim)
    chowned = []
    monkeypatch.setattr(remote.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(remote.os, "fchown", lambda fd, uid, gid: chowned.append(fd),
                        raising=False)
    with pytest.raises(OSError):
        remote.token_add(tokens, "second")
    assert chowned == []


@posix
def test_a_lock_file_already_there_keeps_its_own_permissions(tmp_path: Path):
    """Two editors in one group share it at 0660; narrowing it shut the other out."""
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    tokens.chmod(0o640)
    lock = tmp_path / "tokens.lock"
    lock.chmod(0o660)
    remote.token_add(tokens, "second")
    assert lock.stat().st_mode & 0o777 == 0o660


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="POSIX modes, not root")
def test_a_lock_file_that_may_only_be_read_still_takes_an_edit(tmp_path: Path):
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    (tmp_path / "tokens.lock").chmod(0o400)
    remote.token_add(tokens, "second")
    assert set(remote.load_tokens(tokens)) == {"first", "second"}


@posix
def test_the_access_kept_is_the_token_files_as_it_is_once_the_lock_is_held(
        tmp_path: Path, monkeypatch):
    """The editor we wait for makes the file group-readable before we hold the lock."""
    fcntl = pytest.importorskip("fcntl")
    tokens = tmp_path / "tokens"
    real = fcntl.flock

    def the_other_editor_finishes_first(fd, op):
        real(fd, op)
        tokens.write_text("")
        tokens.chmod(0o640)

    monkeypatch.setattr(fcntl, "flock", the_other_editor_finishes_first)
    remote.token_add(tokens, "second")
    assert tokens.stat().st_mode & 0o777 == 0o640


@posix
def test_run_as_root_a_shared_lock_root_owns_is_left_alone(tmp_path: Path, monkeypatch):
    """Only an owner-only lock of root's shuts the token's owner out; one the group can
    open was set up that way."""
    tokens = tmp_path / "tokens"
    remote.token_add(tokens, "first")
    lock = tmp_path / "tokens.lock"
    lock.chmod(0o660)
    lock_ino, real, chowned = lock.stat().st_ino, os.fstat, []

    def fstat(fd):
        st = real(fd)
        if st.st_ino != lock_ino:
            return st
        return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, 0, st.st_gid,
                               st.st_size, st.st_atime, st.st_mtime, st.st_ctime))

    monkeypatch.setattr(remote.os, "fstat", fstat)
    monkeypatch.setattr(remote.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(remote.os, "fchown", lambda fd, uid, gid: chowned.append(real(fd).st_ino),
                        raising=False)
    remote.token_add(tokens, "second")
    assert lock_ino not in chowned and lock.stat().st_mode & 0o777 == 0o660
