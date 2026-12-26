"""A record refused by its state key names commands that run (F23): the holder's
id in `state --unset` and `trust`, on this store's --db, or for an in-memory store
the library calls."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from anneal_memory import Store
from anneal_memory.store import SupersessionError


def _split(cmd: str, nt: bool = os.name == "nt") -> list[str]:
    # As the printing platform's shell splits it (as tests/test_cancel_texts.py does):
    # a Windows path prints with list2cmdline's bare backslashes, which a POSIX split eats.
    if nt:
        return [a.strip('"') for a in shlex.split(cmd, posix=False)]
    return shlex.split(cmd)


def _commands(message: str) -> list[list[str]]:
    return [_split(c)[1:] for c in re.findall(r"`(anneal-memory [^`]*)`", message)]


def _run(argv: list[str]) -> subprocess.CompletedProcess:
    """A printed command, run as the program runs it (the operator's yes for a
    trust raise given by ANNEAL_OPERATOR, as on a terminal)."""
    return subprocess.run([sys.executable, "-m", "anneal_memory.cli", *argv],
                          capture_output=True, text=True,
                          env={**os.environ, "ANNEAL_OPERATOR": "1"})


def test_a_backdated_record_under_a_lower_trust_holder_names_runnable_commands(
        tmp_path: Path):
    db = tmp_path / "memory.db"
    with Store(db) as s:
        holder = s.record("kettle colour is blue", "decision", state_key="kettle",
                          trust="external")
        with pytest.raises(SupersessionError) as err:
            s.record("kettle colour is green", "decision", state_key="kettle",
                     timestamp="2020-01-01T00:00:00Z")
    message = str(err.value)
    assert "anneal state" not in message and "anneal trust" not in message
    unset, trust = _commands(message)
    assert unset == ["--db", str(db), "state", "--unset", holder.id]
    assert trust == ["--db", str(db), "trust", holder.id, "agent"]
    done = _run(trust)
    assert done.returncode == 0, done.stderr
    with Store(db) as s:
        assert s.effective_trust_map([holder.id]).get(holder.id, "agent") == "agent"
        s.record("kettle colour is green", "decision", state_key="kettle",
                 timestamp="2020-01-01T00:00:00Z")  # unstuck


def test_the_unset_command_unsticks_the_slot(tmp_path: Path):
    db = tmp_path / "memory.db"
    with Store(db) as s:
        holder = s.record("kettle colour is blue", "decision", state_key="kettle")
        with pytest.raises(SupersessionError) as err:
            s.record("kettle colour is green", "decision", state_key="kettle",
                     trust="external")
    [unset] = _commands(str(err.value))  # raising the holder could not help
    done = _run(unset)
    assert done.returncode == 0, done.stderr
    with Store(db) as s:
        s.record("kettle colour is green", "decision", state_key="kettle", trust="external")


def test_an_in_memory_store_names_the_library_calls():
    with Store(":memory:") as s:
        holder = s.record("kettle colour is blue", "decision", state_key="kettle",
                          trust="external")
        with pytest.raises(SupersessionError) as err:
            s.record("kettle colour is green", "decision", state_key="kettle",
                     timestamp="2020-01-01T00:00:00Z")
        message = str(err.value)
        assert f"`store.clear_state_key({holder.id!r})`" in message
        assert f"`store.set_trust({holder.id!r}, 'agent')`" in message
        s.set_trust(holder.id, "agent")
        s.record("kettle colour is green", "decision", state_key="kettle",
                 timestamp="2020-01-01T00:00:00Z")


def test_no_trust_command_that_would_lower_the_holder_or_change_nothing(tmp_path: Path):
    """An operator-class holder derived from an external page reads external: raising it
    changes nothing, and the command printed lowered it to agent (codex, 12-26)."""
    with Store(tmp_path / "memory.db", trust_ceiling="operator") as s:
        page = s.record("a page says the kettle is blue", "observation", trust="external")
        s.record("kettle colour is blue", "decision", state_key="kettle",
                 trust="operator", derived_from=[page.id])
        with pytest.raises(SupersessionError) as err:
            s.record("kettle colour is green", "decision", state_key="kettle",
                     timestamp="2020-01-01T00:00:00Z")
    message = str(err.value)
    assert len(_commands(message)) == 1 and " trust " not in message, message
