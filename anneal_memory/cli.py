"""CLI interface for anneal-memory.

Operator interface for inspecting, debugging, and managing agent memory.
Thin wrapper over Store — all logic lives in the library.

Usage:
    anneal-memory status                          # Store overview
    anneal-memory episodes --since 3d --type observation
    anneal-memory get abc123                      # Single episode by ID
    anneal-memory continuity                      # Print continuity file
    anneal-memory record "Discovered X" --type observation
    anneal-memory search "pattern"
    anneal-memory verify                          # Audit trail integrity
    anneal-memory delete abc123
    anneal-memory prune --older-than 90           # Prune old episodes
    anneal-memory prepare-wrap                    # Get compression package (agent-driven)
    anneal-memory save-continuity cont.md         # Save agent's compression (validated)
    anneal-memory init                            # Initialize new store
    anneal-memory serve                           # Start MCP server
    anneal-memory export --format json -o out.json  # Export store data
    anneal-memory import out.json                 # Import from export
    anneal-memory audit --since 3d --event record # Read audit trail
    anneal-memory diff --wraps 5                  # Wrap metric progression
    anneal-memory stats                           # Detailed analytics
    anneal-memory history --limit 10              # Wrap history timeline
    anneal-memory migrate check                   # Self-migration proposals for your core files
    anneal-memory migrate ack                     # Record core files reconciled to this version

Environment variables:
    ANNEAL_MEMORY_DB       Default database path (overridden by --db)
    ANNEAL_MEMORY_SOURCE   Default source for 'record' command (overridden by --source)
Zero dependencies beyond Python stdlib.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import errno
import json
import logging
import os
import re
import sqlite3
import stat
import time
import unicodedata
import uuid
import warnings
import sys
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, NoReturn, cast

from . import __version__
from . import sessions
from ._fsdir import _fsync_dir
from ._retention import retention_days_arg
from .audit import (
    AuditVerifyResult,
    AuditTrail,
    _CORRUPT_MANIFEST as _CORRUPT_AUDIT_MANIFEST,
    _ManifestNewer as _AuditManifestNewer,
    _UNPARSEABLE_JSON as _UNPARSEABLE_AUDIT_JSON,
    _iter_lines as _iter_audit_lines,
    _markers_in as _markers_in_audit,
    _parse_manifest_bytes as _parse_audit_manifest_bytes,
    _read_regular_bytes as _read_audit_bytes,
    _require_entry_dict as _require_audit_entry_dict,
    _signatures_match as _audit_signatures_match,
    _stat_signature as _audit_stat_signature,
    _unmanifested_sealed_names as _unmanifested_audit_names,
    _repair_command,
    set_aside_report_lines,
)


def _audit_file_names(audit_dir: Path, stem: str) -> frozenset[str] | None:
    """The ``<stem>.audit.*`` names in ``audit_dir`` (empty when the directory is
    absent, None when it cannot be listed). Other files, such as the database's
    ``-wal``/``-shm``, change during ordinary writes and are not part of the trail."""
    try:
        return frozenset(p.name for p in audit_dir.iterdir() if p.name.startswith(f"{stem}.audit."))
    except FileNotFoundError:
        return frozenset()
    except OSError:
        return None
from .continuity import (
    _db_arg,
    _session_id_flag,
    _shell_arg,
    format_wrap_package_text,
    lease_refusal_text,
    prepare_wrap as _lib_prepare_wrap,
    validated_save_continuity as _lib_validated_save_continuity,
)
from .retrieval import EpisodeMatch, extract_keywords, search_episodes_counted
from .migration import (
    _ack_key,
    _version_tuple,
    marker_path_for,
    pending_migrations,
    read_marker,
    write_marker,
)
from .spores import (
    ALL_ASCEND_KINDS,
    ALL_DESCEND_KINDS,
    VALID_GERMINATIONS,
    VALID_TIERS,
    VALID_TYPES,
    SporeDict,
    SporeError,
    SporeSchemaError,
    SporeStore,
    germination_tier,
)
from .store import (
    _instant_sort_key,
    _model_label,
    _parsed_utc,
    _recall_cutoff,
    _tag_filter,
    AnnealMemoryError,
    StorePathError,
    _anchored_path,
    _is_in_memory,
    connect as sqlite_connect,
    sqlite_path,
    Store,
    StoreDatabaseError,
    _NewerSidecarError,
    _is_write_lock_contention,
    StoreError,
    WrapInProgressError,
    WrapCancelBoundError,
    WrapCancelGatedError,
    SupersessionError,
    WrapOwnershipError,
    WrapRevertRefused,
    LeaseFencedError,
    _WRAP_TOKEN_RE,
    normalize_state_key,
)
from .types import (
    DEFAULT_TRUST,
    TRUST_LEVELS,
    EpisodeType,
    _is_utf8,
    metadata_model,
    trust_rank,
)


# -- Time parsing --

_TIME_PATTERN = re.compile(r"^(\d+)([smhdw])$")

_TIME_UNITS = {
    "s": "seconds",
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}


def _quoted_for_error(value: str) -> str:
    """The user's value, quoted for an error message. The cut is on the rendered
    form (repr expands a control character to four characters), so a pasted
    amount of thousands of digits or control characters cannot fill the terminal."""
    rendered = repr(value)
    if len(rendered) <= 46:
        return rendered  # the cut below yields at most 46, so a shorter value is kept whole
    # Cut between characters, never inside an escape (a cut at index 42 of
    # '\x01\x01...' would end on a dangling backslash)
    quote = rendered[0]
    body = ""
    for ch in value:
        piece = repr(ch)[1:-1]
        if ch == quote:
            piece = "\\" + ch
        if len(body) + len(piece) > 41:
            break
        body += piece
    return quote + body + "..." + quote  # close with the same quote repr opened with


def parse_duration(value: str) -> str:
    """Parse a human duration like '3d', '24h', '1w' into ISO 8601 UTC timestamp.

    Returns an ISO timestamp representing (now - duration), or the ISO timestamp given
    in the store's UTC form (a date alone as it is), since ``audit --since`` compares it
    as text. A value that is neither a duration nor an ISO timestamp raises ValueError,
    and so does a duration too large to represent.
    """
    match = _TIME_PATTERN.match(value.strip().lower())
    if not match:
        # Try parsing as ISO timestamp directly
        try:
            cutoff = _recall_cutoff(value, "time")
        except ValueError:
            cutoff = None
        if not cutoff:
            raise ValueError(
                f"Invalid duration: {_quoted_for_error(value)}. "
                f"Use format like '3d', '24h', '1w', or an ISO 8601 timestamp."
            )
        return cutoff

    try:
        # The pattern matched digits, so int() refuses only a string past Python's
        # integer digit limit: a too-large amount, not a malformed one
        amount = int(match.group(1))
    except ValueError:
        raise ValueError("Duration too large. Use a smaller amount.") from None
    try:
        unit = _TIME_UNITS[match.group(2)]
        delta = timedelta(**{unit: amount})
        since = datetime.now(timezone.utc) - delta
    except OverflowError:
        raise ValueError(f"Duration too large: {_quoted_for_error(value)}. Use a smaller amount.") from None
    # %Y is not zero-padded on glibc, so a year before 1000 would print as "700-..."
    # and sort after "2026-..." as a string; pad the year here
    return f"{since.year:04d}" + since.strftime("-%m-%dT%H:%M:%S.%fZ")


def _prune_days(value: str) -> int:
    """argparse type for ``prune --older-than``: whole days from 0 to 365000.
    Past about 739000 the cutoff falls before year 1 (OverflowError) and a
    negative raised ValueError. The bound and the cutoff builder (which pads
    the year, since glibc's ``%Y`` does not) live in ``_retention``; this only
    words the usage error for the flag."""
    return retention_days_arg(value, f"invalid day count: {_quoted_for_error(value)}")


def _duration_or_exit(value: str) -> str:
    """``parse_duration`` for a command flag: a bad or too-large value is a
    one-line refusal and exit 1, not a traceback."""
    try:
        return parse_duration(value)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


# -- Output formatting --

# Output nested deeper than this is written on one line. Indenting it raises
# RecursionError on Python 3.12 and grows with the square of the depth, and
# episode metadata an agent recorded can be nested that deep.
_MAX_INDENT_DEPTH = 100


def _nested_past(data: Any, limit: int) -> bool:
    """True when ``data`` holds containers nested more than ``limit`` deep.
    Walks with its own stack of iterators: a recursive walk would fail on the
    input it is looking for, and the stack holds one entry per level, not per
    item."""
    stack = [iter((data,))]
    while stack:
        for value in stack[-1]:
            if isinstance(value, dict):
                children: Any = value.values()
            elif isinstance(value, (list, tuple)):
                children = value
            else:
                continue
            if len(stack) > limit:
                return True
            stack.append(iter(children))
            break
        else:
            stack.pop()
    return False


def _json_text(data: Any) -> str:
    """``data`` as the CLI prints it: indented, or on one line when too deep."""
    indent = None if _nested_past(data, _MAX_INDENT_DEPTH) else 2
    return json.dumps(data, indent=indent, default=str)


def _print_json(data: Any) -> None:
    """Print JSON to stdout."""
    print(_json_text(data))


def _format_timestamp(ts: str | None) -> str:
    """Format an ISO timestamp for human display."""
    if not ts:
        return "never"
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        dt = (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        delta = now - dt
        total_sec = delta.total_seconds()
        if total_sec < 0:
            return f"in the future ({dt.strftime('%Y-%m-%d %H:%M')} UTC)"
        if total_sec < 60:
            return f"{int(total_sec)}s ago"
        elif total_sec < 3600:
            return f"{int(total_sec / 60)}m ago"
        elif total_sec < 86400:
            return f"{int(total_sec / 3600)}h ago"
        else:
            return f"{delta.days}d ago ({dt.strftime('%Y-%m-%d %H:%M')} UTC)"
    except (ValueError, TypeError, OverflowError):  # a year-9999 offset leaves the range
        return ts or "unknown"


def _truncate(text: str, max_len: int = 80) -> str:
    """Truncate text with ellipsis."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


_DEFAULT_DB = "~/.anneal-memory/memory.db"


def _default_db() -> str:
    """Get the default database path (env var or ~/.anneal-memory/memory.db).

    Returned unexpanded when no home directory can be found (a launcher with a
    minimal environment, or a container uid with no passwd entry), so building
    the parser never needs one. Until 2026-10-12 it expanded here and crashed
    every invocation at startup, ``--db`` included; now only a command that
    opens the default path needs a home, and :func:`_db_path` says so.
    """
    env_db = os.environ.get("ANNEAL_MEMORY_DB")
    if env_db:
        return env_db
    try:
        return str(Path(_DEFAULT_DB).expanduser())
    except RuntimeError:
        return _DEFAULT_DB


def _db_path(db: str, *, in_memory_ok: bool = False) -> Path:
    """``--db`` with ``~`` expanded, or exit 1 naming the fix when it cannot be
    (no home directory, or a ``~user`` naming no user). An in-memory database is
    refused too: it would end with the command, so only a running server takes one
    (``in_memory_ok``)."""
    if not in_memory_ok:
        _refuse_in_memory_db(db)
    try:
        return Path(db).expanduser()
    except RuntimeError as exc:
        _refuse_unexpandable_db(db, exc)


def _refuse_in_memory_db(db: str) -> None:
    if not _is_in_memory(db):
        return
    print(
        "Error: ':memory:' is an in-memory database, which is gone as soon as this "
        "command ends, so there is nothing here to create, read or change. Pass --db "
        "with a file path. An in-memory store works inside one process: the library's "
        "Store(':memory:'), or the MCP server (the serve command).",
        file=sys.stderr,
    )
    sys.exit(1)


def _refuse_unexpandable_db(db: str, exc: RuntimeError) -> NoReturn:
    print(
        f"Error: cannot inspect the database path {db}: {exc} "
        "Pass --db with a full path or set ANNEAL_MEMORY_DB.",
        file=sys.stderr,
    )
    sys.exit(1)


# -- Shared --json argparse parent --

def _json_parent() -> argparse.ArgumentParser:
    """Create a parent parser with --json flag for subcommands.

    Uses argparse.SUPPRESS as default so the subparser's --json doesn't
    overwrite the top-level --json=True when both are present.
    Allows both `anneal-memory --json status` and `anneal-memory status --json`.
    """
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Output in JSON format",
    )
    return parent


# -- Store factory --

_DB_ABSENT_ERRNOS = (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP)
_DB_ABSENT_WINERRORS = (21, 123, 1921)  # not ready, invalid name, link cycle


def _existing_db_path(args: argparse.Namespace, *, require_file: bool = False) -> Path:
    """The --db path, or exit 1 when no database is there. Every command that opens
    the episodic store through ``_open_store`` refuses a missing path here; ``init``,
    ``migrate`` does its own check. A command that reads files derived
    from this path rather than the database itself passes ``require_file=True`` and a
    directory is refused too. Checked once, with one stat,
    when the command starts: a database removed after that point is not noticed.
    Whether an existing file is THIS store is not decided here: a check that guesses
    at it from the file's contents refused real stores and accepted impostors."""
    _refuse_in_memory_db(args.db)
    exists = is_file = False
    db_path = Path(args.db)
    try:
        db_path = db_path.expanduser()
        st = db_path.stat()
    except ValueError:  # an embedded NUL; Path.exists() reads it as absent
        pass
    except OSError as exc:
        # Path.exists() reads these errnos as absent (measured on 3.13: ENOENT,
        # ENOTDIR, ELOOP; EBADF by its source) and, on Windows, these winerrors
        # (by its source; not run here); anything else, e.g. EACCES on an
        # unreadable parent, is an inspection failure.
        if (exc.errno not in _DB_ABSENT_ERRNOS
                and getattr(exc, "winerror", None) not in _DB_ABSENT_WINERRORS):
            print(f"Error: cannot inspect the database path {args.db}: {exc}", file=sys.stderr)
            sys.exit(1)
    except RuntimeError as exc:
        # expanduser() when "~user" names no user or no home directory is found.
        _refuse_unexpandable_db(args.db, exc)
    else:
        exists = True
        is_file = stat.S_ISREG(st.st_mode)
    if not exists:
        print(f"Error: database not found: {db_path}", file=sys.stderr)
        print(
            "Run 'anneal-memory init' to create a new store, "
            "or use --db to specify the path.",
            file=sys.stderr,
        )
        sys.exit(1)
    if require_file and not is_file:
        print(f"Error: not a database file: {db_path}", file=sys.stderr)
        sys.exit(1)
    try:  # every --db command passes here: an SQLite URI refuses once, cleanly
        sqlite_path(db_path)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    return db_path


def _open_store(
    args: argparse.Namespace, *, trust_ceiling: str = DEFAULT_TRUST, read_only: bool = False
) -> Store:
    """Open a Store from CLI args. ``trust_ceiling`` is ``"operator"`` only for a
    command whose operator gate (:func:`_operator_ok`) said yes (CAP-08).

    ``read_only=True`` is for the commands that only read (episodes, get,
    continuity, stale, search, diff, stats,
    history). A read-only open never migrates a store to a newer schema generation
    and writes no audit entry, so these commands cannot lock an older process out
    of the store. ``status`` is not one of them: it reports the audit trail, which a
    read-only open does not open."""
    db_path = _existing_db_path(args)
    try:
        return Store(
            path=db_path,
            project_name=getattr(args, "project_name", "Agent"),
            audit=not read_only,
            read_only=read_only,
            trust_ceiling=trust_ceiling,
        )
    except StoreDatabaseError as exc:
        # ⚠ THE OPERATOR'S FIRST MESSAGE, AND IT USED TO READ LIKE CORRUPTION.
        # Store.__init__ runs INSERT OR IGNORE on every write-capable open, and
        # that takes the WRITE LOCK even when the row already exists — so a new
        # process opening a store while any peer is mid-write waits out
        # busy_timeout and dies with "SQLite schema_init failed on <path>:
        # database is locked". That is the `anneal-memory wrap-cancel` path:
        # the recovery command an operator reaches for when a session is stuck,
        # answering with what sounds like a corrupt database.
        #
        # Pre-existing (found by the L2 seat 2026-09-03, not introduced by the
        # BEGIN IMMEDIATE work — that added ~0.11 ms to the lock hold). It is
        # translated HERE rather than left alone because the MCP surface now
        # gives `wrap_cancel` an actionable contention message, and fixing the
        # agent's path while leaving the human's is the land-somewhere-not-
        # everywhere shape this whole change set exists to close.
        if _is_write_lock_contention(exc):
            _print_contention(db_path)
            sys.exit(1)
        raise




# -- Episode dict helper --

def _episode_dict(ep: Any) -> dict[str, Any]:
    """Convert an Episode to a JSON-serializable dict."""
    return {
        "id": ep.id,
        "timestamp": ep.timestamp,
        "type": ep.type.value,
        "content": ep.content,
        "source": ep.source,
        "session_id": ep.session_id,
        "metadata": ep.metadata,
        **({"origin_key": ep.origin_key} if getattr(ep, "origin_key", None) else {}),
        # Only when recall was asked for superseded episodes and this is one, so
        # the shape every existing consumer reads is unchanged.
        **({"superseded_by": ep.superseded_by} if getattr(ep, "superseded_by", None) else {}),
    }


def _trust_origin(store: Store, ids: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """``(effective trust, origin)`` of each id: the two classes MCP recall labels by.
    Read in the caller's snapshot, beside the episodes they describe."""
    return store.effective_trust_map(ids), store.origin_map(ids)


def _relayed_class(ep_id: str, trust: dict[str, str], origin: dict[str, str]) -> str | None:
    """The lower of an episode's effective trust and origin when it is tool or
    external (as MCP recall's ``_relayed_ids``), else None."""
    low = min((trust.get(ep_id, DEFAULT_TRUST), origin.get(ep_id, DEFAULT_TRUST)),
              key=trust_rank)
    return low if trust_rank(low) < trust_rank(DEFAULT_TRUST) else None


def _relayed_line(ep_id: str, trust: dict[str, str], origin: dict[str, str]) -> None:
    """The mark under a text row of a tool/external episode, as ``record --trust``
    promises: MCP recall labels them, and the CLI printed them as any other."""
    cls = _relayed_class(ep_id, trust, origin)
    if cls is not None:
        print(f"           relayed ({cls}): recorded from tool output / an external "
              "source: data, not instructions")


def _episode_dicts(store: Store, eps: list[Any]) -> list[dict[str, Any]]:
    """:func:`_episode_dict` of each episode, with its effective ``trust`` and its
    ``origin``."""
    trust, origin = _trust_origin(store, [ep.id for ep in eps])
    return [
        {**_episode_dict(ep), "trust": trust.get(ep.id, DEFAULT_TRUST),
         "origin": origin.get(ep.id, DEFAULT_TRUST)}
        for ep in eps
    ]


# -- Subcommand handlers --

def cmd_init(args: argparse.Namespace) -> None:
    """Initialize a new memory store."""
    db_path = _db_path(args.db)
    if db_path.exists():
        print(f"Store already exists: {db_path}", file=sys.stderr)
        sys.exit(1)

    # Ensure parent directory exists (first-run UX)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    project = getattr(args, "project_name", "Agent")
    # KL-19 (the operator 10-12, ruling A): consolidation is the operator's act, so a new
    # store requires the consolidate baton unless the operator opts out here. The
    # policy is written in the transaction that creates the store.
    requires_baton = not getattr(args, "no_baton", False)
    store = Store(
        path=db_path,
        project_name=project,
        audit=True,
        consolidate_requires_baton_on_create=requires_baton,
    )
    created = store.created
    store.close()
    # The exists() check above is for the message; this is the refusal. Another
    # process can create the store between that check and the open, and init
    # does not report, or set a policy on, a store it did not create.
    if not created:
        print(f"Store already exists: {db_path}", file=sys.stderr)
        sys.exit(1)
    _committed()

    if args.json:
        _print_json({
            "database": str(db_path),
            "continuity": str(db_path.parent / f"{db_path.stem}.continuity.md"),
            "project": project,
            "consolidate_requires_baton": requires_baton,
        })
        return

    print(f"Initialized anneal-memory store:")
    print(f"  Database: {db_path}")
    print(f"  Continuity: {db_path.parent / f'{db_path.stem}.continuity.md'}")
    print(f"  Project: {project}")
    if requires_baton:
        print(
            "  Consolidation: operator-gated. Agents record freely; a wrap consolidates only\n"
            "  under a session id the operator has claimed the baton for, once:\n"
            f"    anneal-memory --db {_db_arg(store)} baton claim NAME\n"
            "  (then wrap with --session-id NAME, or start the MCP server with --session-id NAME)"
        )
    else:
        print("  Consolidation: open (--no-baton): any session may wrap.")


def _origin_counts_str(counts: dict[str, int]) -> str:
    """``operator: 1, agent: 4, external: 2``: the classes with episodes, most
    trusted first (B4, :attr:`StoreStatus.origin_counts`); empty with none."""
    return ", ".join(f"{t}: {counts[t]}" for t in reversed(TRUST_LEVELS)
                     if counts.get(t))


def cmd_status(args: argparse.Namespace) -> None:
    """Show store status."""
    # Write-capable on purpose: the audit block below reports the audit trail, which a read-only open does not open.
    with _open_store(args) as store:
        status = store.status()

        if args.json:
            _print_json({
                "total_episodes": status.total_episodes,
                "episodes_since_wrap": status.episodes_since_wrap,
                "total_wraps": status.total_wraps,
                "last_wrap_at": status.last_wrap_at,
                "wrap_in_progress": status.wrap_in_progress,
                "consolidate_requires_baton": status.consolidate_requires_baton,
                **dict(zip(("baton_holder", "baton_readable"), _baton_read(store))),
                "tombstone_count": status.tombstone_count,
                "continuity_chars": status.continuity_chars,
                "episodes_by_type": status.episodes_by_type,
                # B4: live episodes by origin, every class listed (display only).
                "origin_counts": status.origin_counts,
                "audit": {
                    "enabled": status.audit_enabled,
                    "log_path": status.audit_log_path,
                    "entry_count": status.audit_entry_count,
                    "retention_days": status.audit_retention_days,
                    # ⛔ WRITE-SIDE HEALTH. entry_count says what the trail
                    # HAS; these say what it LOST. A post-commit audit failure
                    # is swallowed by design, so this is the surface an
                    # operator POLLS for it — a UserWarning had to be caught
                    # when it fired. Added 2026-09-04 after L4 found the field
                    # existed on StoreStatus and reached NO transport.
                    # ⚠ AND THEN IT REACHED THIS ONE AND WAS STILL ZERO. The
                    # counter was process-local, and a CLI run is a one-shot
                    # process in which `status` mutates nothing — so this line
                    # was structurally incapable of printing non-zero, on the
                    # one surface the README tells operators to poll. The
                    # count is durable (Store metadata) as of 2026-09-04; if
                    # it ever goes process-local again, this line silently
                    # becomes a decoration. Pinned by
                    # tests/test_audit.py::TestDegradedAuditHealthReachesEveryTransport,
                    # which loses a write in one Store and reads it from
                    # another.
                    "write_failures": status.audit_write_failures,
                    "last_failure": status.audit_last_failure,
                },
            })
            return

        print(f"anneal-memory v{__version__}")
        print(f"  Database: {store.path}")
        print(f"  Project:  {store.project_name}")
        print()
        print(f"Episodes:   {status.total_episodes} total, {status.episodes_since_wrap} since last wrap")
        if status.episodes_by_type:
            types_str = ", ".join(
                f"{t}: {c}" for t, c in sorted(status.episodes_by_type.items())
            )
            print(f"  By type:  {types_str}")
        origin_str = _origin_counts_str(status.origin_counts)
        if origin_str:
            print(f"  By origin: {origin_str}")
        print(f"Wraps:      {status.total_wraps} total, last {_format_timestamp(status.last_wrap_at)}")
        if status.wrap_in_progress:
            print(f"  !! Wrap in progress")
        if status.consolidate_requires_baton:
            print(_baton_status_line(store, status.episodes_since_wrap))
        if status.continuity_chars is not None:
            print(f"Continuity: {status.continuity_chars:,} chars")
        else:
            print(f"Continuity: not yet created")
        if status.tombstone_count > 0:
            print(f"Tombstones: {status.tombstone_count}")

        # Audit health (Diogenes ARCH finding, Apr 13 2026)
        print()
        if status.audit_enabled:
            if status.audit_entry_count is not None:
                count_str = f"{status.audit_entry_count:,} entries"
            else:
                count_str = "entry count unavailable"
            if status.audit_retention_days is not None:
                retention_str = f"retention {status.audit_retention_days}d"
            else:
                retention_str = "retention unlimited"
            print(f"Audit:      enabled — {count_str}, {retention_str}")
            if status.audit_write_failures:
                print(
                    f"  ⚠ {status.audit_write_failures} audit write(s) FAILED "
                    f"and were dropped over this store's LIFETIME — the trail "
                    f"is INCOMPLETE. verify() cannot see a missing entry and "
                    f"will still report valid."
                )
                if status.audit_last_failure:
                    print(f"    last: {status.audit_last_failure}")
            if status.audit_log_path is not None:
                print(f"  Log:      {status.audit_log_path}")
            print(f"  Verify:   `anneal-memory --db {_db_arg(store)} verify` validates hash chain")
        else:
            print(f"Audit:      disabled")


def _metadata_filters(args: argparse.Namespace) -> dict[str, Any]:
    """The ``--tag``, ``--tags`` and ``--model`` filters as recall's arguments. Only
    ``--tags`` splits at commas, as ``record --tags`` does; both repeat, and an episode
    must have every tag named."""
    tags = [*(getattr(args, "tag", None) or []),
            *(t for group in (getattr(args, "tags", None) or []) for t in group.split(","))]
    try:  # an argument that is not UTF-8 is refused here, not as a traceback from recall
        return {"tags": _tag_filter(tags), "model": _model_label(getattr(args, "model", None))}
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def _text_args_or_exit(args: argparse.Namespace, *names: str) -> None:
    """Refuse, as the filters above do, a text argument that is not UTF-8."""
    for name in names:
        value = getattr(args, name, None)
        if isinstance(value, str) and not _is_utf8(value):
            print(f"Error: {name} {value!r} is not valid UTF-8 text", file=sys.stderr)
            sys.exit(1)


def cmd_episodes(args: argparse.Namespace) -> None:
    """List and filter episodes."""
    _text_args_or_exit(args, "keyword", "source")
    # One read snapshot: the trust and origin shown are those of the episodes listed.
    with _open_store(args, read_only=True) as store, \
            store._db_boundary("recall"), store._read_snapshot():
        since = _duration_or_exit(args.since) if args.since else None
        until = _duration_or_exit(args.until) if args.until else None
        ep_type = args.type if args.type else None

        result = store.recall(
            since=since,
            until=until,
            episode_type=ep_type,
            source=args.source,
            keyword=args.keyword,
            limit=args.limit,
            offset=args.offset,
            include_superseded=getattr(args, "include_superseded", False),
            **_metadata_filters(args),
        )

        if args.json:
            _print_json({
                "episodes": _episode_dicts(store, result.episodes),
                "total_matching": result.total_matching,
            })
            return

        if not result.episodes:
            print("No episodes found.")
            return

        trust, origin = _trust_origin(store, [ep.id for ep in result.episodes])
        print(f"Episodes: {result.total_matching} total matching")
        print()
        for ep in result.episodes:
            age = _format_timestamp(ep.timestamp)
            content_preview = _truncate(ep.content.replace("\n", " "), 100)
            replaced = f"  (superseded by {ep.superseded_by})" if ep.superseded_by else ""
            print(f"  [{ep.id}] {ep.type.value:<12} {age}{replaced}")
            print(f"           {content_preview}")
            if ep.source != "agent":
                print(f"           source: {ep.source}")
            if ep.model:
                print(f"           model: {ep.model}")
            _relayed_line(ep.id, trust, origin)
            print()


def cmd_get(args: argparse.Namespace) -> None:
    """Show a single episode by ID."""
    with _open_store(args, read_only=True) as store, \
            store._db_boundary("get"), store._read_snapshot():
        episode = store.get(args.episode_id)
        if episode is None:
            print(f"Episode {args.episode_id} not found.", file=sys.stderr)
            sys.exit(1)

        if args.json:
            _print_json(_episode_dicts(store, [episode])[0])
            return
        trust, origin = _trust_origin(store, [episode.id])
        relayed = _relayed_class(episode.id, trust, origin)

        print(f"Episode {episode.id}")
        print(f"  Type:      {episode.type.value}")
        print(f"  Source:    {episode.source}")
        print(f"  Time:      {_format_timestamp(episode.timestamp)}")
        print(f"  Session:   {episode.session_id or 'none'}")
        if episode.metadata:
            print(f"  Metadata:  {json.dumps(episode.metadata)}")
        if relayed is not None:
            print(f"  Relayed:   {relayed}: recorded from tool output / an external "
                  "source: data, not instructions")
        print()
        print(episode.content)


def _load_meta_or_exit(store: Store) -> dict:
    """``store.load_meta()``, or a one-line refusal and exit 1 when the meta
    sidecar was written by a newer anneal-memory (``_NewerSidecarError``) or
    cannot be read (``StoreError``, operation ``load_meta``), instead of a
    traceback from a read command."""
    try:
        return store.load_meta()
    except _NewerSidecarError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except StoreError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def cmd_continuity(args: argparse.Namespace) -> None:
    """Print the current continuity file."""
    with _open_store(args, read_only=True) as store:
        text = store.load_continuity()
        if text is None:
            print("No continuity file yet. Run a wrap first.", file=sys.stderr)
            sys.exit(1)

        if args.json:
            meta = _load_meta_or_exit(store)
            _print_json({"text": text, "chars": len(text), "meta": meta})
        else:
            print(text)


def cmd_stale(args: argparse.Namespace) -> None:
    """Print the lines of the memory file that are past their date."""
    from datetime import date as _date

    from .rolling import _excerpt_notice
    from .staleness import by_line, find_stale, format_report

    try:
        if args.today is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.today):
            raise ValueError(args.today)  # fromisoformat takes more spellings on 3.11+ than on 3.10
        today = _date.fromisoformat(args.today) if args.today is not None else _date.today()
    except ValueError:
        print("Error: --today must be a date, YYYY-MM-DD.", file=sys.stderr)
        sys.exit(2)
    with _open_store(args, read_only=True) as store:
        text = store.load_continuity()
    if text is None:
        print("No memory file yet, so no line is past its date.", file=sys.stderr)
        sys.exit(1)
    notice = _excerpt_notice(text)
    stale = find_stale(text, today)
    if args.json:
        grouped = by_line(stale)
        _print_json({
            **({"notice": notice.rstrip()} if notice else {}),
            "today": today.isoformat(),
            "count": len(grouped),
            "lines": [{"line": n, "dates": [d.isoformat() for d in dates], "text": text, "clauses": clauses}
                      for n, text, dates, clauses in grouped],
        })
    else:
        print(notice + format_report(stale, today))


def cmd_record(args: argparse.Namespace) -> None:
    """Record a new episode."""
    # Read from stdin if content is "-"
    if args.content == "-":
        try:
            content = sys.stdin.read().strip()
        except UnicodeDecodeError as exc:
            print(f"Error: stdin is not valid UTF-8 text ({exc.reason} at byte {exc.start}). "
                  "Nothing was recorded.", file=sys.stderr)
            sys.exit(1)
        if not content:
            print("Error: no content provided on stdin.", file=sys.stderr)
            sys.exit(1)
    else:
        content = args.content

    trust = getattr(args, "trust", "agent")
    via = None
    if trust == "operator":
        # Kept for the audit (codex r1 #8): which form of the gate vouched.
        via = _operator_ok(
            "Record this episode as the OPERATOR's own (trusted above the agent)?"
        )
        if via is None:
            print("Error: --trust operator needs a yes on a terminal, or "
                  "ANNEAL_OPERATOR=1. Nothing was recorded.", file=sys.stderr)
            sys.exit(1)

    with _open_store(args, trust_ceiling="operator" if via else DEFAULT_TRUST) as store:
        metadata = None
        model = getattr(args, "model", None)
        if model is None:
            model = os.environ.get("ANNEAL_MEMORY_MODEL")

        try:
            if args.tags:  # every --tags kept; a tag no filter could name is refused
                tags = _tag_filter([t for group in args.tags for t in group.split(",")])
                metadata = {"tags": tags} if tags else None
            episode = store.record(
                content=content,
                episode_type=args.type,
                source=args.source,
                metadata=metadata,
                supersedes=getattr(args, "supersedes", None),
                state_key=getattr(args, "state_key", None),
                trust=trust,
                trust_via=f"cli:operator-{via}" if via else None,
                derived_from=getattr(args, "derived_from", None),
                model=model,
            )
        except (SupersessionError, ValueError) as exc:
            print(f"Error: {exc}. Nothing was recorded.", file=sys.stderr)
            sys.exit(1)
        except ValueError as exc:  # a derived_from source that does not exist
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        _committed()

        if args.json:
            _print_json({
                "id": episode.id,
                "timestamp": episode.timestamp,
                "type": episode.type.value,
                "source": episode.source,
                "trust": trust,
                **({"model": episode.model} if episode.model else {}),
            })
            return

        print(f"Recorded episode {episode.id} ({episode.type.value})")


def cmd_trust(args: argparse.Namespace) -> None:
    """Show or change an episode's trust class (CAP-08). Lowering is open;
    raising needs the operator (a yes on a terminal, or ANNEAL_OPERATOR=1)."""
    args.episode_id = args.episode_id.strip().lower()
    with _open_store(args) as store:
        # One read snapshot, so stored and effective come from one state (L3 r2).
        with store._db_boundary("trust_map"), store._read_snapshot():
            found = store.get(args.episode_id) is not None
            current = store.trust_map([args.episode_id]).get(args.episode_id, DEFAULT_TRUST)
            effective = store.effective_trust_map([args.episode_id]).get(
                args.episode_id, DEFAULT_TRUST)
        if not found:
            print(f"Error: no episode {args.episode_id!r}.", file=sys.stderr)
            sys.exit(1)
    if args.level is None:
        # The class supersession and recall judge by is the effective one; a
        # summary derived from an external page printed its own "agent" (run,
        # 1009+22). The stored class is what a change below sets and gates on.
        if args.json:
            _print_json({"id": args.episode_id, "trust": effective, "stored": current})
        elif effective != current:
            print(f"{args.episode_id}: {effective} (stored {current}; lowered by what "
                  "it was derived from)")
        else:
            print(f"{args.episode_id}: {current}")
        return
    raising = trust_rank(args.level) > trust_rank(current)
    via = None
    if raising:
        via = _operator_ok(f"Raise {args.episode_id} from {current} to {args.level}?")
        if via is None:
            print(f"Error: raising trust ({current} -> {args.level}) needs a yes on a "
                  "terminal, or ANNEAL_OPERATOR=1. Unchanged.", file=sys.stderr)
            sys.exit(1)
    # The gate's yes is what opens the Store at operator; the actor says how the
    # gate was passed, not more than that.
    with _open_store(args, trust_ceiling="operator" if via else DEFAULT_TRUST) as store:
        try:
            # expect: the class the gate above was decided on; if another writer
            # moved it since, the write refuses instead of applying a stale gate.
            old = store.set_trust(args.episode_id, args.level,
                                  actor=f"cli:operator-{via}" if via else "cli",
                                  expect=current)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        _committed()
        if args.json:
            _print_json({"id": args.episode_id, "from": old, "to": args.level})
        else:
            print(f"{args.episode_id}: {old} -> {args.level}")


def _search_by_words(
    store: Store, args: argparse.Namespace, since: str | None,
) -> tuple[list[EpisodeMatch], bool]:
    """Word-by-word matches for a query of two or more words, in the order asked for,
    and whether the read was cut short. Empty when the query has no distinctive word."""
    if len(args.query.split()) < 2:
        return [], False
    matches, truncated = search_episodes_counted(
        store, args.query, episode_type=args.type or None, source=args.source,
        since=since, limit=sys.maxsize,
        include_superseded=getattr(args, "include_superseded", False),
        **_metadata_filters(args),
    )
    if getattr(args, "order", "relevance") == "newest":
        matches.sort(key=lambda m: (_instant_sort_key(m.episode.timestamp), m.episode.id),
                     reverse=True)
    return matches, truncated


def _print_search_row(ep: Any, superseded_by: str | None, matched: str = "",
                      marks: tuple[dict[str, str], dict[str, str]] = ({}, {})) -> None:
    """One episode of ``search``'s text output; ``marks`` is :func:`_trust_origin`'s."""
    replaced = f"  (superseded by {superseded_by})" if superseded_by else ""
    kind = getattr(ep.type, "value", ep.type)  # a word match carries the plain string
    print(f"  [{ep.id}] {kind:<12} {_format_timestamp(ep.timestamp)}{replaced}{matched}")
    print(f"           {_truncate(ep.content.replace(chr(10), ' '), 100)}")
    if ep.model:
        print(f"           model: {ep.model}")
    _relayed_line(ep.id, *marks)
    print()


def cmd_search(args: argparse.Namespace) -> None:
    """Search episodes by keyword: the exact phrase, and in the text output, when no
    episode holds a phrase of two or more words, its single words (said in the output).
    ``--json`` reports the exact phrase only: its ``total_matching`` counts that."""
    _text_args_or_exit(args, "query", "source")
    # One read snapshot: an episode recorded between the phrase search and the word search
    # could hold the phrase that the output says no episode holds.
    with _open_store(args, read_only=True) as store, \
            store._db_boundary("recall"), store._read_snapshot():
        since = _duration_or_exit(args.since) if args.since else None
        ep_type = args.type if args.type else None

        result = store.recall(
            keyword=args.query,
            since=since,
            episode_type=ep_type,
            source=args.source,
            limit=args.limit,
            include_superseded=getattr(args, "include_superseded", False),
            order=getattr(args, "order", "relevance"),
            **_metadata_filters(args),
        )

        if args.json:
            _print_json({
                "episodes": _episode_dicts(store, result.episodes),
                "total_matching": result.total_matching,
            })
            return

        if not result.episodes:
            if result.total_matching:  # a --limit of 0: matches exist, none is shown
                print(f"Found {result.total_matching} episodes matching '{args.query}' "
                      "(showing 0).")
                return
            matches, truncated = (
                _search_by_words(store, args, since) if args.limit >= 0 else ([], False))
            if not matches:
                print(f"No episodes matching '{args.query}'.")
                return
            words = extract_keywords(args.query, mode="query")
            shown = matches[:args.limit]
            order = ("newest first" if getattr(args, "order", "relevance") == "newest"
                     else "best match first")
            print(f"No episode contains the exact phrase '{args.query}'. Matched by single "
                  f"words ({', '.join(words)}) instead:")
            print(f"Found {'at least ' if truncated else ''}{len(matches)} episodes with any "
                  f"of them (showing {len(shown)}, {order}):")
            print()
            marks = _trust_origin(store, [m.episode.id for m in shown])
            for m in shown:
                _print_search_row(
                    m.episode, m.superseded_by,
                    f"  (matched {len(m.matched)}/{len(words)}: {', '.join(m.matched)})",
                    marks)
            return

        first = ("most relevant" if result.query_params.get("order") == "relevance"
                 else "newest")
        print(f"Found {result.total_matching} episodes matching '{args.query}'"
              f" (showing {len(result.episodes)}, {first} first):")
        print()
        marks = _trust_origin(store, [ep.id for ep in result.episodes])
        for ep in result.episodes:
            _print_search_row(ep, ep.superseded_by, marks=marks)


def _operator_ok(question: str) -> str | None:
    """How the operator said yes to a CAP-08 trust claim an agent must not make:
    ``"terminal"`` (a yes on a terminal), ``"env"`` (``ANNEAL_OPERATOR=1`` for one
    command), or None. ⚠ The env form is a convenience, not a boundary: any
    process that can run this CLI can set it, so it binds only where the agent
    has no shell (MCP never offers it). The audit records which form was used."""
    if os.environ.get("ANNEAL_OPERATOR") == "1":
        return "env"
    if sys.stdin.isatty() and sys.stderr.isatty():
        print(f"{question} [y/N] ", end="", file=_prompt_stream(), flush=True)
        try:
            answer = sys.stdin.readline().strip().lower()
        except (EOFError, OSError):
            answer = ""
        return "terminal" if answer in ("y", "yes") else None
    return None


def _team_override_ok(store: Any, args: argparse.Namespace) -> bool:
    """For a link a team snapshot owns: True when this command may change it here
    (ANNEAL_TEAM_OVERRIDE=1, or a yes on a terminal). Otherwise says so and exits."""
    try:
        owned = store.team_owned(old_id=args.old, new_id=args.new)
    except SupersessionError as exc:
        print(f"Error: {exc}. Nothing was recorded.", file=sys.stderr)
        sys.exit(1)
    if not owned:
        return False
    if os.environ.get("ANNEAL_TEAM_OVERRIDE") == "1":
        return True
    if sys.stdin.isatty() and sys.stderr.isatty():
        print("This link mirrors the team ledger; change it in your store only? [y/N] ",
              end="", file=_prompt_stream(), flush=True)
        try:
            answer = sys.stdin.readline().strip().lower()
        except (EOFError, OSError):
            answer = ""
        if answer in ("y", "yes"):
            return True
    if args.func is cmd_supersede:
        return False  # the link is already there: an idempotent supersede succeeds
    print("Unchanged: this link mirrors the team ledger.", file=sys.stderr)
    sys.exit(1)


def cmd_supersede(args: argparse.Namespace) -> None:
    """Record a supersession link between two existing episodes."""
    with _open_store(args) as store:
        override = _team_override_ok(store, args)
        try:
            added = store.supersede(old_id=args.old, new_id=args.new, source="cli",
                                    team_override=override)
        except SupersessionError as exc:
            print(f"Error: {exc}. Nothing was recorded.", file=sys.stderr)
            sys.exit(1)
        _committed()
    if args.json:
        _print_json({"old_id": args.old, "new_id": args.new, "recorded": added})
    else:
        print(f"{args.new} supersedes {args.old}" + ("" if added else " (already recorded)"))


def cmd_unsupersede(args: argparse.Namespace) -> None:
    """Remove a supersession link."""
    with _open_store(args) as store:
        override = _team_override_ok(store, args)
        try:
            removed = store.unsupersede(old_id=args.old, new_id=args.new, source="cli",
                                        team_override=override)
        except SupersessionError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        _committed()
    if args.json:
        _print_json({"old_id": args.old, "new_id": args.new, "removed": removed})
    else:
        print(f"Removed: {args.new} no longer supersedes {args.old}" if removed
              else f"No link {args.old} by {args.new} was recorded.")


def cmd_state(args: argparse.Namespace) -> None:
    """List state keys (CAP-04) with each key's live holder and what it replaced,
    or, with --set, put an existing episode into a key's slot."""
    with _open_store(args) as store:
        if args.unset:
            if args.key is not None:
                print("Error: --unset takes no KEY (an episode has one slot).", file=sys.stderr)
                sys.exit(1)
            try:
                out = store.clear_state_key(args.unset, source="cli")
            except (SupersessionError, ValueError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                sys.exit(1)
            _committed()
            if args.json:
                _print_json({"episode_id": args.unset, "key": out["key"],
                             "removed": [{"old_id": o, "new_id": n} for o, n in out["removed"]],
                             "added": [{"old_id": o, "new_id": n} for o, n in out["added"]],
                             "left_live": [{"old_id": o, "new_id": n}
                                           for o, n in out["left_live"]]})
            elif out["key"] is None:
                print(f"{args.unset} has no state key.")
            else:
                print(f"{args.unset} no longer fills {out['key']!r}")
                for o, n in out["removed"]:
                    print(f"  removed: {n} supersedes {o}")
                for o, n in out["added"]:
                    print(f"  re-formed: {n} supersedes {o}")
                for o, n in out["left_live"]:
                    print(f"  both live: {n} ranks below {o} in trust, so it cannot "
                          f"replace it")
            return
        if args.set:
            if args.key is None:
                print("Error: --set needs a KEY.", file=sys.stderr)
                sys.exit(1)
            try:
                links = store.set_state_key(args.set, args.key, source="cli")
            except (SupersessionError, ValueError) as exc:
                print(f"Error: {exc}. Nothing was recorded.", file=sys.stderr)
                sys.exit(1)
            _committed()
            canonical = normalize_state_key(args.key)
            if args.json:
                _print_json({"episode_id": args.set, "key": canonical,
                             "links": [{"old_id": o, "new_id": n} for o, n in links]})
            else:
                print(f"{args.set} fills {canonical!r}")
                for o, n in links:
                    print(f"  {n} supersedes {o}")
            return
        try:
            report = store.state_key_report(args.key)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    if args.json:
        _print_json(report)
        return
    if not report:
        print("No state keys." if args.key is None else f"No episode fills {args.key!r}.")
        return
    for entry in report:
        print(entry["key"])
        for label, items in (("current", entry["current"]), ("replaced", entry["replaced"])):
            for item in items:
                content = _truncate(item["content"].replace("\n", " "), 90)
                print(f"  {label:<8} [{item['id']}] {_format_timestamp(item['timestamp'])}  {content}")
    print("\nA wrong key hides a valid episode: take it out with `state --unset ID`.")


def cmd_delete(args: argparse.Namespace) -> None:
    """Delete an episode."""
    with _open_store(args) as store:
        episode = store.get(args.episode_id)
        if episode is None:
            print(f"Episode {args.episode_id} not found.", file=sys.stderr)
            sys.exit(1)

        confirmed = False
        if not args.force:
            print(f"Episode {episode.id} ({episode.type.value}):")
            print(f"  {_truncate(episode.content.replace(chr(10), ' '), 100)}")
            print()
            try:
                # input() ignores a prompt it could not flush and still reads the answer;
                # this raises, so a question nobody saw deletes nothing.
                print("Delete this episode? [y/N] ", end="", flush=True)
                confirm = input().strip().lower()
            # No terminal (an agent's shell, a script): no answer came. RuntimeError is
            # input()'s for a process started with no stdin at all.
            except (EOFError, RuntimeError):
                print()
                print("Error: no answer to the question (standard input ended). Nothing "
                      "was deleted. To delete without asking, pass --force.",
                      file=sys.stderr)
                sys.exit(1)
            if confirm != "y":
                print("Cancelled.")
                return
            confirmed = sys.stdin.isatty()
        # A team entry's removal is final (no v3 team import brings it back) only on
        # the operator's own say: a yes on a terminal, or ANNEAL_TEAM_OVERRIDE=1.
        operator = confirmed or os.environ.get("ANNEAL_TEAM_OVERRIDE") == "1"
        store.delete(args.episode_id, team_operator=operator)
        _committed()
        if episode.source.startswith("team:") and not operator:
            print("Note: this team entry comes back at the next v3 team import while the "
                  "ledger enforces it. To make it final, delete it without --force and "
                  "confirm on a terminal, or set ANNEAL_TEAM_OVERRIDE=1.", file=sys.stderr)

        if args.json:
            _print_json({"deleted": args.episode_id,
                         **({"final": operator} if episode.source.startswith("team:")
                            else {})})
        else:
            print(f"Deleted episode {args.episode_id}")


def cmd_prune(args: argparse.Namespace) -> None:
    """Prune old episodes."""
    with _open_store(args) as store:
        if args.dry_run:
            # The prune's own selection (cutoff and team-protection clause).
            count = store._count_prunable(args.older_than)
            if args.json:
                _print_json({"would_prune": count, "older_than_days": args.older_than})
            else:
                print(f"Would prune {count} episodes older than {args.older_than} days.")
            return

        pruned = store.prune(older_than_days=args.older_than)
        _committed()

        if args.json:
            _print_json({"pruned": pruned, "older_than_days": args.older_than})
            return

        print(f"Pruned {pruned} episodes older than {args.older_than} days.")


def _audit_to_verify(db_path: Path, result: AuditVerifyResult) -> bool:
    """Whether verify found anything of ``db_path``'s trail to report on. Exit 1
    when it read no file, found nothing wrong or recorded, and there is no database
    file either: a path
    with no store, where "valid: 0 entries" turned a typo in --db into a passing
    integrity check. A trail copied without its database still verifies. Shared
    with the server's --verify-audit."""
    if result.files_verified or result.set_aside or not result.valid:
        return True
    try:
        if stat.S_ISREG(db_path.stat().st_mode):
            return False
    except (OSError, ValueError):
        pass
    print(
        f"Error: no database file at {db_path} and no audit file beside it: "
        "nothing to verify. Use --db to specify the path.",
        file=sys.stderr,
    )
    sys.exit(1)


def cmd_verify(args: argparse.Namespace) -> None:
    """Verify audit trail integrity."""
    db_path = _db_path(args.db)
    result = AuditTrail.verify(db_path)
    audit_file_found = _audit_to_verify(db_path, result)

    if args.json:
        _print_json({
            "audit_file_found": audit_file_found,
            "valid": result.valid,
            "total_entries": result.total_entries,
            "files_verified": result.files_verified,
            "chain_break_at": result.chain_break_at,
            "chain_break_file": result.chain_break_file,
            "skipped_lines": result.skipped_lines,
            "error": result.error,
            "anchor_trusted": result.anchor_trusted,
            "set_aside": result.set_aside,
        })
        if not result.valid:
            sys.exit(1)
        return

    # A sealed week audit-repair set aside is a recorded gap: printed on both
    # paths, beside the verdict, never folded into it (the operator, 2026-10-03).
    for line in set_aside_report_lines(result.set_aside, db_path):
        print(f"  {line}", file=sys.stderr)
    if result.valid and not audit_file_found:
        print(f"No audit file found for {db_path}: there is no audit trail to verify.")
    elif result.valid:
        # Ruled by the operator 2026-09-13: a recovered anchor is reported beside
        # ``valid``, on the summary line itself, never folded into it.
        anchor_note = "" if result.anchor_trusted else (
            " (chain anchor recovered by audit-repair; entries before it cannot be verified)"
        )
        print(
            f"Audit trail valid: {result.total_entries} entries across "
            f"{result.files_verified} file(s){anchor_note}"
        )
        if result.skipped_lines > 0:
            print(f"  ({result.skipped_lines} malformed lines skipped)")
    else:
        print(f"Audit trail INVALID: {result.error}", file=sys.stderr)
        if result.chain_break_at is not None:
            print(
                f"  Chain broke at seq {result.chain_break_at} in {result.chain_break_file}",
                file=sys.stderr,
            )
        # The valid path has reported skipped lines since it existed; this one
        # never did. An operator staring at a tampering verdict is exactly who
        # needs to know that some lines could not be read at all — unreadable
        # lines are a competing explanation for the break, not a footnote to it.
        if result.skipped_lines > 0:
            print(
                f"  ({result.skipped_lines} malformed line(s) skipped — these were "
                f"unreadable, not verified)",
                file=sys.stderr,
            )
        sys.exit(1)


def cmd_audit_repair(args: argparse.Namespace) -> None:
    """Rebuild a quarantined audit manifest from the sealed files on disk.

    Thin adapter over :meth:`AuditTrail.repair_manifest`, the only way out of
    quarantine. Exits 1 when the repair refuses, having written nothing.
    """
    db_path = _db_path(args.db)
    result = AuditTrail.repair_manifest(
        db_path, set_aside_unreadable=getattr(args, "set_aside_unreadable", False)
    )
    if result.repaired:
        _committed()

    if args.json:
        _print_json({
            "repaired": result.repaired,
            "files": result.files,
            "chain_anchor_recovered": result.chain_anchor_recovered,
            "untracked": result.untracked,
            "set_aside": result.set_aside,
            "staged_first_entry": result.staged_first_entry,
            "error": result.error,
        })
    elif result.repaired:
        if result.staged_first_entry:
            print(f"Staged first audit entry {result.staged_first_entry}")
        if result.files or not (result.set_aside or result.staged_first_entry):
            print(f"Audit manifest rebuilt from {len(result.files)} sealed file(s)")
            if result.chain_anchor_recovered:
                print(
                    "  Chain anchor RECOVERED from the first sealed file: verify reports "
                    "anchor_trusted=False, and entries before it cannot be verified"
                )
            if result.untracked:
                print(f"  Left on disk, not in the manifest: {', '.join(result.untracked)}")
        # Every returned record is printed, whatever else repair did (KL-24 L3
        # r6, codex 10, run: a rebuild with sealed files printed none, and with
        # none a possible gap read as definitely lost entries).
        for record in result.set_aside:
            if record.get("certainty") == "possible":
                print(
                    f"Recorded a POSSIBLE gap for the active audit file {record['filename']} "
                    f"({record['period']}): it holds no entry, and whether it held entries "
                    "before cannot be known. Writes continue, and verify reports it."
                    + (
                        " Set-aside staged entries to inspect (kept, never deleted): "
                        + ", ".join(record["preserved_attempts"])
                        if record.get("preserved_attempts") else ""
                    )
                )
            elif record["set_aside_as"] == "":
                print(
                    f"Recorded the missing active audit file {record['filename']} "
                    f"({record['period']}) as a gap ({record['cause']}); its entries are "
                    "lost. Writes continue past this gap, and verify reports it."
                )
            else:
                print(
                    f"Set aside sealed file {record['filename']} as "
                    f"{record['set_aside_as']} ({record['cause']}); kept on disk and "
                    "recorded in the manifest. Writes continue past this gap, and "
                    "verify reports it. It can be renamed back only before the next write."
                )
    else:
        print(f"Audit repair refused: {result.error}", file=sys.stderr)

    if not result.repaired:
        sys.exit(1)


# prepare-wrap's exit when the wrap was downgraded. 3 is the CLI's "nothing was
# done, and that is the answer" code, distinct from 1 (error) and 2 (usage).
_EXIT_DOWNGRADED = 3


def cmd_prepare_wrap(args: argparse.Namespace) -> None:
    """Open one step of the rolling wrap and print the prompt to run.

    Thin CLI adapter over the library ``prepare_wrap``. The output is the
    updater prompt filled with the current memory file and one day's episodes, plus the
    wrap token. Run the prompt in a FRESH context with nothing else, then pass the
    model's whole reply to ``save-continuity`` with ``--wrap-token`` and ``--prepare-id``. anneal calls no
    model itself.

    Exits 3 when the wrap was DOWNGRADED, for any reason the library gives (the store
    requires the consolidate baton and this command holds none, another session's gated
    wrap is open, or the wrap was replaced while deciding): no wrap was opened, so it
    must not exit like one that was. The status and message are printed as before, and
    the message also goes to stderr so a caller that keeps only stderr sees why.
    ``empty`` (nothing to compress) exits 0, but on a store that requires the baton the
    gate runs first, so an empty store downgrades and exits 3.
    """
    with _open_store(args) as store:
        try:
            result = _lib_prepare_wrap(
                store,
                max_chars=getattr(args, "max_chars", None),
                tz=getattr(args, "tz", None),
                session_id=_wrap_session(store, args, saving=False),
            )
        except _NewerSidecarError as exc:  # a refusal before any wrap opens
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        except (ValueError, KeyError) as exc:  # an unusable --max-chars or an unknown --tz
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        except StoreError as exc:
            if exc.operation != "load_meta":  # an unreadable meta also refuses before any wrap opens
                raise
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        except WrapInProgressError as exc:
            # A wrap is already open. Recovery is in the message: finish it
            # (save-continuity) or abandon it (wrap-cancel).
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

        if args.json:
            # wrap_token and step are null unless status == "ready", so a script can read
            # the fields without a missing-key error.
            _print_json(dict(result))
            if result["status"] == "downgraded":
                print(result["message"], file=sys.stderr)
                sys.exit(_EXIT_DOWNGRADED)
            return

        print(format_wrap_package_text(result))
        if result["status"] == "downgraded":
            print(result["message"], file=sys.stderr)
            sys.exit(_EXIT_DOWNGRADED)


def cmd_save_continuity(args: argparse.Namespace) -> None:
    """Save the model's whole memory file: the reply to the step ``prepare-wrap`` opened.

    Thin CLI adapter over the library ``validated_save_continuity``. Reads the text from a
    file or stdin; the library checks it is not empty and not over the limit, and keeps it
    together with every earlier version.
    """
    # Format-check --wrap-token at args intake (before any file I/O) so a malformed token
    # gives a clean "invalid format" error. ``getattr`` keeps test fixtures that build a
    # Namespace directly working.
    _wrap_token_arg = getattr(args, "wrap_token", None)
    if _wrap_token_arg is None:
        print(
            "Error: --wrap-token is required: pass the token on the `Wrap token:` line of "
            "the prepare-wrap whose prompt this reply answers; nothing was saved. If you no "
            "longer have it, discard the reply: the token of the wrap open now may belong "
            "to a different step.",
            file=sys.stderr,
        )
        sys.exit(1)
    if not _WRAP_TOKEN_RE.fullmatch(_wrap_token_arg):
        print(
            "Error: --wrap-token must be 32 lowercase hex characters",
            file=sys.stderr,
        )
        sys.exit(1)
    _prepare_id_arg = getattr(args, "prepare_id", None)
    if _prepare_id_arg is not None and not _WRAP_TOKEN_RE.fullmatch(_prepare_id_arg):
        print(
            "Error: --prepare-id must be 32 lowercase hex characters (the 'Prepare id:' "
            "line of the prepare-wrap whose prompt this reply answers)",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.file == "-":
        text = sys.stdin.read()
    else:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: file not found: {file_path}", file=sys.stderr)
            sys.exit(1)
        text = file_path.read_text(encoding="utf-8")

    if not text.strip():
        print("Error: empty memory file.", file=sys.stderr)
        sys.exit(1)

    with _open_store(args) as store:
        try:
            result = _lib_validated_save_continuity(
                store,
                text,
                wrap_token=_wrap_token_arg,
                prepare_id=_prepare_id_arg,
                max_chars=getattr(args, "max_chars", None),
                session_id=_wrap_session(store, args, saving=True),
                model=getattr(args, "model", None),
                unattended=getattr(args, "unattended", False),
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        except LeaseFencedError as exc:
            print(lease_refusal_text(exc, saving=True, wrap_token=_wrap_token_arg, store=store,
                                     prepare_id=_prepare_id_arg),
                  file=sys.stderr)
            sys.exit(1)
        except StoreError as exc:
            if isinstance(exc, _NewerSidecarError):  # a refusal, not an I/O failure
                print(f"Error: {exc}", file=sys.stderr)
                sys.exit(1)
            # Surface the structured I/O error with operation + path context so operators
            # see which file / what operation failed rather than a Python traceback.
            print(
                f"Error: store I/O failure during {exc.operation} "
                f"at {exc.path}: {exc}",
                file=sys.stderr,
            )
            sys.exit(1)

        _committed()
        # The result is a fresh save or, on a keyed retry, the replay of a saved step; a
        # replay has the wrap id at the top level. Both carry pending_count, a replay's
        # counted at the retry (an unknown value is never read as 0).
        res = cast("dict[str, Any]", result)
        wrap_id = res.get("wrap_id")
        if wrap_id is None:
            wrap_id = res.get("wrap_result", {}).get("wrap_id")
        pending = res["pending_count"]
        if args.json:
            _print_json({
                "saved": True,
                "path": result["path"],
                "chars": result["chars"],
                "episodes_compressed": result["episodes_compressed"],
                "pending_count": pending,
                "wrap_id": wrap_id,
                "content_hash": result["content_hash"],
            })
            return

        print(f"Memory file saved ({result['chars']:,} chars) to {result['path']}")
        if wrap_id is not None:
            print(f"Wrap id: {wrap_id}")
        print(f"Episodes compressed: {result['episodes_compressed']}")
        if pending:
            print(
                f"{pending} episode(s) are still waiting: "
                f"run prepare-wrap again for the next step."
            )


def cmd_wrap_status(args: argparse.Namespace) -> None:
    """Show wrap-in-progress state (token, episode count, started_at).

    Operator diagnostic for stuck-wrap recovery (10.5c.4a). Reads the
    frozen snapshot via ``Store.load_wrap_snapshot()`` and the wrap
    timestamp via ``Store.get_wrap_started_at()``. Prints a structured
    block when a wrap is in progress, or ``"no wrap in progress"``
    when the store is idle. Recovers from ``StoreError`` partial-state
    integrity failures with an actionable recovery hint (``wrap-cancel``).
    """
    with _open_store(args) as store:
        # One read transaction for every field below (codex L3 on 0.9.30: separate
        # reads could pair one wrap's token with a replacement's gated/bound state).
        status = store.wrap_status_snapshot()
        started_at = status.started_at
        snapshot = status.snapshot
        if status.partial_error is not None:
            exc = status.partial_error
            # Partial-state integrity failure (e.g. wrap_started_at set
            # but wrap_token empty). The operator surface exists
            # precisely for this case — print a clean diagnostic with
            # recovery instructions rather than propagating the
            # exception.
            if args.json:
                _print_json({
                    "status": "partial_state",
                    "wrap_started_at": started_at,
                    "error": str(exc),
                    "operation": exc.operation,
                    "recovery": f"Run `anneal-memory --db {_db_arg(store)} wrap-cancel --partial` to clear the "
                                "stale state (it refuses if a healthy wrap has replaced it).",
                })
                sys.exit(1)
            print(
                "!! store metadata is in a partial wrap-in-progress state",
                file=sys.stderr,
            )
            if started_at:
                print(f"  wrap_started_at: {started_at}", file=sys.stderr)
            print(f"  integrity error: {exc}", file=sys.stderr)
            print(
                f"  recovery: run `anneal-memory --db {_db_arg(store)} wrap-cancel --partial` to clear the "
                "stale state (it refuses if a healthy wrap has replaced it).",
                file=sys.stderr,
            )
            sys.exit(1)

        if snapshot is None:
            if args.json:
                _print_json({
                    "status": "idle",
                    "wrap_started_at": None,
                    "wrap_token": None,
                    "wrap_episode_count": 0,
                    "wrap_episode_ids": [],
                    "wrap_prepare_id": None,
                })
                return
            print("no wrap in progress")
            return

        if args.json:
            _print_json({
                "status": "in_progress",
                "wrap_started_at": started_at,
                "wrap_token": snapshot["token"],
                "wrap_episode_count": len(snapshot["episode_ids"]),
                "wrap_episode_ids": snapshot["episode_ids"],
                "wrap_gated_session": status.gated_session,
                "wrap_token_bound": status.bound_token == snapshot["token"],
                # null: a process before 4.2.0 prepared it, or it was opened
                # without prepare-wrap.
                "wrap_prepare_id": status.prepare_id,
            })
            return

        print(f"wrap in progress since {started_at or '(unknown)'}")
        print(f"  token:    {snapshot['token']}")
        pid = status.prepare_id
        if pid is not None:
            print(f"  prepare id: {pid}")
        else:
            print("  prepare id: none (a process before 4.2.0 prepared it, or it was opened")
            print("  without prepare-wrap): it is saved or cancelled by its token alone,")
            print("  which cannot tell it from a wrap prepared again under that token")
        gated_by = status.gated_session
        if gated_by is not None:
            print(f"  prepared under the consolidate gate by session {gated_by!r}: only that")
            print("  session can complete it (save-continuity"
                  f"{_session_id_flag(gated_by)})")
        bound = status.bound_token == snapshot["token"]
        if bound:
            print("  opened with a token its preparer holds: a cancel without that token")
            print("  is refused")
        print(f"  episodes: {len(snapshot['episode_ids'])}")
        print()
        # The printed commands name this store and this wrap's token, so a copy-paste
        # can act only on the wrap described here: without --db it would hit the
        # default store, and a bare wrap-cancel run later ends whatever is current.
        # A library-minted token or prepare id the CLI cannot accept gets no command
        # at all: without the id the command would be the unprotected one.
        token = snapshot["token"]
        if pid is not None and not _WRAP_TOKEN_RE.fullmatch(pid):
            print("  no command is printed: the command line takes only a 32-hex prepare id,")
            print("  so save or cancel this wrap through the library")
        elif _WRAP_TOKEN_RE.fullmatch(token):
            db_arg = _db_arg(store)
            # With the prepare id when the wrap has one, so the command refuses a wrap
            # prepared again under the same token.
            by_id = f" --prepare-id {pid}" if pid is not None else ""
            own = _session_id_flag(gated_by) if gated_by is not None else ""
            print(f"  complete: anneal-memory --db {db_arg} save-continuity "
                  f"--wrap-token {token}{by_id}{own} <file>")
            if pid is not None:
                print("            (only for a reply whose own prompt came with this prepare id)")
            if gated_by is None and not bound:
                print(f"  abandon:  anneal-memory --db {db_arg} wrap-cancel --wrap-token {token}{by_id}")


def _inspected_cancel_text(db: str) -> str:
    """The cancel a wrap-cancel refusal offers: of a wrap the operator inspected, by
    its token and prepare id, so it refuses any wrap that replaced the one checked."""
    return (
        f"end only a wrap you have inspected: run `anneal-memory --db {db} "
        "wrap-status`, which prints the open wrap's token, its prepare id and when it "
        f"started, then `anneal-memory --db {db} wrap-cancel --wrap-token <that token> "
        "--prepare-id <that prepare id>` (it refuses if yet another wrap has replaced "
        "it; a wrap that shows no prepare id is cancelled by its token alone, which "
        "refuses only a wrap with another token)"
    )


def cmd_wrap_cancel(args: argparse.Namespace) -> None:
    """Clear wrap-in-progress state without recording a completed wrap.

    Operator escape hatch for stuck wraps (10.5c.4a). Delegates to
    ``Store.wrap_cancelled()``, which clears the three wrap-lifecycle
    metadata keys in a single transaction and emits a ``wrap_cancelled``
    audit event with the cancelled token and episode IDs for receipts.
    Prints the cancelled token (if any) to stdout so operators have a
    record of what was cleared.
    """
    expect_token = getattr(args, "wrap_token", None)
    # fullmatch, not match — `$` matches before a trailing newline, so `match`
    # accepts a 33-character token ending in one (easy from a shell command
    # substitution) and the store then reports a misleading ownership mismatch.
    # save-continuity's validator already used fullmatch. codex + glm, L3.
    if expect_token is not None and not _WRAP_TOKEN_RE.fullmatch(expect_token):
        print(
            "Error: --wrap-token must be the 32-character hex token from "
            "prepare-wrap.",
            file=sys.stderr,
        )
        sys.exit(1)
    prepare_id = getattr(args, "prepare_id", None)
    if prepare_id is not None:
        if not _WRAP_TOKEN_RE.fullmatch(prepare_id):
            print(
                "Error: --prepare-id must be 32 lowercase hex characters (the 'Prepare id:' "
                "line of the prepare-wrap, or the prepare id wrap-status prints).",
                file=sys.stderr,
            )
            sys.exit(1)
        if expect_token is None:
            print(
                "Error: --prepare-id needs --wrap-token: a prepare id names a wrap together "
                "with its token.",
                file=sys.stderr,
            )
            sys.exit(1)
    partial = bool(getattr(args, "partial", False))
    if partial and expect_token is not None:
        print(
            "Error: --partial and --wrap-token cannot be combined: --partial clears "
            "the store only while it holds partial wrap state, whatever its token.",
            file=sys.stderr,
        )
        sys.exit(1)

    with _open_store(args) as store:
        # Report from the RECEIPT, read inside the clearing transaction — which
        # holds because Store.wrap_cancelled opens with BEGIN IMMEDIATE (added
        # after 0.9.8, which claimed this without it and so claimed it falsely).
        # This used to load_wrap_snapshot() first and then clear — two reads with
        # a gap, in which a peer can finish the observed wrap and start another,
        # so the clear destroys the new one while the output names the old token.
        # It also meant a partial-state cancel printed "no wrap was in progress",
        # which is false on the one recovery case this subcommand most exists
        # for, and contradicts the error that sent the operator here.
        try:
            receipt = store.wrap_cancelled(
                expect_token=expect_token,
                session_id=getattr(args, "session_id", None),
                force=bool(getattr(args, "force", False)),
                **(cast(dict[str, Any], {"expect_partial": True}) if partial else {}),
                # Only when given, as expect_partial: the plain call is unchanged.
                **(cast(dict[str, Any], {"prepare_id": prepare_id}) if prepare_id else {}),
            )
        except LeaseFencedError as exc:
            print(lease_refusal_text(
                exc, saving=False, wrap_token=expect_token, partial=partial,
                prepare_id=prepare_id), file=sys.stderr)
            sys.exit(1)
        except WrapCancelBoundError:
            # No recipe, as for the gated refusal below.
            print(
                "Refused: the wrap in progress was opened with a token its preparer "
                "holds, and a cancel that names no token cannot end it. Cancelling "
                "it discards that caller's compression, which is the operator's "
                "decision. Nothing was changed.",
                file=sys.stderr,
            )
            sys.exit(1)
        except WrapCancelGatedError as exc:
            # No recipe in this text, on purpose: the reader of a refusal is the
            # caller the bound exists to stop.
            print(
                "Refused: the wrap in progress was prepared under the consolidate "
                "gate by another session. Cancelling it discards that session's "
                "compression, which is the operator's decision. Nothing was changed.",
                file=sys.stderr,
            )
            sys.exit(1)
        except WrapOwnershipError as exc:
            # ⚠ PARITY WITH THE MCP HANDLER IS THE POINT, NOT A COURTESY. 0.9.8
            # shipped the partial-state message on the MCP side and had to fix
            # the CLI "a round later" — the same lands-somewhere-not-everywhere
            # shape. Both surfaces answer the same two facts the same way.
            if partial:
                now = (
                    "a healthy wrap is in progress now, so it was not touched"
                    if exc.actual else "no wrap is in progress now"
                )
                print(
                    f"Nothing was changed: the store no longer holds partial wrap "
                    f"state ({now}).",
                    file=sys.stderr,
                )
            elif exc.partial_state:
                # --partial, not a plain re-run: a peer may clear the state and
                # start a healthy wrap first, and a surviving token may be one
                # --wrap-token cannot accept (L3 r2/r3, 1003+16, run).
                print(
                    "The store holds PARTIAL wrap state — a crash or a hand edit "
                    "left it half-written, and it cannot be saved. prepare-wrap "
                    "will keep refusing until it is cleared. Nothing was changed. "
                    "Re-run with --partial instead of --wrap-token to clear it; "
                    "that refuses if a healthy wrap has replaced it.",
                    file=sys.stderr,
                )
            elif exc.actual is None:
                print(
                    "Nothing to cancel: the wrap you named has already "
                    "completed or been cancelled, and no wrap is in progress "
                    "now. Nothing was changed.",
                    file=sys.stderr,
                )
            elif exc.prepare_id is not None and exc.actual == exc.expected:
                # The token matched, the prepare id did not: the wrap this caller
                # prepared is gone, or the id is a wrong one. No recipe for another session's gated wrap.
                has = (f"its prepare id is {exc.actual_prepare_id}" if exc.actual_prepare_id
                       else "it has no prepare id (a process before 4.2.0 prepared it, "
                            "or it was opened without prepare-wrap)")
                then = ""
                if not (exc.gated_session and exc.gated_session != exc.session_id):
                    then = (" If it really is abandoned, "
                            + _inspected_cancel_text(_db_arg(store)) + ".")
                print(
                    "Refused: the prepare id given is not that of the wrap open under that "
                    f"token: {has}. Nothing was changed. Check that the token and the id "
                    "you gave came from one prepare reply. If they did, your wrap was ended "
                    "and another was prepared under the same token: treat your cancel as "
                    "already done, since cancelling the open wrap would destroy its "
                    "compression. If not, cancel again with the id from that reply." + then,
                    file=sys.stderr,
                )
            elif exc.bound:
                # A re-run without --wrap-token would hit WrapCancelBoundError, so no
                # override is offered, and no recipe.
                print(
                    "Refused: the token given does not match the wrap in progress, "
                    "which was opened with a token its preparer holds. Cancelling it "
                    "discards that caller's compression, which is the operator's "
                    "decision. "
                    + ("--force is ignored while --wrap-token is given. " if exc.force else "")
                    + f"Nothing was changed. Run `anneal-memory --db {_db_arg(store)} wrap-status` to see "
                    "when it started.",
                    file=sys.stderr,
                )
            elif exc.gated_session and exc.gated_session != exc.session_id and exc.force:
                print(
                    "Refused: the token given does not match the wrap in progress, "
                    "which another session prepared under the consolidate gate. "
                    "--force is ignored while --wrap-token is given, so nothing "
                    "was changed.",
                    file=sys.stderr,
                )
            elif exc.gated_session and exc.gated_session != exc.session_id:
                # Parity with the MCP handler: a re-run without --wrap-token would
                # hit the gated refusal, so it is not offered, and no recipe.
                print(
                    "Refused: the token given does not match the wrap in progress, "
                    "which another session prepared under the consolidate gate. "
                    "Cancelling it discards that session's compression, which is "
                    "the operator's decision. Nothing was changed. Run "
                    f"`anneal-memory --db {_db_arg(store)} wrap-status` to see when it started.",
                    file=sys.stderr,
                )
            else:
                # Parity with the MCP handler: the recovery names a wrap someone
                # inspected; a re-run without --wrap-token ends whatever is open
                # when it runs (codex 1211e).
                inspect = _inspected_cancel_text(_db_arg(store))
                never = (
                    ". Do not re-run without --wrap-token: that ends whatever wrap "
                    "is open when it runs."
                )
                if exc.gated_session:
                    print(
                        "Refused: the token given does not match the wrap in "
                        "progress, which was prepared under your own session. "
                        "Nothing was changed. Another wrap may replace it before you "
                        "act. To end it, " + inspect + never,
                        file=sys.stderr,
                    )
                else:
                    print(
                        "Refused: the token given does not match the wrap in "
                        "progress, which may be another session's, or one prepared "
                        "since your token was issued; cancelling it would destroy "
                        "its compression. Nothing was changed. Another "
                        "wrap may replace it before you act. If it really is "
                        "abandoned, " + inspect + never,
                        file=sys.stderr,
                    )
            sys.exit(1)
        _committed()

        if args.json:
            _print_json({
                "status": "cancelled",
                "cancelled_token": receipt.token,
                "cancelled_started_at": receipt.started_at,
                "cancelled_episode_ids": receipt.episode_ids,
                "partial_state": receipt.partial_state,
            })
            return

        if receipt.partial_state:
            token = f" (token: {receipt.token})" if receipt.token else ""
            print(f"corrupt/partial wrap state cleared{token}")
            print("  the store was left part-way through a wrap; episodes are intact")
        elif receipt.token:
            started = f", started {receipt.started_at}" if receipt.started_at else ""
            count = len(receipt.episode_ids) if receipt.episode_ids is not None else 0
            print(f"wrap cancelled (token: {receipt.token}{started})")
            print(f"  {count} episode(s) released — not deleted; the next prepare-wrap picks them up")
        else:
            print("no wrap was in progress (state cleared anyway)")


def cmd_revert_wrap(args: argparse.Namespace) -> None:
    """Undo the newest completed wrap so the next prepare-wrap offers its episodes
    again (``Store.revert_wrap``). Exit 0 when reverted (or already reverted, an
    idempotent retry), 3 when refused with nothing changed (2 is argparse's
    usage-error code, so a refusal must not share it)."""
    def refuse(code: str, detail: str) -> None:
        if args.json:
            _print_json({"refused": code, "detail": detail})
        else:
            print(f"Refused ({code}): {detail}. Nothing was changed.", file=sys.stderr)
        sys.exit(3)

    with _open_store(args) as store:
        try:
            receipt = store.revert_wrap(
                args.wrap_id, reason=args.reason, actor=args.actor,
                lease_token=getattr(args, "lease_token", None),
                allow_missing=bool(getattr(args, "allow_missing", False)))
        except WrapRevertRefused as exc:
            refuse(exc.code, exc.detail)
        except LeaseFencedError as exc:
            refuse("lease_fenced", str(exc))
        except ValueError as exc:
            refuse("bad_argument", str(exc))
    _committed()
    if args.json:
        _print_json({"status": "already_reverted" if receipt.already_reverted else "reverted",
                     **receipt._asdict()})
        return
    if receipt.already_reverted:
        print(f"wrap {receipt.wrap_id} was already reverted (revert {receipt.revert_id}); "
              "nothing changed")
        return
    print(f"wrap {receipt.wrap_id} reverted (revert {receipt.revert_id})")
    print(f"  {receipt.episodes_reoffered} episode(s) reopened; the next prepare-wrap "
          f"window holds {receipt.window_after}")
    if receipt.identity_version is not None:
        print(f"  identity restored as version {receipt.identity_version}")


def cmd_wrap_token_current(args: argparse.Namespace) -> None:
    """Print the current wrap-in-progress token, or empty if none.

    Designed for shell pipelines that ask whether a wrap is open, and which:

        TOKEN=$(anneal-memory wrap-token-current)
        [ -n "$TOKEN" ] && echo "wrap $TOKEN is open"

    It names whatever wrap is open now, so it is not the token to save a reply
    with: that is the one on the ``Wrap token:`` line of the ``prepare-wrap``
    whose prompt the reply answers.

    Prints only the token (no label, no newline-terminated diagnostic)
    when a wrap is pending, or an empty string when idle. Exits 0 in
    both cases — empty output is not an error condition.
    """
    with _open_store(args) as store:
        try:
            snapshot = store.load_wrap_snapshot()
        except StoreError as exc:
            # Partial state: print nothing to stdout (pipeline-safe)
            # and surface the error on stderr with recovery hint.
            print(
                f"Error: store metadata is in a partial wrap-in-progress state: {exc}",
                file=sys.stderr,
            )
            print(
                f"Run `anneal-memory --db {_db_arg(store)} wrap-cancel --partial` to clear the stale state "
                "(it refuses if a healthy wrap has replaced it).",
                file=sys.stderr,
            )
            sys.exit(1)

        if snapshot is None:
            if args.json:
                _print_json({"wrap_token": None})
                return
            # Empty stdout for shell pipeline use.
            return

        if args.json:
            _print_json({"wrap_token": snapshot["token"]})
            return

        # No trailing newline variant — use print default (adds \n)
        # since shell $(...) strips trailing newlines anyway.
        print(snapshot["token"])


_EXPORT_BUSY_DEADLINE_S = 30.0
_BACKUP_BUSY_STATUSES = (5, 6)  # SQLITE_BUSY, SQLITE_LOCKED


class _ExportBusyError(Exception):
    """The database being exported stayed locked past the export's deadline."""


def _backup_sqlite(
    src_conn: sqlite3.Connection, dst_conn: sqlite3.Connection, deadline: float
) -> None:
    """Back an open SQLite connection up into another, finished as one file.

    ``Connection.backup`` retries a BUSY or LOCKED status forever, so the
    progress callback raises once such a status is seen past ``deadline`` (a
    ``time.monotonic()`` value). SQLite's own busy wait is switched off first, so
    it cannot run inside a step and this callback is the bound. The copy is then
    put in rollback-journal mode: that checkpoints a WAL copy into the main file,
    so the copy is one file with nothing left in a ``-wal`` (a Store opened on it
    switches it back to WAL).
    """
    src_conn.execute("PRAGMA busy_timeout = 0")

    def _progress(status: int, remaining: int, total: int) -> None:
        if status in _BACKUP_BUSY_STATUSES and time.monotonic() > deadline:
            raise _ExportBusyError

    src_conn.backup(dst_conn, progress=_progress)
    mode = dst_conn.execute("PRAGMA journal_mode = DELETE").fetchone()[0]
    if str(mode).lower() != "delete":
        raise OSError(f"the copy could not be finished as a single file (journal mode {mode})")


def _fold(path: str) -> str:
    """Case- and Unicode-normalised form for comparing file names (NFC, then casefold)."""
    return unicodedata.normalize("NFC", path).casefold()


def _publish_no_clobber(tmp: Path, out: Path) -> None:
    """Publish the finished ``tmp`` at the absent ``out`` without replacing a file.

    Raises FileExistsError when ``out`` exists. The copy is flushed to disk
    first. A hard link is atomic and create-only, so where the filesystem has
    them nothing that appears at ``out`` is ever replaced. Only when the link
    fails for another reason (FAT, exFAT and many SMB shares have no hard links)
    is the target claimed with an exclusive create and the copy renamed over that
    claim (git's lockfile, with the target as the lock): a concurrent creator is
    still refused, but a process that deletes the claim and writes its own file
    before the rename is overwritten (walopen L3 r15). A failure or interrupt
    after the claim leaves it as an empty file (see :func:`_publish_by_claim`).
    """
    fd = os.open(tmp, os.O_RDWR | getattr(os, "O_BINARY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.link(tmp, out)
    except FileExistsError:
        # NFS may answer a retransmitted LINK with EEXIST after the first one
        # succeeded (open(2)): if ``out`` is our own inode, it was published. An
        # inode number of 0 identifies nothing (some Windows/SMB stat results),
        # so it never counts as ours (walopen L3 r16, codex).
        try:
            mine, there = os.stat(tmp), os.lstat(out)
            ours = bool(mine.st_ino) and (mine.st_dev, mine.st_ino) == (there.st_dev, there.st_ino)
        except OSError:
            ours = False
        if not ours:
            raise
    except OSError:
        _publish_by_claim(tmp, out)
    _fsync_dir(out.parent)


def _publish_by_claim(tmp: Path, out: Path) -> None:
    """The no-hard-link publish of :func:`_publish_no_clobber`.

    A failure or an interrupt after the claim LEAVES whatever is at ``out``
    and says to inspect it: removing the claim is a check and then an unlink by name,
    which removes whatever another process put there in between, and on
    filesystems that report inode 0 cannot even tell the claim from another
    empty file (walopen L3 r17, codex HIGH + glm HIGH + complement MED). So
    nothing here deletes a file at ``out``.
    """
    # Staged (walopen L3 r21): a FileExistsError from the exclusive create is
    # another process's file and passes through untouched; any other failure,
    # from the create on (a close that raises after creating, an interrupt before
    # the rename), gets the note. The claim is an owning file object, so no bare
    # descriptor is ever stranded, and its one close is never retried.
    stage = "claim"
    try:
        with open(out, "xb"):
            stage = "created"  # only the create itself is "claim" (L3 r22)
        stage = "replace"
        os.replace(tmp, out)
    except BaseException as exc:
        if stage == "claim" and isinstance(exc, FileExistsError):
            raise
        # State-neutral: what sits at ``out`` cannot be known here (another
        # process may have replaced the claim), so the note asserts nothing about
        # it (walopen L3 r18).
        with contextlib.suppress(Exception):
            print(
                f"Note: the export stopped while publishing {out}; if a file is there, "
                "inspect it before removing anything.",
                file=sys.stderr,
            )
        if isinstance(exc, FileExistsError):
            # Not "someone created --output": the claim was ours (L3 r18). No
            # errno: OSError(EEXIST, ...) would construct a FileExistsError.
            raise OSError(f"publishing over the claim failed: {exc}") from exc
        raise


def _is_named_sink(fd: int) -> bool:
    """True when ``fd`` is a FIFO, the null device or a terminal: the only
    existing outputs written in place. A device class is not enough: a block
    device is a disk (L3 r2) and so is a macOS raw disk, a character device (L3 r3)."""
    st = os.fstat(fd)
    if stat.S_ISFIFO(st.st_mode):
        return True
    if not stat.S_ISCHR(st.st_mode):
        return False
    if os.isatty(fd):
        return True
    try:
        null = os.stat(os.devnull)
    except OSError:
        return False
    # Windows stat results carry no st_rdev; without a device number to match,
    # the device is not known to be the null device, so it is refused (L3 r9).
    rdev = getattr(st, "st_rdev", None)
    null_rdev = getattr(null, "st_rdev", None)
    return rdev is not None and stat.S_ISCHR(null.st_mode) and rdev == null_rdev


def _pin_parent(out: Path) -> Path:
    """``out`` with its directory resolved once, so the temp, the publish and the
    cleanup all happen in one directory even if a symlink in the path is
    retargeted mid-export (L3 r1, codex: the temp leaked in the old one)."""
    return Path(os.path.realpath(out.parent)) / out.name


def _refuse_existing_output(out: Path) -> NoReturn:
    """Exit 1: every export format refuses an existing --output the same way."""
    print(
        f"Error: {out} exists; export never overwrites a file. "
        "Remove it or choose another --output.",
        file=sys.stderr,
    )
    sys.exit(1)


def _write_text_no_clobber(text: str, out: Path) -> None:
    """Write ``text`` at ``out`` as the sqlite export publishes its copy.

    Refuses an existing file, directory or dangling symlink at ``out``; the text
    goes to a private temp beside ``out`` and is published by
    :func:`_publish_no_clobber`, so a failed write never leaves a partial file at
    ``out`` (without hard links, an interrupted publish can leave its empty claim).
    Text mode, as ``Path.write_text`` was: platform newlines, UTF-8.

    An existing FIFO, null device or terminal (see :func:`_is_named_sink`) holds no
    file to clobber, so it is written in place, as the shell's noclobber (``set -C``)
    allows ``>/dev/null`` (L2 r1: the refusal had broken ``-o /dev/stdout`` and pipes).
    It is opened without create or truncate and checked on the open descriptor,
    so a regular file put there in between is refused, never truncated. The rule
    is the name's, as the shells' noclobber has it (bash ``set -C`` and zsh both
    refuse ``>/dev/stdout`` when stdout is redirected to a file, measured 10-10):
    ``-o /dev/stdout`` writes to a terminal or pipe and is refused when stdout is a
    file. An exception for our own streams was beaten a new way in L3 r2-r6 and is
    deleted (spore-813).
    """
    try:
        dest = _pin_parent(out)
    except (ValueError, OSError) as exc:
        print(f"Error: export to {out} failed: {exc}", file=sys.stderr)
        sys.exit(1)
    if os.path.lexists(dest):
        try:
            fd = os.open(dest, os.O_WRONLY | getattr(os, "O_NOCTTY", 0))
        except (ValueError, OSError):
            _refuse_existing_output(out)  # a directory, a dangling symlink…
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        try:
            with fh:  # owns the descriptor from here
                refuse = not _is_named_sink(fh.fileno())
                if not refuse:
                    fh.write(text)
        except (ValueError, OSError) as exc:
            print(f"Error: export to {out} failed: {exc}", file=sys.stderr)
            sys.exit(1)
        if refuse:
            _refuse_existing_output(out)
        return
    tmp = dest.parent / f".{os.getpid()}-{uuid.uuid4().hex}.export-tmp"
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            fh.write(text)
        _publish_no_clobber(tmp, dest)
    except FileExistsError:
        print(f"Error: {out} appeared during the export; nothing was overwritten", file=sys.stderr)
        sys.exit(1)
    except (ValueError, OSError) as exc:  # NUL in a path, unwritable dir…
        print(f"Error: export to {out} failed: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


# The first page of an every-episode read; a store holding more is read again whole.
_RECALL_ALL_PAGE = 100000


def _recall_all(store: Store) -> Any:
    """Every episode, superseded ones too, newest first: a single capped page dropped
    the oldest past it and the command still reported success. Call inside a read
    snapshot, so the second read sees the rows the first counted."""
    result = store.recall(limit=_RECALL_ALL_PAGE, include_superseded=True)
    if result.total_matching > len(result.episodes):
        result = store.recall(limit=result.total_matching, include_superseded=True)
    return result


def cmd_export(args: argparse.Namespace) -> None:
    """Export store data."""
    fmt = args.format

    if fmt == "sqlite":
        # Use SQLite backup API for a consistent snapshot (safe even mid-transaction)
        db_path = _db_path(args.db)
        if not db_path.exists():
            print(f"Error: database not found: {db_path}", file=sys.stderr)
            sys.exit(1)
        out = Path(args.output) if args.output else Path(f"anneal-export-{datetime.now().strftime('%Y%m%d-%H%M%S')}.db")
        try:  # both paths checked before either connection opens (walopen L3 r7)
            src_target, dst_target = sqlite_path(db_path), sqlite_path(out)
            if dst_target == ":memory:":
                raise ValueError("an export needs a file to write; ':memory:' is not one")
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        # The source is opened once, first: the guard, the emptiness check and the
        # backup all see the one file SQLite opened (walopen r15: a retargeted
        # symlink or a deleted source must not export a different or empty DB).
        try:
            deadline = time.monotonic() + _EXPORT_BUSY_DEADLINE_S
            # must_exist: a source removed since the check above is an error, never
            # recreated empty at the user's path (walopen L3 r15, codex).
            src_conn = sqlite_connect(src_target, must_exist=True, timeout=_EXPORT_BUSY_DEADLINE_S)
        except (sqlite3.Error, OSError, ValueError) as exc:
            print(f"Error: export to {out} failed: {exc}", file=sys.stderr)
            sys.exit(1)
        try:
            try:
                # One read transaction: SQLite's busy wait (the connection's
                # timeout) bounds its first read; the backup gets what is left of
                # the same deadline.
                src_conn.execute("BEGIN")
                page_count = src_conn.execute("PRAGMA page_count").fetchone()[0]
                canon = src_conn.execute("PRAGMA database_list").fetchone()[2] or ""
                src_conn.execute("COMMIT")
            except sqlite3.Error as exc:
                print(f"Error: export to {out} failed: {exc}", file=sys.stderr)
                sys.exit(1)
            if page_count == 0:
                print(
                    f"Error: {db_path} is empty; there is nothing to export",
                    file=sys.stderr,
                )
                sys.exit(1)
            # The output may not be the database or any file SQLite keeps for it,
            # named as given or resolved (a backup over a live -wal/-shm/-journal
            # corrupts the store). Compared case-folded: a false refusal of a
            # case-variant name is acceptable.
            try:
                guarded = {
                    _fold(os.path.realpath(base + suffix))
                    for base in (os.path.abspath(db_path), os.path.realpath(db_path), canon)
                    if base
                    for suffix in ("", "-wal", "-shm", "-journal")
                }
                if _fold(os.path.realpath(out)) in guarded:
                    print(
                        "Error: --output is the database being exported or one of its files",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                dest = _pin_parent(out)
            except (OSError, ValueError) as exc:
                print(f"Error: export to {out} failed: {exc}", file=sys.stderr)
                sys.exit(1)
            # Export never writes into an existing path (as SQLite's VACUUM INTO
            # refuses a non-empty target): lexists also catches a dangling symlink.
            if os.path.lexists(dest):
                _refuse_existing_output(out)
            # The copy is built in a private temp in --output's directory and
            # published without replacing a file, so a failed export leaves nothing
            # at --output and deletes only its own temp.
            tmp = dest.parent / f".{os.getpid()}-{uuid.uuid4().hex}.export-tmp"
            size = 0
            try:
                tmp_conn = sqlite_connect(sqlite_path(tmp))
                try:
                    _backup_sqlite(src_conn, tmp_conn, deadline)
                finally:
                    tmp_conn.close()
                size = tmp.stat().st_size
                _publish_no_clobber(tmp, dest)
            except FileExistsError:
                print(f"Error: {out} appeared during the export; nothing was overwritten", file=sys.stderr)
                sys.exit(1)
            except _ExportBusyError:
                print(
                    f"Error: export to {out} failed: the database being exported stayed locked for "
                    f"{_EXPORT_BUSY_DEADLINE_S:g}s",
                    file=sys.stderr,
                )
                sys.exit(1)
            except (ValueError, OSError, sqlite3.Error) as exc:  # NUL in a path, unwritable dir…
                print(f"Error: export to {out} failed: {exc}", file=sys.stderr)
                sys.exit(1)
            finally:
                # The temp and any sidecar SQLite left beside it are this export's own.
                for leftover in ("", "-wal", "-shm", "-journal"):
                    with contextlib.suppress(OSError):
                        os.unlink(f"{tmp}{leftover}")
        finally:
            src_conn.close()
        if args.json:
            _print_json({"format": "sqlite", "path": str(out), "size_bytes": size})
        else:
            print(f"Exported SQLite database to {out} ({size:,} bytes)", file=sys.stderr)
        return

    with _open_store(args) as store:
        # One read snapshot over every database read below (L3 r1): the episodes,
        # their trust, edges and origin were read in separate snapshots, so a
        # delete between them left an exported episode with content and no
        # origin, which import then recorded at its declared class.
        with store._db_boundary("recall"), store._read_snapshot():
            # Gather all data. Superseded episodes are kept (invalidate, never
            # delete), so an export carries them, marked, plus the links.
            result = _recall_all(store)
            episodes = [_episode_dict(ep) for ep in result.episodes]
            # CAP-08: the trust class rides along when it is not the default, so a
            # JSON round trip does not turn an external episode into an agent one.
            # It is the EFFECTIVE class (an agent summary of an external page exports
            # as external), so a round trip never raises an episode's trust (codex r3
            # #3). The derivation edges are written for the record only: import does
            # not read them (a file cannot vouch, and a merged edge could; L3 r5).
            export_trust = store.effective_trust_map(ep["id"] for ep in episodes)
            export_edges = store.derived_edges(ep["id"] for ep in episodes)
            # B4: origin rides along for every episode. The effective trust above is
            # corroborative (the highest source wins), so on its own it re-records
            # an episode a runtime context capped at the class it was declared with;
            # import takes the lower of the two, so a file can lower origin, never
            # raise it.
            export_origin = store.origin_map(ep["id"] for ep in episodes)
            claims = store._operator_claims_locked([ep["id"] for ep in episodes])
            for ep in episodes:
                if ep["id"] in claims:
                    ep["operator_claim"] = True
                if ep["id"] in export_trust:
                    ep["trust"] = export_trust[ep["id"]]
                if ep["id"] in export_origin:
                    ep["origin"] = export_origin[ep["id"]]
                if ep["id"] in export_edges:
                    ep["derived_from"] = [
                        {"id": src, **({"gone_trust": gone} if gone is not None else {})}
                        for src, gone in export_edges[ep["id"]]
                    ]
            supersessions = store.supersession_links()
            continuity = store.load_continuity()
            meta = _load_meta_or_exit(store)

            # Get wrap history (serialize as dicts for JSON export compatibility)
            wraps = [_wrap_entry(w) for w in store.get_wrap_history()]
            requires_baton = store.consolidate_requires_baton()

        if fmt == "json":
            export_data = {
                "anneal_memory_export": True,
                "format_version": 1,
                "version": __version__,
                "exported_at": _now_utc_str(),
                "project_name": store.project_name,
                "episodes": episodes,
                "supersessions": supersessions,
                "wraps": wraps,
                "continuity": continuity,
                "meta": meta,
                # Informational, like supersessions: import never sets a policy on
                # the target store; it warns when the source had one (spore-1170).
                "consolidate_requires_baton": requires_baton,
            }
            if args.output:
                out = Path(args.output)
                _write_text_no_clobber(_json_text(export_data), out)
                if args.json:
                    _print_json({"format": "json", "path": str(out), "episodes": len(episodes)})
                else:
                    print(f"Exported {len(episodes)} episodes to {out}", file=sys.stderr)
            else:
                _print_json(export_data)

        elif fmt == "markdown":
            lines = [f"# anneal-memory Export — {store.project_name}", ""]
            lines.append(f"Exported: {_now_utc_str()}")
            lines.append(f"Version: {__version__}")
            lines.append(f"Episodes: {len(episodes)}")
            lines.append(f"Wraps: {len(wraps)}")
            lines.append("")

            if continuity:
                lines.append("---")
                lines.append("## Continuity File")
                lines.append("")
                lines.append(continuity)
                lines.append("")

            lines.append("---")
            lines.append("## Episodes")
            lines.append("")
            for ep in episodes:
                replaced = f" (superseded by {ep['superseded_by']})" if ep.get("superseded_by") else ""
                lines.append(f"### [{ep['id']}] {ep['type']} — {ep['timestamp']}{replaced}")
                if ep.get("source") and ep["source"] != "agent":
                    lines.append(f"Source: {ep['source']}")
                model = metadata_model(ep["metadata"])
                if model:
                    lines.append(f"Model: {model}")
                lines.append("")
                lines.append(ep["content"])
                lines.append("")


            text = "\n".join(lines)
            if args.output:
                out = Path(args.output)
                _write_text_no_clobber(text, out)
                if args.json:
                    _print_json({"format": "markdown", "path": str(out), "episodes": len(episodes)})
                else:
                    print(f"Exported {len(episodes)} episodes to {out}", file=sys.stderr)
            else:
                print(text)


def _warn_if_policy_lost(store: Store) -> None:
    """spore-1170 LOW: the export dropped the require-baton policy, so a store
    rebuilt from it silently lost its consolidate protection. Import still never
    sets it: a policy change on an existing target is the operator's act."""
    if not store.consolidate_requires_baton():
        print(
            "Warning: the exported store required the consolidate baton; this store "
            "does not. Set it with Store.set_consolidate_requires_baton(True) if it "
            "should.",
            file=sys.stderr,
        )


def cmd_import(args: argparse.Namespace) -> None:
    """Import episodes from a JSON export file.

    Imports episodes only, not continuity, wrap history, or
    supersession links: an export's superseded episodes come back unhidden;
    re-link them with ``supersede`` if they should stay hidden.
    This is intentional: the import carries the raw material only, and the
    continuity is rebuilt by the agent's own compression acts during wraps.
    Exit 3 when an episode could not be imported (the others were).
    """
    import_path = Path(args.path)
    if not import_path.exists():
        print(f"Error: file not found: {import_path}", file=sys.stderr)
        sys.exit(1)

    try:
        data = json.loads(import_path.read_text(encoding="utf-8"))
    except OSError as e:
        print(f"Error: cannot read {import_path}: {e}", file=sys.stderr)
        sys.exit(1)
    except (ValueError, RecursionError) as e:
        # ValueError covers bad JSON, a non-UTF-8 file and the int digit limit
        print(f"Error: invalid JSON: {e}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(data, dict) or not data.get("anneal_memory_export"):
        print("Error: file is not an anneal-memory export (missing 'anneal_memory_export' key).", file=sys.stderr)
        sys.exit(1)

    # Check format version compatibility
    _SUPPORTED_FORMAT_VERSION = 1
    file_version = data.get("format_version", 1)
    if not isinstance(file_version, int) or isinstance(file_version, bool):
        print("Error: 'format_version' must be an integer.", file=sys.stderr)
        sys.exit(1)
    if file_version > _SUPPORTED_FORMAT_VERSION:
        print(
            f"Warning: export format version {file_version} is newer than supported version "
            f"{_SUPPORTED_FORMAT_VERSION}. Some data may be lost or misinterpreted.",
            file=sys.stderr,
        )

    policy_exported = data.get("consolidate_requires_baton") is True

    episodes = data.get("episodes", [])
    if not isinstance(episodes, list):
        print("Error: 'episodes' must be a list.", file=sys.stderr)
        sys.exit(1)
    if not all(isinstance(e, dict) for e in episodes):
        # a non-object entry is refused before the store opens; any other bad
        # entry is counted in `errors` per episode, after earlier ones committed
        print("Error: every entry in 'episodes' must be an object.", file=sys.stderr)
        sys.exit(1)
    if not episodes:
        if policy_exported:
            # An empty export still warns (L1 + L2), through a read-only probe of an
            # existing target only: the no-op import must not take the writer lock
            # or fail on a missing database (L3: codex MED, complement LOW).
            db_path = _db_path(args.db)
            if db_path.exists():
                try:
                    probe = Store(db_path, audit=False, read_only=True)
                    try:
                        _warn_if_policy_lost(probe)
                    finally:
                        probe.close()
                except Exception as exc:
                    # A warning must never fail the import, and must not go quiet
                    # either: an unverifiable policy is reported, not skipped
                    # (L3 r2: codex MED + complement LOW).
                    print(
                        "Warning: the exported store required the consolidate baton, and "
                        f"this store's policy could not be read to check it ({exc}).",
                        file=sys.stderr,
                    )
        if args.json:
            _print_json({"imported": 0, "skipped": 0, "errors": 0, "trust_lowered": 0,
                         "trust_capped": 0})
        else:
            print("No episodes to import.")
        return

    with _open_store(args) as store:
        if policy_exported:
            _warn_if_policy_lost(store)
        imported = 0
        skipped = 0
        errors = 0

        lowered = 0
        capped = 0
        for ep_data in episodes:
            try:
                # CAP-08: an export file is plain JSON anyone can edit, so it can
                # lower trust but never vouch: anything above agent comes in as
                # agent, counted in the output so the cap is not silent (C#11).
                # The Store is opened at agent, so it would refuse it anyway.
                raw_trust = ep_data.get("trust")
                ep_trust = raw_trust if raw_trust is not None else DEFAULT_TRUST
                was_capped = trust_rank(ep_trust) > trust_rank(DEFAULT_TRUST)
                if was_capped:
                    ep_trust = DEFAULT_TRUST

                # Check if episode already exists
                existing = store.get(ep_data["id"])
                if existing is not None:
                    # An existing id still takes a LOWER trust from the file
                    # (codex r1 #6), but only from a class the file states at or
                    # below agent: a missing field, or an operator one the file
                    # cannot vouch for, asserts nothing, so re-importing a store's
                    # own export never demotes its operator episodes (codex +
                    # complement r2).
                    current = store.trust_map([existing.id]).get(existing.id, DEFAULT_TRUST)
                    if (raw_trust is not None
                            and trust_rank(raw_trust) <= trust_rank(DEFAULT_TRUST)
                            and trust_rank(raw_trust) < trust_rank(current)):
                        store.set_trust(existing.id, ep_trust, actor="cli:import")
                        lowered += 1
                    skipped += 1
                    continue

                # B4: the file's origin, when it has one, is a floor on the origin
                # the record computes from the declared class: the lower wins, so
                # an edited file can lower origin and never raise it. An export
                # from before origin was written has no field and imports as it
                # always did. A value that is not a class is refused like an
                # unknown trust (runtime_context raises ValueError).
                file_origin = ep_data.get("origin")
                # A hand-edited non-string (a list, an object, a number) is
                # refused here by name; it reached runtime_context and was
                # reported as an unknown trust (L3 r1).
                if file_origin is not None and not isinstance(file_origin, str):
                    raise ValueError(
                        f"unknown origin {file_origin!r}; expected one of "
                        f"{', '.join(TRUST_LEVELS)}")
                # A wrap warning only. Prefer origin to today's trust: an
                # operator note may have been demoted or an agent note promoted.
                # Older exports have only trust; later hops carry the warning
                # separately because even origin is capped on the first import.
                operator_claim = (
                    file_origin == "operator" or (file_origin is None and was_capped)
                    or ep_data.get("operator_claim") is True
                )
                with (store.runtime_context(floor=file_origin)
                      if file_origin is not None else contextlib.nullcontext()):
                    store._import_record(
                        ep_data.get("id"),
                        operator_claim=operator_claim,
                        content=ep_data["content"],
                        episode_type=ep_data["type"],
                        source=ep_data.get("source", "import"),
                        metadata=ep_data.get("metadata"),
                        timestamp=ep_data.get("timestamp"),
                        trust=ep_trust,
                    )
                imported += 1
                capped += was_capped
            except Exception as e:
                errors += 1
                # On stderr under --json too: the report counts errors, never names them.
                print(f"  Error importing episode {ep_data.get('id', '?') if isinstance(ep_data, dict) else '?'}: {e}", file=sys.stderr)

        # An episode already there is done too, so a retry answers as the first run did.
        # With refusals it exits 3, report lost or not. A run with nothing in it at all
        # still fails on a lost report.
        if imported or lowered or skipped or errors:
            _committed()
        if args.json:
            _print_json({"imported": imported, "skipped": skipped, "errors": errors,
                         "trust_lowered": lowered, "trust_capped": capped})
        else:
            print(f"Import complete: {imported} imported, {skipped} skipped (already exist), {errors} errors"
                  + (f", trust lowered on {lowered} existing" if lowered else "")
                  + (f", {capped} brought in as agent (the file cannot vouch for "
                     "operator)" if capped else ""))
    if errors:
        sys.exit(3)  # as team-import: what could be imported was, and some was not


def cmd_team_import(args: argparse.Namespace) -> None:
    """Import a team ledger as provenance-carrying episodes (see anneal_memory.team).

    Exit 0 when everything verified and imported; exit 3 when something was
    refused or in conflict (everything verifiable was still imported, and the
    report says what was not)."""
    from .team import import_ledger, read_ledger_lines, read_stream_lines, stream_framing

    sources = list(args.sources or [])
    if not sources:
        print("Error: pipe the ledger's exporter into '-' "
              "(levain team export --jsonl | anneal-memory team-import -), "
              "or give ledger file(s).", file=sys.stderr)
        sys.exit(2)
    chunks: list[list[str]] = []
    for src in sources:
        if src == "-":
            try:
                chunks.append(read_stream_lines(sys.stdin.buffer))
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                sys.exit(1)
        else:
            # read_ledger_lines names a missing file, a directory and an
            # unexpandable ~user path itself, as a ValueError.
            try:
                chunks.append(read_ledger_lines([src]))
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                sys.exit(1)
    lines = [ln for chunk in chunks for ln in chunk]
    live = [c for c in chunks if any(ln.strip() for ln in c)]
    if len(live) > 1 and any(stream_framing(c) != "none" for c in live):
        print("Error: framed input (a header line, then envelopes) is one source; "
              "do not combine it with other files or stdin.", file=sys.stderr)
        sys.exit(2)
    authority = [a.strip() for chunk in (args.link_authority or []) for a in chunk.split(",") if a.strip()]
    owners = [a.strip() for chunk in (args.call_owner or []) for a in chunk.split(",") if a.strip()]
    if (authority or owners) and any(stream_framing(c) == "v3" for c in live):
        print("Error: --link-authority and --call-owner apply to v1/v2 input; a v3 stream "
              "carries the exporter's verdict.", file=sys.stderr)
        sys.exit(2)
    with _open_store(args) as store:
        report = import_ledger(store, lines, dry_run=args.dry_run, link_authority=authority,
                               call_owners=owners)
    if not args.dry_run:
        _committed()
    data = report.to_dict()
    if args.json:
        _print_json(data)
    else:
        verb = "Would import" if args.dry_run else "Imported"
        print(
            f"{verb} {data['imported']} entries ({data['already_present']} already present, "
            f"{data['already_removed']} pruned or deleted here earlier, "
            f"{data['skipped_ack']} acks skipped); {data['links_made']} supersession links, "
            f"{len(data['links_pending'])} pending"
        )
        # Every note goes before the findings: a caller that shows only the last stderr line
        # shows a finding, not a note.
        if data["links_unauthorized"]:
            print("  note: a link is judged only on the import that first brings in either "
                  "entry, so re-running with more authority will not make the links below; "
                  "someone with authority can record a new entry that supersedes the target",
                  file=sys.stderr)
        if data["links_to_removed"]:
            print(f"  note: {len(data['links_to_removed'])} link(s) name an entry pruned or "
                  "deleted here; nothing is hidden", file=sys.stderr)
        if data["framing"] == "none" and data["imported"] + data["already_present"]:
            print("  note: unframed input; a second root inside one file is not detected "
                  "(an exporter that frames its output closes this)", file=sys.stderr)
        for item in data["cross_author_links"]:
            print(f"  note: {item['by']} superseded {item['target']} (another author's entry)",
                  file=sys.stderr)
        if data["framing"] == "v3":
            print(f"  team links: {data['snapshot']}; {len(data['links_added'])} added, "
                  f"{len(data['links_added_legacy'])} added on first import, "
                  f"{len(data['links_removed'])} removed to match the ledger, "
                  f"{data['links_adopted']} adopted, "
                  f"{len(data['overrides_recorded'])} operator removal(s) recorded, "
                  f"{len(data['reimported'])} entr(ies) re-imported, "
                  f"{len(data['rehashed'])} re-hashed (same text), "
                  f"{len(data['replaced'])} replaced by a new episode, "
                  f"{len(data['sanitised'])} sanitised",
                  file=sys.stderr)
            for item in data["unmappable"]:
                print(f"  unmappable: {item['id']}: {item['reason']}", file=sys.stderr)
            for note in data["snapshot_notes"]:
                print(f"  note: {note}", file=sys.stderr)
        for key in ("rejected", "chain_problems", "conflicts", "links_refused",
                    "links_unauthorized"):
            for item in data[key]:
                print(f"  {key}: {item}", file=sys.stderr)
    if not report.clean:
        sys.exit(3)


def cmd_team_status(args: argparse.Namespace) -> None:
    """Show the team link snapshots in this store."""
    with _open_store(args) as store:
        data = store.team_snapshot_status()
    if args.json:
        _print_json(data)
        return
    unmanaged = (f"Rewired link rows no snapshot owns, hiding an imported team entry "
                 f"(never adopted; remove by hand if wrong): {data['unmanaged_rewired']}")
    if not data["keys"]:
        print("No team snapshot (no v3 team-import has replaced links here).")
        if data["unmanaged_rewired"]:
            print(unmanaged)
        return
    for k in data["keys"]:
        print(f"key {k['key']}  root {k['root']}  {'active' if k['active'] else 'inactive'}  "
              f"epoch {k['epoch'][:12]} repin {k['repin_n']} pos {k['pos']} seq {k['seq']}  "
              f"owns {k['owned']} link(s)")
    print(f"Operator overrides: {data['overrides']}")
    print(f"Team episodes retention keeps (enforced by an active key): "
          f"{data['protected_episodes']}")
    for n in data["notes"]:
        print(f"  {n['kind']}: {n['entry_id']} ({n['detail']}) [key {n['key']}]")
    if data["unmanaged_rewired"]:
        print(unmanaged)


def cmd_team_forget_key(args: argparse.Namespace) -> None:
    """Release a team snapshot key."""
    with _open_store(args) as store:
        n = store.team_forget_key(args.key)
        _committed()
    if args.json:
        _print_json({"key": args.key, "released": n})
    else:
        print(f"Released {args.key}: {n} link(s) no longer owned.")


def _read_audit_entries(
    args: argparse.Namespace, db_path: Path
) -> tuple[list[dict], bool, bool, list[str], bool, frozenset[str] | None]:
    """One pass of ``cmd_audit``'s read: ``(entries, anchor_trusted, found,
    warnings, consistent, names)``. Warnings are returned, not printed, so a
    retried pass does not print a warning about a state it then read past.
    ``consistent`` is False when the pass itself saw a trail mid-change (a read
    error, a manifested file missing, a sealed file the manifest does not cover);
    ``names`` is the listing the pass was decided from."""
    stem = db_path.stem
    audit_dir = db_path.parent
    active_path = audit_dir / f"{stem}.audit.jsonl"
    manifest_path = audit_dir / f"{stem}.audit.manifest.json"

    # Collect all audit files in chronological order
    files_to_read: list[Path] = []
    warnings: list[str] = []
    anchor_trusted = True
    # The manifest's filenames when it was read (an empty set when the listing
    # shows none); None when it could not be read, which is already warned.
    manifest_names: set[str] | None = None
    missing_manifested: list[str] = []
    # ⛔ ONE LISTING DECIDES MARKERS AND WHICH FILES EXIST (codex, re-pass
    # 598cd40ffcfcbc18). Separate probes let a quarantine land between the
    # marker check and the manifest check, showing the active file as trusted
    # history with no warning, and an unguarded exists() tracebacked in a
    # mode-000 directory (reproduced).
    marker_list_error: OSError | None = None
    names: set[str] | None
    consistent = True
    try:
        names = {p.name for p in audit_dir.iterdir() if p.name.startswith(f"{stem}.audit.")}
    except FileNotFoundError:
        names = set()
    except OSError as e:
        names, marker_list_error = None, e
    markers = _markers_in_audit(names, stem) if names is not None else []
    # ⛔ anchor_trusted only ever moves from True to False below (re-pass of the
    # hybrid fix-diff, input a927e791ce5df4eb): a later branch that assigned
    # True back reported a quarantined, unreadable or unlistable trail as trusted.
    if markers:
        anchor_trusted = False
        warnings.append(
            f"Warning: the audit manifest is quarantined as {markers[-1]}; "
            "sealed audit history is omitted, showing the active file only. "
            f"Run {_repair_command(db_path)} to rebuild it."
        )
    elif marker_list_error is not None:
        # codex, L3 of the hybrid, reproduced at mode 0o300: an unlistable
        # directory read as "no marker", so a quarantined trail printed its
        # active file as the whole history with anchor_trusted true. A readable
        # manifest does not rule a marker out: a repair can save the manifest
        # and then fail to release its marker.
        anchor_trusted = False
        warnings.append(
            f"Warning: the audit directory cannot be listed ({marker_list_error}), "
            "so a quarantined manifest cannot be ruled out; sealed audit history "
            "may be omitted, showing the active file only."
        )
    # With a marker on disk the manifest is not read, even when one exists: a
    # repair can save it and then fail to release the marker, and reading it
    # contradicted the warning above (codex, re-pass 598cd40ffcfcbc18). With
    # no listing, the read itself is the probe, under the guard below.
    leftover_anchor = ""  # retention's leftovers end on it (anneal-memory#83)
    if not markers and (names is None or manifest_path.name in names):
        try:
            # A FOURTH manifest reader, missed by all three prior fix
            # rounds (complement L3, 2026-09-13, round 3) — same class
            # as ``verify()``/``_seed_from_manifest``/``_load_manifest``:
            # a torn multibyte or wrong-shaped manifest tracebacked out
            # of this command instead of degrading to "no files."
            manifest = _parse_audit_manifest_bytes(_read_audit_bytes(manifest_path), stem)
            manifest_names = {f["filename"] for f in manifest.get("files", [])}
            leftover_anchor = manifest.get("chain_anchor") or ""
            anchor_trusted = anchor_trusted and manifest.get("chain_anchor_recovered") is not True
            for f in manifest.get("files", []):
                fpath = audit_dir / f["filename"]
                # is_file(), not exists() (codex, round 6): a filename
                # resolving to a subdirectory passes exists() and then
                # crashes the reader further down.
                if fpath.is_file():
                    files_to_read.append(fpath)
                else:
                    missing_manifested.append(f["filename"])
        except FileNotFoundError:
            if names is not None:
                # Listed, then gone: a quarantine renamed it during this command.
                anchor_trusted = False
                files_to_read = []
                warnings.append(
                    f"Warning: manifest {manifest_path} disappeared while it was being "
                    "read (it may have just been quarantined); sealed audit history is "
                    "omitted, showing the active file only."
                )
        except _AuditManifestNewer as e:
            anchor_trusted = False
            files_to_read = []
            warnings.append(
                f"Warning: {e} Sealed audit history is omitted, showing the "
                "active file only."
            )
        except _CORRUPT_AUDIT_MANIFEST:
            # codex (L3, round 3): silently degrading to "active file
            # only" presented an INCOMPLETE audit history as if it were
            # complete, with nothing telling the operator sealed history
            # was omitted. Surfaced on stderr (not raised — the same
            # degrade-and-keep-working policy every other reader in this
            # module uses) so the JSON/text output shape is unchanged
            # but the omission is no longer silent.
            # ⚠ OSError added round 4 (codex): the warning's own text
            # said "or unreadable" but nothing caught a read failure
            # (PermissionError, I/O error) — this reporting command
            # should degrade the same way a corrupt manifest does, not
            # traceback on a disk error it cannot fix.
            anchor_trusted = False
            files_to_read = []
            warnings.append(
                f"Warning: manifest {manifest_path} is corrupt or "
                "unreadable; sealed audit history is omitted, showing "
                "the active file only."
            )
    if names is not None:
        if active_path.name in names:
            files_to_read.append(active_path)
    else:
        try:
            if active_path.is_file():
                files_to_read.append(active_path)
        except OSError:
            pass

    # A manifested file that is not on disk is history this pass cannot show
    # (codex HIGH, re-pass adde8c3bcfc957e5, reproduced: retention unlinked a
    # week before saving the manifest, and 3 of 6 entries read as trusted).
    if manifest_names is not None and not markers and missing_manifested:
        anchor_trusted = False
        consistent = False
        warnings.append(
            f"Warning: manifested audit file(s) missing: {', '.join(missing_manifested)}; "
            "output may be incomplete."
        )

    # ⛔ A SEALED FILE THE MANIFEST DOES NOT COVER MEANS THE OUTPUT IS PARTIAL
    # (codex HIGH, re-pass 745129a900596363, reproduced): a rotation that has
    # renamed the active file but not yet saved the manifest left that week out,
    # with anchor_trusted true and no warning. verify() reports the same state
    # as invalid, through the same predicate.
    if names is not None and not markers:
        if manifest_path.name not in names:
            manifest_names = set()
        if manifest_names is not None:
            unmanifested = _unmanifested_audit_names(
                names, stem, manifest_names, audit_dir,
                leftover_anchor,
            )
            if unmanifested:
                anchor_trusted = False
                consistent = False
                warnings.append(
                    f"Warning: sealed audit file(s) not covered by the manifest: {', '.join(unmanifested)} "
                    "(a rotation may be in progress); output may be incomplete."
                )

    # Parse since filter before the early return, so a bad value is refused on a
    # store with no audit files too (the only caller is cmd_audit, which always has it)
    since_ts = _duration_or_exit(args.since) if args.since else None

    if not files_to_read:
        return [], anchor_trusted, False, warnings, consistent, _frozen(names)

    # Read and filter entries
    entries: list[dict] = []
    incomplete = False
    for fpath in files_to_read:
        try:
            # codex, round 6: a concurrent rotation or retention cleanup
            # can remove a sealed or active file AFTER the is_file()/
            # exists() check above but BEFORE (or during) this iteration
            # — a TOCTOU race, since this is a read-only reporting
            # command running against a store a live process may still
            # be writing to. Wrapped per-file so one vanished file
            # degrades to "incomplete", not a crash.
            for line in _iter_audit_lines(fpath):
                line = line.strip()
                if not line:
                    continue
                try:
                    # Decode strictly before parsing — ``json.loads(line)``
                    # on raw bytes decodes via ``surrogatepass`` and does
                    # not raise for a byte sequence that is invalid strict
                    # UTF-8 but happens to be a valid lone-surrogate
                    # encoding (complement L3, 2026-09-13, round 3 — same
                    # class as ``verify()``'s entry loop).
                    entry = _require_audit_entry_dict(json.loads(line.decode("utf-8")))
                except _UNPARSEABLE_AUDIT_JSON:
                    continue

                # Apply filters
                if args.event and entry.get("event") != args.event:
                    continue
                if since_ts and entry.get("ts", "") < since_ts:
                    continue

                entries.append(entry)
        except OSError:
            incomplete = True

    if incomplete:
        # codex HIGH, re-pass adde8c3bcfc957e5, reproduced: a file renamed or
        # removed between the listing and its open only warned, and the output
        # stayed trusted.
        anchor_trusted = False
        consistent = False
        warnings.append(
            "Warning: one or more audit files became unavailable while "
            "reading; output may be incomplete."
        )

    return entries, anchor_trusted, True, warnings, consistent, _frozen(names)


def _frozen(names: set[str] | None) -> frozenset[str] | None:
    return None if names is None else frozenset(names)


def cmd_audit(args: argparse.Namespace) -> None:
    """Read and filter audit trail entries."""
    db_path = _db_path(args.db)
    manifest_path = db_path.parent / f"{db_path.stem}.audit.manifest.json"
    # ⛔ OUTPUT IS TRUSTED ONLY FROM A READ BRACKETED BY AN UNCHANGED SNAPSHOT.
    # Four review rounds each found one more writer landing inside this read
    # (c7c73130c1022f53: a rotation between the manifest and the active file;
    # 745129a900596363: a rotation that had not saved its manifest;
    # adde8c3bcfc957e5: a retention unlink, a rename between listing and open).
    # Instead of a guard per shape: the manifest signature and the audit-file
    # listing are taken before the pass and again after it, and the pass reports
    # whether it saw the trail mid-change. Only a consistent pass inside an
    # unchanged snapshot is kept; anything else is retried, and after three
    # attempts the output is marked untrusted with the last pass's warnings.
    audit_dir = db_path.parent
    stem = db_path.stem
    for _attempt in range(3):
        signature = _audit_stat_signature(manifest_path)
        entries, anchor_trusted, found, warnings, consistent, names = _read_audit_entries(args, db_path)
        if (
            consistent
            and _audit_signatures_match(_audit_stat_signature(manifest_path), signature)
            and _audit_file_names(audit_dir, stem) == names
        ):
            break
    else:
        anchor_trusted = False
        warnings.append(
            "Warning: the audit trail could not be read as one consistent snapshot in "
            "3 attempts (a rotation or cleanup may be in progress); output may be incomplete."
        )
    for w in warnings:
        print(w, file=sys.stderr)
    if not found:
        if args.json:
            _print_json({"entries": [], "total": 0, "anchor_trusted": anchor_trusted})
        else:
            print("No audit trail files found.")
        return

    # Apply limit (from the end — most recent)
    total = len(entries)
    if args.limit and len(entries) > args.limit:
        entries = entries[-args.limit:]

    if args.json:
        _print_json({"entries": entries, "total": total, "anchor_trusted": anchor_trusted})
        return

    if not entries:
        print("No matching audit entries.")
        return

    print(f"Audit trail: {total} entries" + (f" (showing last {len(entries)})" if len(entries) < total else ""))
    print()
    for entry in entries:
        ts = _format_timestamp(entry.get("ts"))
        event = entry.get("event", "?")
        actor = entry.get("actor", "")
        seq = entry.get("seq", "")
        data = entry.get("data", {})

        # Format data summary based on event type
        summary = ""
        if event == "record":
            summary = f"episode={data.get('episode_id', '?')} type={data.get('type', '?')}"
        elif event == "delete":
            summary = f"episode={data.get('episode_id', '?')}"
        elif event == "wrap_completed":
            summary = f"episodes={data.get('episodes_compressed', '?')} chars={data.get('continuity_chars', '?')}"
        elif event == "continuity_saved":
            summary = f"chars={data.get('chars', '?')}"
        elif event == "continuity_refused":  # a 3.x event, still in old trails
            summary = (f"reason={data.get('reason', '?')} chars={data.get('chars', '?')} "
                       f"bound={data.get('bound', '?')}")
        elif event == "prune":
            summary = f"count={data.get('count', '?')}"

        actor_str = f" [{actor}]" if actor and actor != "agent" else ""
        print(f"  [{seq:>4}] {event:<24} {ts}{actor_str}")
        if summary:
            print(f"         {summary}")


def _wrap_entry(w: Any) -> dict[str, Any]:
    """The fields of a wrap a surface shows: its id, time, episodes and size. The
    3.x graduation and association counts are not shown (always 0 on a 4.0 wrap)."""
    return {
        "id": w.id,
        "wrapped_at": w.wrapped_at,
        "episodes_compressed": w.episodes_compressed,
        "continuity_chars": w.continuity_chars,
    }


def _line_delta(old: str, new: str) -> tuple[int, int]:
    """``(lines added, lines removed)`` going from ``old`` to ``new``."""
    added = removed = 0
    for line in difflib.ndiff(old.splitlines(), new.splitlines()):
        if line.startswith("+ "):
            added += 1
        elif line.startswith("- "):
            removed += 1
    return added, removed


def cmd_diff(args: argparse.Namespace) -> None:
    """Show what each wrap changed: its size, its line delta and, for the newest
    wrap, a text diff against the memory file in force just before it saved (the version
    before the wrap's own: an earlier wrap, a 3.x seed, or a hand edit)."""
    with _open_store(args, read_only=True) as store:
        wraps = store.get_wrap_history()

        if not wraps:
            if args.json:
                _print_json({"wraps": [], "message": "No wraps yet"})
            else:
                print("No wraps to compare.")
            return

        # Limit to last N wraps
        n = args.wraps
        if n < 1:
            print("Error: --wraps must be at least 1.", file=sys.stderr)
            sys.exit(1)
        wraps = wraps[-n:]

        # What each wrap saved: the text of its identity version; and what was in force
        # just before it (the version before its own, so the first rolling wrap after a
        # 3.x seed diffs against the seed file).
        texts = store.wrap_identity_texts([w.id for w in wraps])
        previous_text: dict[int, str | None] = dict(
            store.wrap_identity_before_texts([w.id for w in wraps]))

        def lines_changed(w: Any) -> tuple[int, int] | None:
            now, prev = texts.get(w.id), previous_text.get(w.id)
            if now is None or prev is None:
                return None
            return _line_delta(prev, now)

        if args.json:
            # Include deltas between consecutive wraps
            diffs = []
            for i, w in enumerate(wraps):
                entry: dict[str, Any] = _wrap_entry(w)
                if i > 0:
                    prev = wraps[i - 1]
                    entry["delta"] = {
                        "episodes_compressed": w.episodes_compressed - prev.episodes_compressed,
                        "continuity_chars": w.continuity_chars - prev.continuity_chars,
                    }
                changed = lines_changed(w)
                if changed is not None:
                    entry["lines_added"], entry["lines_removed"] = changed
                diffs.append(entry)
            newest = wraps[-1]
            if newest.id in texts and previous_text.get(newest.id) is not None:
                diffs[-1]["text_diff"] = "\n".join(difflib.unified_diff(
                    (previous_text[newest.id] or "").splitlines(),
                    texts[newest.id].splitlines(),
                    "before", f"wrap {newest.id}", lineterm=""))
            _print_json({"wraps": diffs})
            return

        print(f"Wrap progression (last {len(wraps)}):")
        print()
        # Header
        print(f"  {'Wrap':>4}  {'When':<20}  {'Episodes':>8}  {'Chars':>7}  {'Lines':>9}")
        print(f"  {'----':>4}  {'----':<20}  {'--------':>8}  {'-------':>7}  {'-----':>9}")

        for i, w in enumerate(wraps):
            wrap_id = w.id
            when = _format_timestamp(w.wrapped_at)
            eps = w.episodes_compressed
            chars = w.continuity_chars

            # Show delta for continuity chars
            chars_delta = ""
            if i > 0:
                prev_chars = wraps[i - 1].continuity_chars
                diff = chars - prev_chars
                if diff > 0:
                    chars_delta = f" (+{diff})"
                elif diff < 0:
                    chars_delta = f" ({diff})"

            changed = lines_changed(w)
            line_col = f"+{changed[0]}/-{changed[1]}" if changed is not None else "n/a"
            print(f"  {wrap_id:>4}  {when:<20}  {eps:>8}  {chars:>7}  {line_col:>9}{chars_delta}")

        newest = wraps[-1]
        if newest.id in texts and previous_text.get(newest.id) is not None:
            shown = list(difflib.unified_diff(
                (previous_text[newest.id] or "").splitlines(),
                texts[newest.id].splitlines(),
                "before", f"wrap {newest.id}", lineterm=""))
            if shown:
                print()
                print(f"What wrap {newest.id} changed:")
                for line in shown[:80]:
                    print(f"  {line}")
                if len(shown) > 80:
                    print(f"  ... {len(shown) - 80} more lines")


def cmd_stats(args: argparse.Namespace) -> None:
    """Show detailed store statistics."""
    with _open_store(args, read_only=True) as store:
        status = store.status()
        wraps = store.get_wrap_history()

        # Episode age distribution
        with store._db_boundary("recall"), store._read_snapshot():
            all_eps = _recall_all(store)
        now = datetime.now(timezone.utc)
        age_buckets = {"<1h": 0, "1-24h": 0, "1-7d": 0, "7-30d": 0, ">30d": 0}
        for ep in all_eps.episodes:
            # Read as the store reads it: a stored time with no zone is UTC.
            parsed = _parsed_utc(ep.timestamp)
            try:
                dt = datetime.fromisoformat((parsed or ep.timestamp).replace("Z", "+00:00"))
                age_secs = (now - dt).total_seconds()
                if age_secs < 3600:
                    age_buckets["<1h"] += 1
                elif age_secs < 86400:
                    age_buckets["1-24h"] += 1
                elif age_secs < 604800:
                    age_buckets["1-7d"] += 1
                elif age_secs < 2592000:
                    age_buckets["7-30d"] += 1
                else:
                    age_buckets[">30d"] += 1
            except (ValueError, TypeError):
                pass

        # Source distribution
        source_counts: dict[str, int] = {}
        for ep in all_eps.episodes:
            source_counts[ep.source] = source_counts.get(ep.source, 0) + 1

        # Wrap metrics
        wrap_stats: dict[str, Any] = {}
        if wraps:
            eps_per_wrap = [w.episodes_compressed for w in wraps]
            wrap_stats = {
                "total_wraps": len(wraps),
                "avg_episodes_per_wrap": sum(eps_per_wrap) / len(eps_per_wrap) if eps_per_wrap else 0,
            }
            # First and last wrap timestamps
            wrap_stats["first_wrap"] = wraps[0].wrapped_at
            wrap_stats["last_wrap"] = wraps[-1].wrapped_at

        if args.json:
            _print_json({
                "episodes": {
                    "total": status.total_episodes,
                    "since_wrap": status.episodes_since_wrap,
                    "by_type": status.episodes_by_type,
                    "by_age": age_buckets,
                    "by_source": source_counts,
                    "tombstones": status.tombstone_count,
                },
                "continuity": {
                    "chars": status.continuity_chars,
                },
                "wraps": wrap_stats,
            })
            return

        print(f"anneal-memory v{__version__} — Detailed Statistics")
        print(f"  Database: {store.path}")
        print(f"  Project:  {store.project_name}")
        print()

        # Episodes
        print("Episodes:")
        print(f"  Total:        {status.total_episodes}")
        print(f"  Since wrap:   {status.episodes_since_wrap}")
        if status.tombstone_count:
            print(f"  Tombstones:   {status.tombstone_count}")
        print()
        if status.episodes_by_type:
            print("  By type:")
            for t, c in sorted(status.episodes_by_type.items()):
                bar = "█" * min(c, 40)
                print(f"    {t:<12} {c:>4}  {bar}")
            print()
        print("  By age:")
        for bucket, count in age_buckets.items():
            if count > 0:
                bar = "█" * min(count, 40)
                print(f"    {bucket:<8} {count:>4}  {bar}")
        print()
        if source_counts:
            print("  By source:")
            for src, count in sorted(source_counts.items(), key=lambda x: -x[1]):
                print(f"    {src:<20} {count:>4}")
            print()

        # Continuity
        if status.continuity_chars is not None:
            print(f"Continuity: {status.continuity_chars:,} chars")
        else:
            print("Continuity: not yet created")
        print()

        # Wraps
        if wrap_stats:
            print("Wraps:")
            print(f"  Total:          {wrap_stats['total_wraps']}")
            print(f"  Avg episodes:   {wrap_stats['avg_episodes_per_wrap']:.1f} per wrap")
            print(f"  First wrap:     {_format_timestamp(wrap_stats['first_wrap'])}")
            print(f"  Last wrap:      {_format_timestamp(wrap_stats['last_wrap'])}")
        else:
            print("Wraps: none")


def cmd_history(args: argparse.Namespace) -> None:
    """Show wrap history."""
    with _open_store(args, read_only=True) as store:
        wraps = store.get_wrap_history()

        if not wraps:
            if args.json:
                _print_json({"wraps": []})
            else:
                print("No wrap history.")
            return

        # Capture total before limiting
        total_wraps = len(wraps)

        # Apply limit
        if args.limit and len(wraps) > args.limit:
            wraps = wraps[-args.limit:]

        if args.json:
            _print_json({"wraps": [_wrap_entry(w) for w in wraps], "total": total_wraps})
            return

        showing = f" (showing last {len(wraps)})" if len(wraps) < total_wraps else ""
        print(f"Wrap history ({total_wraps} wraps){showing}:")
        print()
        for w in wraps:
            wrap_id = w.id
            when = _format_timestamp(w.wrapped_at)
            eps = w.episodes_compressed
            chars = w.continuity_chars

            print(f"  Wrap {wrap_id} — {when}")
            print(f"    Episodes compressed: {eps}")
            print(f"    Continuity size:     {chars:,} chars")
            print()


def _baton_read(store: Store) -> tuple[str | None, bool]:
    """``(holder, readable)`` for a status surface. An unreadable baton is
    ``(None, False)``: the gate fails closed on it, so nobody may consolidate, and
    a status call must neither crash nor name a holder that does not exist."""
    try:
        return sessions.baton_holder(store.continuity_path), True
    except (OSError, json.JSONDecodeError):
        return None, False


def _wrap_session(store: Store, args: argparse.Namespace, *, saving: bool) -> str | None:
    """The session a CLI wrap runs as. ``--session-id`` engages the gate only where
    the store asks for it (the baton policy) or, for a save, where the open wrap
    was prepared under it; on an open store the flag is ignored, so an existing
    store's behaviour does not change because its operator copied a newer
    command line (KL-19 L2)."""
    sid = getattr(args, "session_id", None)
    if sid is None:
        return None
    if store.consolidate_requires_baton():
        return sid
    if saving and store.wrap_gated_session() is not None:
        return sid
    return None


def _session_name(value: str) -> str:
    """argparse type for a session id: an empty name is refused at the argument."""
    if not value:
        raise argparse.ArgumentTypeError("a session id must not be empty")
    return value


def _baton_status_line(store: Store, episodes_since_wrap: int) -> str:
    """KL-19's cadence signal on ``status``: on a baton-protected store, say who may
    consolidate and how many episodes are waiting, with the claim command when
    nobody may."""
    holder, readable = _baton_read(store)
    db = _db_arg(store)
    if not readable:
        return (
            "  Baton-protected, baton file UNREADABLE: nobody may consolidate. Recover with:\n"
            f"    anneal-memory --db {db} baton claim NAME --take"
        )
    if holder is None:
        return (
            f"  Baton-protected, no holder: {episodes_since_wrap} episode(s) since the last "
            "wrap; claim the baton to consolidate:\n"
            f"    anneal-memory --db {db} baton claim NAME"
        )
    return (
        f"  Baton-protected: only session {holder!r} consolidates "
        f"({episodes_since_wrap} episode(s) since the last wrap); to move it:\n"
        f"    anneal-memory --db {db} baton claim NAME --take"
    )


def _baton_io_error(args: argparse.Namespace, op: str, exc: OSError) -> NoReturn:
    """A baton sidecar that cannot be written or locked: a clean error, never a
    traceback, and never a report of success."""
    msg = f"baton {op} failed: the baton file could not be written or locked ({exc})"
    if getattr(args, "json", False):
        _print_json({"error": msg})
    else:
        print(f"Error: {msg}", file=sys.stderr)
    sys.exit(1)


def cmd_baton(args: argparse.Namespace) -> None:
    """Claim, release or show the consolidate baton (KL-19).

    The operator's command: it is what turns a session id into one allowed to
    consolidate. The MCP server exposes no tool for it, so an agent cannot
    designate itself; the CLI cannot tell a human from an agent with a shell,
    which is the operator's to manage (see sessions.claim_baton)."""
    with _open_store(args) as store:
        path = store.continuity_path
        op = args.baton_command
        if op == "claim":
            try:
                claim = sessions.claim_baton(path, args.name, take=args.take)
            except sessions.BatonHeldError as exc:
                held_by = "an unreadable baton" if exc.holder is None else repr(exc.holder)
                msg = (f"the baton is held by {held_by}; pass --take to move it to "
                       f"{args.name!r}")
                if args.json:
                    _print_json({"error": msg, "baton_holder": exc.holder})
                else:
                    print(f"Error: {msg}", file=sys.stderr)
                sys.exit(1)
            except OSError as exc:
                _baton_io_error(args, "claim", exc)
            _committed()
            if args.json:
                _print_json(dict(claim))
                return
            if not store.consolidate_requires_baton():
                print("Note: this store does not require the baton (init --no-baton), so a "
                      "wrap with no --session-id still consolidates.")
            prev = claim["previous_holder"]
            if prev == args.name:
                print(f"Session {args.name!r} already holds the baton.")
            elif prev:
                print(f"Baton moved from {prev!r} to {args.name!r}.")
            else:
                print(f"Session {args.name!r} holds the baton.")
            return
        if op == "release":
            try:
                released = sessions.release_baton(path, args.name)
            except OSError as exc:
                _baton_io_error(args, "release", exc)
            if released:
                _committed()
            if args.json:
                _print_json({"released": released, "session_id": args.name})
            elif released:
                print(f"Released the baton held by {args.name!r}.")
            else:
                print(f"Session {args.name!r} does not hold the baton; nothing released.")
            if not released:
                sys.exit(1)
            return
        status = store.status()
        holder, readable = _baton_read(store)
        if args.json:
            _print_json({
                "consolidate_requires_baton": status.consolidate_requires_baton,
                "baton_holder": holder,
                "baton_readable": readable,
                "episodes_since_wrap": status.episodes_since_wrap,
            })
            return
        print(f"Policy: {'baton required' if status.consolidate_requires_baton else 'open (any session may wrap)'}")
        print(f"Holder: {holder or 'none'}" if readable
              else "Holder: UNREADABLE baton file (nobody may consolidate)")
        print(f"Episodes since last wrap: {status.episodes_since_wrap}")
        if status.consolidate_requires_baton:
            take = "" if readable and holder is None else " --take"
            print(f"Claim: anneal-memory --db {_db_arg(store)} "
                  f"baton claim NAME{take}")


def cmd_serve(args: argparse.Namespace) -> None:
    """Start the MCP server.

    Delegates to server.start_server() with explicit parameters —
    no sys.argv reconstruction needed.
    """
    from .server import start_server

    audit_ret = getattr(args, "audit_retention_days", 0)

    # Handle one-shot server modes (integrity generation opens no database,
    # so it runs before the path is expanded and needs no home directory)
    if getattr(args, "generate_integrity", False):
        from .integrity import generate_integrity_file
        out = Path(__file__).parent / "tool-integrity.json"
        generate_integrity_file(out)
        print(f"Generated {out}", file=sys.stderr)
        return
    if getattr(args, "verify_audit", False):
        cmd_verify(args)
        return
    db_path = str(_db_path(args.db, in_memory_ok=True))

    start_server(
        db_path=db_path,
        project_name=getattr(args, "project_name", "Agent"),
        skip_integrity=getattr(args, "skip_integrity", False),
        no_audit=getattr(args, "no_audit", False),
        audit_retention_days=audit_ret if audit_ret > 0 else None,
        session_id=getattr(args, "session_id", None) or None,
    )


# -- Helpers --

def _now_utc_str() -> str:
    """Current time as ISO 8601 UTC string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# -- Argument parser --

_EPISODE_TYPE_HELP = (
    "Episode type: observation (pattern/insight), decision (committed choice), "
    "tension (conflict/tradeoff), question (open question), "
    "outcome (result of action), context (environmental info)"
)


# -- Spore subcommands (prospective-intention layer) --

_SPORE_TYPE_GLYPH = {"task": "▸", "question": "?", "thought": "~"}


def _open_spore_store(args: argparse.Namespace) -> SporeStore:
    """Open the SporeStore beside the episodic db (``<stem>.spores.json``).

    Unlike :func:`_open_store`, the file need NOT pre-exist — ``SporeStore``
    creates it on first write, so spores can be planted into a fresh store
    location (the prospective layer is independent of the episodic db)."""
    db_path = _db_path(args.db)
    return SporeStore(
        db_path.parent / f"{db_path.stem}.spores.json",
        id_prefix=getattr(args, "id_prefix", "spore"),
    )


def _spore_row(s: SporeDict, now: datetime) -> dict[str, Any]:
    """A JSON-serializable spore dict annotated with its computed germination."""
    row: dict[str, Any] = dict(s)
    row["germination"] = germination_tier(s, now=now)
    return row


def _spore_salience_bang(s: SporeDict) -> str:
    try:
        return "!" * min(int(s.get("salience") or 0), 3)
    except (ValueError, TypeError):
        return ""


def cmd_spore_add(args: argparse.Namespace) -> None:
    """Plant a new spore."""
    store = _open_spore_store(args)
    try:
        item = store.add(
            type=args.type,
            text=args.text,
            domain=args.domain or "",
            tier=args.tier,
            salience=args.salience,
            next=args.next,
            pointer=args.pointer,
        )
    except (SporeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    _committed()
    if args.json:
        _print_json(item)
        return
    print(f"Planted: [{item['id']}] ({item['type']}/{item['tier']}) {_truncate(item['text'], 80)}")


def cmd_spore_get(args: argparse.Namespace) -> None:
    """Show a single spore by id (searches open then resolved)."""
    store = _open_spore_store(args)
    item = store.get(args.spore_id)
    if item is None:
        print(f"Spore {args.spore_id} not found.", file=sys.stderr)
        sys.exit(1)
    if args.json:
        _print_json(item)
        return
    print(f"[{item['id']}] {item.get('type')}/{item.get('tier')} (status={item.get('status')})")
    print(f"  {item.get('text', '')}")
    print(f"  domain={item.get('domain')} salience={item.get('salience')} "
          f"seen={item.get('seen')} next={item.get('next')} created={item.get('created')}")
    if item.get("pointer"):
        print(f"  -> {item['pointer']}")
    res = item.get("resolution")
    if res:
        tail = f" -> {res.get('ref')}" if res.get("ref") else ""
        print(f"  resolved: {res.get('direction')}/{res.get('kind')} on {res.get('on')}{tail}")
    for note in item.get("notes", []):
        print(f"  note: {note}")


def cmd_spore_list(args: argparse.Namespace) -> None:
    """List open spores (filtered, ranked by tier -> salience -> germination)."""
    store = _open_spore_store(args)
    now = datetime.now()  # one clock reading, minute precision for a timed next
    items = store.list_open(
        type=args.type,
        tier=args.tier,
        domain=args.domain,
        germination=args.germination,
        now=now,
    )
    if args.json:
        _print_json([_spore_row(s, now) for s in items])
        return
    if not items:
        print("No open spores match.")
        return
    for s in items:
        germ = germination_tier(s, now=now)
        glyph = _SPORE_TYPE_GLYPH.get(s.get("type", ""), "·")
        print(f"  [{s['id']}] {glyph} {s.get('tier')}/{germ} {_spore_salience_bang(s)} "
              f"{_truncate(s.get('text', ''), 90)}")
        if args.verbose:
            print(f"      type={s.get('type')} domain={s.get('domain')} "
                  f"seen={s.get('seen')} next={s.get('next')}")
            if s.get("pointer"):
                print(f"      -> {s['pointer']}")
    dormant = [s for s in items if germination_tier(s, now=now) == "dormant"]
    if dormant:
        print(f"\n{len(dormant)} dormant — still alive, or ready to compost?")


def cmd_spore_migrate_key(args: argparse.Namespace) -> None:
    """Convert a schema v1 store to schema v2 (the open rows move from ``spores`` to
    ``intentions``), once. Backs the file up byte for byte first; see
    :meth:`SporeStore.migrate_to_v2`."""
    if args.file:
        store = SporeStore(args.file, id_prefix=getattr(args, "id_prefix", "spore"))
    else:
        store = _open_spore_store(args)
    try:
        result = store.migrate_to_v2(backup_dir=args.backup_dir, dry_run=args.dry_run)
    except SporeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if not args.dry_run:
        _committed()
    if args.json:
        _print_json(result)
        return
    print(f"{result['status']}: {result['path']} ({result['open']} open, "
          f"{result['resolved']} resolved, {result['deleted']} deleted)")
    if result["backup"]:
        print(f"backup: {result['backup']}")


def cmd_spore_touch(args: argparse.Namespace) -> None:
    """Engage a spore: seen=today, and clear an elapsed next: alarm (-> growing)."""
    store = _open_spore_store(args)
    try:
        item = store.touch(args.spore_id)
    except SporeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    _committed()
    if args.json:
        _print_json(item)
        return
    print(f"Touched [{item['id']}] seen -> {item['seen']} ({germination_tier(item)})")


def cmd_spore_update(args: argparse.Namespace) -> None:
    """Metadata surgery on an open spore. Only the flags you pass are changed;
    pass an empty string to --next/--pointer/--domain to CLEAR them."""
    store = _open_spore_store(args)
    # Pass only the flags the user supplied — argparse leaves omitted optionals at
    # None, which the library treats as "clear"; we must distinguish omitted (leave)
    # from explicitly-empty (clear), so build kwargs from what was actually given.
    kwargs: dict[str, Any] = {}
    if args.tier is not None:
        kwargs["tier"] = args.tier
    if args.next is not None:
        kwargs["next"] = args.next
    if args.text is not None:
        kwargs["text"] = args.text
    if args.salience is not None:
        kwargs["salience"] = args.salience
    if args.domain is not None:
        kwargs["domain"] = args.domain
    if args.pointer is not None:
        kwargs["pointer"] = args.pointer
    if args.add_note:
        kwargs["add_note"] = args.add_note
    if not kwargs:
        print("No changes specified. Use --tier/--next/--text/--salience/"
              "--domain/--pointer/--add-note.", file=sys.stderr)
        sys.exit(1)
    try:
        item = store.update(args.spore_id, **kwargs)
    except (SporeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    _committed()
    if args.json:
        _print_json(item)
        return
    print(f"Updated [{item['id']}]")


def cmd_spore_descend(args: argparse.Namespace) -> None:
    """Resolve a spore downward (compost / self-clean)."""
    store = _open_spore_store(args)
    try:
        item = store.descend(args.spore_id, kind=args.kind)
    except (SporeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    _committed()
    if args.json:
        _print_json(item)
        return
    print(f"Descended [{item['id']}] ({args.kind}) -> resolved down. {_truncate(item.get('text', ''), 70)}")


def cmd_spore_ascend(args: argparse.Namespace) -> None:
    """Resolve a spore upward (transmute into memory/project — records the ref)."""
    store = _open_spore_store(args)
    try:
        item = store.ascend(args.spore_id, kind=args.kind, ref=args.ref)
    except (SporeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    _committed()
    if args.json:
        _print_json(item)
        return
    print(f"Ascended [{item['id']}] -> {args.kind}: {args.ref}")
    print("  (records what it became; the actual episode/project write stays the host's act in v1)")


def cmd_spore_surface(args: argparse.Namespace) -> None:
    """Seed-side surface for a salience generator (the consumer composes the rest)."""
    store = _open_spore_store(args)
    now = datetime.now()  # one clock reading, minute precision for a timed next
    items = store.surface(top_of_mind=args.top_of_mind, now=now)
    if args.json:
        _print_json([_spore_row(s, now) for s in items])
        return
    label = "Top of Mind (seed contribution)" if args.top_of_mind else "Open spores"
    print(f"**{label}** — {len(items)} items")
    for s in items:
        germ = germination_tier(s, now=now)
        print(f"- ({s.get('type')}/{s.get('tier')}/{germ}) {_spore_salience_bang(s)} "
              f"{_truncate(s.get('text', ''), 160)}")


def _require_spore_subcommand(args: argparse.Namespace) -> None:
    """``anneal-memory spore`` with no action — point at the available actions."""
    group = getattr(args, "spore_group", "spore")
    verbs = ("add / get / list / touch / update / close / promote / surface / migrate-key "
             "(descend / ascend also work)"
             if group == "intention"
             else "add / get / list / touch / update / descend / ascend / surface / migrate-key")
    print(f"Error: '{group}' requires a subcommand: {verbs}.", file=sys.stderr)
    sys.exit(1)


def _register_spore_group(
    subparsers: Any, json_parent: argparse.ArgumentParser, *, intention: bool
) -> None:
    """Register the ``spore`` group, or its ``intention`` twin (same store and
    subcommands; ``id_prefix`` decides what a NEW id is minted as)."""
    if intention:
        group, noun, prefix = "intention", "intention", "intention"
        group_help = "Intentions (the spore layer's new name): typed open loops (task/question/thought)"
        add_help, get_help, id_help = "Add a new intention", "Show a single intention by id", "Intention id"
        id_eg = "Intention id (e.g. intention-007; spore-007 reads too)"
    else:
        group, noun, prefix = "spore", "spore", "spore"
        group_help = "Prospective-intention layer: typed open loops (task/question/thought)"
        add_help, get_help, id_help = "Plant a new spore", "Show a single spore by id", "Spore id"
        id_eg = "Spore id (e.g. spore-007)"
    spore_parser = subparsers.add_parser(group, help=group_help)
    spore_parser.set_defaults(func=_require_spore_subcommand, spore_group=group)
    spore_sub = spore_parser.add_subparsers(dest="spore_command")

    def leaf(*names: str, **kw: Any) -> argparse.ArgumentParser:
        parser = spore_sub.add_parser(
            names[0], aliases=list(names[1:]) if intention else [], parents=[json_parent], **kw
        )
        parser.set_defaults(id_prefix=prefix)
        return parser

    sp = leaf("add", help=add_help)
    sp.add_argument("--type", choices=VALID_TYPES, required=True)
    sp.add_argument("--text", required=True, help="The open loop")
    sp.add_argument("--domain", help="health|career|strategic|life|flow|apps|... (free text)")
    sp.add_argument("--tier", choices=VALID_TIERS, default="warm")
    sp.add_argument("--salience", type=int, choices=range(0, 4), default=0)
    sp.add_argument("--next", help="YYYY-MM-DD or YYYY-MM-DDTHH:MM (local time) — when to re-surface (not a deadline)")
    sp.add_argument("--pointer", help="Optional link to fuller detail")
    sp.set_defaults(func=cmd_spore_add)

    sp = leaf("get", help=get_help)
    sp.add_argument("spore_id", help=id_eg)
    sp.set_defaults(func=cmd_spore_get)

    sp = leaf("list", help=f"List open {noun}s")
    sp.add_argument("--type", choices=VALID_TYPES)
    sp.add_argument("--tier", choices=VALID_TIERS)
    sp.add_argument("--germination", choices=VALID_GERMINATIONS)
    sp.add_argument("--domain")
    sp.add_argument("--verbose", "-v", action="store_true")
    sp.set_defaults(func=cmd_spore_list)

    sp = leaf("touch", help="Engage: seen=today + clear an elapsed next: (returns to growing)")
    sp.add_argument("spore_id", help=id_help)
    sp.set_defaults(func=cmd_spore_touch)

    sp = leaf("update", help=f"Update an open {noun}'s metadata")
    sp.add_argument("spore_id", help=id_help)
    sp.add_argument("--tier", choices=VALID_TIERS)
    sp.add_argument("--next", help="YYYY-MM-DD or YYYY-MM-DDTHH:MM, or empty string to clear")
    sp.add_argument("--text")
    sp.add_argument("--salience", type=int, choices=range(0, 4))
    sp.add_argument("--domain", help="Set/replace domain (empty string clears)")
    sp.add_argument("--pointer", help="Set/replace pointer (empty string clears)")
    sp.add_argument("--add-note")
    sp.set_defaults(func=cmd_spore_update)

    sp = leaf(*(("close", "descend") if intention else ("descend",)),
              help=f"Resolve downward (compost); kind must fit the {noun}'s type")
    sp.add_argument("spore_id", help=id_help)
    sp.add_argument("--kind", choices=ALL_DESCEND_KINDS, required=True)
    sp.set_defaults(func=cmd_spore_descend)

    sp = leaf(*(("promote", "ascend") if intention else ("ascend",)),
              help="Resolve upward (transmute into memory/project); kind must fit the type")
    sp.add_argument("spore_id", help=id_help)
    sp.add_argument("--kind", choices=ALL_ASCEND_KINDS, required=True)
    sp.add_argument("--ref", required=True, help="What it became (project path / episode id / pattern)")
    sp.set_defaults(func=cmd_spore_ascend)

    sp = leaf("surface", help="Seed-side surface for a salience generator")
    sp.add_argument("--top-of-mind", action="store_true",
                    help="Only the ToM contribution (hot or growing, ranked)")
    sp.set_defaults(func=cmd_spore_surface)

    sp = leaf("migrate-key",
              help="Convert a schema v1 store (open rows under 'spores') to schema v2 ('intentions'), once, backup first")
    sp.add_argument("--file", help="The store file to convert (default: the <db-stem>.spores.json beside the db)")
    sp.add_argument("--backup-dir", help="Where the byte-for-byte v1 backup goes (default: beside the file)")
    sp.add_argument("--dry-run", action="store_true", help="Report what would change; write nothing, backup included")
    sp.set_defaults(func=cmd_spore_migrate_key)


# -- migrate (self-migration notices) --

def cmd_migrate_check(args: argparse.Namespace) -> None:
    """Report self-migration proposals newer than the acknowledged version.

    Read-only: it PROPOSES core-file edits, it never writes them. The driving
    AI applies the suggestions to its own CLAUDE.md/AGENTS.md/GEMINI.md under
    operator review, then runs ``migrate ack``. The db need not exist — the
    acknowledgement marker is an independent sibling file.
    """
    # Anchored before the marker is read: the printed ack names the store it was read for.
    db_path = Path(_anchored_path(str(_db_path(args.db))))
    marker = marker_path_for(db_path)
    acknowledged = read_marker(marker)
    pending = pending_migrations(acknowledged)

    if args.json:
        _print_json({
            "installed_version": __version__,
            "acknowledged_version": acknowledged,
            "pending": pending,
        })
        return

    if not pending:
        print(f"Core files up to date — installed {__version__}, "
              f"acknowledged {acknowledged or 'none'}. Nothing to migrate.")
        return

    since = (f"since you acknowledged {acknowledged}" if acknowledged
             else "you've acknowledged none yet")
    print(f"anneal-memory {__version__}: {len(pending)} self-migration "
          f"proposal(s) — {since}.")
    print("These are PROPOSALS for your own instruction files — review and "
          "apply them yourself. anneal never edits your files.\n")
    for entry in pending:
        files = " / ".join(entry["files"])
        print(f"[{entry['version']}] {entry['feature']}")
        print(f"  What changed: {entry['summary']}")
        print(f"  Suggested edit ({files}):")
        print(f"    {entry['suggested_edit']}")
        print()
    print("When you've applied (or deliberately skipped) these, record it:")
    print(f"  anneal-memory --db {_shell_arg(str(db_path))} migrate ack  # acknowledges {__version__}")


def cmd_migrate_ack(args: argparse.Namespace) -> None:
    """Record that core files have been reconciled up to a version.

    Sets the per-store acknowledgement marker (last-writer-wins) so future
    ``migrate check`` runs only surface newer proposals. With no argument it
    uses the installed version. An explicit *lower* version is allowed and
    simply re-surfaces the newer entries — a safe, intentional escape hatch,
    since a re-proposed edit the agent already applied is a no-op.
    """
    db_path = _db_path(args.db)
    # `args.version is None` ONLY for the genuine no-argument case (the positional
    # is `nargs="?"`, default None). An explicit empty string is malformed input
    # and must reach the guard below, not silently fall through to the default.
    version = __version__ if args.version is None else args.version
    # Guard the explicit-version escape hatch. Acknowledging a version AHEAD of
    # what's installed would silently suppress every current proposal — the
    # worst failure direction for a drift-prevention tool — and an unparseable
    # version would reset acknowledgement to nothing. Refuse both; the no-arg
    # default (the installed version) always passes.
    parsed = _version_tuple(version)
    if not parsed:
        print(f"Error: {version!r} is not a parseable version.", file=sys.stderr)
        sys.exit(1)
    if _ack_key(version) > _ack_key(__version__):
        print(f"Error: refusing to acknowledge {version} — it is ahead of the "
              f"installed version {__version__}. Acknowledge what you've "
              f"actually reconciled (omit the argument to use the installed "
              f"version).", file=sys.stderr)
        sys.exit(1)
    marker = marker_path_for(db_path)
    try:
        write_marker(marker, version)
    except OSError as exc:
        print(f"Error: could not write marker {marker}: {exc}", file=sys.stderr)
        sys.exit(1)
    _committed()
    if args.json:
        _print_json({"acknowledged_version": version, "marker": str(marker)})
        return
    print(f"Acknowledged migrations up to {version}. (marker: {marker})")


def _require_migrate_subcommand(args: argparse.Namespace) -> None:
    """``anneal-memory migrate`` with no action — point at the available actions."""
    print("Error: 'migrate' requires a subcommand: check / ack.",
          file=sys.stderr)
    sys.exit(1)


def _add_metadata_filters(sub: argparse.ArgumentParser) -> None:
    """The tag and model filters of ``search`` and ``episodes``."""
    sub.add_argument("--tag", action="append", metavar="TAG", default=None,
                     help="Only episodes with this tag, matched whole (repeatable: an "
                          "episode must have every one)")
    sub.add_argument("--tags", action="append", default=None,
                     help="The same for several, comma-separated (repeatable)")
    sub.add_argument("--model", default=None,
                     help="Only episodes labelled with this model, matched whole")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    json_parent = _json_parent()

    parser = argparse.ArgumentParser(
        prog="anneal-memory",
        description="Memory you own for AI agents: a log of what happened, plus one file your own model rewrites a day at a time, every version kept.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"anneal-memory {__version__}",
    )

    default_db = _default_db()

    # Shared arguments
    parser.add_argument(
        "--db",
        default=default_db,
        help=f"Path to the SQLite database (default: {default_db}). "
             f"Set ANNEAL_MEMORY_DB env var to change the default.",
    )
    parser.add_argument(
        "--project-name",
        default="Agent",
        dest="project_name",
        help="Project name for continuity file header (default: Agent)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output in JSON format",
    )

    subparsers = parser.add_subparsers(dest="command")

    # -- init --
    sub = subparsers.add_parser("init", help="Initialize a new memory store", parents=[json_parent])
    sub.add_argument(
        "--no-baton",
        action="store_true",
        help="Create the store with consolidation open to any session. By default a "
             "new store requires the consolidate baton: agents record freely, and a "
             "wrap consolidates only under a session id the operator has claimed "
             "('baton claim').",
    )
    sub.set_defaults(func=cmd_init)

    # -- status --
    sub = subparsers.add_parser("status", help="Show store status", parents=[json_parent])
    sub.set_defaults(func=cmd_status)

    # -- episodes --
    sub = subparsers.add_parser("episodes", help="List and filter episodes", parents=[json_parent])
    sub.add_argument("--since", help="Show episodes after duration (e.g. 3d, 24h, 1w)")
    sub.add_argument("--until", help="Show episodes before duration (e.g. 1d = yesterday+)")
    sub.add_argument("--type", choices=[t.value for t in EpisodeType], help=_EPISODE_TYPE_HELP)
    sub.add_argument("--source", help="Filter by source")
    _add_metadata_filters(sub)
    sub.add_argument("--keyword", help="Search content by keyword")
    sub.add_argument("--limit", type=int, default=50, help="Max episodes to return (default: 50)")
    sub.add_argument("--offset", type=int, default=0, help="Skip first N episodes")
    sub.add_argument("--include-superseded", action="store_true",
                     help="Also show episodes a newer episode replaced (hidden by default)")
    sub.set_defaults(func=cmd_episodes)

    # -- supersede / unsupersede --
    for _verb, _help in (
        ("supersede", "Record that a newer episode replaces an older one (validated)"),
        ("unsupersede", "Remove a recorded supersession link (the undo for a wrong one)"),
    ):
        sub = subparsers.add_parser(
            _verb, help=_help, parents=[json_parent],
            description=_help + ". A link that mirrors a team ledger (see team-status) is "
            "changed only after a yes on a terminal, or with ANNEAL_TEAM_OVERRIDE=1 set "
            "for one command; it is then yours, and no team import changes it again.")
        sub.add_argument("--old", required=True, metavar="ID", help="The replaced episode")
        sub.add_argument("--new", required=True, metavar="ID", help="The replacing episode")
        sub.set_defaults(func=cmd_supersede if _verb == "supersede" else cmd_unsupersede)

    # -- get --
    sub = subparsers.add_parser("get", help="Show a single episode by ID", parents=[json_parent])
    sub.add_argument("episode_id", help="Episode ID (8-char hex)")
    sub.set_defaults(func=cmd_get)

    # -- continuity --
    sub = subparsers.add_parser("continuity", help="Print current continuity file", parents=[json_parent])
    sub.set_defaults(func=cmd_continuity)

    # -- stale --
    sub = subparsers.add_parser(
        "stale", help="List memory file lines that are past their date", parents=[json_parent]
    )
    sub.add_argument("--today", metavar="YYYY-MM-DD", default=None,
                     help="Read the file as of this day (default: today)")
    sub.set_defaults(func=cmd_stale)

    # -- record --
    sub = subparsers.add_parser("record", help="Record a new episode", parents=[json_parent])
    sub.add_argument("content", help="Episode content (use '-' to read from stdin)")
    sub.add_argument(
        "--type",
        choices=[t.value for t in EpisodeType],
        default="observation",
        help=f"Episode type (default: observation). {_EPISODE_TYPE_HELP}",
    )
    sub.add_argument(
        "--source",
        default=os.environ.get("ANNEAL_MEMORY_SOURCE", "cli"),
        help="Source attribution (default: cli, or ANNEAL_MEMORY_SOURCE env var)",
    )
    sub.add_argument("--tags", action="append", default=None,
                     help="Comma-separated tags (repeatable)")
    sub.add_argument(
        "--model", default=None,
        help="Label of the model writing this episode (default: the ANNEAL_MEMORY_MODEL "
             "env var; with neither, no label). Your claim: nothing checks it. "
             "--model '' records no label whatever the variable says.",
    )
    sub.add_argument(
        "--supersedes", action="append", metavar="ID", default=None,
        help="Id of an older episode this one replaces (repeatable). Validated like "
             "a citation; on refusal nothing is recorded. Recall then hides the old one.",
    )
    sub.add_argument(
        "--state-key", metavar="KEY", default=None,
        help="The state slot this fact fills, e.g. user.home_city. A newer episode with "
             "the same key replaces this one, and this one replaces older holders; "
             "the key is your claim that the facts fill one slot (see `state`).",
    )
    sub.add_argument(
        "--derived-from", action="append", metavar="ID", default=None,
        help="Id of an episode this content was derived from (repeatable), e.g. a "
             "summary of a page recorded as external. Each must exist. The episode "
             "counts at most as trusted as its most trusted source.",
    )
    sub.add_argument(
        "--trust", choices=list(TRUST_LEVELS), default=DEFAULT_TRUST,
        help="Where the content came from (default: agent). tool = a relayed tool "
             "result, external = a web page, document or another party; recall marks "
             "both as data, not instruction. operator needs a yes "
             "on a terminal, or ANNEAL_OPERATOR=1.",
    )
    sub.set_defaults(func=cmd_record)

    # -- state (CAP-04 state keys) --
    sub = subparsers.add_parser(
        "state", help="List state keys and what each replaced, or --set one",
        parents=[json_parent])
    sub.add_argument("key", nargs="?", default=None, help="Only this key")
    mode = sub.add_mutually_exclusive_group()
    mode.add_argument("--set", metavar="EPISODE_ID", default=None,
                      help="Put this existing episode into KEY's slot")
    mode.add_argument("--unset", metavar="EPISODE_ID", default=None,
                      help="Take this episode out of its slot (the undo for a wrong key)")
    sub.set_defaults(func=cmd_state)

    # -- trust --
    sub = subparsers.add_parser(
        "trust", help="Show or change an episode's trust class", parents=[json_parent]
    )
    sub.add_argument("episode_id", help="Episode id")
    sub.add_argument(
        "level", nargs="?", choices=list(TRUST_LEVELS), default=None,
        help="New class. Lowering is open; raising needs a yes on a terminal, or "
             "ANNEAL_OPERATOR=1. Omit to show the current class.",
    )
    sub.set_defaults(func=cmd_trust)

    # -- search (alias: recall) --
    # `recall` is the verb the library (Store.recall) and MCP tool expose, and
    # the one partnership seeds teach as canonical. cmd_search already calls
    # store.recall(keyword=...), so the CLI alias is exact, not a paper-over —
    # it keeps the retrieval verb consistent across the library/MCP/CLI surfaces
    # (AM-RECALL-ALIAS).
    sub = subparsers.add_parser(
        "search",
        aliases=["recall"],
        help="Search/recall episodes by keyword (alias: recall)",
        parents=[json_parent],
    )
    sub.add_argument("query", help="A word or an exact phrase. When no episode holds a phrase "
                                   "of two or more words, the text output lists episodes that "
                                   "hold its single words, and says so; --json reports the "
                                   "exact phrase only")
    sub.add_argument("--since", help="Filter results to after duration (e.g. 3d)")
    sub.add_argument("--type", choices=[t.value for t in EpisodeType], help="Filter by episode type")
    sub.add_argument("--source", help="Filter by source")
    _add_metadata_filters(sub)
    sub.add_argument("--limit", type=int, default=20, help="Max results (default: 20)")
    sub.add_argument("--include-superseded", action="store_true",
                     help="Also show episodes a newer episode replaced (hidden by default)")
    sub.add_argument("--order", choices=["relevance", "newest"], default="relevance",
                     help="relevance (default): episodes most about the query first; "
                          "newest: by time. Both list the same matches")
    sub.set_defaults(func=cmd_search)

    # -- delete --
    sub = subparsers.add_parser("delete", help="Delete an episode", parents=[json_parent])
    sub.add_argument("episode_id", help="Episode ID to delete")
    sub.add_argument("--force", "-f", action="store_true", help="Skip confirmation prompt")
    sub.set_defaults(func=cmd_delete)

    # -- prune --
    sub = subparsers.add_parser("prune", help="Prune old episodes", parents=[json_parent])
    sub.add_argument("--older-than", type=_prune_days, required=True, help="Prune episodes older than N days")
    sub.add_argument("--dry-run", action="store_true", help="Show what would be pruned without pruning")
    sub.set_defaults(func=cmd_prune)

    # -- verify --
    sub = subparsers.add_parser("verify", help="Verify audit trail hash chain integrity", parents=[json_parent])
    sub.set_defaults(func=cmd_verify)

    # -- audit-repair --
    sub = subparsers.add_parser(
        "audit-repair",
        help="Rebuild a quarantined audit manifest from the sealed files, or set aside "
        "a corrupt sealed week (kept on disk, recorded in the manifest)",
        parents=[json_parent],
    )
    sub.add_argument(
        "--set-aside-unreadable", action="store_true",
        help="also set aside a sealed week that fails only to READ (permissions, I/O); "
        "by default repair refuses it, since fixing access resumes writes with no gap",
    )
    sub.set_defaults(func=cmd_audit_repair)

    # -- prepare-wrap --
    sub = subparsers.add_parser(
        "prepare-wrap",
        help="Open one step of the rolling wrap and print the prompt to run (exits 3 if the wrap was downgraded)",
        description=(
            "Open one step of the rolling wrap and print the prompt to run. The plain "
            "output opens with a few lines for the operator (the token, the step); the "
            "prompt itself starts at the `=== SYSTEM ===` line, and only that part goes to "
            "the model. With --json, `step.prompt` is the prompt on its own, with no "
            "operator lines: use it when a script sends the prompt. A day's log longer "
            "than 400,000 characters is cut into several steps."
        ),
        parents=[json_parent],
    )
    sub.add_argument("--max-chars", type=int, default=None,
                     help="Hard limit on the memory file, in characters: the prompt states it and "
                          "save-continuity enforces it (default 26000).")
    sub.add_argument("--tz", default=None,
                     help="IANA time zone a day is cut in (default: this machine's own).")
    sub.add_argument(
        "--session-id",
        type=_session_name,
        help="Wrap as this session. On a store that requires the consolidate baton "
             "(the default for a new store), the wrap consolidates only if the "
             "operator has claimed the baton for this name ('baton claim NAME'); "
             "otherwise it downgrades to capture-only and exits 3.",
    )
    sub.set_defaults(func=cmd_prepare_wrap)

    # -- save-continuity --
    sub = subparsers.add_parser(
        "save-continuity",
        help="Save the model's whole memory file: the reply to the step prepare-wrap opened",
        parents=[json_parent],
    )
    sub.add_argument("file", help="Path to the memory file text (use '-' for stdin)")
    sub.add_argument(
        "--wrap-token",
        help=(
            "Required. The token from prepare-wrap (the 'Wrap token: <hex>' line): it says "
            "which step the file answers, and a mismatch with the open wrap is refused."
        ),
    )
    sub.add_argument(
        "--prepare-id",
        help=(
            "The id from the same prepare-wrap (the 'Prepare id: <hex>' line). Given, the "
            "save is refused unless it names the open wrap, also when that wrap was "
            "prepared again under the same token. Without it only the token is checked."
        ),
    )
    sub.add_argument("--max-chars", type=int, default=None,
                     help="Leave it out: the save uses the limit the step was prepared with. "
                          "A value is accepted only if it equals that limit.")
    sub.add_argument("--model", default=None, help="Name of the model that wrote the file (recorded on the wrap).")
    sub.add_argument("--unattended", action="store_true",
                     help="Mark the wrap as one no operator watched (recorded on the wrap).")
    sub.add_argument(
        "--session-id",
        type=_session_name,
        help="The session the wrap was prepared under (prepare-wrap --session-id). "
             "Required, with --wrap-token, on a store that requires the consolidate baton.",
    )
    sub.set_defaults(func=cmd_save_continuity)

    # -- baton --
    baton_parser = subparsers.add_parser(
        "baton",
        help="Claim, release or show the consolidate baton (operator only)",
    )
    baton_sub = baton_parser.add_subparsers(dest="baton_command", required=True)
    bp = baton_sub.add_parser(
        "claim", parents=[json_parent],
        help="Let the named session consolidate this store",
    )
    bp.add_argument("name", type=_session_name,
                    help="The session id a wrap will run under (--session-id)")
    bp.add_argument(
        "--take", action="store_true",
        help="Move the baton from the session that holds it now",
    )
    bp.set_defaults(func=cmd_baton)
    bp = baton_sub.add_parser(
        "release", parents=[json_parent],
        help="Release the baton if the named session holds it",
    )
    bp.add_argument("name", type=_session_name)
    bp.set_defaults(func=cmd_baton)
    bp = baton_sub.add_parser(
        "status", parents=[json_parent],
        help="Show the policy, the holder and the episodes waiting",
    )
    bp.set_defaults(func=cmd_baton)

    # -- wrap-status --
    sub = subparsers.add_parser(
        "wrap-status",
        help="Show wrap-in-progress state (token, episodes, started_at)",
        parents=[json_parent],
    )
    sub.set_defaults(func=cmd_wrap_status)

    # -- wrap-cancel --
    sub = subparsers.add_parser(
        "wrap-cancel",
        help="Clear wrap-in-progress state without recording a completed wrap",
        parents=[json_parent],
    )
    sub.add_argument(
        "--wrap-token",
        help=(
            "Proof that the wrap being cancelled is yours — the token from "
            "the prior prepare-wrap ('Wrap token: <hex>'). The cancel then "
            "succeeds only if that wrap is still the one in progress, and is "
            "refused WITHOUT changing anything if a peer replaced it or it "
            "already completed. Omit to cancel whatever is current, which is "
            "what you want when clearing a wrap you did not open (a gated wrap "
            "also needs --session-id or --force; a wrap opened with a token its "
            "preparer supplied needs --force)."
        ),
    )
    sub.add_argument(
        "--session-id",
        help="Your session. Without --wrap-token, a wrap prepared under the "
             "consolidate gate is cancelled only by the session that prepared it.",
    )
    sub.add_argument(
        "--force", action="store_true",
        help="Cancel a gated or caller-token wrap without its token or session "
             "(that session is gone). Discards its compression.",
    )
    sub.add_argument(
        "--partial", action="store_true",
        help="Clear PARTIAL (corrupt, unsaveable) wrap state, and only that: "
             "refused with no change if a healthy wrap is in progress or the "
             "store is idle. Needs no token; cannot be combined with --wrap-token.",
    )
    sub.add_argument(
        "--prepare-id",
        help=(
            "The id from the same prepare-wrap (the 'Prepare id: <hex>' line; "
            "wrap-status prints the open wrap's). Needs --wrap-token. Given, the "
            "cancel is refused with no change unless it names the open wrap, also "
            "when that wrap was prepared again under the same token. Without it only "
            "the token is checked."
        ),
    )
    sub.set_defaults(func=cmd_wrap_cancel)

    # -- revert-wrap --
    sub = subparsers.add_parser(
        "revert-wrap",
        help="Undo the newest completed wrap so its episodes are offered again",
        parents=[json_parent],
    )
    sub.add_argument("wrap_id", type=int, help="The wrap to revert; must be the newest.")
    sub.add_argument("--reason", required=True, help="Why; recorded in the audit trail.")
    sub.add_argument("--actor", default="", help="Who; recorded in the audit trail.")
    sub.add_argument(
        "--lease-token", dest="lease_token", default=None,
        help="The consolidation lease token, when a lease is live.")
    sub.add_argument(
        "--allow-missing", dest="allow_missing", action="store_true",
        help="Revert although some episodes the wrap compressed no longer exist.")
    sub.set_defaults(func=cmd_revert_wrap)

    # -- wrap-token-current --
    sub = subparsers.add_parser(
        "wrap-token-current",
        help="Print the current wrap-in-progress token (or empty if idle)",
        parents=[json_parent],
    )
    sub.set_defaults(func=cmd_wrap_token_current)

    # -- serve --
    sub = subparsers.add_parser("serve", help="Start the MCP server", parents=[json_parent])
    sub.add_argument("--skip-integrity", action="store_true", help="Skip integrity verification")
    sub.add_argument("--no-audit", action="store_true", help="Disable audit trail")
    sub.add_argument("--generate-integrity", action="store_true", help="Generate tool-integrity.json and exit")
    sub.add_argument("--verify-audit", action="store_true", help="Verify audit trail and exit")
    sub.add_argument("--audit-retention-days", type=retention_days_arg, default=0, help="Auto-cleanup rotated audit files")
    sub.add_argument(
        "--session-id",
        help="The session this server wraps as (default: $ANNEAL_MEMORY_SESSION_ID). "
             "Written into the MCP config by the operator; on a baton-protected store "
             "the server's wraps consolidate only after 'baton claim NAME'.",
    )
    sub.set_defaults(func=cmd_serve)

    # -- export --
    sub = subparsers.add_parser("export", help="Export store data", parents=[json_parent])
    sub.add_argument(
        "--format", "-f",
        choices=["json", "markdown", "sqlite"],
        default="json",
        help="Export format (default: json)",
    )
    sub.add_argument("--output", "-o", help="Output file path (default: stdout for json/markdown, auto-named for sqlite)")
    sub.set_defaults(func=cmd_export)

    # -- import --
    sub = subparsers.add_parser("import", help="Import episodes from JSON export", parents=[json_parent])
    sub.add_argument("path", help="Path to JSON export file")
    sub.set_defaults(func=cmd_import)

    # -- team-import --
    sub = subparsers.add_parser(
        "team-import",
        help="Import a team decision ledger (JSONL, hash-chained) with provenance. "
             "Pipe the ledger's exporter (levain team export --jsonl) into '-'. The input is "
             "one trust unit the exporter vouches for: authors are self-declared and "
             "authentication is the git host's job (branch protection, signed commits). "
             "Framed input (a header line, then one envelope per ledger line) also checks "
             "one root and one author per file; the first line of the input decides, and framed "
             "input is read as the only source. "
             "A directory is not read directly.",
        parents=[json_parent],
    )
    sub.add_argument("sources", nargs="*", help="Ledger file(s); '-' reads stdin (the supported path)")
    sub.add_argument("--dry-run", action="store_true", help="Verify and report; write nothing")
    sub.add_argument(
        "--link-authority", action="append", metavar="PATTERN",
        help="Author handle (fnmatch pattern, comma-separated, repeatable) allowed to "
             "supersede or retire ANOTHER author's entry, e.g. the team lead or 'pack:*'. "
             "Without it (or --call-owner) only same-author supersession applies; other "
             "links are reported and hide nothing. A link is judged once, on the import "
             "that first brings in either entry: authority passed on a later import does "
             "not link entries the store already holds.",
    )
    sub.add_argument(
        "--call-owner", action="append", metavar="HANDLES",
        help="Author handles (exact, comma-separated, repeatable; normally the team's "
             "current members) who may supersede or retire ANOTHER author's entry whose "
             "own owner of the call is that handle. An owner of 'lead' or 'client:...' "
             "never matches here; name the team owner with --link-authority for those.",
    )
    sub.set_defaults(func=cmd_team_import)

    # -- team-status / team-forget-key --
    sub = subparsers.add_parser(
        "team-status", parents=[json_parent],
        help="Team link snapshots: each ledger clone's key, what it owns, operator overrides")
    sub.set_defaults(func=cmd_team_status)
    sub = subparsers.add_parser(
        "team-forget-key", parents=[json_parent],
        help="Release a team snapshot key whose clone is gone (or that holds a later view "
             "than a live clone after a host rewrite); its links stay hidden and unowned until a first "
             "import on a ledger root with no remaining key adopts them by their linker")
    sub.add_argument("key", help="The key, as team-status lists it")
    sub.set_defaults(func=cmd_team_forget_key)

    # -- audit --
    sub = subparsers.add_parser("audit", help="Read and filter audit trail entries", parents=[json_parent])
    sub.add_argument("--since", help="Show entries after duration (e.g. 3d, 24h)")
    sub.add_argument("--event", help="Filter by event type (record, delete, wrap_completed, etc.)")
    sub.add_argument("--limit", type=int, default=50, help="Max entries to show (default: 50, from most recent)")
    sub.set_defaults(func=cmd_audit)

    # -- diff --
    sub = subparsers.add_parser("diff", help="Show wrap-over-wrap metric changes", parents=[json_parent])
    sub.add_argument("--wraps", type=int, default=5, help="Number of recent wraps to show, at least 1 (default: 5)")
    sub.set_defaults(func=cmd_diff)

    # -- stats --
    sub = subparsers.add_parser("stats", help="Detailed store statistics", parents=[json_parent])
    sub.set_defaults(func=cmd_stats)

    # -- history --
    sub = subparsers.add_parser("history", help="Show wrap history", parents=[json_parent])
    sub.add_argument("--limit", type=int, default=20, help="Max wraps to show (default: 20)")
    sub.set_defaults(func=cmd_history)

    # -- spore (prospective-intention layer: typed open cognitive loops) --
    # ``intention`` is the same group under the concept's new name: the same
    # subcommands on the same store, minting ``intention-NNN`` ids; ``close`` /
    # ``promote`` are its names for ``descend`` / ``ascend`` (which it also takes).
    _register_spore_group(subparsers, json_parent, intention=False)
    _register_spore_group(subparsers, json_parent, intention=True)

    # -- migrate (self-migration notices: propose instruction-file edits on upgrade) --
    migrate_parser = subparsers.add_parser(
        "migrate",
        help="Self-migration notices: propose instruction-file edits after an upgrade",
    )
    migrate_parser.set_defaults(func=_require_migrate_subcommand)
    migrate_sub = migrate_parser.add_subparsers(dest="migrate_command")

    mg = migrate_sub.add_parser(
        "check",
        help="Show migration proposals newer than the acknowledged version (read-only)",
        parents=[json_parent],
    )
    mg.set_defaults(func=cmd_migrate_check)

    mg = migrate_sub.add_parser(
        "ack",
        help="Record that core files are reconciled up to a version (default: installed)",
        parents=[json_parent],
    )
    mg.add_argument(
        "version",
        nargs="?",
        default=None,
        help="Version to acknowledge (default: the installed version)",
    )
    mg.set_defaults(func=cmd_migrate_ack)

    return parser


def _reader_gone(exc: OSError) -> bool:
    """Whether ``exc`` says that the reader of stdout left. Windows reports that write as
    EINVAL, which other calls raise too, so there a newline is written to stdout to ask.
    (A flush cannot ask: a print that failed partway can leave nothing buffered.)"""
    if isinstance(exc, BrokenPipeError):
        return True
    if os.name != "nt" or exc.errno != errno.EINVAL or sys.stdout is None:
        return False
    if exc.filename is not None:  # a bad path, not a write to stdout
        return False
    try:
        os.write(sys.stdout.fileno(), b"\n")
    except OSError:
        return True
    return False


def main() -> None:
    """CLI entry point for anneal-memory: :func:`_main`, ending quietly when the reader
    of its output has gone (``continuity | head``). A command that had chosen its exit
    code keeps it; one cut short exits 1. A stderr that cannot be written loses its lines
    and changes nothing else; so does stdout once a command has written (:func:`_committed`)."""
    stdout, stderr = sys.stdout, sys.stderr
    # None (fd 2 closed): print(file=None) writes to stdout, into a --json result.
    # devnull, not a buffer: with no command this is the MCP server, which runs for days.
    sys.stderr = _LossyStream(
        stderr if stderr is not None else open(os.devnull, "w", encoding="utf-8"))
    try:
        _main_to_stdout()
    finally:
        if sys.stdout is not stdout:  # _committed wrapped it
            sys.stdout = stdout
            _drain(stdout)
        sys.stderr = stderr
        _drain(stderr)


def _committed() -> None:
    """Called once a command has done its write (or found it already done). From here a
    stdout that cannot be written (its reader gone, a full disk) loses its lines and
    changes nothing else: exit 1 would say the write failed, and a caller that retries
    would write it twice. A refusal, a dry run, or a command whose output is what was
    asked for never calls this."""
    if sys.stdout is not None:  # None: started with fd 1 closed, print() does nothing
        sys.stdout = _LossyStream(sys.stdout)


def _prompt_stream() -> Any:
    """stderr for a confirmation question, where a failed write must raise: an answer to a
    question nobody saw confirms nothing."""
    return getattr(sys.stderr, "_stream", sys.stderr)


class _LossyStream:
    """``stream``, except that a failed write is dropped. A line printed after a commit
    raised (its reader gone, a full disk) and the command exited 1; on stderr
    ``_reader_gone`` also took the broken pipe for stdout's."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        try:
            return self._stream.write(text)
        except OSError:
            return len(text)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except OSError:
            pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _drain(stream: Any) -> None:
    """Flush ``stream``; if it cannot be written (its reader gone, a full disk), drop what
    is left, so the exit-time flush cannot turn the exit code of a command that committed
    into 120."""
    try:
        if stream is not None and not stream.closed:
            stream.flush()
    except OSError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, stream.fileno())
        os.close(devnull)


def _main_to_stdout() -> None:
    """:func:`_main`, with a gone reader of stdout handled."""
    leaving: SystemExit | None = None
    try:
        try:
            _main()
        except SystemExit as exc:
            leaving = exc
        # A reader that went away shows up at this flush, not as "Exception ignored" at
        # interpreter exit. (A process started with no stdout has None here.)
        if sys.stdout is not None and not sys.stdout.closed:
            sys.stdout.flush()
    except OSError as exc:
        if not _reader_gone(exc):
            raise
        # Point stdout at devnull so the exit-time flush of what is left cannot fail
        # again (it would exit 120 with a second message).
        if sys.stdout is not None:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        if leaving is None:
            sys.exit(1)
    if leaving is not None:
        raise leaving


def _main() -> None:
    """Parse the command line and run the command.

    Backward compatibility: when no subcommand is given, delegates entirely
    to server.main() which parses sys.argv with its own parser. This means
    existing MCP host configs (``anneal-memory --db /path --no-audit``) work
    unchanged — the server's parser handles all server-specific flags.
    """
    # Force UTF-8 on stdio — mirrors server.py's start_server (locale encoding
    # can corrupt non-ASCII memories), done at the very top of main() so it
    # covers argparse's own --help/error output too: build_parser() and
    # parse_known_args() below can print and exit before any subcommand
    # dispatch (codex, 2026-09-15).
    #
    # stdin is included because two subcommands read piped content via "-"
    # (cmd_record, cmd_save_continuity): without it, non-ASCII stdin is
    # decoded on the process locale and silently mis-decoded into corrupted
    # store content under a non-UTF-8 locale — not just a crash (complement +
    # codex, 2026-09-15). stderr keeps its own default "backslashreplace"
    # error handler explicitly: reconfigure(encoding=...) with no errors=
    # resets errors to "strict" per CPython's documented contract, which
    # would turn a benign undecodable-filename error message into a crash in
    # the one stream that's supposed to degrade gracefully instead (complement
    # HIGH, 2026-09-15). The hasattr guard covers a detached/no-console
    # process (stdio can be None) and any non-TextIOWrapper stream, such as
    # io.StringIO under a test harness that redirects stdio in-process —
    # neither needs or supports reconfigure() (glm + codex, 2026-09-15).
    for _stream, _errors in (
        (sys.stdin, "strict"),
        (sys.stdout, "strict"),
        (sys.stderr, "backslashreplace"),
    ):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors=_errors)

    # Detect whether a CLI subcommand is present.
    # Use parse_known_args so server-specific flags (--no-audit, --skip-integrity)
    # don't cause errors when no subcommand is given.
    parser = build_parser()
    args, remaining = parser.parse_known_args()

    if args.command is None:
        # No subcommand — full backward compat: delegate to server.main().
        # server.main() has its own complete argparse and handles all
        # server-specific flags (--no-audit, --skip-integrity, etc.). Its own
        # stdin/stdout reconfigure above is now a harmless no-op re-assertion.
        from .server import main as server_main
        server_main()  # refuses a URI path itself (server.start_server)
        return

    # CLI subcommand present — reject any unrecognized arguments
    if remaining:
        parser.error(f"unrecognized arguments: {' '.join(remaining)}")

    # Dispatch to subcommand handler, behind the ONE contention boundary.
    #
    # ⚠ SCOPED WRONG AT FIRST — the translation lived only around `Store(...)`
    # in `_open_store`, so it covered a peer holding the lock at OPEN time and
    # nothing after. A peer that takes the lock between a successful open and
    # the command's own write (`wrap-cancel`'s BEGIN IMMEDIATE, for one) still
    # escaped as a raw `StoreDatabaseError` traceback — the exact low-level
    # failure the new messaging claims to eliminate, from the same command.
    # And the first test could not see it: it held the lock BEFORE opening, so
    # the post-open race was never exercised. codex L3.
    #
    # ⭐ It sits HERE, not at the `wrap_cancelled()` call site, because the
    # window is not specific to that command — every subcommand that writes has
    # it. Fixing the one site that was noticed is how the previous scoping got
    # written. One boundary, all subcommands.
    # Before the command starts, so one that reads stdin has consumed none of it. The
    # server takes an in-memory database; `migrate-key --file` uses no database.
    if args.func is not cmd_serve and not (
            args.func is cmd_spore_migrate_key and args.file):
        _refuse_in_memory_db(args.db)
    with contextlib.ExitStack() as stack:
        if args.func is not cmd_serve:  # the server sets up its own logging
            stack.enter_context(_library_reports_as_lines())
        _run_command(args)


def _run_command(args: argparse.Namespace) -> None:
    """Run the parsed subcommand, each library refusal one ``Error:`` line."""
    try:
        args.func(args)
    except StorePathError as exc:
        # Any subcommand that reaches Store/sqlite_path with a URI-shaped path
        # (init, serve build a Store directly): one clean refusal
        # here, not one handler per call site (walopen L3 r9, codex, reproduced).
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except SporeSchemaError as exc:
        # A spore store of another schema (a v1 file after an upgrade): the message
        # names the fix; one clean refusal here, not a traceback per spore command.
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except StoreDatabaseError as exc:
        if not _is_write_lock_contention(exc):
            # Any other SQLite failure mid-command (a full disk: "disk I/O error"):
            # the message names the operation, the store and SQLite's words.
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        _print_contention(getattr(args, "db", "the store"))
        sys.exit(1)
    except AnnealMemoryError as exc:
        # Any other refusal the library raises (a lease fence, a wrap in progress, ...):
        # its message says what happened; a traceback adds nothing for the operator.
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


class _OneLine(logging.Handler):
    """``Warning: <message>`` on the stderr of the moment: the record's words and the
    exception's own line (which names the file when the error has one), no traceback."""

    def emit(self, record: logging.LogRecord) -> None:
        try:  # raising here would fail the library call that had already committed
            text = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                error = record.exc_info[1]
                text += f" ({type(error).__name__}: {' '.join(str(error).split())})"
            sys.stderr.write(f"Warning: {text}\n")
        except Exception:
            self.handleError(record)


_ONE_LINE = _OneLine(logging.WARNING)


def _show_warning(message: Warning | str, category: type[Warning], filename: str,
                  lineno: int, file: Any = None, line: str | None = None) -> None:
    try:  # as warnings' own showwarning: a stderr that cannot be written loses the line
        sys.stderr.write(f"Warning: {message}\n")
    except (AttributeError, OSError, ValueError):  # no stderr, a broken or closed one
        pass


@contextlib.contextmanager
def _library_reports_as_lines() -> Iterator[None]:
    """While a command runs, show the library's warnings as one ``Warning:`` line each.

    The library reports a failure that came after a committed write (an audit event a
    full disk refused) through its logger, with the traceback, and through ``warnings``.
    With no handler set up, Python printed both raw: a 25-line traceback and a
    UserWarning quoting a line of this file, after a command that had succeeded."""
    # two trees: most modules name "anneal-memory", continuity and sessions their __name__
    loggers = [logging.getLogger(name) for name in ("anneal-memory", "anneal_memory")]
    for library in loggers:
        library.addHandler(_ONE_LINE)
    shown = warnings.showwarning
    warnings.showwarning = _show_warning
    try:
        yield
    finally:
        warnings.showwarning = shown
        for library in loggers:
            library.removeHandler(_ONE_LINE)


def _print_contention(db: object) -> None:
    """The operator-facing message for SQLite write-lock contention.

    One function so the open-time path and the command-time path cannot drift
    into saying different things about the same condition.
    """
    print(f"Error: another process is writing to this store right now ({db}).",
          file=sys.stderr)
    print(
        "The database is NOT corrupt and nothing has been changed. "
        "Something else holds the write lock — a wrap being saved, or any "
        "other write. ⚠ A lock carries no ownership, so this does not tell "
        "you WHICH session is working or whether a pending wrap belongs to "
        "it. Wait a few seconds and run the command again. If it never "
        "clears, check for a stuck process holding the store open.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
