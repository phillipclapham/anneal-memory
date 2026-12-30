"""SQLite episodic store for anneal-memory.

The episodic store is the substrate layer — fast, indexed, append-heavy.
It stores typed episodes.
The continuity file (markdown) is the human-readable layer.

Zero dependencies beyond Python stdlib.
"""

from __future__ import annotations

import dataclasses
import errno
import fnmatch
import inspect
import itertools
import hashlib
import heapq
import hmac
import logging
import json
import glob
import os
import sys
import tempfile
import threading
import urllib.parse
import re
import secrets
import shutil
import sqlite3
import time
import unicodedata
import uuid
import warnings
import weakref
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal, NamedTuple, NoReturn, overload

try:  # POSIX advisory locking; absent on Windows (see continuity_lock).
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

# A lock-LESS POSIX filesystem (some NFS configs) imports ``fcntl`` fine but
# ``flock`` raises one of these — that is "advisory locking unavailable here",
# NOT a bug, so ``continuity_lock`` degrades to a no-op on them (see its
# docstring) rather than propagating. ``ENOTSUP``/``EOPNOTSUPP`` are the same
# value on macOS; both listed defensively. Any OTHER ``OSError`` from ``flock``
# (e.g. ``EBADF``) is a real fault and is re-raised unmasked.
_LOCK_UNAVAILABLE_ERRNOS = frozenset(
    e for e in (
        getattr(errno, "ENOLCK", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOTSUP", None),
    ) if e is not None
)

# Shared wrap-token shape constant. Mirrors the JSON schema pattern in
# ``integrity.py`` for the ``save_continuity`` MCP tool's
# ``wrap_token`` field. Lives at ``store.py`` module scope so both
# the CLI and the MCP server import from the store layer (not across
# the cli ↔ server boundary). Moved from ``server.py`` in 10.5c.5
# L1-review fix — importing from a transport module for a shape
# constant was an architectural wart (CLI had to load the entire MCP
# server module to reach one compiled regex). Both transports now
# import from here.
_WRAP_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")

from ._sqlkeys import json_each_available, key_list
from ._fsdir import _fsync_dir
from .audit import AuditTrail
from ._retention import check_retention_days, retention_cutoff
from .origin import ORIGIN_KEY_CHECK_SQL, validate_origin_key

#: SQLite's own write-lock message grammar, for the Python 3.10 fallback in
#: :func:`_is_write_lock_contention` where no primary result code is available.
#: Anchored so a table or column name that merely CONTAINS "database" and
#: "locked" cannot pass.
_WRITE_LOCK_MESSAGE = re.compile(
    r"^database(?: table| schema)? is (?:locked|busy)(?::|$)"
)


def _is_write_lock_contention(exc: StoreDatabaseError) -> bool:
    """True when a StoreDatabaseError came from SQLite write-lock contention.

    ⛔ ONE DEFINITION, IMPORTED BY BOTH SURFACES. This lived as two byte-wise
    separate copies in ``cli.py`` and ``server.py`` — AST-identical, so they
    agreed only by luck, and a fix to either would have silently left the other
    surface classifying contention differently. Two things that should be one
    computed by two pieces of code.

    Matches on the ``sqlite3`` error preserved as ``__cause__`` (the store's
    ``_db_boundary`` always chains it) — never on the wrapper's formatted
    message, which embeds the store PATH, so a database under a directory named
    ``locked/`` would fool a substring test on the message. ``cause_type_name``
    cannot do this job either: SQLITE_BUSY and a malformed database image are
    both ``OperationalError``. The primary result CODE is the real discriminator
    and arrived in Python 3.11, so it is guarded — ``requires-python`` is >=3.10.
    ⚠ CODE, not NAME. This sentence said "name" until 2026-09-05, inherited
    verbatim from the two pre-window copies in cli.py and server.py that matched
    ``sqlite_errorname`` against a three-name tuple. A name allowlist is the
    exact defect codex filed against this function on 2026-09-04 and the whole
    reason it was rewritten — see the ⛔ below. ``sqlite_errorcode`` arrived in
    3.11 alongside ``sqlite_errorname``, so the guarding rationale and the
    >=3.10 fallback are correct as written; only the word was wrong, and it was
    wrong in the direction that argued for the abandoned approach.
    """
    cause = exc.__cause__
    if not isinstance(cause, sqlite3.OperationalError):
        return False
    return _sqlite_error_is_contention(cause)


def _sqlite_error_is_contention(cause: sqlite3.OperationalError) -> bool:
    """The one contention classifier: a raw ``OperationalError`` that is a
    peer holding the database (BUSY/LOCKED), as :func:`_is_write_lock_contention`
    reads it, so the WAL-switch retry at open uses the same rule."""
    # ⛔ CLASSIFY BY PRIMARY RESULT CODE, NOT BY A NAME ALLOWLIST.
    # This listed three extended names and returned False for every other
    # one — so SQLITE_BUSY_RECOVERY, SQLITE_LOCKED_SHAREDCACHE and friends
    # were reported as NOT contention, and because the name existed the text
    # fallback below was skipped too (codex L3, 2026-09-04). A hand-kept list
    # of extended codes is the same shape as a hand-kept list of anything
    # else: it is correct only until SQLite adds one. The low byte of the
    # extended code IS the primary code, which is the stable classification
    # SQLite documents.
    errorcode = getattr(cause, "sqlite_errorcode", None)
    if isinstance(errorcode, int):
        return (errorcode & 0xFF) in (_SQLITE_BUSY, _SQLITE_LOCKED)
    # ⛔ THE FALLBACK IS THE 3.10 PATH AND IT MISSED REAL CONTENTION (codex L3
    # MED, 2026-09-05). It read ``"database is locked" or "database is busy"``,
    # and SQLite does not phrase every lock that way. MEASURED, not reasoned —
    # two live connections, the errors captured with their codes:
    #   SQLITE_BUSY (5)                 -> 'database is locked'
    #   SQLITE_LOCKED_SHAREDCACHE (262) -> 'database table is locked: sqlite_master'
    # The second matches NEITHER clause, so on an interpreter without
    # ``sqlite_errorcode`` genuine contention was classified as not-contention
    # and the CLI rethrew a low-level StoreDatabaseError while MCP missed its
    # contention response. ``requires-python`` is >=3.10, so that interpreter
    # is supported. SQLITE_LOCKED also phrases as 'database schema is locked'.
    # ⚠ ``"database"`` IS REQUIRED AS WELL, deliberately. The measured message
    # carries an OBJECT NAME (``: sqlite_master``), so a bare ``"locked" in
    # text`` would also match an unrelated error naming a table like
    # ``locked_items``. Every real SQLite lock message contains "database";
    # that conjunct is what keeps this a heuristic about locks rather than
    # about the word.
    # ⚠ AND IT IS A HEURISTIC, which the code-based branch above is not. It
    # runs only where the stable classification is unavailable.
    # ⛔ ANCHORED, NOT A SUBSTRING TEST (codex L3 MED, 2026-09-06). The bare
    # form was `("locked" in text or "busy" in text) and "database" in text`,
    # which classifies `no such table: database_locked_items` as write-lock
    # contention — a SCHEMA error reported to the operator as "another process
    # is writing right now". MEASURED: the anchored form rejects it and still
    # matches every real phrasing, including the two this predicate was
    # explicitly widened to keep on 2026-09-05 (`database table is locked:
    # sqlite_master`, the SQLITE_LOCKED_SHAREDCACHE form, and `database schema
    # is locked`).
    # ⚠ NARROWING THIS IS THE DANGEROUS DIRECTION and has already been got
    # wrong once: a breadth seat proposed excluding any message containing
    # "schema", which would have broken the fix outright. Any change here must
    # be measured against real messages, not reasoned about — the table above
    # is the one to re-run.
    # ⚠ 3.10 ONLY. On 3.11+ the primary result code decides and this is never
    # reached, which is exactly why it went three nights flagged as
    # unexercised and has now yielded two real defects in two days.
    return bool(_WRITE_LOCK_MESSAGE.match(str(cause).lower()))


#: Parameter names of :meth:`Store._audit_log_after_commit` that must never
#: appear in the pass-through ``**kwargs`` queued for a deferred audit replay.
#:
#: ⛔ DERIVED FROM THE SIGNATURE, NOT TYPED — assigned at the bottom of this
#: module, once ``Store`` exists. The hand-written version listed FOUR names
#: and the method has SIX collision-capable parameters: ``event`` and
#: ``payload`` are passed POSITIONALLY at the flush splat, which produces the
#: identical uncatchable ``TypeError`` at the identical call site as the four
#: that were refused. Measured 2026-09-04 — ``{"event": "x"}`` passed the
#: guard and then raised *got multiple values for argument 'event'* out of a
#: fully committed batch.
#:
#: ⚡ Unreachability is not the discriminator, and that is the whole argument:
#: the four names that WERE guarded are equally unreachable today. The guard's
#: own docstring says it exists so a FUTURE caller cannot choose an
#: overlapping name — and for two of the six it was still relying on exactly
#: the thing it says it replaces. Deriving it means adding a parameter to that
#: method cannot silently widen the hole again.
_RESERVED_AUDIT_KWARGS: frozenset[str]


def _reject_reserved_audit_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Refuse audit pass-through kwargs that would collide at the flush splat.

    ⛔ THE COLLISION RAISES AT THE CALL SITE, NOT INSIDE THE CALLEE — which is
    why this is a free function checked at ENQUEUE and not a guard inside
    ``_audit_log_after_commit``. The ``_batch`` flush calls that method with
    ``method=``/``committed=``/``stacklevel=``/``batch_aware=`` explicit and
    then splats the queued kwargs; a queued key with one of those names makes
    Python raise ``TypeError: got multiple values for keyword argument``
    BEFORE the callee runs, so the callee's own try/except cannot see it — and
    it fires after ``commit_succeeded``, propagating a raw TypeError out of a
    fully committed batch. That is verbatim the "operation succeeded, caller
    told it failed" path this whole mechanism exists to close.

    Raised by complement at L3 (2026-09-04). ⚠ The first fix for it was a
    guard placed INSIDE the callee, which measurement showed can never fire:
    Python binds every one of those names to the PARAMETER, so they never
    reach ``**kwargs`` there. The assertion's subject was the callee's kwargs;
    the claim's subject is the caller's splat — the day's class, one more time,
    inside the fix for a finding about it.

    Not reachable today (``actor=`` is the only pass-through in the codebase);
    this refuses it structurally instead of relying on no future caller
    choosing an overlapping name.
    """
    collisions = _RESERVED_AUDIT_KWARGS & set(kwargs)
    if collisions:
        raise TypeError(
            f"audit pass-through kwargs may not use {sorted(collisions)}: "
            "these are _audit_log_after_commit's own parameter names, and a "
            "queued collision raises out of the post-commit flush path, after "
            "the batch has committed."
        )
    return kwargs


# Same logger the audit layer uses for the exactly analogous failure (a
# secondary side-effect failing after a durable write — ``audit.py`` reports
# an ``on_event`` callback failure this way). A post-commit audit failure is
# reported on BOTH channels on purpose: ``warnings`` is the caller-facing one
# and is deduplicated per location by Python's default filter (measured
# 2026-09-04: five consecutive failures produced ONE warning) and silenced
# entirely under ``-W error`` (measured: zero signal of any kind), so it
# cannot be the only one.
_LOG = logging.getLogger("anneal-memory")
from .types import (
    DEFAULT_TRUST,
    DeleteResult,
    MODEL_KEY,
    _is_utf8,
    metadata_model,
    metadata_tags,
    OriginKeyStatus,
    TRUST_LEVELS,
    Episode,
    EpisodeType,
    RecallResult,
    StoreStatus,
    WrapRecord,
    WrapResult,
    WrapSnapshot,
    trust_rank,
)

class AnnealMemoryError(Exception):
    """Base class for all anneal-memory library errors.

    Users integrating anneal-memory should catch this at their
    boundary to handle "something in the memory system broke" as a
    single category, regardless of which subsystem raised it
    (store I/O, future SQLite wrapping, future audit integrity,
    etc.). All domain-specific errors in the library inherit from
    this class.

    anneal-memory does **not** subclass :class:`OSError` for its
    domain errors. File-write failures are wrapped in
    :class:`StoreError` and the original ``OSError`` is preserved via
    ``__cause__`` chaining (``raise StoreError(...) from exc``).
    Library-level domain errors belong in a library-level hierarchy;
    users who need the underlying errno dig via ``err.__cause__``.
    This mirrors the convention in ``sqlalchemy.exc``, ``httpx``, and
    other mature library-level Python packages — the boundary is
    "the library failed," not "a file operation failed."

    Subclasses:

    - :class:`StoreError` — store I/O or integrity failure
    - :class:`StoreDatabaseError` — SQLite-origin failure (subclass
      of ``StoreError`` so existing ``except StoreError`` handlers
      catch both file-write and DB-origin failures unchanged)

    This library deliberately does **not** mirror PEP 249 / DB-API
    2.0's nine-class hierarchy (``InterfaceError``, ``DatabaseError``,
    ``DataError``, ``OperationalError``, ``IntegrityError``, etc.).
    PEP 249 is a contract for driver authors — those nine classes
    exist so generic ORMs can sit on top of any compliant driver.
    anneal-memory is the opposite: it consumes ``sqlite3`` internally
    and presents a domain API (episodes, wraps) to
    callers. Callers branch on operational intent ("log and retry"
    vs "log and escalate"), not on vendor-level failure taxonomy. If
    a second useful branch ever emerges in practice we add it as a
    new subclass at that point — pre-emptively widening the hierarchy
    is the wrong default. (See also ``docs/library-quickstart.md``
    for the caller guidance.)

    .. note::
        Currently colocated in ``store.py`` because ``StoreError`` /
        ``StoreDatabaseError`` are the only subclasses and are raised
        only from store methods. When the hierarchy grows beyond
        store-family errors the base class and its subclasses will
        move to a dedicated ``exceptions.py`` module. Import paths
        via ``anneal_memory.AnnealMemoryError`` will remain stable
        across the relocation.
    """


# ``operation`` values are typed as a Literal so callers catching
# ``StoreError`` can safely switch on them with autocomplete and
# type-checker coverage.
#
# **Enforcement is static only**: ``StoreError``'s ``operation``
# parameter is typed with this alias, so mypy rejects a raise with a
# value outside it, and a structural test in the suite checks the
# alias against the raise sites in both directions; nothing checks it
# at program runtime. This began as a
# soft contract written before mypy ran in CI, and its convention
# still holds for anyone not running mypy locally: new raise sites
# MUST add their identifier to the Literal before raising. If growth
# makes the alias brittle, promote it to an ``Enum``.
StoreOperation = Literal[
    # Episode origin keys (P(2))
    "get_by_origin_key",
    "read_episode_versioned",
    "origin_key_status",
    "delete_by_origin_key",
    # File-write + integrity surfaces (10.5c.3 / 10.5c.4 / 10.5c.5)
    "save_continuity",
    "save_meta",
    "load_meta",  # gen 2: a meta sidecar written by a newer anneal-memory
    "load_continuity",  # gen 3: the identity is read from the database
    "continuity_lock",  # taken again by the thread that holds it
    "load_wrap_snapshot",
    "wrap_completed",
    "revert_wrap",
    # Two-phase commit tmp sidecar writes (10.5c.5 — pre-existing
    # raise sites that were missing from the Literal until 10.5c.6
    # audit caught the drift. Both surface from
    # ``validated_save_continuity`` under disk-full / permission
    # failures during the tmp write phase.)
    "prepare_continuity_write",
    "prepare_meta_write",
    # SQLite-origin surfaces (10.5c.6) — every public Store method
    # that touches the SQLite connection. New raise sites MUST extend
    # this Literal before raising (see _db_boundary docstring). Kept
    # in method-name parity so grep lands on the raise site and the
    # handler simultaneously.
    "record",
    "get",
    "delete",
    "recall",
    "keyword_candidates",
    "redirectable_ids",
    "wrap_status_snapshot",
    "supersede",
    "unsupersede",
    "import_team_entries",
    "import_team_snapshot",
    "supersession_exists",
    "superseded_by_map",
    # CAP-08 provenance trust
    "trust_map",
    "trust_counts",
    "origin_map",
    "origin_counts",
    "set_trust",
    "derived_edges",
    "supersession_problem",
    "supersession_links",
    "set_state_key",
    "clear_state_key",
    "state_key_report",
    "episodes_since_wrap",
    "store_id",
    # Row materialization (post-SQL): a corrupt/legacy/badly-imported row whose
    # ``type`` isn't a valid EpisodeType (ValueError) surfaces here as a StoreError
    # rather than escaping the store's documented error boundary as a raw built-in.
    "row_to_episode",
    "status",
    "wrap_started",
    "wrap_cancelled",
    "get_wrap_started_at",
    "last_wrap_id",
    "count_episodes_since_wrap",
    "consolidate_requires_baton",
    "wrap_gated_session",
    "wrap_bound_token",
    "wrap_today",
    "wrap_max_chars",
    "set_consolidate_requires_baton",
    "outbox_requeue",
    "get_wrap_history",
    "wrap_identity_texts",
    "wrap_identity_before_texts",
    # Generation 3: the fenced consolidation lease
    "lease_acquire",
    "lease_renew",
    "lease_release",
    "prune",
    "schema_init",
    "batch_begin",
    "batch_commit",
    "supersession_repair",
    "close",
]

# The phase operations :meth:`Store._db_boundary` names in its docstring: a nested
# boundary under one of these names keeps it, every other nested name becomes the
# outer operation's.
_PHASE_OPERATIONS: frozenset[str] = frozenset(
    {"schema_init", "batch_commit", "batch_begin", "supersession_repair"})



# P(2) origin keys (design ``project_memory/episode_origin_key_design_1010.md`` r6 §2, §11.5 item 8).
# Bump the generation when any body below changes; see
# ``Store._migrate_episode_origin_key``.
_ORIGIN_TRIGGER_GEN = 1

# The episode version (design r6 §11.1, §12.1): every table with a row that names
# an episode, as ``table: (id columns matched against the episode id, value columns
# hashed)``. Left out of the hashed columns: wrap bookkeeping (``session_id``) and
# timestamps of rows whose content is hashed. ``tests/test_episode_origin_delete.py``
# classifies every table of a fresh store as covered, excluded or unrelated, so a
# new table that names episodes fails until someone decides it.
_EPISODE_VERSION_COVERED: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "episodes": (("id",), ("id", "content", "type", "source", "timestamp", "metadata", "origin_key")),
    "episode_trust": (("episode_id",), ("episode_id", "trust")),
    "episode_derived": (("episode_id", "source_id"), ("episode_id", "source_id", "gone_trust")),
    "supersessions": (("old_id", "new_id"), ("old_id", "new_id", "source")),
    "state_keys": (("episode_id",), ("episode_id", "key")),
    "pattern_grounding": (("episode_id",), ("name", "level", "earned_on", "earning", "rule", "episode_id", "gone_trust")),
    "team_entries": (("episode_id",), ("entry_id", "hash", "episode_id", "removal")),
    "team_overrides": (("old_id", "new_id"), ("old_id", "new_id")),
    "team_snapshot_rows": (("old_id", "new_id"), ("key", "old_id", "new_id")),
    "rewire_origin": (("old_id", "new_id"), ("old_id", "new_id", "standin_old", "standin_new", "standin_source")),
}
# Tables that name episodes and are deliberately NOT versioned, with the reason.
_EPISODE_VERSION_EXCLUDED: dict[str, str] = {
    "associations": "a 3.x legacy table; nothing writes it in 4.0",
    "tombstones": "rows about episodes already deleted",
    "retired_origin_keys": "keys of episodes already deleted",
    "episode_origin": "a provenance fact written once (with its episode, or by "
                      "the generation-3 migration's backfill) and never changed, "
                      "so no later write can race an operator's read of it",
}
_ORIGIN_TRIGGERS: dict[str, str] = {
    # "AND origin_key IS NULL": a second mint trigger left by another build updates
    # zero rows, so a row never gets two keys.
    "episode_origin_key_mint": """CREATE TRIGGER IF NOT EXISTS episode_origin_key_mint
        AFTER INSERT ON episodes WHEN NEW.origin_key IS NULL BEGIN
        UPDATE episodes SET origin_key = lower(hex(randomblob(16)))
            WHERE rowid = NEW.rowid AND origin_key IS NULL; END""",
    "episode_origin_key_immutable": """CREATE TRIGGER IF NOT EXISTS episode_origin_key_immutable
        BEFORE UPDATE OF origin_key ON episodes
        WHEN OLD.origin_key IS NOT NULL AND NEW.origin_key IS NOT OLD.origin_key BEGIN
        SELECT RAISE(ABORT, 'anneal: an episode origin_key is immutable'); END""",
    "episode_origin_key_retire": """CREATE TRIGGER IF NOT EXISTS episode_origin_key_retire
        AFTER DELETE ON episodes WHEN OLD.origin_key IS NOT NULL BEGIN
        INSERT OR IGNORE INTO retired_origin_keys (origin_key, episode_id)
            VALUES (OLD.origin_key, OLD.id); END""",
}


class StoreError(AnnealMemoryError):
    """Raised when a store I/O or integrity operation fails.

    Carries operation context (``operation``, ``path``) so transports
    can surface meaningful errors to agents and users without parsing
    ``errno``/``strerror`` strings. The underlying exception is
    always attached as ``__cause__`` (``raise StoreError(...) from exc``),
    so users who need errno or the original traceback can dig one
    level deeper.

    Raised by:

    - :meth:`Store.save_continuity` — atomic continuity file write
    - :meth:`Store.save_meta` — atomic metadata sidecar write
    - :meth:`Store.load_wrap_snapshot` — partial-state integrity failures
    - :meth:`Store.wrap_completed` — ``episode_ids`` exceeds the SQLite
      IN-clause variable guard ``Store._MAX_SQL_VARS_IN_CLAUSE`` (only on a
      SQLite library without JSON1)
    - :meth:`Store.close` — called inside an active :meth:`Store._batch`
      context (explicit guard; closing mid-batch would lose deferred
      writes)
    - **Any** :meth:`Store._db_boundary`-wrapped public method called
      on a closed store. The boundary's pre-yield closed-state check
      raises bare ``StoreError("Cannot {operation} on a closed store",
      operation=..., path=...)`` so callers see their own operation
      name rather than a bare ``AttributeError`` from the underlying
      connection. ``StoreDatabaseError`` is NOT raised on this path
      because no SQL ran. The set of operation identifiers is a
      subset of the ``StoreOperation`` ``Literal`` defined at module
      scope — specifically, the ``_db_boundary``-wrapped operations.
      The Literal is broader than this subset: it also includes
      file-write operation identifiers (``save_continuity`` and
      ``save_meta`` have their own bullets above, ``prepare_continuity_write``
      and ``prepare_meta_write`` are internal sidecar-write helpers
      reached only via ``save_continuity`` / ``save_meta`` and surface
      ``StoreError`` from disk-full / permission failures during the
      tmp-write phase). The canonical source of truth for "which
      methods hit the closed-store guard" is grep at the call sites
      (``with self._db_boundary(...)``) — v0.3.0 replaced the prior
      inline enumeration with this pointer because the previous form
      had drift (it omitted ``wrap_completed`` and ``load_wrap_snapshot``).

    These are file-write + integrity + invariant-guard paths where a
    transport boundary is expected to translate failures into
    protocol-level errors.

    **SQLite-origin failures** surface as :class:`StoreDatabaseError`,
    a subclass of this class added in 10.5c.6. Every public Store
    method that executes SQL is wrapped in :meth:`Store._db_boundary`,
    which catches ``sqlite3.DatabaseError`` subclasses
    (``OperationalError``, ``IntegrityError``, ``DataError``,
    ``NotSupportedError``, ``ProgrammingError``) and re-raises as
    ``StoreDatabaseError`` with operation context. ``sqlite3.InterfaceError``
    (API misuse — wrong arg count, bad bindings, closed connection
    reuse) propagates bare because it indicates a programming bug
    rather than a runtime DB failure; wrapping it would mislead
    callers into retrying a deterministic defect. Because the subclass
    relationship is ``StoreDatabaseError → StoreError → AnnealMemoryError``,
    any existing ``except StoreError`` handler continues to catch
    both file-write and DB-origin failures unchanged. Callers who
    need to branch on "retryable DB error vs non-retryable file
    error" can catch :class:`StoreDatabaseError` specifically.

    **Pickle / copy safety.** ``StoreError`` uses a keyword-only
    constructor for the context fields but implements ``__reduce__``
    so the instance round-trips cleanly through ``pickle``,
    ``copy.copy``, and ``copy.deepcopy``. This matters for downstream
    consumers that marshal exceptions across process boundaries
    (``concurrent.futures.ProcessPoolExecutor``, ``pytest-xdist``,
    logging frameworks that pickle exception context, RPC
    transports).

    **Cross-process retry decisions via** ``cause_type_name``. The
    ``__cause__`` chain does not survive pickle (standard Python
    limitation), which would break the ``is_retryable()`` pattern
    shown in ``docs/library-quickstart.md`` for cross-process
    consumers — the helper checks ``err.__cause__`` which is ``None``
    after unpickling. To close that gap, 10.5c.6 added a
    ``cause_type_name: str | None`` field populated at raise time in
    :meth:`Store._db_boundary` with the ``__name__`` of the caught
    sqlite3 exception class (``"OperationalError"``,
    ``"IntegrityError"``, etc.). This field DOES survive pickle
    because it's a plain string on the instance, not chained state.
    Retry helpers should prefer ``err.cause_type_name`` over
    ``err.__cause__`` for portability — the former works in-process
    and post-pickle identically, while ``__cause__`` only works
    in-process.

    .. note::
        The live ``__cause__`` exception object itself is not
        preserved across pickle/copy round trips — only the type
        name. This is a standard Python limitation (the default
        exception pickling model does not serialize the cause chain,
        and reconstructing arbitrary foreign exception types on the
        receiving side would be a security vulnerability). The
        message on the wrapped ``StoreError`` already embeds the
        underlying failure text (e.g. ``"Failed to write continuity
        file to /path: [Errno 28] No space left on device"``), and
        ``cause_type_name`` preserves the dispatch-level identity.
        In-process callers can still introspect ``err.__cause__``
        for errno / args detail; cross-process callers use
        ``cause_type_name`` + string parsing for programmatic
        decisions.
    """

    def __init__(
        self,
        message: str,
        *,
        operation: StoreOperation,
        path: str | None = None,
        cause_type_name: str | None = None,
    ) -> None:
        super().__init__(message)
        self.operation: StoreOperation = operation
        self.path = path
        # 10.5c.6: populated at raise time in ``_db_boundary`` with
        # ``type(exc).__name__``. Survives pickle. Plain string, no
        # live exception reference.
        self.cause_type_name: str | None = cause_type_name

    def __reduce__(self) -> tuple:
        """Support pickle / copy round-trips.

        Default ``Exception.__reduce__`` reconstructs via
        ``type(self)(*self.args)`` which would lose the keyword-only
        ``operation`` / ``path`` / ``cause_type_name`` fields (and
        crash with ``TypeError: missing 1 required keyword-only
        argument``). We override to route through the generic
        module-level reconstructor, passing ``type(self)`` so the
        round-trip preserves the exact subclass identity — a single
        reconstructor handles ``StoreError`` and every subclass
        without needing a parallel reconstructor per subclass.
        """
        return (
            _reconstruct_store_error,
            (
                type(self),
                str(self),
                self.operation,
                self.path,
                self.cause_type_name,
            ),
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({str(self)!r}, "
            f"operation={self.operation!r}, path={self.path!r}, "
            f"cause_type_name={self.cause_type_name!r})"
        )


def _reconstruct_store_error(
    cls: "type[StoreError]",
    message: str,
    operation: StoreOperation,
    path: str | None,
    cause_type_name: str | None = None,
) -> StoreError:
    """Module-level generic reconstructor for :class:`StoreError` pickles.

    Takes the class as its first argument so a single function
    handles :class:`StoreError`, :class:`StoreDatabaseError`, and any
    future subclass — no parallel per-subclass reconstructors needed.
    Lives at module scope (not as a classmethod) because pickle
    requires the reconstructor to be importable by qualified name.

    10.5c.6 refactor: replaces the prior parallel-reconstructor
    pattern (``_reconstruct_store_error`` + separate
    ``_reconstruct_store_database_error``) which required a new
    function per subclass. The "add a subclass, forget the
    reconstructor, silently downgrade to parent class on unpickle"
    failure mode is now structurally impossible — there's only one
    reconstructor and it honors whichever class the caller passes.

    The ``cause_type_name`` parameter has a default of ``None`` for
    forward compatibility with any pickled errors from a hypothetical
    pre-10.5c.6 era (there are none in the wild because the pickle
    shape changed pre-v0.2.0, but the default-None signature keeps
    the function tolerant).
    """
    return cls(
        message,
        operation=operation,
        path=path,
        cause_type_name=cause_type_name,
    )


class _NewerSidecarError(StoreError):
    """A store-attached sidecar was written by a newer anneal-memory
    (:meth:`Store.load_meta`). A refusal, not an I/O failure: transports that
    print ``StoreError`` as "store I/O failure" print this one's message as it
    is. Still a :class:`StoreError`, so every existing handler catches it."""


class StoreDatabaseError(StoreError):
    """Raised when a SQLite operation fails inside the store.

    Subclass of :class:`StoreError` so every existing ``except StoreError``
    handler in transports (server.py, cli.py) and user code continues to
    work unchanged. Callers who care about the difference between a file
    I/O failure and a database failure — e.g. DB-locked errors are often
    retryable while disk-full file errors are not — can branch on this
    subclass specifically.

    The underlying ``sqlite3.DatabaseError`` subclass
    (``OperationalError``, ``IntegrityError``, ``DataError``,
    ``NotSupportedError``, ``ProgrammingError``) is attached as
    ``__cause__`` at raise time for callers that need errno-level
    detail, AND its type name is captured in
    ``self.cause_type_name`` (a plain string that survives pickle).
    Cross-process consumers use ``cause_type_name`` for dispatch;
    in-process consumers can use either.

    Raised by :meth:`Store._db_boundary` whenever a contained block of
    SQLite work raises ``sqlite3.DatabaseError`` or any subclass. That
    boundary is wrapped around every public Store method that executes
    SQL, including ``record``, ``recall``, ``delete``, ``prune``,
    ``status`` and the wrap lifecycle methods.

    .. note::
        Pickle round-trips work because :class:`StoreError` implements
        a generic ``__reduce__`` that passes ``type(self)`` through the
        single module-level reconstructor. No per-subclass reconstructor
        required — new subclasses inherit correct pickle behavior
        automatically.
    """

    # __reduce__ is inherited from StoreError and handles subclass
    # identity via type(self). __repr__ is inherited too — the base
    # class uses type(self).__name__ so the subclass gets the right
    # class name automatically.


# -- Wrap-recovery hints (AM-MCP-WRAPCANCEL, 0.9.8) --
#
# Every recovery hint about the wrap lifecycle is spelled out HERE, once,
# and names all three transports. It used to name the Python API alone
# ("abandon it with store.wrap_cancelled()"), which is the only one of
# the three an MCP client cannot reach — so the agent most likely to hit
# WrapInProgressError was the one told to call a method it has no way of
# calling. A user reported it from a stuck wrap that stayed stuck
# for three days.
#
# Both halves had the defect, not just the one reported: validated_save_
# continuity is as unreachable from MCP as store.wrap_cancelled() is.
# A constant rather than four literals, so a fourth site cannot drift.
_WRAP_FINISH_PATHS = (
    "finish it (MCP: the `save_continuity` tool · CLI: "
    "`anneal-memory save-continuity` · Python: `validated_save_continuity()`)"
)
# The cancel names the wrap by its token and prepare id: a tokenless one ends whatever
# wrap is open when it runs, a token looked up later may be that of the wrap that
# replaced it, and the prepare id refuses a wrap prepared again under the same token.
_WRAP_CANCEL_PATHS = (
    "cancel it with the token and prepare id its prepare returned (MCP: the "
    "`wrap_cancel` tool with wrap_token and prepare_id · CLI: `anneal-memory --db "
    "<this store> wrap-cancel --wrap-token <that token> --prepare-id <that prepare id>` "
    "· Python: `store.wrap_cancelled(expect_token=<that token>, prepare_id=<that "
    "prepare id>)`; a wrap prepared by a version before 4.2 has no prepare id and is "
    "cancelled by its token alone)"
)
# Partial (corrupt) state is cleared by the partial-only compare-and-swap, never a
# plain cancel: a peer may clear it and start a healthy wrap before the retry, and
# a plain cancel would end that wrap too (L3 r2/r3, 1003+16, run). It needs no
# token, so a surviving token the transports cannot accept is no obstacle.
_WRAP_PARTIAL_CANCEL_PATHS = (
    "clear the partial state (MCP: `wrap_cancel` with partial=true · CLI: "
    "`anneal-memory --db <this store> wrap-cancel --partial` · Python: "
    "`store.wrap_cancelled(expect_partial=True)`), which refuses if a healthy "
    "wrap has replaced it"
)


class WrapCancelReceipt(NamedTuple):
    """What a :meth:`Store.wrap_cancelled` call actually cleared.

    Read inside the clearing transaction, so it cannot disagree with what was
    cleared — which a separate ``load_wrap_snapshot()`` before the clear can
    (see that method's note on the race it removes). That atomicity comes from
    the ``BEGIN IMMEDIATE`` in :meth:`Store.wrap_cancelled` and from nothing
    else; 0.9.8 made this claim without it and it was false.

    ``token`` / ``started_at`` are ``None`` on an idle store. ``episode_ids``
    is ``None`` whenever a list of strings could not be recovered: no
    ``wrap_episode_ids`` metadata was set at all, the stored JSON was
    unreadable, OR it parsed to something that is not a list of strings
    (``[1, 2]``, ``{"a": 1}``, ``"hello"``, ``null`` — all readable JSON, all
    ``None`` here, all ``partial_state``). ⚠ This sentence said "in exactly two
    cases" until 2026-09-03; the third was missing even though the code's own
    comment in :meth:`wrap_cancelled` names wrong-shape JSON as a deliberate
    category. It is NOT ``None`` for a wrap that simply had no episodes — that freezes the string ``"[]"`` and reads
    back as ``[]``. ⚠ Do not branch ``if episode_ids is None`` and call it
    "no episodes": that treats the CORRUPT case as the benign one, which is
    the confusion ``partial_state`` exists to make loud. Branch on
    ``partial_state``, and use ``episode_ids`` only for the list itself.
    ``partial_state`` is True when some lifecycle keys were present but the set
    was incomplete or corrupt: the recovery case, worth saying out loud rather
    than reporting as "no wrap was in progress".
    """

    token: str | None
    started_at: str | None
    episode_ids: list[str] | None
    partial_state: bool


class WrapRevertReceipt(NamedTuple):
    """What a :meth:`Store.revert_wrap` call did, read inside its transaction.

    ``already_reverted`` is True when the wrap had been reverted before this
    call: nothing changed, ``revert_id`` is the earlier revert's, and
    ``episodes_reoffered`` is 0, so a caller that retries after a crash gets
    an answer and not an error. ``episodes_reoffered`` is the growth of the
    open compression window (what the next ``prepare_wrap`` is offered), so an
    episode recorded while the revert ran counts only if it was already in the
    window. ``identity_version`` is the generation-3 identity version the
    revert appended (the prior text carried forward), or ``None`` when it
    restored none.
    """

    wrap_id: int
    revert_id: int
    episodes_reoffered: int
    window_after: int
    last_wrap_id_after: int
    already_reverted: bool
    identity_version: int | None


class WrapRevertRefused(AnnealMemoryError):
    """Raised by :meth:`Store.revert_wrap` when it will not revert; nothing is
    changed. ``code`` is one of:

    - ``not_latest``: ``wrap_id`` is not the newest wrap. A wrap's episodes
      are stamped with its id, so undoing an earlier one would reopen episodes
      a later wrap has already compressed on top of.
    - ``unknown_wrap``: no such wrap, and none was reverted under that id.
    - ``wrap_open``: a wrap is in progress (or its lifecycle state is
      partial); cancel it first.
    - ``identity_moved``: the identity changed after the wrap (a section edit,
      a raw save): restoring the prior text would discard that change.
    - ``no_prior_identity``: the wrap's identity version is the store's first,
      so there is no earlier text to restore.
    - ``episodes_gone``: fewer episodes would be reopened than the wrap
      compressed (some were pruned or deleted since), so reverting would discard
      the only summary of them; ``allow_missing=True`` reverts anyway.
    - ``no_identity_version``: a generation-3 store holds no identity version
      for the wrap (it was recorded by a direct ``wrap_completed`` call or before
      the store migrated), so reverting it would leave its text in the identity
      while its episodes were compressed again.
    """

    def __init__(self, code: str, detail: str, *, wrap_id: int | None = None) -> None:
        self.code = code
        self.detail = detail
        self.wrap_id = wrap_id
        super().__init__(f"revert_wrap refused ({code}): {detail}")


class WrapInProgressError(AnnealMemoryError):
    """Raised when a new wrap is started while one is already in progress.

    The continuity consolidate is **single-writer by design** (the
    opposite of the spore store, which is many-writers-serialize-safe).
    Once :func:`~anneal_memory.prepare_wrap` marks a wrap in progress
    (``wrap_started_at`` + a frozen ``wrap_token`` + the episode-ID
    snapshot), starting a SECOND wrap would clobber that token and
    snapshot — the first wrap's compression text could then only be
    saved with a token the store no longer recognizes. Before this
    guard (0.4.2) the clobber succeeded silently and only the save-side
    compare-and-swap caught the mismatch, after the agent had already
    spent the compression.

    This refusal makes the single-writer invariant **structural** at the
    library layer, so every adapter inherits it — a harness entity
    that wires :func:`~anneal_memory.prepare_wrap` directly, the MCP
    ``prepare_wrap`` tool, the ``prepare-wrap`` CLI, a future agent. It
    would otherwise live only in a wrapper around the CLI, leaving every
    other caller unprotected.

    Subclasses :class:`AnnealMemoryError` directly — **not**
    :class:`StoreError`. It is a precondition/state refusal, not a store
    I/O or integrity failure, so an ``except StoreError`` handler (which
    means "a store operation failed") must NOT swallow it. Callers that
    want to treat "a wrap is already open" as a recoverable condition
    catch this class, or the :class:`AnnealMemoryError` base, explicitly.

    **Recovery:** finish the open wrap with
    :func:`~anneal_memory.validated_save_continuity`, or abandon it with
    :meth:`Store.wrap_cancelled`, then start a new wrap. Both have
    transport equivalents an out-of-process caller can reach — the
    ``save_continuity`` / ``wrap_cancel`` MCP tools and the
    ``save-continuity`` / ``wrap-cancel`` CLI subcommands — and the
    message this class raises names all three (``_WRAP_FINISH_PATHS``,
    ``_WRAP_CANCEL_PATHS`` above) for a plain wrap. For a wrap prepared under
    the consolidate gate or opened with a token its preparer holds (``held``),
    it says only whose the wrap is to end, and no recipe, as the cancel
    refusals of those wraps do; except that a gated wrap's refusal to the session
    that prepared it (the ``session_id`` the gate itself goes by) names the exact
    cancel of that wrap. For a wrap in partial state (``held="partial"``,
    whatever its kind) it names ``wrap-status`` and the partial-only clear, never
    the healthy wrap's recipe. A deliberate
    "discard the in-progress wrap and restart compression" path passes
    ``allow_restart=True`` to :meth:`Store.wrap_started` — though
    :meth:`Store.wrap_cancelled` followed by a fresh ``prepare_wrap``
    achieves the same thing with a cancel event in the audit trail.

    Carries ``started_at`` — the timestamp of the in-progress wrap, or
    ``None`` when the raiser had no timestamp to hand — for
    operator-facing messages. Pickle-safe via ``__reduce__``.
    """

    def __init__(self, started_at: str | None = None, held: str | None = None) -> None:
        self.started_at = started_at
        # "partial" (its state is partial, checked first), "gated" (prepared under
        # the consolidate gate) or "bound" (opened with a token its preparer holds)
        # when the raiser read it; None for a plain wrap, or when the raiser did not
        # know.
        self.held = held
        super().__init__(self._build_message(started_at, held))

    @staticmethod
    def _build_message(started_at: str | None, held: str | None = None) -> str:
        when = f" (started {started_at})" if started_at else ""
        if held == "partial":
            # Never the healthy wrap's recipe: a save of this wrap is refused, and its
            # token may be gone. wrap-status diagnoses it and prints the partial-only
            # recovery, which this names too.
            return (
                f"a wrap is already in progress{when}, but its state is PARTIAL — a "
                "crash or a hand edit left it half-written, and it cannot be saved. "
                "Nothing was changed. `anneal-memory --db <this store> wrap-status` "
                "(Python: `store.wrap_status_snapshot()`) "
                f"diagnoses it; to recover, {_WRAP_PARTIAL_CANCEL_PATHS}, then start "
                "a new wrap."
            )
        if held:
            # No recipe, as in WrapCancelGatedError and WrapCancelBoundError: the
            # reader may be the caller those bounds exist to stop (Diogenes
            # b368b17b15aa: the token-lookup recipe ended a gated wrap).
            how = (
                "was prepared under the consolidate gate"
                if held == "gated" else "was opened with a token its preparer holds"
            )
            return (
                f"a wrap is already in progress{when}. It {how}, so it is its "
                "preparer's to finish or cancel, or the operator's to end. Nothing "
                "was changed. Start a new wrap once it has ended."
            )
        return (
            f"a wrap is already in progress{when}. Either "
            f"{_WRAP_FINISH_PATHS}, or {_WRAP_CANCEL_PATHS}, "
            "before starting a new wrap. Without that token, "
            "`anneal-memory --db <this store> wrap-status` (Python: "
            "`store.wrap_status_snapshot()`) shows the wrap open when it "
            "runs, its token and its prepare id; another may have replaced this one, so check its start "
            "time before you cancel it. If it was prepared under the consolidate "
            "gate, or opened with a token its preparer holds, it is the preparer's "
            "or the operator's to end, and a plain cancel of it is refused."
        )

    @classmethod
    def _for_preparing_session(
        cls, started_at: str, session_id: str, cancel: str,
    ) -> "WrapInProgressError":
        """The refusal of a gated wrap to the session that prepared it. ``cancel``
        names that wrap by its token and prepare id, so it ends that wrap or none.
        The text does not offer the token for a save: a reply that outlived its
        prompt may answer another wrap's."""
        exc = cls(started_at=started_at, held="gated")
        exc.args = (
            f"a wrap is already in progress (started {started_at}). It was prepared "
            f"under the consolidate gate by this session ({session_id!r}). Nothing was "
            "changed. If its step is still being worked on, here or in another process "
            "of this session, let it finish and save. If that step was lost, cancel the "
            f"wrap with {cancel}, then prepare again: its episodes are offered again.",
        )
        return exc

    def __reduce__(self) -> tuple[Any, ...]:
        # Reconstruct via the positional args so ``.started_at`` and ``.held`` survive
        # a pickle round-trip; the state carries the text, which
        # ``_for_preparing_session`` replaces. No
        # module-level reconstructor needed (cf. ``_reconstruct_store_error``)
        # because this class has no subclasses whose identity would need
        # disambiguating — ``self.__class__`` is always WrapInProgressError.
        return (self.__class__, (self.started_at, self.held), {"args": self.args})


def _safe_unlink(path: Path) -> None:
    """Delete ``path`` if it exists, swallowing any OSError.

    Used by atomic-write cleanup paths. The cleanup MUST NOT raise:
    we're already in an exception-handler or a ``finally`` block
    where the real error is the reason we're cleaning up. A second
    failure from the unlink itself (permission denied, file already
    gone) must not mask the primary exception. Any unlink failure
    leaves a stale ``.tmp`` sidecar on disk, which is recoverable on
    next successful write via ``.replace()``.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _warn_after_commit(message: str, *, stacklevel: int = 2) -> None:
    """A ``UserWarning`` for a diagnostic raised after a commit or during an
    open: logged instead when a warnings filter turns it into an exception,
    so a landed write is never reported as failed and an open that has
    already migrated or reconciled does not fail (``continuity.py`` has the
    same helper for the wrap's warnings). ``stacklevel`` counts from the
    caller, as ``warnings.warn``'s does."""
    try:
        warnings.warn(message, UserWarning, stacklevel=stacklevel + 1)
    except Exception:
        try:
            _LOG.warning("%s", message)
        except Exception:
            pass


def _reconstruct_wrap_ownership_error(
    expected: str,
    actual: str | None,
    partial_state: bool,
    gated_session: str | None = None,
    session_id: str | None = None,
    force: bool = False,
    expect_partial: bool = False,
    bound: bool = False,
    prepare_id: str | None = None,
    actual_prepare_id: str | None = None,
) -> "WrapOwnershipError":
    """Module-level reconstructor for pickling :class:`WrapOwnershipError`.

    Needed because the constructor is keyword-only: the default
    ``Exception.__reduce__`` rebuilds via ``type(self)(*self.args)`` and dies
    with ``TypeError: takes 1 positional argument but 2 were given``. Found by
    codex at L3 — a public exception that cannot cross a process boundary
    breaks multiprocessing, RPC and any logging layer that serializes it, and
    it fails while HANDLING a refusal, which is the worst moment for it.
    """
    return WrapOwnershipError(
        expected=expected, actual=actual, partial_state=partial_state,
        gated_session=gated_session, session_id=session_id, force=force,
        expect_partial=expect_partial, bound=bound,
        prepare_id=prepare_id, actual_prepare_id=actual_prepare_id,
    )


class SaveAuthorityError(ValueError):
    """Raised by ``validated_save_continuity`` when the consolidate gate refuses a save: the
    caller is not authorized to commit this wrap, or the call omits a ``session_id`` or
    ``wrap_token`` the gate requires. Nothing is written and the wrap stays in progress.

    A ``ValueError`` subclass so callers that catch ``ValueError`` are unchanged; test with
    ``isinstance`` rather than matching the message text.
    """


class WrapWindowMovedError(AnnealMemoryError):
    """Raised by ``wrap_started(expect_last_wrap_id=...)`` when a wrap has
    completed since the caller read its compression window (spore-1233).

    The caller's episode snapshot and continuity were read before that wrap
    committed, so a wrap opened on them would compress episodes already
    compressed and, at save, replace the newer continuity. Nothing is written;
    :func:`~anneal_memory.prepare_wrap` turns it into a "retry" result.
    """

    def __init__(self, expected: int, actual: int) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"wrap_started: a wrap completed since this window was read "
            f"(last wrap {expected} when read, {actual} now). Re-run prepare_wrap."
        )

    def __reduce__(self) -> tuple:
        # Two-argument __init__, so the default reduce (which passes self.args, the
        # one message) cannot rebuild it.
        return (type(self), (self.expected, self.actual))


class _WrapEpisodesMovedError(AnnealMemoryError):
    """A row read for the prompt disappeared or was replaced before wrap start."""


class WrapContinuityMovedError(AnnealMemoryError):
    """Raised by ``wrap_started(expect_continuity_sha256=...)`` when the
    continuity file changed between ``prepare_wrap``'s read and the wrap's start
    (a save landed in between). Nothing is written;
    :func:`~anneal_memory.prepare_wrap` turns it into a "retry" result."""

    def __init__(
        self,
        message: str = (
            "wrap_started: the continuity file changed since prepare_wrap read it. "
            "Re-run prepare_wrap."
        ),
    ) -> None:
        super().__init__(message)


class WrapOwnershipError(AnnealMemoryError):
    """Raised when ``wrap_cancelled(expect_token=...)`` is called and the store's
    current wrap token is not the one the caller claims to own.

    **The ownership half of the single-writer invariant.**
    :class:`WrapInProgressError` stops a second wrap CLOBBERING the first;
    this stops a second session CANCELLING it. Reported by a user
    2026-08-04 (A3) and deliberately not shipped in 0.9.8, whose letter said
    so rather than letting him assume it had landed: the lock recorded only
    ``started_at`` — no owner, no PID, no expiry — so ``wrap_cancel`` could not
    refuse on the grounds that the wrap belonged to somebody else.

    ⚡ **It is a REAL compare-and-swap, and it could not have been before
    2026-09-03.** The compare and the clear run inside
    :meth:`Store.wrap_cancelled`'s ``BEGIN IMMEDIATE``, so no peer connection
    can replace the token between them. Until that statement landed, the
    metadata reads ran in autocommit and a check-then-clear here would have
    been a read-compare-write with a live window — i.e. a guard carrying the
    exact defect it was written to close.

    ⛔ **A LOCK CANNOT ESTABLISH OWNERSHIP, WHICH IS WHY THIS EXISTS.** Write-lock
    contention proves only that SOMETHING is writing — an unrelated ``record``,
    a prune, a schema init on a fresh open, or an abandoned transaction holds it
    identically while an old wrap stays stranded (codex, L3, 2026-09-03). Only
    persisted per-wrap identity can answer "is this mine", and the token minted
    by :func:`~anneal_memory.prepare_wrap` is that identity.

    **Omitting ``expect_token`` is the override** for an ungated wrap: an unproven
    cancel is a cancel with no claim. A wrap prepared under the consolidate gate
    also needs the preparing ``session_id`` or an explicit ``force`` (see
    :class:`WrapCancelGatedError`), and a wrap opened with a caller-supplied token
    needs ``force`` (see :class:`WrapCancelBoundError`; ``bound`` is then True).

    ⛔ **THE STATE IS THREE-WAY AND THE THIRD ONE IS LOAD-BEARING:**

    * ``actual`` is a token — a healthy, different wrap: another session's, or
      one prepared since the caller's token was issued. Cancelling it destroys
      its compression. Back off.
    * ``actual is None`` and ``partial_state`` False — the store is IDLE. The
      caller's own wrap already completed or was cancelled. Retry-safe; there
      is nothing to do.
    * ``partial_state`` True — CORRUPT/PARTIAL state: lifecycle keys are set but
      not coherently (``wrap_started_at`` present with an empty ``wrap_token``,
      say, after a crash or a hand edit). ``actual`` is ``None`` when no token
      survived and the surviving token otherwise. The way out is
      ``expect_partial=True``, which clears only while the state is still
      partial; a plain cancel would also end a healthy wrap a peer started
      after clearing it.
    * ``actual == expected`` with ``prepare_id`` set — the caller named the token
      and the prepare id (4.2.0), and the open wrap has that token but another
      prepare id, or none (``actual_prepare_id``). If the pair came from one
      ``prepare_wrap``, the caller's wrap was ended and another prepared under the same
      token (a process before 4.0.7 can do that): cancelling it destroys that wrap's
      compression, so back off. Otherwise the id given is a wrong one.
    * ``expect_partial`` True — the caller asked for ``expect_partial=True`` and
      the store is no longer partial: ``actual`` is the healthy wrap now in
      progress, or ``None`` when idle. Test the attribute, never ``expected``:
      a caller's token can be any string (L3 r4 codex, 1003+16, run).

    ⚠ The first cut collapsed the last two into ``actual is None`` and told the
    operator NO WRAP IS IN PROGRESS while ``wrap_started_at`` survived the
    rollback — so the next ``prepare_wrap`` failed with
    :class:`WrapInProgressError` and the store looked permanently stuck. That is
    the original three-day lockout, reachable through the guard written to
    prevent it. Both L3 seats caught it (glm HIGH, codex MED).
    """

    def __init__(
        self,
        *,
        expected: str,
        actual: str | None,
        partial_state: bool = False,
        gated_session: str | None = None,
        session_id: str | None = None,
        force: bool = False,
        expect_partial: bool = False,
        bound: bool = False,
        prepare_id: str | None = None,
        actual_prepare_id: str | None = None,
    ) -> None:
        self.expected = expected
        self.actual = actual
        self.partial_state = partial_state
        # The session that prepared ``actual`` under the consolidate gate, read
        # under the same lock as the compare; None when ``actual`` is ungated.
        # ``session_id`` is the caller's. A tokenless cancel of a gated wrap by
        # anyone but that session raises WrapCancelGatedError, so the override
        # below is offered to the preparing session only, with its session id.
        # ``gated_session`` names the session a cancel would need; that is no new
        # exposure (WrapCancelGatedError and wrap-status carry it): the bound is
        # anti-reflex, not anti-adversary, and only the TEXT withholds the recipe.
        self.gated_session = gated_session
        self.session_id = session_id
        # The caller passed force=True, which is ignored when expect_token is given.
        self.force = force
        # Set only by the expect_partial=True refusal. ``expected`` cannot carry
        # this: a token is caller-chosen and could equal any marker string.
        self.expect_partial = expect_partial
        # ``actual`` was opened with a caller-supplied token (prepare_wrap's
        # ``wrap_token``), so a tokenless cancel of it raises WrapCancelBoundError
        # and no override is offered in the text.
        self.bound = bound
        # The prepare id the caller named (None when it named none), and the open
        # wrap's, read under the same lock as the compare (None: idle, or the open
        # wrap has none, as one prepared before 4.2.0 or without prepare_wrap).
        self.prepare_id = prepare_id
        self.actual_prepare_id = actual_prepare_id
        # The cancel the refusals below offer for the open wrap: by its token and, when
        # it has one, its prepare id. Only the id tells it from a wrap prepared again
        # under the same token.
        own = f", session_id={session_id!r}" if gated_session and gated_session == session_id else ""
        if actual_prepare_id:
            recipe = (f"wrap_cancelled(expect_token={actual!r}, prepare_id={actual_prepare_id!r}"
                      f"{own}), which refuses if yet another wrap has replaced it, one "
                      f"prepared again under the same token included")
        else:
            recipe = (f"wrap_cancelled(expect_token={actual!r}{own}), which refuses if a wrap "
                      f"with another token has replaced it (this wrap has no prepare id: a "
                      f"process before 4.2.0 prepared it, or it was opened without "
                      f"prepare_wrap, so a wrap prepared again under its token is not told "
                      f"apart)")
        if expect_partial:
            now = f"wrap {actual!r} is in progress" if actual else "it is idle"
            super().__init__(
                f"wrap_cancelled(expect_partial=True): the store no longer holds "
                f"partial wrap state ({now}). Nothing was changed."
            )
        elif partial_state:
            # Whether or not a token survived: a token may be one the transports
            # cannot accept, and a token CAS cannot see a replacement that reused
            # it (L3 r3, run), so the recovery is the partial-only clear.
            super().__init__(
                f"wrap_cancelled: caller claims wrap {expected!r}, but the store "
                f"holds PARTIAL wrap state (a crash or a manual edit); it cannot "
                f"be saved. Nothing was changed — call with expect_partial=True "
                f"to clear it; that refuses if a healthy wrap has replaced it."
            )
        elif actual is None:
            super().__init__(
                f"wrap_cancelled: caller claims wrap {expected!r} but NO wrap is "
                f"in progress — it already completed or was cancelled. Nothing "
                f"was changed. Treat this as already done: a cancel without "
                f"expect_token can end a wrap opened since."
            )
        elif prepare_id is not None and actual == expected:
            # The token matched; the prepare id did not: the wrap the caller prepared is
            # gone and the open one is another caller's, or the id given is a wrong one.
            has = (f"prepare id {actual_prepare_id!r}" if actual_prepare_id else
                   "no prepare id")
            then = (
                "" if gated_session and gated_session != session_id else
                f" Check `wrap_status_snapshot()` for its start time and prepare id; if it "
                f"really is abandoned, call {recipe}."
            )
            super().__init__(
                f"wrap_cancelled: caller claims wrap {expected!r} with prepare id "
                f"{prepare_id!r}, but the wrap open under that token has {has}. Nothing was "
                f"changed. If the token and the id came from one prepare_wrap, the wrap you "
                f"prepared was ended and another was prepared under the same token: treat "
                f"your cancel as already done, since cancelling the open wrap would destroy "
                f"its compression. If not, cancel again with the id that prepare_wrap "
                f"returned.{then}"
            )
        elif bound:
            # No recipe, as for a gated wrap: only the holder of the token, or the
            # operator with force, may end it.
            ignored = " force is ignored while expect_token is given." if force else ""
            super().__init__(
                f"wrap_cancelled: caller claims wrap {expected!r} but the store "
                f"holds {actual!r}, opened with a token its preparer holds. "
                f"Cancelling it discards that caller's compression, which is the "
                f"operator's decision.{ignored} Nothing was changed. Check "
                f"`wrap_status_snapshot()` for its start time."
            )
        elif gated_session and gated_session != session_id and force:
            super().__init__(
                f"wrap_cancelled: caller claims wrap {expected!r} but the store "
                f"holds {actual!r}, prepared under the consolidate gate by another "
                f"session. force is ignored while expect_token is given, so "
                f"nothing was changed."
            )
        elif gated_session and gated_session != session_id:
            # No recipe, as in WrapCancelGatedError: the reader of this refusal is
            # the caller the gate exists to stop. The status pointer is not one.
            super().__init__(
                f"wrap_cancelled: caller claims wrap {expected!r} but the store "
                f"holds {actual!r}, prepared under the consolidate gate by another "
                f"session. Cancelling it discards that session's compression, "
                f"which is the operator's decision. Nothing was changed. Check "
                f"`wrap_status_snapshot()` for its start time."
            )
        elif gated_session:
            super().__init__(
                f"wrap_cancelled: caller claims wrap {expected!r} but the store "
                f"holds {actual!r}, prepared under the caller's own session "
                f"{session_id!r}; the token given does not match it. Nothing was changed. Check "
                f"`wrap_status_snapshot()` for its start time; to end it, call "
                f"{recipe}. Do not call without expect_token: that can end a wrap "
                f"that replaced the one you checked."
            )
        else:
            super().__init__(
                f"wrap_cancelled: caller claims wrap {expected!r} but the store "
                f"holds {actual!r}; the token given does not match it, and it may "
                f"be another session's wrap, or one prepared since your token was "
                f"issued; cancelling it would "
                f"destroy its compression. Nothing was "
                f"changed. Check `wrap_status_snapshot()` for its start time; if "
                f"it really is abandoned, call {recipe}. Do not call "
                f"without expect_token: that can end a wrap that replaced the "
                f"one you checked."
            )

    def __reduce__(self) -> tuple:
        # Keyword-only __init__, so route through the module-level
        # reconstructor rather than the default type(self)(*self.args).
        return (
            _reconstruct_wrap_ownership_error,
            (
                self.expected,
                self.actual,
                self.partial_state,
                self.gated_session,
                self.session_id,
                self.force,
                self.expect_partial,
                self.bound,
                self.prepare_id,
                self.actual_prepare_id,
            ),
        )


class WrapCancelGatedError(AnnealMemoryError):
    """Raised by ``wrap_cancelled()`` without ``expect_token`` when the wrap in
    progress was prepared under the consolidate gate by a session other than the
    caller's ``session_id`` and ``force`` is not set. Nothing is changed.

    A gated wrap belongs to the session that prepared it; ``validated_save_continuity``
    already refuses to commit it for anyone else. Before this bound a cancel that
    named no token ended it anyway, so any session could discard the baton
    holder's compression by reflex (spore-699). Passing the wrap's token, the
    preparing ``session_id``, or ``force`` each lets the cancel through.

    ⚠ This is an ANTI-REFLEX bound, not an anti-adversary one. ``session_id`` is
    asserted by the caller and never verified, and the token is readable by
    anyone who can run ``wrap-status`` / ``wrap-token-current``. It stops a
    cancel made without thinking about whose wrap it is; it does not stop a
    caller set on ending the wrap. The refusal texts carry no recipe for the same
    reason. Partial (corrupt) lifecycle state is never gated: it has no valid
    wrap to protect, and clearing it is the recovery. ``wrap_started(
    allow_restart=True)`` is a separate explicit discard and is not gated here.
    """

    def __init__(self, *, gated_session: str, session_id: str | None) -> None:
        self.gated_session = gated_session
        self.session_id = session_id
        caller = f"session {session_id!r}" if session_id else "a caller that named no session"
        super().__init__(
            f"wrap_cancelled: the wrap in progress was prepared under the consolidate "
            f"gate by another session, and {caller} has no claim to it. Cancelling it "
            f"discards that session's compression, which is the operator's decision. "
            f"Nothing was changed."
        )

    def __reduce__(self) -> tuple:
        return (_reconstruct_wrap_cancel_gated_error, (self.gated_session, self.session_id))


def _reconstruct_wrap_cancel_gated_error(
    gated_session: str, session_id: str | None
) -> "WrapCancelGatedError":
    """Pickle reconstructor for :class:`WrapCancelGatedError` (keyword-only init)."""
    return WrapCancelGatedError(gated_session=gated_session, session_id=session_id)


class WrapCancelBoundError(AnnealMemoryError):
    """Raised by ``wrap_cancelled()`` without ``expect_token`` (and without
    ``force=True``) when the wrap in progress was opened with a caller-supplied
    token (``prepare_wrap(wrap_token=...)``). Nothing is changed.

    A caller that supplies its own token holds the wrap's identity before the wrap
    exists, so every cancel it makes can be a compare-and-swap on that token, even
    one made while ``prepare_wrap`` has not yet returned. This error closes the
    other side: a cancel that names no token cannot end such a wrap, whatever
    ``session_id`` it passes, because a tokenless cancel cannot tell that wrap from
    a peer's. ``force=True`` still clears it (the holder is gone).

    ⚠ Anti-reflex, like :class:`WrapCancelGatedError`: the token is readable by
    anyone who can run ``wrap-status``, and ``force`` is open to any caller. The
    refusal texts carry no recipe.

    ⚠ The bound is on ``wrap_cancelled`` only. ``wrap_completed`` without its
    token, ``wrap_started(allow_restart=True)``, a binary older than the bound
    (which does not know the key), and a cancel of a bound wrap whose lifecycle
    state is partial (no valid wrap left to protect) all end it as before.
    """

    def __init__(self, *, session_id: str | None = None) -> None:
        self.session_id = session_id
        super().__init__(
            "wrap_cancelled: the wrap in progress was opened with a token its "
            "preparer holds, and a cancel that names no token cannot end it. "
            "Cancelling it discards that caller's compression, which is the "
            "operator's decision. Nothing was changed."
        )

    def __reduce__(self) -> tuple:
        return (_reconstruct_wrap_cancel_bound_error, (self.session_id,))


def _reconstruct_wrap_cancel_bound_error(session_id: str | None) -> "WrapCancelBoundError":
    """Pickle reconstructor for :class:`WrapCancelBoundError` (keyword-only init)."""
    return WrapCancelBoundError(session_id=session_id)


# Version names of the rules that read an episode's class. The effective trust
# read stays on the corroborative rule; origin is the conservative one. Changing
# either is a new name, not an edit of the old one.
TRUST_RULE_CORROBORATIVE = "trust-corroborative-v1"
ORIGIN_RULE_CONSERVATIVE = "origin-conservative-v1"
# The same rule, applied once per store (at its first open by a build with the
# backfill) to an episode that predates origin storage. Named apart because the
# inputs differ: it was
# computed from the trust and sources as they stood at the migration, with no
# runtime context (none existed when the episode was written), so a reader can
# tell it from an origin fixed at write time.
ORIGIN_RULE_BACKFILL = "origin-conservative-v1-backfill"
# Same conservative computation after the JSON trust cap, but with a claim
# the file cannot vouch for. Keep that distinction for wrap and re-export
# only. This names a rule, never a trust or origin class.
_ORIGIN_RULE_OPERATOR_CLAIM = "origin-conservative-v1-import-operator-claim"


def _corroborative_trust(own: str, source_levels: Iterable[str]) -> str:
    """CAP-08 D3's one rule (``trust-corroborative-v1``): an episode's class is
    the lower of its own and the highest class among its sources (no sources: its
    own): how well it is supported, not where it came from (that is origin,
    :data:`ORIGIN_RULE_CONSERVATIVE`). :meth:`Store.effective_trust_map` applies
    it to a fixed point; ``record`` applies it to an episode not yet inserted."""
    levels = list(source_levels)
    if not levels:
        return own
    return min(own, max(levels, key=trust_rank), key=trust_rank)


# The name this rule had before the three axes were named apart; kept for callers
# that imported it, until a later MAJOR release.
_derived_trust = _corroborative_trust


def _lowest_class(levels: Iterable[str]) -> str | None:
    """The lowest trust class among ``levels``, or None when there are none."""
    got = list(levels)
    return min(got, key=trust_rank) if got else None


class ReplacedMatches(NamedTuple):
    """What :meth:`Store.replaced_matches` found: the old episodes (``superseded_by`` set,
    grouped by replacement, most current replacement first) and what its caps left out."""
    episodes: list[Episode]
    more_heads: int  # servable replacements beyond ``max_heads``
    more_olds: int  # matches under the shown replacements beyond ``max_olds`` each
    # The shown replacements themselves, read in the same snapshot as ``episodes``
    # (a later ``get`` could find one deleted and render nothing, uncapped).
    heads: dict[str, Episode]
    # Effective trust of the shown heads and matches that is not ``agent``, read in
    # the same snapshot, so a relayed head is labelled as one (L3 r1 1009+22).
    trust: dict[str, str]


class OriginKeyConflict(AnnealMemoryError, ValueError):
    """Raised by ``record(origin_key=...)`` when the key is stored on an episode
    whose ``content``, ``type`` or ``source`` differ from the call's. A key names
    one payload, as an idempotency key does: a retry returns the stored episode,
    a different payload is refused. Nothing was written."""


class IdempotencyConflictError(StoreError):
    """Raised when an ``idempotency_key`` is reused with a different request:
    its stored request hash (:func:`_idempotency_request_hash`, over the
    operation, principal, store and every outcome-changing argument) differs
    from the call's. The key named one request; this call is another. Nothing
    was written by this call, and the first request's effect stands.

    ``reason`` is ``"request_mismatch"`` for that case; ``"wrap_closed"``
    when a keyed ``prepare_wrap`` is retried after the wrap it opened was
    saved or cancelled: the key's result was that wrap, which no longer
    exists, so no package is returned; ``"sources_moved"`` when a keyed
    ``prepare_wrap`` retry would rebuild a package other than the one the
    first call returned; ``"effect_erased"`` when a keyed ``record`` retry
    finds its episode deleted, or another episode under the same id. Every
    replay fails closed: never a result other than the first call's."""

    def __init__(
        self, message: str, *, operation: StoreOperation, path: str | None = None,
        cause_type_name: str | None = None, reason: str = "request_mismatch",
    ) -> None:
        super().__init__(message, operation=operation, path=path,
                         cause_type_name=cause_type_name)
        self.reason = reason

    def __reduce__(self) -> tuple:
        return (*super().__reduce__()[:2], {"reason": self.reason})


LeaseFenceReason = Literal[
    "held_by_other", "no_lease", "token_mismatch", "expired", "version_moved",
    "lease_held",
]


class LeaseFencedError(AnnealMemoryError):
    """Raised when the consolidation lease does not admit the caller.

    From :meth:`Store.lease_acquire` while an unexpired lease exists; from
    :meth:`Store.lease_renew` when the token is not the live lease's; from
    ``prepare_wrap(lease_token=...)`` when the token holds no unexpired lease,
    and from ``prepare_wrap`` without one while an unexpired lease exists;
    from ``validated_save_continuity`` when the fence predicate fails; and from
    every identity commit (``save_continuity``, ``save_meta``, a wrap's
    save) on a store where an unexpired lease
    exists and the caller does not present its token; and from
    ``wrap_cancelled`` of a leased wrap under a live lease without a
    token that owns it. Nothing was written.

    ``reason`` says which: ``held_by_other`` (another tenure holds the lease),
    ``no_lease`` (no lease row, or none for the presented token),
    ``token_mismatch`` (the token presented is not the one the wrap was
    prepared under or the live lease's, or a leased wrap's save presented
    none, or the wrap's lease record is unreadable), ``expired`` (the tenure the token names has lapsed or was
    released), ``version_moved`` (another identity version was written since
    the prepare), ``lease_held`` (an unexpired lease exists and the commit
    presented no token). ``holder``, ``epoch`` and ``expires_at`` describe the
    lease row when one was read, else ``None``."""

    def __init__(
        self, message: str, *, reason: LeaseFenceReason,
        holder: str | None = None, epoch: int | None = None,
        expires_at: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason: LeaseFenceReason = reason
        self.holder = holder
        self.epoch = epoch
        self.expires_at = expires_at

    def __reduce__(self) -> tuple:
        return (_reconstruct_lease_fenced, (
            type(self), str(self), self.reason, self.holder, self.epoch, self.expires_at))


def _reconstruct_lease_fenced(
    cls: "type[LeaseFencedError]", message: str, reason: LeaseFenceReason,
    holder: str | None, epoch: int | None, expires_at: str | None,
) -> LeaseFencedError:
    """Pickle reconstructor for :class:`LeaseFencedError` (keyword-only fields)."""
    return cls(message, reason=reason, holder=holder, epoch=epoch, expires_at=expires_at)


# Lock order, one for every writer (integration L3 I2): the continuity flock
# (``<stem>.continuity.md.lock``, :func:`continuity_lock`), then the baton lock
# (``<stem>.continuity.md.baton.lock``, ``sessions._baton_lock``), then the SQLite
# write lock (``BEGIN IMMEDIATE``). A writer takes only the locks it needs, but
# never one earlier in this order while it holds a later one.


def _lease_token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _conn_has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


def _conn_latest_identity_version(conn: sqlite3.Connection) -> int | None:
    """The latest ``identity_versions`` version on ``conn``; ``None`` when
    there is none or the table is absent (a generation-2 store)."""
    if not _conn_has_table(conn, "identity_versions"):
        return None
    version = conn.execute("SELECT MAX(version) FROM identity_versions").fetchone()[0]
    return None if version is None else int(version)


def _conn_lease_row(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """The consolidation lease row on ``conn`` as a dict (``holder``,
    ``epoch``, ``token_hash``, ``expires_at``, ``latest_version``), whatever
    the connection's row factory; ``None`` with no row or no lease table."""
    if not _conn_has_table(conn, "consolidation_lease"):
        return None
    row = conn.execute(
        "SELECT holder, epoch, token_hash, expires_at FROM consolidation_lease "
        "WHERE id = 1").fetchone()
    if row is None:
        return None
    return {"holder": row[0], "epoch": row[1], "token_hash": row[2],
            "expires_at": row[3], "latest_version": _conn_latest_identity_version(conn)}


def _conn_lease_live(conn: sqlite3.Connection) -> bool:
    """Whether an unexpired consolidation lease exists on ``conn``."""
    row = _conn_lease_row(conn)
    return row is not None and row["expires_at"] > _now_utc()


def _lease_fenced_error(
    row: Any, reason: LeaseFenceReason, what: str,
) -> LeaseFencedError:
    why = {
        "held_by_other": "another tenure holds the consolidation lease",
        "no_lease": "no consolidation lease exists for the token presented",
        "token_mismatch": "the lease token presented is not the one this write "
                          "needs (none was presented, or another one)",
        "expired": "the lease tenure the token names has expired or was released",
        "version_moved": "another identity version was written since the prepare",
        "lease_held": "an unexpired consolidation lease exists and no lease token "
                      "was presented",
    }[reason]
    return LeaseFencedError(
        f"{what}: {why} (reason={reason}). Nothing was written.",
        reason=reason,
        holder=None if row is None else row["holder"],
        epoch=None if row is None else int(row["epoch"]),
        expires_at=None if row is None or not row["expires_at"] else row["expires_at"],
    )


def _lease_gate(
    conn: sqlite3.Connection, what: str, lease_token: str | None,
    prepared: dict[str, Any] | None,
) -> None:
    """THE lease fence (design B3, r1 T1/T2; integration L3 I1), one
    function on a connection: every identity commit and the save of a wrap run
    it inside their write transaction (the write lock is
    held from ``BEGIN IMMEDIATE``, so no acquire, itself a write, can move the
    lease before the commit; a lease that lapses by the clock in that window
    lapses with no one able to take it over). The writer presents the token;
    the store compares it.

    Two mechanisms, never conflated. Ownership (fencing tokens): with
    ``prepared`` holding a ``token_hash`` (the wrap was prepared under a
    lease), admitted only when the token presented hashes to it and the lease
    row still holds that hash and epoch, unexpired; a leased wrap's save that
    presents no token is refused, never defaulted. Otherwise, with an
    unexpired lease the token presented must be its own (none:
    ``lease_held``); with none, a write that presents no token passes as it
    always has, and one that presents a token is refused (it asserts a tenure
    it does not hold). Optimistic concurrency (B3 L3 r1 U1, integration L3
    I1): any ``prepared`` record, leased or not, carries the identity version
    the wrap was prepared on; the save is refused (``version_moved``) when it
    moved. A ``crystal_hash`` in a record a 3.x wrap left is ignored. Raises
    :class:`LeaseFencedError`."""
    row = _conn_lease_row(conn)
    now = _now_utc()
    live = row is not None and row["expires_at"] > now
    presented = None if lease_token is None else _lease_token_digest(lease_token)
    reason: LeaseFenceReason | None = None
    if prepared is not None and prepared.get("token_hash") is not None:
        if presented is None or presented != prepared.get("token_hash"):
            reason = "token_mismatch"
        elif row is None:
            reason = "no_lease"
        elif row["token_hash"] != presented or int(row["epoch"]) != prepared.get("epoch"):
            reason = "held_by_other" if live else "expired"
        elif not live:
            reason = "expired"
    elif presented is None:
        if live:
            reason = "lease_held"
    elif live and row is not None and row["token_hash"] == presented:
        pass
    elif row is None:
        reason = "no_lease"
    elif row["token_hash"] == presented:
        reason = "expired"
    elif live:
        reason = "token_mismatch"
    else:
        reason = "no_lease"
    if (reason is None and prepared is not None
            and _conn_latest_identity_version(conn) != prepared.get("identity_version")):
        reason = "version_moved"
    if reason is not None:
        raise _lease_fenced_error(row, reason, what)


@dataclasses.dataclass(frozen=True)
class LeaseGrant:
    """What :meth:`Store.lease_acquire` and :meth:`Store.lease_renew` return.

    ``token`` is the fencing token: minted fresh by every acquire
    (``secrets.token_hex(16)``), kept by a renew, and presented by the holder
    on every write it makes under the lease (``lease_token=``). The store keeps
    only its sha256, so the token exists only in this grant; it is left out
    of the repr. ``holder`` is a human-readable name and is never checked;
    ``epoch`` moves on every acquire and every release, and never repeats.
    ``expires_at`` is the lease's end in UTC (``%Y-%m-%dT%H:%M:%S.%fZ``)."""

    holder: str
    epoch: int
    token: str = dataclasses.field(repr=False)
    expires_at: str


class SupersessionError(AnnealMemoryError, ValueError):
    """Raised when a supersession link fails validation. Nothing was written:
    not the link, and on ``record(supersedes=...)`` not the episode either.

    A link is validated like a citation: the superseded episode exists, is not
    the new episode, is not newer than it, does not already supersede it, and
    the two texts overlap enough (:data:`SUPERSEDE_MIN_OVERLAP_RATIO` of the
    shorter one's meaningful words; the derivation is beside the constant). The
    rule is lexical, so a real update worded with almost nothing in common with
    the old fact is refused; record it without the link, or reword it.

    ⚠ The floor rejects unrelated episodes, not related ones: two episodes about
    the same subject clear it whether or not one replaces the other, and short
    episodes sharing boilerplate clear it too. The decision is the writer's
    explicit link; a wrong link hides a still-valid episode from default recall
    until :meth:`Store.unsupersede` removes it.
    """


class ContinuityLockUnavailable(AnnealMemoryError):
    """Raised by :func:`continuity_lock` / :meth:`Store.continuity_lock` with
    ``require=True`` when an exclusive cross-process lock cannot be acquired — a
    non-POSIX platform (no ``fcntl``) or a lock-less POSIX filesystem (``flock``
    raises ``ENOLCK`` / ``EOPNOTSUPP``, e.g. some NFS configs).

    The default (``require=False``) degrades to a no-op on those platforms and the
    context manager yields ``False`` (lock NOT held) — anneal's own consolidate
    relies on this so a post-DB-commit acquire can't brick every wrap on such a
    filesystem. A caller with no other serialization net — e.g. a governed
    external editor doing read→modify→``os.replace`` with no 2PC / recovery oracle
    of its own — passes ``require=True`` and FAILS
    CLOSED on this rather than risk a silent lost update. [spore-091 #2]"""


# The continuity lock files each thread holds: a second acquire by the holder raises
# instead of waiting on itself forever (flock is per open file, so it would).
_continuity_locks_held = threading.local()


def _continuity_lock_held(continuity_path: str | os.PathLike[str]) -> bool:
    """Whether this thread holds :func:`continuity_lock` for ``continuity_path``."""
    cp = Path(continuity_path).resolve()
    return cp.with_name(cp.name + ".lock") in getattr(_continuity_locks_held, "paths", ())


@contextmanager
def continuity_lock(
    continuity_path: str | os.PathLike[str], *, require: bool = False
) -> Iterator[bool]:
    """Hold the exclusive cross-process advisory lock anneal's continuity writers
    take. **THE cross-process coordination primitive (AM-CONTLOCK).**

    Since schema generation 3 the identity lives in the database
    (``identity_versions``); the continuity file and its meta sidecar are
    projections of its latest row. Every anneal writer (:meth:`Store.save_continuity`,
    :meth:`Store.save_meta`, :func:`validated_save_continuity`, the projection on
    open) takes this lock around the file's atomic ``os.replace``, so two writers
    in different processes do not interleave their files. The database commit is
    not always inside it (the save calls commit, then take the lock to project),
    so under this lock the file may be a version behind the database.

    **For an external editor:** change the identity through
    :meth:`Store.save_continuity` (or :func:`validated_save_continuity`), which
    takes this lock itself; never call it while holding the lock. Do not write
    the continuity file directly, under the lock or not: the database does not
    know that text, and once it holds a version of its own the next open or save
    sets the file aside as ``<name>.diverged-<UTC stamp>`` and projects the
    database's text over it (before that first version, the file is adopted).
    Hold this lock only to read the file and its sidecar as one consistent pair,
    and write nothing under it.

    The lock file is **exactly the continuity file path + ``.lock``**
    (``memory.continuity.md`` -> ``memory.continuity.md.lock``), a separate
    sidecar: the continuity file itself is never locked, so a reader is never
    blocked. It does NOT span ``prepare_wrap`` -> ``validated_save_continuity``
    (two calls with an agent composing in between): that window is owned by the
    wrap token and the consolidation lease, not this lock.

    It is an exclusive advisory ``flock`` on the sidecar, released when the fd
    closes or the process dies, so a crashed holder can never strand it.

    **NOT reentrant.** ``flock`` is per open file, so a second acquire on a
    fresh fd would wait for the first forever. A second acquire of the same lock
    by the thread that holds it raises :class:`StoreError` at once instead
    (``save_continuity`` inside ``with store.continuity_lock():`` is that case).
    Another thread or process still waits for the holder to release it. Where the
    lock is a no-op (below) nothing is held, and nothing is refused.

    Platform: ``fcntl`` is POSIX-only and reliable on a LOCAL filesystem. The
    lock degrades to a **no-op** in TWO cases: a non-POSIX platform (``fcntl``
    import fails) and a lock-LESS POSIX filesystem where ``flock`` raises
    ``ENOLCK`` / ``EOPNOTSUPP`` (some NFS configs). The write still succeeds and
    atomic ``os.replace`` still protects a single writer; only cross-process
    serialization is unavailable. (``validated_save_continuity`` takes this lock
    AFTER its DB commit, so a propagating ``flock`` error would leave every wrap
    in committed-DB / unrenamed-file recovery on such a filesystem.) Any other
    ``OSError`` from ``flock`` is a real fault and propagates.

    Mutual exclusion keys on the lock file's INODE, and the sidecar is derived
    from the continuity path's **resolved** identity (``Path(...).resolve()``),
    so two processes that spell the same file differently (a symlinked
    directory, a relative path) land on the same ``.lock`` inode. [spore-091 #1]
    Acquiring also creates the lock file's parent directory if absent.

    **Return value / ``require``.** Yields ``True`` when the exclusive lock is
    held, ``False`` when it degraded to a no-op and ``require`` was not set.
    With ``require=True`` a degradation raises :class:`ContinuityLockUnavailable`
    instead, for a caller that must fail CLOSED rather than proceed
    unserialized. anneal's own writers keep ``require=False`` (best-effort,
    post-DB-commit).
    """
    # Canonicalize FIRST: resolve(strict=False) follows directory symlinks but
    # keeps a not-yet-existing continuity leaf (first wrap), so the sidecar is the
    # file's resolved identity + ".lock" regardless of how the caller spelled it.
    cp = Path(continuity_path).resolve()
    lock_path = cp.with_name(cp.name + ".lock")
    # The lock fd goes INSIDE the try so a flock failure can't leak it: the
    # finally's None-guard covers "os.open failed (fd still None)" and any
    # re-raised "flock failed (fd open)".
    held = _continuity_locks_held.__dict__.setdefault("paths", set())
    if lock_path in held:  # see _continuity_lock_held
        raise StoreError(
            f"continuity lock {lock_path} is already held by this thread; it is not "
            "reentrant (waiting would never end). Call save_continuity/save_meta "
            "outside `with continuity_lock(...)`.",
            operation="continuity_lock", path=str(cp))
    os.makedirs(lock_path.parent, exist_ok=True)
    lock_fd: int | None = None
    acquired = False
    try:
        if fcntl is not None:
            lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                acquired = True
            except OSError as exc:
                # Lock-less POSIX FS (ENOLCK/EOPNOTSUPP): close the fd and (unless
                # require) degrade to a no-op, proceeding UNLOCKED — exactly as the
                # no-op contract promises (so a post-commit acquire can't brick
                # every wrap). A non-lock-unavailable OSError (e.g. EBADF) is a
                # real bug → re-raise.
                if exc.errno not in _LOCK_UNAVAILABLE_ERRNOS:
                    raise
                os.close(lock_fd)
                lock_fd = None
        # fcntl is None (non-POSIX) leaves acquired False with no fd held.
        if not acquired and require:
            raise ContinuityLockUnavailable(
                f"exclusive cross-process continuity lock unavailable for {cp} "
                "(lock-less filesystem or non-POSIX platform) and require=True — "
                "refusing to proceed without serialization"
            )
        # Only a lock really held: where it is a no-op a second acquire never
        # waited, so it is not refused.
        if acquired:
            held.add(lock_path)
        yield acquired
    finally:
        if acquired:
            held.discard(lock_path)
        if lock_fd is not None:
            os.close(lock_fd)


@contextmanager
def _continuity_lock_nowait(continuity_path: str | os.PathLike[str]) -> Iterator[bool]:
    """:func:`continuity_lock`'s lock file, taken without waiting. Yields False
    when another holder has it, so a reader that only repairs a projection
    skips the repair instead of blocking (or deadlocking on a lock its own
    caller holds: flock is per open file, so a second acquire in one process
    waits on the first). Where no lock exists it yields True and proceeds
    unlocked, as :func:`continuity_lock` degrades."""
    cp = Path(continuity_path).resolve()
    lock_path = cp.with_name(cp.name + ".lock")
    if fcntl is None:
        yield True
        return
    lock_fd: int | None = None
    proceed = True
    try:
        try:
            lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                proceed = False
            elif exc.errno not in _LOCK_UNAVAILABLE_ERRNOS:
                raise
        yield proceed
    finally:
        if lock_fd is not None:
            os.close(lock_fd)


# AM-SNAPSHOT ① — the orphan-recovery verdict vocabulary. A Literal (not a bare
# str) so mypy enforces the producer/consumer string chain: a typo in either a
# ``return ("...")`` in _orphan_recovery_verdict OR a ``verdict == "..."`` in
# _warn_orphan_tmp_files becomes a type error instead of silently routing to the
# fail-safe branch (L1 LOW-1).
RecoveryVerdict = Literal[
    "committed_verified",
    "committed_unverifiable",
    "committed_hash_mismatch",
    "debris",
    "inconclusive",
]

# The EXACT ①-era tmp pair-id shape: ``<token12>-<uuid8>``, both hex (the wrap
# token is ``uuid.uuid4().hex`` sliced to 12, the per-attempt suffix is hex
# sliced to 8). The oracle is authoritative ONLY about suffixes of this exact
# shape — a structural match (not a "-"-presence inference) so classification
# fails CLOSED to ``inconclusive`` on anything else (a legacy <12hex> suffix, a
# malformed name, or any future suffix form), protecting the one dangerous
# direction: only a confirmed new-format id absent from ``wraps`` is ever called
# ``debris`` (→ a suggested ``rm``). structural_invariants_beat_discipline (L2 L4).
_NEW_FORMAT_PAIR_ID_RE = re.compile(r"[0-9a-f]{12}-[0-9a-f]{8}")

# The store's schema GENERATION. One number for the database and every
# store-attached sidecar (continuity meta, audit manifest): a format change to
# any of them raises it (docs/stability.md). Generation 2 is the 1.0 store
# (the operator 2026-10-13, "yes, let's have it in 1.0"); it changes no layout, it
# arms the write guard below (tests/test_store.py, ``TestGenerationGuards``).
# Generation 3 makes the database the identity's home: ``identity_versions``
# holds every continuity version (the files are projections of the latest),
# ``crystal_document`` is a dead table kept only for old stores and
# ``audit_outbox`` holds a batched write's audit events until they are logged.
_SCHEMA_VERSION = 3
# The continuity meta sidecar's own ``format_version`` (every wrap writes it
# from ``load_meta``'s defaults): ``load_meta`` refuses a greater one rather
# than reading it as this format. A
# change to the meta format raises this AND ``_SCHEMA_VERSION`` (rule above).
_META_FORMAT_VERSION = 1
# ⛔ THE SQL FUNCTION THE GENERATION GUARD CALLS (the operator 2026-10-03, "3A").
# Every connection the package opens registers it (in :func:`connect`), returning
# ``_SCHEMA_VERSION``. A store at generation N carries BEFORE INSERT/UPDATE/DELETE
# triggers on every table that ``RAISE(ABORT, ...)`` when this function returns
# less than N, so a process that opened the store before it was migrated is
# refused inside its own write transaction. A release that never registered it
# (before 0.9.24) fails the same triggers with "no such function", which also
# refuses.
_WRITER_SCHEMA_FUNCTION = "anneal_writer_schema"
# Guard trigger names are ``anneal_gen<N>_guard_<table>_<op>``; the generation is
# in the name so a later migration can tell its own guards from stale ones.
_GEN_GUARD_NAME_RE = re.compile(r"anneal_gen(\d+)_guard_.+_(insert|update|delete)")
_GEN_GUARD_OPS = ("INSERT", "UPDATE", "DELETE")
# Generation 1 (every release through 0.9.x) never carried guards, so a store at
# generation 1 has none: what a test builds by simulating generation 1 is then
# exactly what those releases left on disk.
_FIRST_GUARDED_GENERATION = 2
# Present in ``metadata`` once the one-shot drop of off-list guards has run on
# a store (see :func:`_install_generation_guards`).
_HOST_GUARD_CLEANUP_KEY = "host_guard_cleanup_done"
# Present in ``metadata`` once the episodes a store held when it first opened
# under origin storage have their origin rows (B4, Store._backfill_episode_origin).
_ORIGIN_BACKFILL_KEY = "origin_backfill_done"
# The tables the guards cover: anneal's own physical tables, by name. A host's
# table in the same file (an FTS5 index and its shadow tables, say) is the
# host's: SQLite refuses a trigger on a virtual table, which failed every
# write-capable open of such a store (rc1 L3 --final, codex MED), and no older
# anneal writes a host's table anyway. Explicit, so a table a release adds must
# be named here: ``test_every_table_a_new_store_creates_is_on_the_guard_list``
# fails until it is.
_ANNEAL_TABLES = frozenset({
    "associations", "audit_outbox", "consolidation_lease", "crystal_document",
    "drift_probes", "drift_results", "episode_derived", "episode_origin",
    "episode_trust", "episodes",
    "identity_versions", "idempotency_keys", "metadata", "pattern_aliases",
    "pattern_associations", "pattern_graph_projection_meta", "pattern_grounding",
    "pattern_history", "pattern_levels", "processed_co_surface_events",
    "retired_origin_keys", "rewire_origin", "state_keys", "supersessions",
    "team_chain", "team_entries", "team_overrides", "team_snapshot",
    "team_snapshot_enforced",
    "team_snapshot_notes", "team_snapshot_rows", "tombstones", "wrap_graduations",
    "wrap_reverts", "wrap_undo", "wraps",
})


def register_writer_schema(conn: sqlite3.Connection) -> None:
    """Register ``_WRITER_SCHEMA_FUNCTION`` on ``conn``. :func:`connect` calls
    it on every connection it returns, so no call site can forget it (L3 r1
    10-03, codex + complement: the CLI's store-id mint once wrote ``metadata``
    on a raw connection that lacked it). Exported for hosts that open a store
    with plain ``sqlite3`` and must write to it.

    The connection must have ``PRAGMA trusted_schema=ON`` (SQLite's default):
    the guards call a Python function, which SQLite does not mark innocuous, so
    under OFF every guarded write fails "unsafe use of anneal_writer_schema()".
    A connection with it OFF is refused here, with ``sqlite3.NotSupportedError``,
    before anything is registered, and its setting is left as the host chose it
    (rc1 L3 --final, codex MED: the write failed later; rc2 L3 r1, codex HIGH:
    turning it ON for the host re-arms every schema-resident function the host
    turned it OFF to block). :func:`connect` sets it ON on anneal's own
    connections before calling this.

    The generation is captured HERE, once: the connection reports the
    generation of the code that opened it for its whole life (L3 r1 10-14,
    codex: a closure over the module global changed its answer when the global
    did)."""
    # Read through a cursor of plain tuples: a host's row_factory may return
    # mappings, where row[0] is a KeyError (rc2 L3 r1, codex). An SQLite older
    # than the pragma (3.31) answers no row and has no such restriction.
    cur = conn.cursor()
    cur.row_factory = None
    try:
        row = cur.execute("PRAGMA trusted_schema").fetchone()
    finally:
        cur.close()
    if row is not None and row[0] != 1:
        raise sqlite3.NotSupportedError(
            "anneal-memory: this connection has trusted_schema OFF, so its writes to "
            "an anneal store would fail the generation guards (\"unsafe use of "
            f"{_WRITER_SCHEMA_FUNCTION}()\"). anneal-memory does not change that "
            "setting for you. Use a connection with PRAGMA trusted_schema=ON (the "
            "SQLite default) to write to the store, or open it with "
            "anneal_memory.Store."
        )
    generation = _SCHEMA_VERSION
    conn.create_function(
        _WRITER_SCHEMA_FUNCTION, 0, lambda: generation, deterministic=True,
    )


def _gen_guard_sql(table: str, op: str, generation: int) -> tuple[str, str]:
    """(name, CREATE TRIGGER statement) for one generation guard.

    ⛔ THE GENERATION IS A LITERAL, NOT A READ OF ``format_version``. The 10-03
    prototype compared against ``CAST(value AS INTEGER)`` of the marker: a
    second parser of the marker in a second language (the defect
    ``_parse_format_version`` exists to prevent), under which a garbled marker
    casts to 0 and disarms the guard. The literal and the stamp are written in
    one transaction by :meth:`Store._init_schema_locked`."""
    name = f"anneal_gen{generation}_guard_{table}_{op.lower()}"
    quoted = '"' + table.replace('"', '""') + '"'
    message = (
        f"anneal-memory: this store is schema generation {generation} and this "
        "process writes an older generation; upgrade anneal-memory"
    )
    sql = (
        f'CREATE TRIGGER "{name}" BEFORE {op} ON {quoted} BEGIN '
        f"SELECT RAISE(ABORT, '{message}') "
        f"WHERE {_WRITER_SCHEMA_FUNCTION}() < {int(generation)}; END"
    )
    return name, sql


def _generation_guard_state(
    conn: sqlite3.Connection, generation: int,
) -> tuple[dict[str, str], dict[str, str], str | None]:
    """(expected guards, present guards, the name of a newer-generation guard
    or None), each guard as name -> SQL. The ONE reading of "is this store
    guarded at ``generation``": the installer and the pre-migration copy
    decision both use it (L3 r2 10-14, codex: the copy decision trusted one
    name while the installer compared the full set)."""
    tables = [] if generation < _FIRST_GUARDED_GENERATION else [
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ) if row[0].lower() in _ANNEAL_TABLES  # SQLite names are case-insensitive
    ]
    want = dict(
        _gen_guard_sql(table, op, generation)
        for table in tables for op in _GEN_GUARD_OPS
    )
    have: dict[str, str] = {}
    newer: str | None = None
    for name, sql in conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'trigger'"
    ).fetchall():
        match = _GEN_GUARD_NAME_RE.fullmatch(name)
        if match is None:
            continue
        if int(match.group(1)) > generation:
            newer = newer or name
            continue
        have[name] = sql
    return want, have, newer


def _install_generation_guards(
    conn: sqlite3.Connection, generation: int | None = None,
) -> None:
    """Make every anneal table (``_ANNEAL_TABLES``) present in the store carry
    exactly this generation's three guards (``generation`` defaults to
    ``_SCHEMA_VERSION`` read at call time).

    Runs inside the caller's transaction and never commits. Tables are read
    from ``sqlite_master`` after all DDL. Guards of an OLDER generation are
    dropped (a migration replaces them); a guard on a listed table whose SQL is
    not exactly this generation's is recreated, so a name alone never counts as
    a guard (L3 r1 10-14, codex: a same-named no-op trigger was trusted).

    A guard of THIS generation on a table off the list is dropped ONCE per
    store, while ``_HOST_GUARD_CLEANUP_KEY`` is absent from ``metadata``, and
    the key is written in this same transaction. 1.0.0rc1 put guards on a
    host's tables; a later release of this generation that adds a table puts
    the same-named guards on a table this release does not know, and the two
    cannot be told apart. Dropping on every open stripped the newer release's
    guards and made it copy the store again on each of its next opens
    (diogenes 10-15, measured; the operator ruled option (a) 10-15). After the one
    cleanup such a guard is left alone: it belongs to whichever release named
    the table.

    ⛔ A NEWER generation's guard is never dropped: it raises ``StoreError``.
    The marker check can be skipped (a garbled or missing marker opens), so the
    guards themselves must refuse an older release rather than be replaced by
    it (L3 r1 10-14, complement)."""
    if generation is None:
        generation = _SCHEMA_VERSION
    want, have, newer = _generation_guard_state(conn, generation)
    if newer is not None:
        raise StoreError(
            f"this store carries schema generation guards newer than {generation} "
            f"({newer}); refusing to open it with this anneal-memory, which writes "
            f"generation {generation}. Upgrade anneal-memory.",
            operation="schema_init",
        )
    if generation < _FIRST_GUARDED_GENERATION:
        cleanup_pending = False  # no guards exist to clean, and none to mark
    else:
        cleanup_pending = conn.execute(
            "SELECT 1 FROM metadata WHERE key = ?", (_HOST_GUARD_CLEANUP_KEY,),
        ).fetchone() is None
    off_list = {
        name for name, table in conn.execute(
            "SELECT name, tbl_name FROM sqlite_master WHERE type = 'trigger'"
        ) if table.lower() not in _ANNEAL_TABLES
    }
    for name in sorted(have):
        if want.get(name) == have[name]:
            continue
        match = _GEN_GUARD_NAME_RE.fullmatch(name)  # never None: ``have`` holds matches only
        this_generation = match is not None and int(match.group(1)) == generation
        if this_generation and name in off_list and not cleanup_pending:
            continue
        conn.execute(f'DROP TRIGGER IF EXISTS "{name}"')
    for name in sorted(want):
        if have.get(name) != want[name]:
            conn.execute(want[name])
    if cleanup_pending:
        conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, '1')",
            (_HOST_GUARD_CLEANUP_KEY,),
        )

def _sql_statements(script: str) -> list[str]:
    """Split a DDL script into individual statements.

    ⛔ EXISTS BECAUSE ``executescript`` IMPLICITLY COMMITS. Python's sqlite3
    issues a COMMIT before running a script, which ENDS any open transaction
    and RELEASES SQLite's writer lock. ``_init_schema`` has to hold that lock
    across the version check and every migration (``spore-773``), so the DDL
    is executed statement by statement instead. MEASURED 2026-09-06: after
    ``BEGIN IMMEDIATE``, ``executescript`` leaves ``in_transaction`` False
    while ``execute`` leaves it True.

    Split with SQLite's own tokenizer rather than on ``;`` — a naive split
    breaks on any semicolon inside a string literal or a future trigger body.
    VERIFIED: the schema produced statement-by-statement is byte-identical to
    the schema ``executescript`` produces from the same three scripts.

    ⚠ A script ending in a bare comment yields that comment as a trailing
    "statement". MEASURED: SQLite executes it as a no-op and the transaction
    stays open, so this needs no filter — do not add one on the assumption it
    would raise.
    """
    statements: list[str] = []
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if buffer.strip() and sqlite3.complete_statement(buffer):
            statements.append(buffer.strip())
            buffer = ""
    if buffer.strip():
        statements.append(buffer.strip())
    return statements


def _parse_format_version(raw: object) -> int | None:
    """The ONE rule for reading a ``format_version`` marker. ``None`` = garbage.

    ⛔ ONE RULE, IN ONE LANGUAGE, AND THAT IS THE WHOLE POINT (codex L3 HIGH,
    2026-09-06). The guard parsed the marker in Python with ``int(...)`` while
    the stamp decided in SQL whether the text was canonical, and the two
    disagreed about ``'01'`` and ``'+1'``: Python read them as version 1 and
    migrated, SQL refused to restamp them, and the marker stayed at ``'01'``
    naming a generation the database had left. MEASURED — an older binary was
    then ADMITTED to the migrated store, which is precisely the hazard the
    guard exists to prevent. Two notions of "parseable" in two languages is
    the defect; a shared parser is the fix.
    """
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'agent',
    session_id TEXT,
    metadata TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_episodes_timestamp ON episodes(timestamp);
CREATE INDEX IF NOT EXISTS idx_episodes_type ON episodes(type);
CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id);
CREATE INDEX IF NOT EXISTS idx_episodes_source ON episodes(source);

-- CAP-08: an episode's trust class when it is not the default 'agent'
-- (types.TRUST_LEVELS). Absence = 'agent', so every existing row reads as agent.
CREATE TABLE IF NOT EXISTS episode_trust (
    episode_id TEXT PRIMARY KEY,
    -- The schema refuses a class trust_rank cannot rank (glm r1: a hand-edited
    -- row crashed every reader with ValueError). Spelled out, not derived.
    trust TEXT NOT NULL CHECK (trust IN ('external', 'tool', 'agent', 'operator'))
);

-- A trust row never outlives its episode, whatever path deletes it: episode
-- ids are 8 hex characters, and a stale row would label the next episode that
-- happened to get the same id.
CREATE TRIGGER IF NOT EXISTS episode_trust_follows_delete
AFTER DELETE ON episodes
BEGIN
    DELETE FROM episode_trust WHERE episode_id = OLD.id;
END;

-- CAP-08 D3 (C#11): the episodes an episode was derived from (an agent's
-- summary of a page it fetched). An episode's effective trust is at most that of
-- the most trusted of its sources, so a summary of an external page cannot
-- read as more trusted than that page. Written with the episode, in
-- its transaction; a row leaves with its derived episode. gone_trust is NULL
-- while the source lives (its trust is then computed, never stored) and is set,
-- for good, when the source is removed (episode_gone_marks_rows below; prune sets
-- it first). Recording another episode under the source's id never clears it.
CREATE TABLE IF NOT EXISTS episode_derived (
    episode_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    gone_trust TEXT DEFAULT NULL
        CHECK (gone_trust IS NULL
               OR gone_trust IN ('external', 'tool', 'agent', 'operator')),
    PRIMARY KEY (episode_id, source_id)
);

CREATE TRIGGER IF NOT EXISTS episode_derived_follows_delete
AFTER DELETE ON episodes
BEGIN
    DELETE FROM episode_derived WHERE episode_id = OLD.id;
END;

CREATE TABLE IF NOT EXISTS tombstones (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    pruned_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS wraps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    wrapped_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    episodes_compressed INTEGER,
    graduations_validated INTEGER DEFAULT 0,
    graduations_demoted INTEGER DEFAULT 0,
    citation_reuse_max INTEGER DEFAULT 0,
    continuity_chars INTEGER,
    patterns_extracted INTEGER DEFAULT 0,
    unattended INTEGER NOT NULL DEFAULT 0,
    model TEXT
);

CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Supersession (§3.3): a newer episode recorded as replacing an older one.
-- Invalidate, never delete: both episodes stay; recall hides the old one by
-- default. Additive, like pattern_history: an older binary ignores the table.
CREATE TABLE IF NOT EXISTS supersessions (
    old_id TEXT NOT NULL,
    new_id TEXT NOT NULL,
    recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    source TEXT NOT NULL DEFAULT 'agent',
    PRIMARY KEY (old_id, new_id)
);
CREATE INDEX IF NOT EXISTS idx_supersessions_new ON supersessions(new_id);

-- CAP-04 state keys: the slot a fact fills ("user.home_city"), named by the writer.
-- A newer episode in the same slot replaces the older one through an ordinary
-- supersessions row, so hiding, unsupersede and delete rewiring all apply. Additive.
CREATE TABLE IF NOT EXISTS state_keys (
    episode_id TEXT PRIMARY KEY,
    key TEXT NOT NULL,
    set_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_state_keys_key ON state_keys(key);
-- In the schema itself so an older binary's delete or prune fires it too: a key row
-- never outlives its episode (a re-recorded id must not inherit a slot).
CREATE TRIGGER IF NOT EXISTS state_keys_follow_episodes AFTER DELETE ON episodes
BEGIN
    DELETE FROM state_keys WHERE episode_id = OLD.id;
END;

-- Legacy tables (3.x drift probes); nothing writes them in 4.0, and they stay for old stores.
CREATE TABLE IF NOT EXISTS drift_probes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    name TEXT,
    text TEXT,
    min_level INTEGER,
    section TEXT,
    note TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    retired_at TEXT
);

CREATE TABLE IF NOT EXISTS drift_results (
    wrap_id INTEGER NOT NULL,
    probe_id INTEGER NOT NULL,
    status TEXT NOT NULL,
    detail TEXT,
    PRIMARY KEY (wrap_id, probe_id)
);

-- Legacy table (3.x graduations per save); nothing writes it in 4.0.
CREATE TABLE IF NOT EXISTS wrap_graduations (
    wrap_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    level INTEGER NOT NULL,
    explanation TEXT,
    PRIMARY KEY (wrap_id, name)
);

-- What Store.revert_wrap archived: the wraps row it removed and what else it
-- undid. Append-only (a revert is never itself reverted) and additive: an older
-- binary ignores the table. wrap_id is UNIQUE, so a second revert of the same
-- wrap is told apart from a first. wraps.id is AUTOINCREMENT, so a reverted id
-- is never given to a later wrap and the audit trail's wrap_id stays unambiguous.
-- Holds no episode ids and no episode content.
CREATE TABLE IF NOT EXISTS wrap_reverts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    wrap_id INTEGER NOT NULL UNIQUE,
    reverted_at TEXT NOT NULL,
    reason TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT '',
    wrap_row_json TEXT NOT NULL,
    episodes_reoffered INTEGER NOT NULL,
    identity_version_restored INTEGER,
    restored_content_hash TEXT,
    undone_json TEXT NOT NULL DEFAULT '{}'
);

-- Legacy (3.x): what the newest wrap's save overwrote or added, so a revert could
-- put it back. 4.0 neither writes nor reads it; the table stays so an older store
-- opens unchanged and a downgrade finds it. kind had no CHECK on purpose;
-- keyed by the first 12 characters of the wrap token.
CREATE TABLE IF NOT EXISTS wrap_undo (
    token12 TEXT NOT NULL,
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    prior_json TEXT,
    PRIMARY KEY (token12, kind, key)
);

-- Team ledger entries this store imported (0.9.40): the ledger id and hash outlive
-- the episode, so a whole-ledger re-import after a prune or delete does not bring
-- the entry back. No content: both values are in the shared ledger already, so a
-- delete keeps the row whatever keep_tombstones says. Additive: an older binary
-- ignores the table.
CREATE TABLE IF NOT EXISTS team_entries (
    entry_id TEXT PRIMARY KEY,
    hash TEXT NOT NULL,
    episode_id TEXT NOT NULL
);

-- Every ledger line a v1 or v2 team import took, the ones that make no episode (acks,
-- refused entries) included, so a later import can tell the chain's next entry from a
-- fork. Hashes and the author only, all in the shared ledger. Additive.
CREATE TABLE IF NOT EXISTS team_chain (
    hash TEXT PRIMARY KEY,
    prev TEXT NOT NULL,
    source TEXT NOT NULL
);

-- Team link snapshot (v3 team-import): each exporting clone ("key") of one ledger
-- ("root") replaces the links it owns with its latest complete verdict. Additive.
CREATE TABLE IF NOT EXISTS team_snapshot (
    key TEXT PRIMARY KEY,
    root TEXT NOT NULL,
    epoch TEXT NOT NULL,
    repin_n INTEGER NOT NULL,
    pos INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    active INTEGER NOT NULL
);
-- The supersessions rows a key's snapshot put there and still owns.
CREATE TABLE IF NOT EXISTS team_snapshot_rows (
    key TEXT NOT NULL,
    old_id TEXT NOT NULL,
    new_id TEXT NOT NULL,
    PRIMARY KEY (key, old_id, new_id)
);
CREATE INDEX IF NOT EXISTS idx_team_snapshot_rows_pair ON team_snapshot_rows(old_id, new_id);
CREATE INDEX IF NOT EXISTS idx_team_snapshot_rows_new ON team_snapshot_rows(new_id);
-- The enforced entries of each key's last complete stream: retention never prunes
-- a team episode an active key enforces.
CREATE TABLE IF NOT EXISTS team_snapshot_enforced (
    key TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    hash TEXT NOT NULL,
    PRIMARY KEY (key, entry_id, hash)
);
CREATE INDEX IF NOT EXISTS idx_team_snapshot_enforced_entry ON team_snapshot_enforced(entry_id);
-- What each key's last complete stream could not mirror (an unmappable enforced
-- line, a refused cycle, a target id held by several episodes): team-status counts it.
CREATE TABLE IF NOT EXISTS team_snapshot_notes (
    key TEXT NOT NULL,
    kind TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    detail TEXT NOT NULL
);
-- Team links an operator took back: a snapshot never re-adds them.
CREATE TABLE IF NOT EXISTS team_overrides (
    old_id TEXT NOT NULL,
    new_id TEXT NOT NULL,
    PRIMARY KEY (old_id, new_id)
);
-- What a 'rewired' row (A -> C made when B was removed) stands in for: the pair
-- (A, B) as LEDGER ids when both were team entries, and that pair's source (kept
-- as a record; no rule reads it). It serves only the keep rule of a rewired row a
-- snapshot already owns: rewired rows are never adopted and never take a key over.
CREATE TABLE IF NOT EXISTS rewire_origin (
    old_id TEXT NOT NULL,
    new_id TEXT NOT NULL,
    standin_old TEXT NOT NULL,
    standin_new TEXT NOT NULL,
    standin_source TEXT NOT NULL,
    PRIMARY KEY (old_id, new_id, standin_old, standin_new)
);

-- Legacy table (3.x pattern history); nothing writes it in 4.0.
CREATE TABLE IF NOT EXISTS pattern_history (
    pattern_name TEXT PRIMARY KEY,
    max_level_reached INTEGER NOT NULL,
    -- Newline-joined corpus of every distinct prior explanation seen
    -- for this pattern across all sessions. The cross-session check
    -- compares today's explanation against the FULL corpus (not just
    -- the most recent explanation), so agents who try to rotate
    -- vocabulary across multiple sessions to dodge the per-explanation
    -- overlap check have to make their new explanations distinct from
    -- the entire history — and accumulated history grows monotonically
    -- so this gets harder, not easier, over time.
    explanation_corpus TEXT NOT NULL DEFAULT '',
    -- The most recent individual explanation. Kept for forensic /
    -- debugging surfaces (CLI inspection, audit log entries) where
    -- the most-recent attempt is the relevant data point.
    last_explanation TEXT NOT NULL DEFAULT '',
    last_seen_at TEXT NOT NULL,
    last_wrap_id INTEGER,
    FOREIGN KEY (last_wrap_id) REFERENCES wraps(id)
);

-- Legacy table (3.x pattern levels); nothing writes it in 4.0.
CREATE TABLE IF NOT EXISTS pattern_levels (
    kind TEXT NOT NULL CHECK (kind IN ('name', 'text', 'init')),
    key TEXT NOT NULL,
    level INTEGER NOT NULL,
    saved_at TEXT NOT NULL,
    PRIMARY KEY (kind, key)
);

-- Legacy table (3.x grounding of a pattern's rungs); nothing writes it in 4.0. Its rows still
-- name episodes, so an episode's version change reaches them (_EPISODE_VERSION_COVERED).
CREATE TABLE IF NOT EXISTS pattern_grounding (
    name TEXT NOT NULL,
    level INTEGER NOT NULL,
    earned_on TEXT NOT NULL,
    -- One earning: the wrap's token plus the line's ordinal in it. Two earnings
    -- of the same rung on the same day stay two (codex r3 #5).
    earning TEXT NOT NULL,
    rule TEXT NOT NULL CHECK (rule IN ('checked', 'unchecked')),
    episode_id TEXT NOT NULL,
    -- As episode_derived.gone_trust: NULL while the episode lives, set for good
    -- when it is removed. The grounding reads it when set, else the episode's
    -- effective trust now.
    gone_trust TEXT DEFAULT NULL
        CHECK (gone_trust IS NULL
               OR gone_trust IN ('external', 'tool', 'agent', 'operator')),
    PRIMARY KEY (name, level, earning, rule, episode_id)
);

-- Generation 3: the identity lives here; memory.continuity.md and its meta
-- sidecar are projections of the latest row (Store._project_identity).
-- Append-only: every continuity writer adds a row in its own transaction.
CREATE TABLE IF NOT EXISTS identity_versions (
    version INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    meta_json TEXT,
    wrap_id INTEGER,
    source TEXT NOT NULL CHECK (source IN
        ('wrap', 'section_edit', 'raw_save', 'migration', 'adopted_file')),
    created_at TEXT NOT NULL
);

-- Generation 3: the crystal store's document (the crystal store was removed in
-- 4.0; the table stays, unwritten, in a store that has it). One row; the
-- <stem>.crystal.json file was its projection. content_hash is the sha256 of
-- doc_json's UTF-8 bytes (the projection's exact bytes); prev_hash is the
-- content_hash the row replaced (or the hash of the file a first write adopted),
-- so a projection a crash left one write behind is recognised as stale rather
-- than foreign.
CREATE TABLE IF NOT EXISTS crystal_document (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    doc_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    prev_hash TEXT,
    updated_at TEXT NOT NULL
);

-- Generation 3: audit events of a batched write, inserted in its transaction
-- and deleted once appended to the audit log (Store._flush_audit_outbox). A
-- flusher CLAIMS rows (state, claim_token, claim_expires_at, attempts bumped at
-- the claim), appends outside any transaction, and ACKS by a token-checked
-- delete. AUTOINCREMENT: an id is never reused once the table empties, because
-- the audit entry names its row by id (outbox_claim_ack_design_1028.md, sec. 3).
-- claim_tail_seq is the audit tail seq at the FIRST claim, kept across reclaims.
-- A 'dead' row is retained; gap_logged says its gap marker reached the chain.
CREATE TABLE IF NOT EXISTS audit_outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending'
        CHECK (state IN ('pending', 'claimed', 'dead')),
    attempts INTEGER NOT NULL DEFAULT 0,
    claim_token TEXT,
    claim_expires_at TEXT,
    claim_tail_seq INTEGER,
    not_before TEXT,
    last_error TEXT,
    dead_at TEXT,
    gap_logged INTEGER NOT NULL DEFAULT 0
);

-- Generation 3: one row per idempotency key, inserted in the same transaction
-- as the effect it names. request_hash binds the key to the whole request
-- (_idempotency_request_hash). Keys are scoped by principal_scope ('' until a
-- host binds principals; the hash covers it too). Known edge: rows never expire
-- in this generation; a service adds a TTL column and a sweep (additive).
CREATE TABLE IF NOT EXISTS idempotency_keys (
    principal_scope TEXT NOT NULL DEFAULT '',
    key TEXT NOT NULL,
    operation TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    result_json TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (principal_scope, key)
);

-- Generation 3 (B4): where an episode's content came from, fixed when it was
-- recorded (a provenance fact, not a salience). origin is the lowest class among
-- the declared trust, the sources' origins, and any runtime context active at
-- the write; rule names the version of that computation, so a later rule is a
-- new value, never a silent redefinition. The first open of an existing store
-- by a build with the backfill writes a row for every episode it holds (rule
-- origin-conservative-v1-backfill, Store._backfill_episode_origin); an episode
-- with no row was written into the file by an older build afterwards and reads
-- its origin by the same rule over today's rows (Store.origin_map).
-- Authority (trust_ceiling) and origin (this) are separate axes.
CREATE TABLE IF NOT EXISTS episode_origin (
    episode_id TEXT PRIMARY KEY,
    origin TEXT NOT NULL CHECK (origin IN ('external', 'tool', 'agent', 'operator')),
    rule TEXT NOT NULL
);

-- As episode_trust_follows_delete: episode ids are short, and a stale row would
-- label the next episode that happened to get the same id.
CREATE TRIGGER IF NOT EXISTS episode_origin_follows_delete
AFTER DELETE ON episodes
BEGIN
    DELETE FROM episode_origin WHERE episode_id = OLD.id;
END;

-- Generation 3: the service consolidation lease (one row). Every acquire mints a
-- fencing token (only its sha256 is stored) and moves the epoch; a release moves
-- it too, so epochs never repeat. A writer presents the token on every identity
-- commit (Store._lease_gate). expires_at '' is a released lease (never unexpired).
CREATE TABLE IF NOT EXISTS consolidation_lease (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    holder TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    token_hash TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

-- CAP-08 D3 R3: a removal leaves a sticky marker on every row that cited the id,
-- whatever path removed it (raw SQL included): an unexplained removal is a
-- failed ground (codex r3 #1). Store.prune sets the marker to the episode's
-- effective trust first, so aging out is not a retraction. A row already marked
-- keeps its marker, so a later episode under the same id never inherits a row
-- written for the one before it.
CREATE TRIGGER IF NOT EXISTS episode_gone_marks_rows
AFTER DELETE ON episodes
BEGIN
    UPDATE episode_derived SET gone_trust = 'external'
        WHERE source_id = OLD.id AND gone_trust IS NULL;
    UPDATE pattern_grounding SET gone_trust = 'external'
        WHERE episode_id = OLD.id AND gone_trust IS NULL;
END;
"""

# Inert legacy DDL (4.0): the episode ``associations`` table. Nothing writes it
# any more; it stays so an older store still opens and a new store has the same
# tables. Appended separately so existing DBs get the table via CREATE IF NOT EXISTS.
_ASSOCIATIONS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS associations (
    episode_a TEXT NOT NULL,
    episode_b TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 1.0,
    first_linked TEXT NOT NULL,
    last_strengthened TEXT NOT NULL,
    co_citations INTEGER NOT NULL DEFAULT 1,
    affective_tag TEXT,
    affective_intensity REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (episode_a, episode_b),
    CHECK (episode_a < episode_b),
    FOREIGN KEY (episode_a) REFERENCES episodes(id) ON DELETE CASCADE,
    FOREIGN KEY (episode_b) REFERENCES episodes(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_assoc_a ON associations(episode_a);
CREATE INDEX IF NOT EXISTS idx_assoc_b ON associations(episode_b);
CREATE INDEX IF NOT EXISTS idx_assoc_strength ON associations(strength DESC);
"""

# Inert legacy DDL (4.0): the pattern graph table set (3.x). Nothing writes it.
_PATTERN_ASSOCIATIONS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pattern_associations (
    name_a TEXT NOT NULL,
    name_b TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 0.0,
    -- ACT-R fan-effect affordance: v1 treats edges as undirected, but the
    -- column exists NOW so a directed/asymmetric Sji can be added without a
    -- migration. 'undirected' until Slice C measures whether direction pays.
    direction TEXT NOT NULL DEFAULT 'undirected',
    first_linked_at TEXT NOT NULL,        -- ISO date (logical clock)
    last_strengthened_at TEXT NOT NULL,   -- ISO date — last reinforcement (any source)
    last_co_surfaced_at TEXT NOT NULL,    -- ISO date — last co-RETRIEVAL (telemetry)
    last_decay_at TEXT NOT NULL,          -- ISO date — strength is materialized as-of THIS date
    co_surface_count INTEGER NOT NULL DEFAULT 0,         -- raw co-surface events
    co_surface_session_count INTEGER NOT NULL DEFAULT 0, -- distinct sessions (burst-damped)
    formation_source TEXT NOT NULL,       -- 'co_graduation' | 'co_surface' | 'co_touch'
    PRIMARY KEY (name_a, name_b),
    CHECK (name_a < name_b)
);

CREATE INDEX IF NOT EXISTS idx_pattern_assoc_a ON pattern_associations(name_a);
CREATE INDEX IF NOT EXISTS idx_pattern_assoc_b ON pattern_associations(name_b);
CREATE INDEX IF NOT EXISTS idx_pattern_assoc_strength ON pattern_associations(strength DESC);

-- Legacy table (3.x pattern renames); nothing writes it in 4.0.
CREATE TABLE IF NOT EXISTS pattern_aliases (
    alias TEXT NOT NULL,
    canonical_name TEXT,
    generation INTEGER NOT NULL DEFAULT 1,
    kind TEXT NOT NULL,                   -- 'rename' | 'generation'
    created_at TEXT NOT NULL,             -- ISO date (logical clock)
    PRIMARY KEY (alias, generation)
);

-- Idempotency backstop for the wrap drain. Records every co-surface event_id
-- already applied to the graph, so a re-fed spool (harness truncation crashed
-- between drain-commit and spool-clear) cannot double-count. Inserted in the
-- SAME transaction as the strengthening — atomic all-or-nothing.
CREATE TABLE IF NOT EXISTS processed_co_surface_events (
    event_id TEXT PRIMARY KEY,
    drained_at TEXT NOT NULL              -- ISO date (logical clock) — for retention pruning
);

CREATE INDEX IF NOT EXISTS idx_processed_cosurface_drained ON processed_co_surface_events(drained_at);

-- Projection checkpoint for the pattern graph as a CQRS read-model (spore-104
-- dep-1). A retrieval receipt stamps (projection_version, high_water_mark) at
-- recall time so the Slice-C offline A/B replay harness can PIN which graph
-- state produced it (bucket receipts by graph generation; detect/exclude
-- receipts logged against a different snapshot than the one the harness replays
-- against). Single row (id = 1, CHECK-guarded), lazily inserted on the first
-- mutation/read — keeping a logical date out of this static schema string.
--   * high_water_mark — a monotonic REVISION counter, +1 inside the SAME
--     transaction as any committed graph-EDGE mutation (drain / seed / rename /
--     sever / gc). Two receipts share an hwm iff they saw the same stored graph;
--     recall is read-only so it never advances it. (Effective strengths still
--     vary with the query date via lazy decay — a pure function of stored state
--     × today — so (version, hwm, today) fully determines the effective graph.)
--   * projection_version — the projection GENERATION, bumped only by a future
--     blue/green REBUILD (the CQRS "remainder"; deliberately DEFERRED — see the
--     module docstring). It is stamped now (constant 1) so the receipt corpus is
--     forward-distinguishable once a rebuild starts bumping it.
CREATE TABLE IF NOT EXISTS pattern_graph_projection_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    projection_version INTEGER NOT NULL DEFAULT 1,
    high_water_mark INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT ''
);
"""

# SQLite PRIMARY result codes for lock contention. The low byte of any
# extended code is its primary code, so these two cover every SQLITE_BUSY_*
# and SQLITE_LOCKED_* variant, including ones added after this was written.
_SQLITE_BUSY = 5
_SQLITE_LOCKED = 6

# Durable degraded-audit-health keys in the ``metadata`` table. Deliberately
# NOT in ``_DEFAULT_METADATA``: an absent row is a store that has never lost an
# audit write, which ``_seed_audit_health`` already reads as zero, and seeding
# a "0" into every database on earth to say "nothing has gone wrong yet" is
# storage spent on the absence of news.
# Per-store consolidate policy; see Store.consolidate_requires_baton.
_CONSOLIDATE_REQUIRES_BATON_KEY = "consolidate_requires_baton"
# One metadata row per token a wrap was ever started with, keyed by the token's
# sha256 (see :meth:`Store.wrap_started`): a token names one wrap only, so a reply
# written for a cancelled or saved wrap can never be saved against a later one.
_USED_WRAP_TOKEN_PREFIX = "wrap_token_used:"
_AUDIT_FAILURES_KEY = "audit_write_failures"
_AUDIT_LAST_FAILURE_KEY = "audit_last_failure"

_DEFAULT_METADATA = {
    "format_version": str(_SCHEMA_VERSION),
    "project_name": "Agent",
    # Wrap lifecycle state. ``wrap_started_at`` is the legacy
    # in-progress flag (ISO 8601 UTC timestamp when prepare_wrap ran,
    # empty when no wrap in progress). 10.5c.4 added two companions
    # that form the session-handshake-token snapshot: ``wrap_token``
    # is a uuid4().hex minted at prepare_wrap time, and
    # ``wrap_episode_ids`` is a JSON-encoded list of 8-char episode
    # IDs frozen at prepare time — the exact set the agent was shown
    # for compression. ``validated_save_continuity`` reads both to
    # (a) optionally verify the caller passed the right token and
    # (b) filter ``episodes_since_wrap()`` down to the frozen set
    # regardless of what's been recorded since. These three legacy
    # keys are cleared together in ``wrap_completed`` and
    # ``wrap_cancelled`` inside a single SQL transaction so a
    # mid-clear crash cannot leave partial state.
    #
    # **State machine invariant (the three LEGACY keys):** those three
    # are canonically either all zero-length (idle — no wrap in
    # progress) or all populated (canonical wrap in progress). Any
    # partial state (e.g. ``wrap_started_at`` set but ``wrap_token``
    # empty) is a store-integrity failure surfaced as a ``StoreError``
    # from ``load_wrap_snapshot``. This is the 10.5c.4 fix-pass
    # tightening: the pre-fix-pass code tolerated the partial state
    # as a "legacy skipped_prepare" path, which silently bypassed
    # the snapshot filter. The canonical pipeline has exactly one
    # valid state machine.
    #
    # ``wrap_section_schema`` (below) is a 3.x lifecycle key and is NOT bound by
    # that all-or-nothing invariant. 4.0 never writes it; it stays in the
    # defaults so ``wrap_cancelled`` / ``wrap_completed`` still clear it, on
    # every terminal path, for a wrap that was opened on 3.x and is still open.
    "wrap_started_at": "",
    "wrap_token": "",
    "wrap_episode_ids": "",
    # 3.x lifecycle key (the section schema frozen at wrap_started). 4.0 never
    # writes or reads it; it is cleared with the other wrap keys.
    "wrap_section_schema": "",
    # The session_id that prepared the current wrap under the consolidate gate,
    # or empty (idle, or an ungated prepare). Additive lifecycle key like
    # wrap_today: cleared on every terminal path, and a store that
    # predates it reads "" (ungated), so an in-flight wrap across an upgrade
    # keeps the old behaviour.
    "wrap_gated_session": "",
    # 3.x lifecycle key (the re-derive root map). 4.0 never writes it; it stays
    # in the metadata defaults so wrap_cancelled / wrap_completed still clear it
    # on a wrap that was opened on 3.x and is still open.
    "wrap_derive_roots": "",
    # A date a caller recorded with the wrap (3.x told the composer to stamp it).
    # 4.0's prepare_wrap passes none, so it reads empty; the key stays so a wrap
    # opened on 3.x still clears it. Additive lifecycle key like wrap_gated_session,
    # cleared on every terminal path.
    "wrap_today": "",
    # The memory-file size limit the step's prompt stated (a decimal int), or empty
    # (a wrap opened before the key, or by a direct ``wrap_started``). The save
    # enforces it. Additive lifecycle key, cleared on every terminal path.
    "wrap_max_chars": "",
    # The wrap's token again when prepare_wrap was given a caller-supplied
    # wrap_token, else empty. The wrap is token-bound only while this EQUALS
    # wrap_token, so a value a binary that predates the key left behind can never
    # bind a later wrap. Additive lifecycle key, cleared on every terminal path.
    "wrap_bound_token": "",
    # Generation 3: what a wrap was prepared under, JSON {"token",
    # "identity_version"} plus {"token_hash", "holder", "epoch"} when under a
    # lease; empty on a generation-2 handle or a wrap a binary before it opened.
    # Bound to the wrap's token, so a value left by an earlier wrap never fences a later one.
    # Additive lifecycle key, cleared on every terminal path.
    "wrap_lease": "",
    # The prepare id (4.2.0): JSON {"id", "token", "started_at"} when prepare_wrap
    # opened the wrap, else empty. A new id for every wrap, whatever its token; the
    # save refuses a reply that names another. It is the open wrap's only while its
    # token and started_at equal the open wrap's: a binary that predates the key
    # leaves it behind when it cancels, saves or prepares again (each rewrites
    # wrap_started_at), and the stale value then names no wrap. Additive lifecycle
    # key, cleared on every terminal path of a binary that knows it.
    "wrap_prepare_id": "",
}


def _now_utc() -> str:
    """Current time as ISO 8601 UTC string with microsecond precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# Generation 3 outbox claim/ack (outbox_claim_ack_design_1028.md, D3). All three
# are constants, tunable without a schema change.
_OUTBOX_MAX_ATTEMPTS = 5
_OUTBOX_CLAIM_TTL_SECONDS = 60
_OUTBOX_BACKOFF_CAP_SECONDS = 300
_OUTBOX_CLAIM_BATCH = 32
#: The reason a claim gives a row that used up its attempts; the flush looks for
#: its entry in the log before it writes a gap marker for it.
_OUTBOX_EXHAUSTED = "attempts exhausted"
#: Earlier-shape outbox tables already reported in this process, by database.
_OUTBOX_SHAPE_REPORTED: set[str] = set()


def _utc_after(seconds: float) -> str:
    """:func:`_now_utc` plus ``seconds``, in the same sortable form."""
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ")


class _OutboxClaim(NamedTuple):
    """One ``audit_outbox`` row held by a claim. ``kind`` is ``"event"`` for a
    row whose event still has to be appended, ``"gap"`` for a dead row whose
    gap marker has not reached the chain yet (``reason`` says why it died)."""

    id: int
    token: str
    event_json: str
    attempts: int
    tail_seq: int | None
    kind: Literal["event", "gap"]
    reason: str | None
    bumped: bool = False  # this claim counted an attempt (only a batch's head does)
    created_at: str | None = None  # when the row was queued: no entry of it is older


# Generation 3: the principal scope idempotency keys are bound under. '' until a
# host binds principals (the service profile); it is the key table's primary-key
# prefix and part of the request hash, so scoping later needs no table rebuild.
_IDEMPOTENCY_SCOPE = ""


def _idempotency_request_hash(
    operation: str, principal_scope: str, store_id: str | None, args: dict[str, Any],
) -> str:
    """THE request hash an idempotency key is bound to (generation 3, design B3).

    sha256 over the pinned canonical JSON (sorted keys, ``(",", ":")``
    separators, ``ensure_ascii=False``, no NaN) of ``{operation,
    principal_scope, store_id, args}``, where ``args`` holds every argument that changes the
    outcome, already reduced to JSON values by the caller. A value JSON cannot
    carry raises ``TypeError`` rather than being stringified, so two different
    requests can never share a hash through ``repr``. Every entry point that
    accepts ``idempotency_key=`` hashes through this one function."""
    canonical = json.dumps(
        {"operation": operation, "principal_scope": principal_scope,
         "store_id": store_id, "args": args},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_idempotency_key(key: object) -> str:
    """An idempotency key is a non-empty str of at most 256 characters."""
    if not isinstance(key, str):
        raise TypeError(f"idempotency_key must be a str, got {type(key).__name__}")
    if not key or len(key) > 256:
        raise ValueError("idempotency_key must be 1 to 256 characters")
    return key


class _IdempotentReplay(Exception):
    """Internal: raised inside a write transaction that found its key already
    committed with the same request hash (a concurrent duplicate won), so the
    transaction rolls back and the caller returns ``result_json``."""

    def __init__(self, result_json: str | None) -> None:
        super().__init__("idempotent replay")
        self.result_json = result_json


# Supersession grounding floor: the meaningful words two episodes share, as a
# fraction of the SHORTER episode's meaningful words. Derived 2026-10-02 by
# scripts/supersede_floor.py: it equals the probe updates' minimum ratio (tight,
# no margin), which test_the_floor_is_tight_against_the_probe_minimum asserts.
# The random and same-topic pass counts are a sampled band, not a constant; the
# measured band is in CHANGELOG [0.9.23]. No lexical floor tells "replaces"
# from "is about the same thing", so the link remains the writer's decision.
# Re-derive with the script, on a COPY of a store, before changing the number.
SUPERSEDE_MIN_OVERLAP_RATIO = 0.25


STATE_KEY_MAX_LEN = 200


def normalize_state_key(key: object) -> str:
    """The canonical form of a CAP-04 state key: NFKC, whitespace collapsed,
    case-folded. Two keys name the same slot exactly when their normal forms are equal;
    punctuation counts (``home_city`` and ``home-city`` are two slots) and no other
    structure is read (``subject.relation`` is a convention, not a rule).

    Raises:
        ValueError: not a string, empty after normalising, longer than
            :data:`STATE_KEY_MAX_LEN`, or carrying a control or format character.
    """
    if not isinstance(key, str):
        raise ValueError(f"state_key must be a string, not {type(key).__name__}")
    # NFKC, case-fold, NFKC again: case-folding can produce text NFKC would change,
    # and a stored key pasted back must name the same slot.
    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", key).casefold())
    norm = " ".join(folded.split())
    if not norm:
        raise ValueError("state_key must not be empty")
    if len(norm) > STATE_KEY_MAX_LEN:
        raise ValueError(f"state_key is longer than {STATE_KEY_MAX_LEN} characters")
    if any(unicodedata.category(c).startswith("C") for c in norm):
        raise ValueError("state_key must not contain control or format characters")
    return norm


_ISO_INSTANT = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:[.,](\d+))?)?"
    r"(Z|[+-]\d{2}(?::?\d{2})?)?"
)


def _instant_key(ts: str, tiebreak: Any = "") -> tuple:
    """A sort key for a stored timestamp by the instant it names: ISO 8601 with any
    number of fraction digits, ``Z`` or an offset, naive read as UTC (parsed here, not by
    ``datetime.fromisoformat``, whose accepted forms differ between Python 3.10 and
    3.11). A timestamp that does not parse sorts after every one that does, by its text
    (deterministic, never an error)."""
    m = _ISO_INSTANT.fullmatch(ts) if isinstance(ts, str) else None
    if m is None:
        return (1, str(ts), tiebreak)
    y, mo, d, h, mi, sec, frac, tz = m.groups()
    try:
        dt = datetime(int(y), int(mo), int(d), int(h), int(mi), int(sec or 0),
                      int((frac or "0")[:6].ljust(6, "0")), tzinfo=timezone.utc)
    except ValueError:
        return (1, ts, tiebreak)
    if tz and tz != "Z":
        sign = 1 if tz[0] == "+" else -1
        digits = tz[1:].replace(":", "")
        if int(digits[:2]) > 23 or int(digits[2:4] or 0) > 59:
            return (1, ts, tiebreak)  # timedelta would carry "-05:60" into -06:00
        try:
            dt -= sign * timedelta(hours=int(digits[:2]), minutes=int(digits[2:4] or 0))
        except OverflowError:
            return (1, ts, tiebreak)
    return (0, dt, tiebreak)


def _canonical_utc(ts: str) -> str | None:
    """``ts`` in the store's own timestamp form (UTC, microseconds, ``Z``), or None
    when it does not parse. Keyed episodes are stored in this form so the string order
    every SQL cutoff uses agrees with the instant order the key rule uses."""
    m = _ISO_INSTANT.fullmatch(ts) if isinstance(ts, str) else None
    if m is None or len(m.group(7) or "") > 6:
        return None  # finer than a microsecond would be truncated and could tie or invert
    key = _instant_key(ts)
    if key[0] != 0:
        return None
    return _stored_form(key[1])


def _stored_form(dt: datetime) -> str:
    # %Y is not zero-padded on glibc: a year before 1000 would sort after 2026.
    return f"{dt.year:04d}" + dt.strftime("-%m-%dT%H:%M:%S.%fZ")


def _parsed_utc(ts: object) -> str | None:
    """``ts`` in the store's own timestamp form, or None when it does not parse: the
    ISO 8601 forms :func:`_instant_key` reads (finer than a microsecond is cut), or
    failing that what ``datetime.fromisoformat`` reads on this Python, the forms the
    CLI's ``--since`` passes through. A time with no zone is UTC."""
    if not isinstance(ts, str):
        return None
    ts = ts.upper()  # "t" and "z" are the same timestamp
    offset = _OFFSET_AT_END.search(ts)
    if offset and (int(offset[1]) > 23 or int(offset[2] or 0) > 59):
        return None  # either parser would carry it into another instant
    key = _instant_key(ts)
    if key[0] == 0:
        return _stored_form(key[1])
    if _ISO_INSTANT.fullmatch(ts):
        return None  # this form with a field out of range: not the other parser's to mend
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return _stored_form(dt.astimezone(timezone.utc))
    except (ValueError, OverflowError):
        return None


_DATE_ONLY = re.compile(r"\d{4}-\d{2}-\d{2}")
# The form record stores; the offset a time ends in; a digit past the microsecond.
_STORED_FORM = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z")
_OFFSET_AT_END = re.compile(r"[T ][\d:.,]+[+-](\d{2})(?::?(\d{2}))?$")
_FINER_THAN_STORED = re.compile(r"[.,]\d{6}0*[1-9]")


@overload
def _stored_instant(ts: str) -> str: ...
@overload
def _stored_instant(ts: object) -> object: ...
def _stored_instant(ts: object) -> object:
    """A stored timestamp in the form :func:`_recall_cutoff` gives a cutoff, so SQL
    compares the two as instants. Releases before 4.2.3 kept the caller's own form,
    and as text "…00Z" sorts after "…00.000000Z". The rows are not rewritten. A date
    alone is the start of its UTC day (midnight, the meaning a cutoff of a date alone
    has); a value that does not parse on this Python (a week date before 3.11)
    compares as it is. A string gives a string; any
    other value (the SQL function can be handed what a damaged row holds) comes back
    as it is."""
    if not isinstance(ts, str):
        return ts
    if _STORED_FORM.fullmatch(ts):
        return ts
    if _DATE_ONLY.fullmatch(ts):
        return ts + "T00:00:00.000000Z" if _parsed_utc(ts) is not None else ts
    return _parsed_utc(ts) or ts


# The stored form as an SQL GLOB: a row in it sorts by text as by instant, so the
# timestamp index serves those rows in order. Every other row is "odd" (an earlier
# release kept the caller's form) and is merged in by its instant.
_STORED_GLOB = ("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:"
                "[0-9][0-9].[0-9][0-9][0-9][0-9][0-9][0-9]Z")
# likely(): without it SQLite 3.53+ reads the GLOB as selective and sorts every row
# instead of walking the index.
_IS_STORED_SQL = f"likely(timestamp GLOB '{_STORED_GLOB}')"
_IS_ODD_SQL = f"unlikely(NOT ifnull(timestamp GLOB '{_STORED_GLOB}', 0))"


def _odd_floor(instant: str) -> str:
    """A text no odd row naming ``instant`` or later sorts below, for a stored-form
    ``instant``. An odd form that starts with its local date is at most a day from
    its UTC date (an offset is under 24 hours; two days are kept). One that does not
    (a week date "2026-W52-5", a basic "20261225") starts with a year and sorts
    after every "YYYY-MM-DD" of that year, and names at most a few days into the
    next: in the first week of January the floor is the "-W" of the year before
    when that is lower. A row
    that does not parse compares as its own text, at or above ``instant``, which is
    above the floor."""
    try:  # "" (no floor) for a stored-looking row whose date is not one, "2026-13-01"
        at = datetime.strptime(instant[:10], "%Y-%m-%d")
        two, week = at - timedelta(days=2), at - timedelta(days=7)
    except (ValueError, OverflowError):
        return ""
    return min(f"{two.year:04d}" + two.strftime("-%m-%d"), f"{week.year:04d}-W")


def _instant_sort_key(value: object) -> tuple[int, Any]:
    """``ORDER BY anneal_instant(timestamp)`` in Python: SQLite orders NULL, then
    numbers, then text, then blobs; text by its bytes, which for str is code point
    order."""
    if value is None:
        return (0, 0)
    if isinstance(value, (int, float)):
        return (1, value)
    if isinstance(value, str):
        return (2, _stored_instant(value))
    return (3, bytes(value))  # type: ignore[call-overload]


_INSTANT_FUNCTION = "anneal_instant"


def _recall_cutoff(value: object, name: str) -> str | None:
    """A recall ``since``/``until`` in the stored form, so the string comparison
    the SQL makes is the instant comparison (an offset compared as text was off by
    the offset). A date alone is kept as given: as text it sorts before every
    timestamp of its UTC day, the meaning it always had. None and "" (no cutoff)
    pass. Anything else raises ValueError: as text, "yesterday" matched nothing."""
    if value is None:
        return None
    if value == "":
        return ""
    if isinstance(value, str) and _DATE_ONLY.fullmatch(value):
        if _parsed_utc(value) is not None:
            return value
    else:
        form = _parsed_utc(value)
        if form is not None:
            return form
    raise ValueError(
        f"{name} {value!r} is not an ISO 8601 date or timestamp "
        "(for example 2026-12-25 or 2026-12-25T20:00:00-05:00)")


# Stop words for the supersession floor's overlap check.
_STOP_WORDS = frozenset(
    "a an the is are was were be been being have has had do does did "
    "will would shall should may might can could this that these those "
    "it its he she they we you i me my our his her their in on at to "
    "for of by with from and or but not no nor so if as".split()
)


# Scripts written without spaces between words (Thai, Hiragana, Katakana, Han): a
# run of them has no word edges to split on, so it is read as character bigrams.
_SPACELESS_RUN = re.compile(
    "([\u0e00-\u0e7f\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    "\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003134f]+)")


def _meaningful_words(text: str, *, stop: frozenset[str] = _STOP_WORDS) -> set[str]:
    """The meaningful-word set of a text: lowercased tokens of length >2, minus stop
    words. A token is a run of letters, digits and combining marks in any script
    (NFC first, and marks stay inside their word, so Devanagari does not shatter);
    in a run of a spaceless script each pair of neighbouring characters is a token
    (a lone character is one). Pure-ASCII text splits exactly as it always did, on
    anything that is not an ASCII letter or digit."""
    if text.isascii():
        return {
            w for w in re.split(r"[^a-zA-Z0-9]+", text.lower())
            if len(w) > 2 and w not in stop
        }
    words: set[str] = set()
    run: list[str] = []
    for ch in unicodedata.normalize("NFC", text).lower() + " ":
        if unicodedata.category(ch)[0] in "LNM":
            run.append(ch)
            continue
        for i, piece in enumerate(_SPACELESS_RUN.split("".join(run))):
            if i % 2:  # a spaceless run
                words.update(piece[j:j + 2] for j in range(max(1, len(piece) - 1)))
            elif len(piece) > 2 and piece not in stop:
                words.add(piece)
        run = []
    return words


def _supersession_grounds(new_text: str, old_text: str) -> bool:
    """True when ``new_text`` shares at least one meaningful word with
    ``old_text`` and the shared words are at least
    :data:`SUPERSEDE_MIN_OVERLAP_RATIO` of the shorter text's meaningful words."""
    a, b = _meaningful_words(new_text), _meaningful_words(old_text)
    shared = len(a & b)
    return shared >= 1 and shared / max(1, min(len(a), len(b))) >= SUPERSEDE_MIN_OVERLAP_RATIO


# recall's keyword match: LOWER(content) against a lower-cased pattern, so matching ignores
# ASCII case whatever the SQLite build does with LIKE. Dropping LOWER was faster but relied
# on LIKE's case setting, which a build can fix case-sensitive with no pragma to undo it
# (codex, 0.9.31 review); it was reverted to this form.
_KEYWORD_LIKE_SQL = "LOWER(content) LIKE ? ESCAPE '\\'"
# A keyword with a non-ASCII character is compared against content lowered by Python
# instead: SQLite's LOWER folds ASCII only, so `Москва` lowered in Python never
# met `Москва` in the content. Pure-ASCII keywords keep the SQL above (and its speed).
# The content goes in as bytes, as the tag filter's metadata does, so a row that does
# not decode cannot fail the query.
_LOWER_FUNCTION = "anneal_lower"
_KEYWORD_LOWERED_UNICODE = f"{_LOWER_FUNCTION}(CAST(content AS BLOB), CAST('{{' AS BLOB))"
# Keywords per scan in Store.keyword_candidates; each adds two LIKE nodes and two bound
# parameters, so 100 stays under the 999-parameter limit of SQLite before 3.32 with room
# for the filter and supersession parameters.
_KEYWORD_SCAN_GROUP = 100


def _keyword_lowered_sql(keyword: str) -> str:
    """The SQL for ``content`` lowered as :func:`_keyword_like_pattern` lowers
    ``keyword``: SQLite's ``LOWER`` for an ASCII keyword, Python's otherwise."""
    return "LOWER(content)" if keyword.isascii() else _KEYWORD_LOWERED_UNICODE


def _keyword_like_sql(keyword: str) -> str:
    """:data:`_KEYWORD_LIKE_SQL`, or for a non-ASCII ``keyword`` the same match
    against Python's lowering (see :func:`_keyword_lowered_sql`)."""
    if keyword.isascii():
        return _KEYWORD_LIKE_SQL
    return f"{_KEYWORD_LOWERED_UNICODE} LIKE ? ESCAPE '\\'"


def _lowered(text: str) -> str:
    """``text.lower()`` with the one context-dependent result undone: Greek capital
    sigma lowers to "ς" at a word's end and "σ" inside, so a keyword cut from a
    word did not match it."""
    return text.lower().replace("ς", "σ")


def _lowered_content(raw: bytes | None, brace: bytes) -> str | None:
    """``content`` lowered by Python, for :data:`_LOWER_FUNCTION`. ``raw`` is its
    bytes in the database's encoding, which ``brace`` shows (as for
    :func:`_metadata_or_none`); bytes that do not decode are replaced, not raised."""
    if raw is None:
        return None
    encoding = {b"{\0": "utf-16-le", b"\0{": "utf-16-be"}.get(brace, "utf-8")
    return _lowered(raw.decode(encoding, "replace"))


def _keyword_like_pattern(keyword: str) -> str:
    escaped = _lowered(keyword).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _keyword_found(keyword: str, lowered: str, whole_word: bool = False) -> bool:
    """Whether a word search's ``keyword`` (lower case) is in ``lowered`` (the text,
    lower-cased): as a substring, or with ``whole_word`` as a whole word, which may
    carry a plural ``s`` (``dog`` in ``dogs``, not in ``dogma`` or ``hotdog``). A word's
    edge is any character that is not an ASCII letter or digit, so ``caf`` is a whole
    word in ``café`` and ``sql`` in ``sqlで集計``. Plain string search, with the
    neighbouring characters looked at only where the keyword occurs."""
    keyword = keyword.replace("ς", "σ")  # as :func:`_lowered` wrote the text
    at = lowered.find(keyword)
    if not whole_word or at < 0:
        return at >= 0
    end = len(lowered)
    while at >= 0:
        if at == 0 or not _ascii_alnum(lowered[at - 1]):
            after = at + len(keyword)
            if after < end and lowered[after] == "s":
                after += 1
            if after == end or not _ascii_alnum(lowered[after]):
                return True
        at = lowered.find(keyword, at + 1)
    return False


def _ascii_alnum(char: str) -> bool:
    return char.isascii() and char.isalnum()


# Store.recall(order="relevance"): the episodes the keyword's LIKE matched, ranked by a
# BM25-shaped score computed in SQL, so ranking reorders the match set and never changes
# it (FTS5 was not used for that reason: its tokenized MATCH selects a different set than
# a substring LIKE, and it needs an index the store would have to migrate). The score is
# term-frequency saturation (k1) with partial length normalisation (b) against a fixed
# reference length, plus a flat boost when the keyword appears in the
# episode's opening, where episodes name their subject. Newest first breaks ties.
# b sits below BM25's usual 0.75 because a long episode ABOUT the subject (a call
# outcome) must not lose to a short one that mentions it (2026-10-25, a judged set of
# real queries on a long-running store: at 0.75 such an episode fell out of the top 8).
# The reference length is a constant, not the store's mean, so an episode's score
# depends on that episode alone and a write that does not match cannot reorder the
# matches between two pages (BM25's own reference is the collection mean).
RECALL_ORDERS = ("newest", "relevance")

# SQL functions behind recall's tag and model filters, registered by the one opener.
_HAS_TAG_FUNCTION = "anneal_has_tag"
_MODEL_FUNCTION = "anneal_model"


def _metadata_or_none(raw: bytes | None, kind: str = "blob", brace: bytes = b"{") -> Any:
    """An episode row's metadata, or None when there is none or it does not parse, read
    as :meth:`Store._row_to_episode` reads it: a TEXT value (``kind``, SQLite's
    ``typeof``) as text, which takes no byte-order mark, a BLOB as bytes. The SQL
    passes the value as bytes so text that does not decode cannot fail the call; the
    bytes of a TEXT value are in the database's encoding, which ``brace`` (a ``{``
    cast to bytes by the same statement) shows. The value's own bytes are not asked:
    a row can hold UTF-16 in a UTF-8 database, which the episode reader cannot read."""
    if not raw:
        return None
    try:
        if kind == "text":
            encoding = {b"{\0": "utf-16-le", b"\0{": "utf-16-be"}.get(brace, "utf-8")
            return json.loads(raw.decode(encoding))  # a byte-order mark fails here
        return json.loads(raw)
    except (ValueError, RecursionError):  # UnicodeDecodeError is a ValueError
        return None


def _model_label(model: object) -> str | None:
    """``model`` trimmed, or None when it is None or blank."""
    if model is None:
        return None
    if not isinstance(model, str):
        raise ValueError(f"model must be a string, not {type(model).__name__}")
    if not _is_utf8(model):
        raise ValueError(f"model {model!r} is not valid UTF-8 text")
    return model.strip() or None


def _tag_filter(tags: object) -> list[str]:
    """The tags a recall asks for: one tag or several, trimmed, blank ones left out."""
    wanted = [tags] if isinstance(tags, str) else [] if tags is None else tags
    if not isinstance(wanted, Sequence) or not all(isinstance(t, str) for t in wanted):
        raise ValueError("tags must be a string or a list of strings")
    bad = next((t for t in wanted if not _is_utf8(t)), None)
    if bad is not None:
        raise ValueError(f"tag {bad!r} is not valid UTF-8 text")
    return list(dict.fromkeys(t.strip() for t in wanted if t.strip()))
_RANK_K1 = 1.2
_RANK_B = 0.3
_RANK_REF_LEN = 1000
_RANK_LEAD_CHARS = 200
_RANK_LEAD_BOOST = 1.5


def _keyword_rank_sql(keyword: str) -> tuple[str, list[Any]]:
    """The relevance score of :meth:`Store.recall` as an SQL expression over
    ``content``, with its parameters, for a keyword already matched by
    :func:`_keyword_like_sql` (so it occurs at least once). The keyword is compared
    as :func:`_keyword_like_pattern` lowers it, without wildcards: ``REPLACE`` and
    ``INSTR`` take it literally."""
    kw = _lowered(keyword)
    low = _keyword_lowered_sql(keyword)
    tf = f"((LENGTH({low}) - LENGTH(REPLACE({low}, ?, ''))) * 1.0 / ?)"
    norm = f"({_RANK_K1} * (1 - {_RANK_B} + {_RANK_B} * LENGTH(content) / {_RANK_REF_LEN}.0))"
    sql = (f"({tf} * {_RANK_K1 + 1} / ({tf} + {norm})"
           f" + CASE WHEN INSTR({low}, ?) BETWEEN 1 AND {_RANK_LEAD_CHARS}"
           f" THEN {_RANK_LEAD_BOOST} ELSE 0 END)")
    return sql, [kw, len(kw), kw, len(kw), kw]


def _team_entry_id_of(metadata: Any) -> str | None:
    """The ledger entry id an episode's metadata carries, as the importer wrote it,
    or None (unparseable metadata, no ``team`` object, or a non-string id)."""
    try:
        team = json.loads(metadata).get("team") if metadata else None
    except (ValueError, TypeError, AttributeError):
        return None
    entry = team.get("entry_id") if isinstance(team, dict) else None
    return entry if isinstance(entry, str) else None


def _team_replaced_entry_of(metadata: Any) -> str | None:
    """The ledger entry id a team row that entry left records (``team.replaced``)."""
    try:
        team = json.loads(metadata).get("team") if metadata else None
    except (ValueError, TypeError, AttributeError):
        return None
    left = team.get("replaced") if isinstance(team, dict) else None
    entry = left.get("entry_id") if isinstance(left, dict) else None
    return entry if isinstance(entry, str) else None


def _hidden_by_supersession_sql(until: str | None) -> tuple[str, list[str]]:
    """SQL selecting every episode id hidden by a supersession, and its params.

    An episode is hidden while ANY live episode is reachable down its chain of
    links (A -> B -> C hides A even after B is deleted), and, when ``until`` is
    given, only by replacements at or before it: a query for the state of the
    store at a cutoff must not hide a fact replaced after that cutoff (a caller
    excluding recent episodes lost a just-updated fact entirely before this,
    reproduced in review)."""
    # A direct join is enough, and it runs on every recall, so no recursive
    # closure here. Two invariants make it exact: delete()/prune() rewire links THROUGH a removed
    # episode (A->B->C, delete B: A->C), so a link's replacement is live; and a
    # replacement is never older than what it replaces, so if the direct one is
    # after ``until`` every later one is too. A link whose replacement vanished
    # anyway (an older binary deleted it) simply stops hiding.
    cut = f" WHERE {_INSTANT_FUNCTION}(r.timestamp) <= ?" if until else ""
    return (
        "SELECT s.old_id FROM supersessions s JOIN episodes r ON r.id = s.new_id" + cut,
        [until] if until else [],
    )


def _normalize_supersedes(ids: list[str] | tuple[str, ...] | None) -> list[str]:
    """Strip, lowercase and de-duplicate supersession ids, keeping order.
    A bare string is refused: iterating it would link each character."""
    if ids is None:
        return []
    if not isinstance(ids, (list, tuple)):
        raise SupersessionError(
            f"supersedes must be a list of episode ids, not {type(ids).__name__}"
        )
    out: list[str] = []
    for raw in ids:
        if not isinstance(raw, str) or not raw.strip():
            raise SupersessionError(f"supersedes: {raw!r} is not an episode id")
        norm = raw.strip().lower()
        if norm not in out:
            out.append(norm)
    return out


def _episode_id(content: str, timestamp: str, nonce: int = 0,
                salt: bytes | None = None) -> str:
    """Generate 8-char hex ID from content + timestamp + optional nonce.

    Uses 8 hex chars (32 bits). Birthday collision expected around ~65k episodes.
    The nonce parameter handles same-content-same-timestamp edge cases.
    Microsecond-precision timestamps make natural collisions extremely unlikely.

    With ``salt`` the id is HMAC-SHA256 keyed by the store's content salt (W3
    erasure): the id outlives a delete in the tombstone and the audit trail, and
    an unkeyed id is a 32-bit verifier of the content, so a short deleted value
    is guessed back from it (L2 1014+22, run: 0.006 s for "my SSN is ..." from
    the tombstone id and timestamp). Without ``salt`` it is the plain sha256 id:
    team-imported episodes keep it, because every member's store must derive the
    same id for the same ledger entry, and that text is in the shared ledger.
    """
    raw = f"{content}{timestamp}{nonce}".encode("utf-8")
    if salt is not None:
        return hmac.new(salt, raw, hashlib.sha256).hexdigest()[:8]
    return hashlib.sha256(raw).hexdigest()[:8]


# The per-store salt for episode content hashes (W3 erasure, ruled "fix both"
# 10-13): a metadata row minted once, under ``_init_schema``'s lock, by the first
# write-capable open of this release. Never written to the audit trail.
_CONTENT_SALT_KEY = "content_hash_salt"
# Set in the same transaction as a PRE-EXISTING store's salt: that store may hold
# content freed before secure_delete was on, which only a VACUUM clears. Deleted
# once the VACUUM has run; while it stands, each write-capable open retries.
_ERASURE_VACUUM_KEY = "erasure_vacuum_pending"
# The prefix that marks a salted content hash. A bare 64-hex value is an
# unsalted sha256 written before the salt existed; the value says which it is.
_SALTED_HASH_PREFIX = "hmac-sha256:"
# The shape of an episode id an import may carry over (``Store._import_record``).
_EPISODE_ID_SHAPE = re.compile(r"[0-9a-f]{8}")
# A team ledger line's hash, as ``team.chain_hash`` writes it.
_LEDGER_HASH = re.compile(r"[0-9a-f]{64}")
# An imported entry's source: ``team:<author handle>``, or ``team:`` alone.
_TEAM_SOURCE = re.compile(r"team:[A-Za-z0-9._@:+-]{0,200}")


def _content_hash(content: str, salt: bytes) -> str:
    """The content hash a tombstone and an audit event carry: HMAC-SHA256 keyed by
    the store's salt, as ``"hmac-sha256:<hex>"``. Without the salt a short secret
    cannot be recovered from it by guessing; the salt is in the store, so whoever
    holds the database file can still guess (see ``Store.delete``)."""
    return _SALTED_HASH_PREFIX + hmac.new(
        salt, content.encode("utf-8"), hashlib.sha256).hexdigest()


class _WrapStatusFields(NamedTuple):

    started_at: str | None
    snapshot: Any
    partial_error: "StoreError | None"
    gated_session: str | None
    bound_token: str | None


class WrapStatusSnapshot(_WrapStatusFields):
    """What :meth:`Store.wrap_status_snapshot` read, in one transaction.

    ``prepare_id`` (4.2.0) is an attribute and not a sixth tuple field, so code that
    unpacks the five still works. ``_replace`` carries it over and ``repr`` shows it;
    ``_asdict`` and ``_fields`` hold the five tuple fields only."""

    # The open wrap's prepare id, or None: idle, or a wrap with none (a process
    # before 4.2.0 prepared it, or it was opened without prepare_wrap).
    prepare_id: str | None = None

    def _replace(self, **kwargs: Any) -> "WrapStatusSnapshot":
        # The tuple's own _replace builds a new instance from the five fields, which
        # would read prepare_id as None: "cancel by the token alone".
        new = super()._replace(**kwargs)
        new.prepare_id = self.prepare_id
        return new

    # ``copy.replace`` (Python 3.13) calls this name, which the tuple binds to its own.
    __replace__ = _replace

    def __repr__(self) -> str:
        return f"{super().__repr__()[:-1]}, prepare_id={self.prepare_id!r})"


# Team episodes retention keeps: the copy (entry id AND hash) of an entry that an
# ACTIVE snapshot key's last complete stream enforces.
_STALE_TWIN_MARK = ("[stale: the team ledger's current entry with this id could not be "
                    "imported; see team-status] ")
_PROTECTED_TEAM_EPISODES = (
    "SELECT te.episode_id FROM team_entries te "
    "JOIN team_snapshot_enforced se ON se.entry_id = te.entry_id AND se.hash = te.hash "
    "JOIN team_snapshot ts ON ts.key = se.key AND ts.active = 1"
)

# The one selection prune() deletes by and prune --dry-run counts by (one bind: the cutoff).
# By instant, as recall's since/until: as text, an episode stored with an offset by a
# release before 4.3.0 was deleted up to that offset early.
_PRUNABLE_WHERE = f"{_INSTANT_FUNCTION}(timestamp) < ? AND id NOT IN ({_PROTECTED_TEAM_EPISODES})"


def connect(
    path: str | Path, *, must_exist: bool = False, read_only: bool = False, **kwargs: Any
) -> sqlite3.Connection:
    """THE way this package opens SQLite: :func:`sqlite_path` first, then
    ``sqlite3.connect``. ``tests/test_store.py::test_every_sqlite_connect_goes_
    through_the_one_opener`` fails on any other ``sqlite3.connect`` call in the
    package, so a new call site cannot bypass the URI refusal (walopen L3 r6-r11:
    each round found a caller that did).

    ``must_exist=True`` opens an existing file only: a missing one raises
    ``sqlite3.OperationalError`` instead of being created empty at ``path``
    (walopen L3 r15, codex: an export whose source was removed recreated it). The
    URI is built here, from the path :func:`sqlite_path` already accepted, so a
    caller still cannot hand SQLite a URI of its own.

    ``read_only=True`` is the same existing-only open in SQLite's ``mode=ro``
    (it implies ``must_exist``: a read-only open cannot create the file)."""
    if "uri" in kwargs:  # the URI is this function's to build (c-pull-label L3 r2)
        raise TypeError("connect() builds its own URI; it does not accept uri=")
    target = sqlite_path(path)
    if must_exist or read_only:
        if target == ":memory:":
            raise StorePathError("':memory:' is not an existing database file")
        full = _absolute_path(target)
        try:
            os.fsencode(full).decode("utf-8")
        except UnicodeDecodeError:
            # SQLite leaves a URI that decodes to invalid UTF-8 undefined
            # (sqlite.org/c3ref/open.html), and every non-URI way to keep
            # must-exist was a check then an open that a removal in between
            # defeats (walopen L3 r17-r20, codex): refused, never weakened.
            raise StorePathError(
                f"Database path {target!r} is not valid UTF-8; it cannot be opened as an "
                "existing-only database. Rename it to a UTF-8 name."
            ) from None
        conn = sqlite3.connect(_existing_file_uri(full, "ro" if read_only else "rw"), uri=True, **kwargs)
    else:
        conn = sqlite3.connect(target, **kwargs)
    # The guards call a Python function, which SQLite does not mark innocuous:
    # under trusted_schema=OFF (a build option on hardened hosts) every guarded
    # write fails "unsafe use of anneal_writer_schema()". MEASURED 2026-10-14 on
    # sqlite 3.53.4; ON is SQLite's default and fixes it (L3 r1, codex). Set on
    # anneal's own connections only; a host's is checked, never changed.
    conn.execute("PRAGMA trusted_schema=ON")
    # Every connection, read-only included (harmless there): a write through
    # one that lacked it fails a migrated store's generation guards.
    register_writer_schema(conn)
    # The tag and model filters read metadata in Python: SQLite's JSON functions may be
    # missing from a build, and one row of bad JSON would fail the whole query.
    conn.create_function(_HAS_TAG_FUNCTION, 4,
                         lambda raw, kind, brace, tag: tag in metadata_tags(_metadata_or_none(raw, kind, brace)),
                         deterministic=True)
    conn.create_function(_MODEL_FUNCTION, 3,
                         lambda raw, kind, brace: metadata_model(_metadata_or_none(raw, kind, brace)),
                         deterministic=True)
    conn.create_function(_LOWER_FUNCTION, 2, _lowered_content, deterministic=True)
    conn.create_function(_INSTANT_FUNCTION, 1, _stored_instant, deterministic=True)
    # Deleted content is overwritten with zeros, not left in freed space (W3
    # erasure, ruled "fix both" 10-13). Per connection, not stored in the file: a
    # host writing with its own sqlite3 connection does not get it.
    conn.execute("PRAGMA secure_delete=ON")
    return conn


def _absolute_path(target: str) -> str:
    """``target`` made absolute against the current directory, naming the same file.

    Joined, never normalised: abspath collapses ``link/..`` by text, which can name a
    different file than the OS resolves (walopen L3 r17), and no symlink is resolved, so
    the final name stays the one given. Windows resolves a path by text (Win32
    normalisation), so abspath matches it there, drive-relative forms included (L3 r18)."""
    if os.name == "nt":
        return os.path.abspath(target)
    if os.path.isabs(target):
        return target
    return os.path.join(os.getcwd(), target)


def _anchored_path(target: str) -> str:
    """Where a :class:`Store` opened by ``target`` lives: its absolute spelling with the
    PARENT directory resolved (symlinked directories followed) and the file's own name
    kept as given, so ``alias.db`` keeps its ``alias.*`` sidecars while a later move of
    a directory link (``current -> a`` becoming ``current -> b``) cannot move this store's
    sidecars or the ``--db`` it prints to another store. A missing directory is resolved
    as far as it exists (``realpath``, non-strict).

    The same on Windows, for symbolic links and junctions: the absolute path is already
    collapsed by text there, as the OS itself does, so following the links of what is
    left names the file an open of ``target`` reaches. ``realpath`` also spells out a
    short (8.3) name and turns a mapped or ``subst`` drive into what it stands for.
    Where a volume's driver cannot answer, ``realpath`` raises on Windows, and the
    absolute spelling is kept: such a store opens as it did, but a directory link in
    its path is not followed."""
    full = _absolute_path(target)
    head, name = os.path.split(full)
    # A component that exists and is no directory (``notes.txt/../memory.db``) is kept as
    # given, so the open fails as it would have: ``realpath`` would collapse the ``..``
    # past it by text and open whatever store lies beyond.
    probe = head
    while not os.path.lexists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    if os.path.lexists(probe) and not os.path.isdir(probe):
        return full
    try:
        return os.path.join(os.path.realpath(head), name)
    except OSError:
        return full


def _shell_word(text: str) -> str:
    from .continuity import _shell_arg  # not at the top: continuity imports this module
    return _shell_arg(text)


def _is_in_memory(path: str | Path) -> bool:
    """Whether a database path, as SQLite receives it, names no file but the in-memory
    database. The one spelling this package takes is ``:memory:``: :func:`sqlite_path`
    refuses SQLite's URI spellings, and an empty path is the current directory."""
    return str(Path(path)) == ":memory:"


def _usual_temp_dirs() -> list[str]:
    """Where :mod:`tempfile` looks, in its documented order, when no environment variable
    names a directory and before it falls back to the current one."""
    if os.name == "nt":
        return [os.path.expanduser(r"~\AppData\Local\Temp"),
                os.path.expandvars(r"%SYSTEMROOT%\Temp"),
                r"c:\temp", r"c:\tmp", r"\temp", r"\tmp"]
    return ["/tmp", "/var/tmp", "/usr/tmp"]


def _takes_a_file(directory: str) -> bool:
    """Whether a file can be made and written there, which is what :mod:`tempfile` asks
    of a directory before it takes it. ``os.access`` answers less: it says yes for a
    directory with no search permission, and for a full disk."""
    path = os.path.join(directory, f"anneal-memory-{secrets.token_hex(8)}")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            try:
                os.write(fd, b"anneal")
            finally:
                os.close(fd)  # a full disk may be reported only here
        finally:
            os.unlink(path)
    except OSError:
        return False
    return True


def _current_directory() -> str | None:
    """The current directory, or None when it was removed: tempfile cannot have fallen
    back to a directory that is not there. Any other failure to read it (a parent that
    may not be read) is raised, since tempfile may have fallen back to it."""
    try:
        return os.path.realpath(os.getcwd())
    except FileNotFoundError:
        return None


def _private_sidecar_base(owner: object) -> tuple[Path, Callable[[], object] | None]:
    """A path for an in-memory store's side files, in a directory of its own, and the
    call that removes that directory.

    The directory is absolute, private to this user and new for each store, so two
    in-memory stores share no baton, continuity file or audit trail, and nothing is
    written where the caller happens to be. It is removed by that call, or when
    ``owner`` is collected, or at exit. A forked child never removes its parent's.

    With no writable temporary directory the path is one below ``os.devnull``, which no
    call can create: the store records and recalls, and a write of a side file fails
    rather than leave it in a place other users can read."""
    try:
        base = tempfile.gettempdir()
        # Past its usual places tempfile falls back to the current directory; that is
        # not private, so it counts as none. A usual place that is also the current
        # directory is no fallback, nor is anything where TMPDIR (TEMP, TMP) names a
        # directory that takes a file: tempfile had that one to use.
        named = [os.environ.get(v) or "" for v in ("TMPDIR", "TEMP", "TMP")]
        if (os.path.realpath(base) not in map(os.path.realpath, _usual_temp_dirs())
                and not any(d and _takes_a_file(d) for d in named)
                and os.path.realpath(base) == _current_directory()):
            raise FileNotFoundError(base)
        made = tempfile.mkdtemp(prefix="anneal-memory-", dir=base)
    except OSError:
        return Path(os.devnull) / "no-temporary-directory" / "memory.db", None
    try:
        made = os.path.realpath(made)
    except OSError:
        pass
    pid = os.getpid()
    later = weakref.finalize(owner, _remove_private_dir, made, pid)

    def remove() -> None:
        # What cannot be removed now (a file another program holds open, on Windows) is
        # tried again at collection or exit.
        if _remove_private_dir(made, pid):
            later.detach()

    return Path(made) / "memory.db", remove


def _remove_private_dir(path: str, pid: int) -> bool:
    """Whether the directory is gone, or is not this process's to remove."""
    if os.getpid() == pid:
        shutil.rmtree(path, ignore_errors=True)
        return not os.path.lexists(path)
    return True


def _existing_file_uri(abs_path: str, mode: str = "rw") -> str:
    """An SQLite ``mode=rw`` (or ``mode=ro``) URI that names exactly ``abs_path``.

    Every byte of the filesystem-encoded path is percent-escaped, ``/`` and
    ``\\`` included, so the URI has no authority and SQLite decodes the very
    string it was given, on every platform: no drive-letter, UNC or verbatim
    (``\\\\?\\``) rewriting, which lost or changed paths (walopen L3 r16, codex
    + complement). A NUL, which SQLite would read as the end of the name, is
    refused."""
    if "\0" in abs_path:
        raise StorePathError(f"Database path {abs_path!r} contains a NUL character")
    return "file:" + urllib.parse.quote_from_bytes(os.fsencode(abs_path), safe="") + "?mode=" + mode


class StorePathError(ValueError):
    """A database path that reaches SQLite as a URI (see :func:`sqlite_path`).
    A ``ValueError``, so existing callers are unchanged; its own class so the CLI
    boundary can turn it into one clean refusal for every subcommand."""


def sqlite_path(path: str | Path) -> str:
    """The exact string handed to ``sqlite3.connect`` for a database path; refuses
    an SQLite URI.

    A database path is a filesystem path (or ``:memory:``), never a URI. Whether
    SQLite reads ``file:`` as a URI depends on how it was built (measured 1008+11
    on Homebrew Python 3.13: honoured without ``uri=True``), so one string meant a
    file on one machine and a shared in-memory database on another, and
    shared-cache memory use fails SQLITE_LOCKED with no busy wait. The check runs
    on the NORMALISED string, the one SQLite receives: ``./file::memory:`` became
    ``file::memory:`` after ``Path()`` (walopen L3 r6, codex, reproduced). Every
    ``sqlite3.connect`` in the package goes through here.
    """
    final = str(Path(path))
    if final.startswith("file:"):
        raise StorePathError(
            f"Database path {str(path)!r} reaches SQLite as {final!r}, an SQLite URI; "
            "pass a filesystem path (or ':memory:'). URIs are not supported."
        )
    return final


class Store:
    """SQLite-backed episodic store.

    Thread safety: The underlying SQLite connection uses the default
    ``check_same_thread=True``. All access must happen from the thread
    that created the Store instance. For async or multi-threaded MCP
    servers, create one Store per thread; a lock does not help, since the
    connection refuses every thread but its own.

    Use as a context manager (``with Store(...) as s:``) to ensure the
    connection is closed properly.

    ``Store(":memory:")`` keeps the database in memory. Its side files (the continuity
    file and its metadata, the baton, the audit trail) are in a private temporary
    directory, new for each store and removed when the store closes or is collected:
    :attr:`continuity_path` names the place while the store is open.

    **Wrap-lifecycle invariants (10.5c.4):** The wrap state machine is
    tracked across three metadata keys — ``wrap_started_at``,
    ``wrap_token``, ``wrap_episode_ids`` — that MUST stay in sync:

    - **All zero-length** (idle / no wrap in progress) — canonical
      state between wraps.
    - **All populated** (canonical wrap in progress) — a snapshot
      exists for the current wrap.
    - **Any partial state** (e.g. timestamp set but token empty) is
      a store integrity failure and :meth:`load_wrap_snapshot` will
      raise :class:`StoreError` on it. The canonical pipeline has
      exactly one valid shape.

    **Rule for contributors:** all metadata writes inside
    :meth:`wrap_started`, :meth:`wrap_cancelled`, and
    :meth:`wrap_completed` MUST share a single
    ``self._conn.commit()`` call. Write the ``INSERT OR REPLACE INTO
    metadata`` SQL inline — never introduce or reuse a per-key
    helper inside those methods, because a per-key helper would
    commit after every write and a crash mid-sequence would leave
    the state machine in a partial (integrity-failure) state.
    ``_set_metadata`` was intentionally removed in 10.5c.4 for
    exactly this reason.

    Args:
        path: Path to the SQLite database file. Created if it doesn't exist.
        retention_days: Optional. Prune episodes older than N days (a whole
            number from 0 to 365000, else ValueError). None = keep all.
        keep_tombstones: When pruning or deleting, preserve a tombstone row
            (episode ID, original timestamp, episode type, and a content hash
            keyed by the store's salt, ``hmac-sha256:...``; see :meth:`delete`)
            as an existence proof for the audit trail. Original text is erased.
            Default True. Either way, an imported team entry's ledger id and hash
            stay in ``team_entries``, and, where the line was recorded in the
            chain, ``team_chain`` keeps the ledger line's hash, its predecessor's
            hash and the author's ``team:<handle>`` (see
            :meth:`import_team_entries`).
        project_name: Name for the continuity file header. Default "Agent".
        audit: Enable hash-chained JSONL audit trail. Default True.
        audit_retention_days: Auto-cleanup for rotated audit files, in days (a
            whole number from 0 to 365000, else ValueError; 0 removes every
            rotated file older than now). None = keep forever.
        on_audit_event: Optional callback receiving each audit entry dict after write.
        read_only: Open a pure-reader handle for per-turn recall consumers (e.g. a
            recall hook firing on every prompt). The connection rejects writes
            (``PRAGMA query_only=ON``) and the constructor SKIPS all schema-init,
            migration, metadata-write, WAL-pragma, and orphan-detection steps — a
            normal (write-capable) open runs DDL + a commit on every construction,
            which contends with a concurrent single-writer wrap. Assumes the db
            already exists and is schema-current (a reader cannot migrate); audit is
            disabled. Default False (full read-write store).
        trust_ceiling: The highest trust class (``types.TRUST_LEVELS``) a write
            through this Store may carry: ``record(trust=)``, :meth:`set_trust`, and
            so the CLI's JSON import. Above it a write is refused with ``ValueError``
            before anything is written. Default ``"agent"``. The code that constructs
            the Store is the host: only it sets the ceiling, and the labels it writes
            (``trust``, ``trust_via``, ``actor``) are its statement, held by the
            human who configured it. The MCP server opens at ``"agent"``; the CLI
            opens at ``"operator"`` only after its operator gate.
    """

    def __init__(
        self,
        path: str | Path,
        retention_days: int | None = None,
        keep_tombstones: bool = True,
        project_name: str | None = None,
        audit: bool = True,
        audit_retention_days: int | None = None,
        on_audit_event: Callable | None = None,
        read_only: bool = False,
        trust_ceiling: str = DEFAULT_TRUST,
        consolidate_requires_baton_on_create: bool = False,
    ) -> None:
        # ``path`` as given is what :attr:`path` returns. Everything else is anchored to
        # where it points now (``_anchored_path``): the absolute spelling with its parent
        # directory resolved, so a caller that changes directory, or a directory link
        # moved afterwards, still reaches this store's sidecars, and a printed ``--db``
        # names this file. The file's own name is kept, so a store opened through
        # ``alias.db`` keeps the ``alias.*`` sidecars it has always had.
        given = sqlite_path(path)
        self._given_path = Path(given)
        self._in_memory: bool = _is_in_memory(given)
        # What the side files are named after: the database file, or for an in-memory
        # store a path in a private directory that goes when the store does.
        self._remove_sidecars: Callable[[], object] | None = None
        if self._in_memory:
            self._path = self._given_path
            self._sidecar_base, self._remove_sidecars = _private_sidecar_base(self)
        else:
            self._path = self._sidecar_base = Path(_anchored_path(given))
        # An in-memory store that got no private directory has its side files below
        # os.devnull: nothing is there to read, and no baton can be claimed for it.
        self._no_side_dir: bool = self._in_memory and self._remove_sidecars is None
        # KL-19: the require-baton consolidate policy a store gets when THIS open
        # creates it, written in the transaction that creates the schema, so no
        # moment exists in which the new store is open to any session (rc1 L3
        # --final, codex HIGH: it was a second transaction, and a kill between
        # the two left the store unprotected for good). An existing store's
        # policy is never touched by it. ``created`` reports which happened.
        if not isinstance(consolidate_requires_baton_on_create, bool):
            raise TypeError(
                "consolidate_requires_baton_on_create must be a bool, got "
                f"{type(consolidate_requires_baton_on_create).__name__}"
            )
        self._requires_baton_on_create: bool = consolidate_requires_baton_on_create
        self._created: bool = False
        # CAP-08 (C#11): the highest trust class any write through this instance
        # may carry. The code that constructs the Store is the host, so the host
        # sets it; no call argument moves it (record, set_trust and the CLI's JSON
        # import all go through it). Refused, never capped, above it: a capped
        # label would read as the one the caller asked for.
        trust_rank(trust_ceiling)
        self._trust_ceiling: str = trust_ceiling
        # B4: the host's runtime contexts, innermost last (``runtime_context``).
        # Plain per-instance state: a Store is single-threaded (its connection
        # is opened ``check_same_thread=True``), so no lock guards it, and a
        # second Store on the same file never sees it.
        self._runtime_contexts: list[tuple[str | None, tuple[str, ...]]] = []
        # Read-only mode (per-turn recall consumers): the connection rejects writes and
        # the DB-setup branch below skips ALL init writes, so a per-prompt open can't
        # contend with a concurrent single-writer wrap. See the schema_init block.
        self._read_only: bool = read_only
        if retention_days is not None:
            retention_days = check_retention_days(retention_days, "retention_days")
        if audit_retention_days is not None:
            audit_retention_days = check_retention_days(audit_retention_days, "audit retention_days")
        self._retention_days = retention_days
        self._keep_tombstones = keep_tombstones
        self._project_name = project_name or "Agent"

        # Two-phase commit / batch mode (10.5c.5). When ``_defer_commit``
        # is True, write-path methods accumulate DML without calling
        # ``self._conn.commit()`` and queue audit events into
        # ``_deferred_audits`` instead of firing them immediately. The
        # :meth:`_batch` context manager manages the flag and flushes
        # both on successful exit. Audit events are only replayed AFTER
        # the outer DB commit succeeds, preserving the "audit after
        # externalize" invariant the rest of the codebase relies on.
        self._defer_commit: bool = False
        # Deferred audit queue: each entry is
        # ``(event, payload, kwargs)`` — the kwargs slot carries
        # pass-through keyword arguments for ``AuditTrail.log``
        # (e.g. ``actor="source"`` for record events). 10.5c.5 L3
        # Fix #17 widened the tuple from 2 to 3 elements; 2026-09-04 widened
        # it to 5 by appending ``(method, committed)`` — the ORIGIN of the
        # queued event. Without it every flush-time warning read
        # "_batch: the batched write COMMITTED", including for
        # ``wrap_completed``, so the diagnostic this policy exists to produce
        # was at its least specific exactly where a loss costs most.
        self._deferred_audits: list[
            tuple[str, dict[str, Any] | None, dict[str, Any], str, str]
        ] = []
        # Generation 3: each queued event is also an ``audit_outbox`` row in
        # the batch's transaction (``_box_deferred_audit``); this holds the
        # indexes of the ones that could not be (a payload JSON cannot hold),
        # which the replay logs from memory as before.
        self._deferred_unboxed: list[int] = []

        # Audit trail — hash-chained JSONL sidecar (writers only; a read-only handle
        # must not write an audit sidecar on every per-turn open).
        # Degraded-audit-health counters. A post-commit audit write that was
        # swallowed is invisible to every existing surface — ``status()``
        # already reports ``audit_entry_count`` and would happily show a count
        # that trails ``total_episodes`` with nothing computing the difference.
        #
        # ⛔ THESE ARE DURABLE AND LIFETIME-SCOPED, AND BOTH WORDS ARE
        # LOAD-BEARING. The first version of this field was process-local and
        # said "POLLABLE" right here, which was FALSE on the one surface
        # anyone actually polls: a CLI invocation is a one-shot process that
        # opens a Store, runs one subcommand and exits, and ``status``
        # mutates nothing — so no CLI ``status`` could EVER report non-zero.
        # MEASURED 2026-09-04: two episodes committed with their audit writes
        # dropped, and ``status --json`` printed ``"entry_count": 0`` and
        # ``"write_failures": 0`` two lines apart, on a store that had
        # genuinely lost both entries. The counter had been routed to the one
        # transport where it is structurally always zero, and README:218 told
        # operators to poll exactly that.
        #
        # So the count now lives in the SQLite ``metadata`` table — a
        # DIFFERENT I/O PATH from the JSONL sink that is already failing —
        # and is SEEDED FROM DISK at open, which is what makes the CLI
        # transport real. It is MONOTONIC over the store's lifetime and never
        # resets, because that is the honest number: a trail that lost an
        # entry is permanently incomplete, and ``verify()`` walks a clean
        # chain over that hole and returns ``valid=True`` forever.
        #
        # ⚠ Do not import the "a resettable integer only MOVES the window"
        # objection here — it is about ``AuditTrail._dropped_since_last``,
        # the ride-along marker, which must chain into the NEXT entry to
        # become durable and so genuinely needs an outbox. That one is still
        # process-local and ``AuditTrail.__init__`` says so.
        #
        # ⛔ AMENDED AFTER A CODEX L3 (2026-09-04, same day): the FIRST version
        # of this persisted the whole in-memory total, and I argued in writing
        # that whole-value beat an atomic increment because a lost increment
        # is lost forever while a lost whole-value write is repaired by the
        # next one. THAT ARGUMENT WAS WRONG, and the counter was not actually
        # monotonic: two writers seeded from the same base could overwrite
        # each other and drive it BACKWARDS. The shape that has both
        # properties is a per-process DELTA added under ``BEGIN IMMEDIATE``
        # and cleared only after commit — atomic AND self-healing. See
        # ``_persist_audit_health``, which now carries the whole argument.
        # ⚠ AND THE GUARANTEE IS BOUNDED, not absolute: this is a best-effort
        # write issued after the mutation committed. If the volume is full,
        # the metadata write fails too, and a process that exits before a
        # later flush loses the count. What is guaranteed is that a loss
        # RECORDED here survives the process, not that every loss is
        # recorded — the honest distinction codex insisted on.
        self._audit_write_failures: int = 0
        self._audit_last_failure: str | None = None
        # Failures counted in this process but not yet committed to metadata.
        # Cleared only by a successful flush, so a refused or deferred write
        # (a caller's open transaction, a full disk) keeps the count alive for
        # the next attempt instead of losing it. See _persist_audit_health.
        self._audit_failures_unpersisted: int = 0
        # Post-commit auto-prune health (Diogenes 2026-09-17). THIS
        # ``Store`` INSTANCE local only, unlike ``_audit_write_failures``
        # above — a prune failure has no metadata-table flush point, so this
        # does not survive a restart AND does not converge across two Store
        # instances open on the same database (codex L3, 2026-09-17). It
        # exists so an MCP server holding ONE long-lived Store instance can
        # poll ``status()`` instead of relying on catching a
        # ``warnings.warn`` that the default filter dedups per (message,
        # category, lineno) — repeated failures at the same call site stop
        # being delivered after the first, but this counter keeps counting.
        # Deliberately NOT wired into the CLI (server.py's ``_tool_status``
        # only) — a fresh-per-invocation CLI process would structurally
        # always print 0, which reads as healthy retention and is not.
        self._prune_failures: int = 0
        self._prune_last_failure: str | None = None
        # True from a recorded post-commit prune failure until the next
        # prune() that completes AND covers the configured retention_days (a
        # wider older_than_days override does not clear it); lets status() tell "still behind" from
        # "failed once, retention has since caught up" (Diogenes 2026-09-18).
        self._prune_behind: bool = False
        self._audit: AuditTrail | None = None
        # How many _flush_audit_outbox frames this Store is inside, and whether
        # a nested one (an on_audit_event callback's own write) ran while the
        # outer still held claims, so the outer re-reads the table's end.
        self._outbox_flush_depth: int = 0
        self._outbox_reflush: bool = False
        if audit and not read_only:
            self._audit = AuditTrail(
                self._sidecar_base,
                retention_days=audit_retention_days,
                on_event=on_audit_event,
            )

        # Ensure parent directory exists (writers only — a read-only open never creates).
        if not read_only:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        elif not self._path.exists():
            # A reader must not CREATE the db (sqlite3.connect(path) would). Fail
            # clearly — per-turn callers should guard existence themselves.
            raise FileNotFoundError(
                f"read_only Store requires an existing database at {self._path}; "
                f"refusing to create one."
            )

        # 10.5c.6: wrap the entire constructor DB-setup path in a
        # single _db_boundary so construction failures surface as
        # StoreDatabaseError with ``operation="schema_init"``. Callers
        # of ``Store(path)`` can catch StoreDatabaseError / StoreError
        # at construction instead of bare sqlite3 errors leaking
        # through. The boundary starts at ``sqlite3.connect`` itself
        # (which can raise on unable-to-open, permissions, disk full)
        # and extends through schema init + PRAGMA setup + orphan
        # detection, all of which exercise SQLite. The outer
        # ``except Exception: self._conn.close()`` catches
        # StoreDatabaseError (subclass of Exception) and still cleans
        # up a half-initialized connection correctly.
        #
        # A single boundary (rather than the two-boundary pattern in
        # the first draft) matches the "one _db_boundary per public
        # entry point" rule documented on _db_boundary itself.
        #
        # Initialize ``self._conn`` to None BEFORE the try so the
        # cleanup-on-failure path can distinguish "connect never
        # succeeded" from "connect succeeded but schema/PRAGMA
        # failed." AttributeError on ``self._conn.close()`` in the
        # cleanup path would mask the primary exception.
        # Explicit annotation ensures mypy narrows every subsequent
        # ``self._conn.execute(...)`` to ``sqlite3.Connection`` without
        # per-site ``assert`` clutter. Runtime invariant: by the time
        # any public Store method is reachable, ``_conn`` has been
        # set to a real Connection inside ``_db_boundary("schema_init")``
        # below. The brief None window during init failure cleanup is
        # already protected by the enclosing try/except.
        self._conn: sqlite3.Connection = None  # type: ignore[assignment]
        # 10.5c.6 L3 codex H1: track close state via a separate flag
        # rather than nulling ``_conn`` after close. Nulling the
        # attribute means a post-close method call fails with a bare
        # ``AttributeError`` from ``self._conn.execute(...)`` BEFORE
        # reaching any boundary — violating the "every store failure
        # flows through the hierarchy" contract. The flag lets the
        # boundary detect closed-store usage and raise StoreError
        # with the caller's operation name instead.
        self._closed: bool = False
        # W3 erasure: the store's content-hash salt (None on a read-only handle,
        # which never hashes) and whether a WAL clear after an erasing write is
        # still owed (see ``_clear_wal_after_erasure``).
        self._content_salt: bytes | None = None
        self._wal_clear_owed: bool = False
        # The id an import carries over, for the one ``record`` call it wraps
        # (``_import_record``); None everywhere else.
        self._import_id: str | None = None
        # True inside ``_import_record``: ``record`` keeps a timestamp it cannot read.
        self._importing = False
        self._import_operator_claim = False
        try:
            with self._db_boundary("schema_init"):
                self._conn = connect(self._path)
                self._conn.row_factory = sqlite3.Row
                # ⛔ FIRST, BEFORE EVERY PERSISTENT WRITE — INCLUDING THE
                # PRAGMAS. This used to sit just above ``_init_schema``, on the
                # reasoning that schema init is what mutates the database.
                # MEASURED FALSE (codex L3, 2026-09-04): ``PRAGMA
                # journal_mode=WAL`` is a PERSISTENT database property, so a
                # store that was then REFUSED had already been changed from
                # ``delete`` to ``wal`` — the guard mutating the very database
                # it declines to understand. The old test asserted
                # ``_init_schema`` was never CALLED, which was true and
                # insufficient: the pragma is not inside ``_init_schema``.
                self._refuse_a_newer_schema()
                if self._read_only:
                    # Pure-reader open (per-turn recall): reject writes via query_only
                    # and SKIP every init write below (WAL/synchronous pragmas,
                    # _init_schema, migrations, the metadata INSERT, orphan detection) —
                    # a write-capable open runs DDL + a commit on EVERY construction,
                    # contending with a concurrent single-writer wrap. The handle is
                    # read-WRITE so the WAL -shm wal-index attaches (a true mode=ro open
                    # of a LIVE WAL db is the fragile path — it needs -shm write access);
                    # query_only then makes any write impossible. The db is assumed to
                    # exist + be schema-current — a reader cannot migrate; a stale-schema
                    # read surfaces as a normal query error to the caller's handling.
                    self._conn.execute("PRAGMA query_only=ON")
                    # A reader polls audit health too, and seeding is a bare
                    # SELECT — permitted under query_only. Without this, a
                    # read-only handle reports a permanently clean trail.
                    self._seed_audit_health()
                    return
                self._enable_wal_with_retry()
                # synchronous=FULL makes commit() fsync the WAL so a
                # successful COMMIT is durable at the block-device layer.
                # Under the default synchronous=NORMAL (which WAL
                # promotes from NORMAL's weaker semantic to "fsync on
                # checkpoint but not on every commit") a post-commit
                # power loss can revert the most recent committed
                # transactions. 10.5c.5's two-phase commit ordering
                # assumes "DB commit returns ⇒ data is durable" — FULL
                # is required for that invariant to actually hold. The
                # cost is ~1 extra fsync per commit, paid only at wrap
                # boundaries in the canonical pipeline, which is
                # negligible against the fsync already happening for
                # the continuity/meta tmp writes. L2 L3.
                self._conn.execute("PRAGMA synchronous=FULL")
                if sys.platform == "darwin":
                    # On macOS fsync leaves the data in the drive's cache;
                    # fullfsync makes SQLite use F_FULLFSYNC (measured 10-10:
                    # record() 0.5 ms -> 4.1 ms). K2b slice-P delta.
                    self._conn.execute("PRAGMA fullfsync=ON")
                    self._conn.execute("PRAGMA checkpoint_fullfsync=ON")
                self._conn.execute("PRAGMA foreign_keys=ON")
                self._init_schema()
                self._content_salt = self._read_content_salt()
                self._run_pending_erasure_vacuum()
                self._repair_dangling_supersessions()
                # 10.5c.5 L3 Fix #13: detect orphan tmp sidecars from a
                # prior crashed pipeline before any new wrap runs. If a
                # previous ``validated_save_continuity`` crashed between
                # DB commit and file rename, the tmp files hold committed
                # content that needs manual recovery. We emit a warning
                # (not a hard raise) so programmatic callers aren't
                # broken and interactive users see the issue. Detection
                # must run AFTER _init_schema so the metadata table
                # exists — Fix #21 cross-references active wrap_token
                # from that table to avoid flagging live in-flight tmps.
                # Orphan tmp detection runs inside the schema_init
                # boundary because _find_orphan_tmp_files → _get_metadata
                # hits SQLite and a DB failure here must flow through
                # the unified error hierarchy just like _init_schema.
                # 10.5c.6 L3 contrarian F1: wrap the call in a local
                # try/except so a failure during orphan detection (on
                # a corrupted metadata table, say) does NOT abort the
                # constructor AND does not silently vanish. The schema
                # has already been initialized + committed at this
                # point; failing the constructor would strand a valid
                # store. Emit a warning instead so the operator sees
                # that detection was skipped without losing the store.
                # Generation 3 first brings the files in line with the DB
                # (re-projection; projection debris removed), so the scan below
                # reports only what the DB cannot account for.
                try:
                    self._reconcile_identity_files()
                except Exception as reconcile_exc:
                    _warn_after_commit(
                        f"anneal-memory: the continuity files could not be "
                        f"re-projected at open ({type(reconcile_exc).__name__}: "
                        f"{reconcile_exc}). The identity in the database is "
                        f"unaffected; load_continuity retries.",
                        stacklevel=3,
                    )
                try:
                    self._warn_orphan_tmp_files()
                except Exception as orphan_exc:
                    _warn_after_commit(
                        f"anneal-memory: orphan tmp-file detection "
                        f"failed during Store initialization "
                        f"({type(orphan_exc).__name__}: {orphan_exc}). "
                        f"The store is usable but any prior-crash "
                        f"orphan tmp sidecars were NOT reported. Run "
                        f"the operator recovery CLI subcommands "
                        f"(wrap-status / wrap-token-current) manually "
                        f"if you suspect a prior crashed wrap.",
                        stacklevel=3,
                    )
        except Exception:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
            raise

        # Seed the durable degraded-audit counters from disk. AFTER the
        # boundary, so a store whose health record is unreadable still
        # constructs — and after ``_init_schema``, so the metadata table
        # exists on a freshly created database.
        self._seed_audit_health()
        # Events a batch committed but a crash kept out of the audit log.
        self._flush_audit_outbox()
        if self._created and self._requires_baton_on_create:
            self._audit_log_after_commit("consolidate_policy_set", {
                "requires_baton": True,
                "was": False,
            }, method="Store", committed="the new store's consolidate policy",
                batch_aware=False)

    def _init_schema(self) -> None:
        """Initialize database schema and default metadata.

        ⛔ THE VERSION CHECK AND EVERY MIGRATION RUN UNDER ONE WRITER LOCK
        (``spore-773``, codex L3 HIGH 2026-09-04 and again 2026-09-06, built
        2026-09-06). Before this they were a check-then-act: process A read
        ``format_version = 1`` and passed ``_refuse_a_newer_schema``; process
        B migrated and stamped 2; A then ran THIS version's DDL against a v2
        database and stayed live on it as a write-capable older handle. The
        stamp's monotonic predicate stops the marker being written back DOWN;
        it does nothing about A's subsequent writes.

        ``BEGIN IMMEDIATE`` takes SQLite's RESERVED lock up front, so the
        re-check below and everything after it are one serialized critical
        section against any other process opening the same store.

        ⚠ WHY ``_refuse_a_newer_schema`` IS CALLED TWICE, AND NEITHER CALL IS
        REDUNDANT — do not delete one. The FIRST call, in ``__init__``, runs
        before the WAL pragma, because ``PRAGMA journal_mode=WAL`` is a
        PERSISTENT write and a store we are about to decline must not be
        mutated by the declining (codex, 2026-09-04). The SECOND is this one,
        which is the only one that is ATOMIC with the migrations. The first
        answers "may I touch this at all", the second answers "is it still
        true now that I hold the lock". They cannot be merged: the pragma
        cannot run inside a transaction, so the lock cannot be taken before
        it.

        ⛔ THIS LOCK MAKES OPEN-TIME ATOMIC; IT SAYS NOTHING ABOUT A HANDLE
        THAT IS ALREADY OPEN (codex L3 HIGH, 2026-09-06). Process A opens
        under generation 1 and goes idle; B opens, migrates, stamps 2 and
        releases this lock; A then calls ``record()`` without rechecking the
        marker. The already-open handle is refused by the GENERATION GUARDS,
        not by this lock: triggers on every table that compare
        ``anneal_writer_schema()`` with the store's generation inside A's own
        write statement (:func:`_install_generation_guards`, installed with
        the stamp below in this one transaction; spore-846 made them a release
        blocker for the first second generation, which is 2).

        ⚠ THIS TAKES THE WRITE LOCK EARLIER THAN BEFORE, AND THAT IS NOT A
        NEW FAILURE MODE — MEASURED 2026-09-06. Opening a write-capable store
        while another process holds the write lock ALREADY failed, with
        ``database is locked`` after the same ~5s sqlite timeout, because the
        unconditional commit at the end of this method needed the same lock.
        ``BEGIN IMMEDIATE`` moves that acquisition earlier; it does not add
        contention that was not already there.

        ▶ THE ~5s WAS CHALLENGED AND RE-MEASURED 2026-09-07, and it stands
        on this box. A 2026-09-07 review read it as the CONFIGURED setting
        wearing the word "measured" and put the real block at ~11.7s — 2.4x.
        Re-derived four times against a held ``BEGIN IMMEDIATE`` in a second
        process: **5.37 / 5.36 / 5.41 / 5.38 s**, with
        ``PRAGMA busy_timeout`` read back as 5000 ms and the open traced to
        EXACTLY ONE ``BEGIN IMMEDIATE`` — no second acquisition and no
        hidden retry, which is what a ~11.7s reading would most naturally be
        (two 5s timeouts back to back). So the figure is a measurement here,
        the overshoot is ~8% rather than 2.4x, and the 11.7s did not
        reproduce. ⚠ NOT "the review was wrong" — it is one box, one
        filesystem (APFS) and one SQLite build against another; what is
        established is that this number is not merely the setting copied
        down. The load-bearing half — that the contention is not NEW — was
        confirmed independently by both runs.

        ⭐ THE OTHER FOUR NUMBERS ARE MINE; THIS ONE IS NOT, AND IT IS THE
        ONE TO RE-RUN. ``TestWriteLockContentionIsNotReportedAsCorruption::
        test_real_contention_reports_a_peer_not_a_broken_database`` in
        ``tests/test_cli.py`` reaches this exact failure through REAL
        contention — a second connection holding an actual
        ``BEGIN IMMEDIATE`` — and its own docstring has said "costs ~5s"
        since before the figure was disputed. Timed by pytest rather than by
        anyone's stopwatch:
            python3 -m pytest tests/test_cli.py --durations=3 \
                -k real_contention_reports_a_peer
        -> ``5.21s call``. A standing test is a better oracle than a probe
        written to settle the argument it is settling.
        """
        with ExitStack() as seed_lock:
            # Integration L3 I2: when this open may seed the identity (a store
            # that predates generation 3, with a continuity file beside it), the
            # continuity lock is taken here too, before SQLite (the order above
            # ``_lease_token_digest``), and held through
            # the seed's commit: a generation-2 writer mid-write finishes its
            # rename first, so its text is seeded, never filed as ``.diverged``.
            if (not self._in_memory
                    and _conn_has_table(self._conn, "episodes")
                    and not _conn_has_table(self._conn, "identity_versions")
                    and os.path.lexists(self.continuity_path)):
                seed_lock.enter_context(continuity_lock(self.continuity_path))
            # ⛔ NOT ``executescript`` — it implicitly COMMITs and would drop the
            # lock this method exists to hold. See ``_sql_statements``.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._init_schema_locked()
                self._conn.commit()
            except BaseException:
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    def _init_schema_locked(self) -> None:
        """The body of :meth:`_init_schema`, run under its writer lock.

        Split out so the lock acquisition, the commit and the rollback read as
        one unit above, and so nothing in here can be mistaken for a step that
        may commit on its own. NOTHING CALLED FROM HERE MAY COMMIT — a commit
        releases the lock and reopens ``spore-773``. That is why the three
        migrations below are passed ``commit=False``.
        """
        # Re-check UNDER the lock. This is the call that makes the sequence
        # atomic; see the docstring above for why the __init__ call stays too.
        self._refuse_a_newer_schema()
        # COPY FIRST, before this transaction changes anything: a store that
        # exists at an older generation is backed up whole before it migrates.
        # Under the lock, so no writer lands between the copy and the change.
        copy_label = self._pre_migration_copy_label()
        if copy_label is not None:
            self._copy_before_migration(copy_label)
        # Read before the DDL below creates the tables: a store with episodes
        # already in place may hold content freed before secure_delete was on.
        pre_existing = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'episodes' COLLATE NOCASE"
        ).fetchone() is not None
        # Under this method's write lock too, so a concurrent migration of the
        # same store waits here and then finds the table: one seed, not two.
        had_identity_table = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'identity_versions' COLLATE NOCASE"
        ).fetchone() is not None
        for script in (
            _SCHEMA_SQL,
            _ASSOCIATIONS_SCHEMA_SQL,
            _PATTERN_ASSOCIATIONS_SCHEMA_SQL,
        ):
            for statement in _sql_statements(script):
                self._conn.execute(statement)
        # This open creates the store exactly when the episodes table was not
        # there under this lock, so of two processes creating one path only
        # the first reports it, and its policy commits with the schema.
        self._created = not pre_existing
        if self._created and self._requires_baton_on_create:
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, '1')",
                (_CONSOLIDATE_REQUIRES_BATON_KEY,),
            )
        # Migrate wraps table to include the legacy association count columns
        # (kept so an old and a new store share one shape; 4.0 writes 0 in them)
        self._migrate_wraps_association_columns(commit=False)
        # Migrate wraps table to include the durable recovery-oracle columns
        # (AM-SNAPSHOT ①). Runs after the association migration and BEFORE
        # _warn_orphan_tmp_files (called later in __init__), so the orphan
        # classifier can query pair_id on a legacy store without faulting.
        self._migrate_wraps_recovery_columns(commit=False)
        self._migrate_team_entries_removal(commit=False)
        self._migrate_episode_origin_key(commit=False)
        if pre_existing and not had_identity_table:
            self._seed_identity_from_files()
        # B4: origin rows for the episodes already here, once per store. Keyed on
        # a marker rather than on the table's absence (the identity seed's probe
        # above): the first build that stored origin created the table without
        # a backfill, and a store it opened must still get one.
        if self._conn.execute("SELECT 1 FROM metadata WHERE key = ?",
                              (_ORIGIN_BACKFILL_KEY,)).fetchone() is None:
            if pre_existing:
                self._backfill_episode_origin()
            self._conn.execute("INSERT OR IGNORE INTO metadata (key, value) VALUES (?, '1')",
                               (_ORIGIN_BACKFILL_KEY,))

        # Insert default metadata (ignore if already exists)
        # format_version read now, not from the import-time dict, so the
        # stamped generation and the guards' literal come from one value.
        defaults = {
            **_DEFAULT_METADATA,
            "project_name": self._project_name,
            "format_version": str(_SCHEMA_VERSION),
        }
        for key, value in defaults.items():
            self._conn.execute(
                "INSERT OR IGNORE INTO metadata (key, value) VALUES (?, ?)",
                (key, value),
            )
        # The store's identity, minted once and never rewritten (idempotency keys
        # and sidecars are scoped by it). Write-capable opens only, so an
        # existing store gains one on its next normal open and a read-only open
        # never mints one.
        self._conn.execute(
            "INSERT OR IGNORE INTO metadata (key, value) VALUES ('store_id', ?)",
            (uuid.uuid4().hex,),
        )
        # The content-hash salt (W3 erasure), minted the same way: once, under
        # this lock, on a fresh store at creation and on an existing store at its
        # first open by this release. Hashes written before it stay unsalted.
        minted = self._conn.execute(
            "INSERT OR IGNORE INTO metadata (key, value) VALUES (?, ?)",
            (_CONTENT_SALT_KEY, secrets.token_bytes(32).hex()),
        ).rowcount == 1
        if minted and pre_existing:
            # Owed a one-time VACUUM, which cannot run in this transaction; the
            # marker commits with the salt, so a crash before the VACUUM still
            # leaves it owed (``_run_pending_erasure_vacuum``).
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, '1')",
                (_ERASURE_VACUUM_KEY,),
            )

        # ⚖⚖ STAMP THE WRITING VERSION ON EVERY WRITE-CAPABLE OPEN (ruled
        # 2026-09-05; codex L3 HIGH, spore-747).
        #
        # ⛔ ``INSERT OR IGNORE`` ABOVE MAKES ``format_version`` A TRUE
        # STATEMENT ABOUT THE WRONG MOMENT. Seeded once at creation and never
        # touched again, the field records WHO CREATED THIS DATABASE — while
        # ``_refuse_a_newer_schema`` reads it as WHAT SCHEMA THIS DATA IS IN.
        # Two different questions, one field answering both. A v2 binary
        # opening a v1 store ran its migrations and left the marker at "1", so
        # a v1 binary then passed the guard and wrote to a migrated v2
        # database: the guard only ever protected databases the NEWER binary
        # had CREATED, which is not the case that produces skew.
        #
        # Stamping on write makes the field answer the question it is actually
        # asked, and matches what ``spores.py`` already does —
        # leaving SQLite create-time-only kept one contract with two mechanisms
        # giving two answers, which is the same asymmetry the guard shipped on
        # 2026-09-04 to fix, one layer down.
        #
        # ⚠ WRITE-CAPABLE ONLY, and that is structural rather than checked
        # here: a ``read_only`` open returns from ``__init__`` before
        # ``_init_schema`` is ever called. A reader must not restamp a store it
        # cannot migrate.
        # ⚠ AFTER the migrations above, not before — the stamp asserts the
        # layout this process has actually finished establishing.
        # ⚠ The read that GUARDS this ran before any persistent write, at
        # ``_refuse_a_newer_schema``; by here a greater version has already
        # been refused, so this can only ever hold or raise the marker.
        # ⛔ MONOTONIC — IT MAY RAISE THE MARKER, NEVER LOWER IT, AND THE FIRST
        # VERSION OF THIS STAMP COULD LOWER IT. The predicate was
        # ``metadata.value IS NOT excluded.value``, which writes whenever the
        # values DIFFER — in either direction. MEASURED 2026-09-05 against the
        # ``spore-773`` window (the version check and the migrations are not one
        # atomic step): process A at this version passes ``_refuse_a_newer_
        # schema`` while the marker still reads 1; process B at the next version
        # migrates and stamps 2; A then reaches this line and wrote the marker
        # BACK DOWN to 1. Every later open at the older version was then let
        # through — so the stamp did not merely fail to refuse, it DESTROYED THE
        # EVIDENCE that a newer binary had been here, turning a one-shot race
        # into a permanent defeat of the guard. ``INSERT OR IGNORE``, which this
        # replaced, would have left the 2 standing.
        # A schema generation only ever advances, so a strictly-less-than
        # predicate is the honest one and the no-lower property is structural
        # rather than a rule someone has to remember.
        # ⛔ THE MARKER IS READ AND COMPARED IN PYTHON, WITH THE SAME PARSER
        # THE GUARD USES (codex L3 HIGH, 2026-09-06). It was an SQL predicate
        # with a CAST, and that split the notion of "parseable" across two
        # languages that disagreed. A bare CAST reads any non-numeric string
        # as 0, so ``'v2'`` / ``'garbled'`` / ``''`` all compared as 0 < 1 and
        # were silently rewritten — destroying the evidence this stamp exists
        # to protect, and overruling ``_refuse_a_newer_schema``'s written
        # ruling that an UNPARSEABLE value is left alone. A canonical-text
        # conjunct fixed those three and immediately opened a WORSE hole:
        # ``'01'`` and ``'+1'`` PARSE as 1 in Python, so a v2 process migrated
        # the store and then could not restamp it, and a v1 process was
        # afterwards ADMITTED to the migrated database. MEASURED both ways
        # 2026-09-06. Two parsers was the defect; ``_parse_format_version`` is
        # the fix, and it must stay the only one.
        # ⚠ A read-then-update is safe HERE and would not have been before:
        # this runs inside ``_init_schema``'s ``BEGIN IMMEDIATE`` (spore-773),
        # so no other process can change the marker between the two
        # statements. If that lock is ever removed, this becomes a
        # check-then-act and needs a CAS on the exact raw value instead.
        # ⚠ It still no-ops when the marker is already current, which was the
        # point of the original predicate.
        # The generation guards go in with the stamp, in this one transaction,
        # after every DDL statement above so every table is covered.
        _install_generation_guards(self._conn)
        stamped = self._conn.execute(
            "SELECT value FROM metadata WHERE key = 'format_version'"
        ).fetchone()
        marker = _parse_format_version(stamped["value"]) if stamped else None
        if stamped is not None and marker is not None and marker < _SCHEMA_VERSION:
            self._conn.execute(
                "UPDATE metadata SET value = ? WHERE key = 'format_version'",
                (str(_SCHEMA_VERSION),),
            )
        # ⛔ WHAT THIS DOES **NOT** CLOSE, and the distinction is the whole
        # point: this stamps the SCHEMA generation, not the PACKAGE version.
        # ``spore-747`` / ``spore-751`` are about two anneal RELEASES wiring one
        # store — measured 0.9.9 against 0.9.10.dev0 — and BOTH of those are at
        # ``_SCHEMA_VERSION == 1``. A schema stamp cannot see that skew, so
        # anyone reading this as "the downgrade hazard is handled" is reading a
        # true statement about a different question — the same error this stamp
        # exists to fix, one level up. Detecting a package downgrade needs its
        # own field (``last_writer_version``); it is NOT built.
        # No commit here — ``_init_schema`` owns it, so the writer lock is
        # held from the re-check above through to that single commit.

    def _migrate_wraps_association_columns(self, *, commit: bool = True) -> None:
        """Add the legacy association count columns to existing wraps tables.

        Safe to call on tables that already have the columns (checks first). Kept so
        every store has the same ``wraps`` shape; a 4.0 wrap writes 0 in them.
        """
        cursor = self._conn.execute("PRAGMA table_info(wraps)")
        existing_cols = {row[1] for row in cursor.fetchall()}

        if "associations_formed" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE wraps ADD COLUMN associations_formed INTEGER NOT NULL DEFAULT 0"
            )
        if "associations_strengthened" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE wraps ADD COLUMN associations_strengthened INTEGER NOT NULL DEFAULT 0"
            )
        if "associations_decayed" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE wraps ADD COLUMN associations_decayed INTEGER NOT NULL DEFAULT 0"
            )
        # ``commit=False`` from ``_init_schema_locked``: a commit there
        # releases the writer lock that method holds across the version
        # check and every migration (``spore-773``).
        if commit:
            self._conn.commit()

    def _migrate_wraps_recovery_columns(self, *, commit: bool = True) -> None:
        """Add the durable recovery-oracle columns to existing wraps tables.

        AM-SNAPSHOT ① — the per-commit content-hash + pair-id that make
        orphan-tmp recovery self-classifying. Both are written inside
        ``wrap_completed``'s Phase-2 ``_db_boundary`` (atomic with the wraps
        row), so they are durable the instant the wrap commits — present even
        when a crash-before-rename means Phase 4's ``continuity_saved`` audit
        event never fired. ``_warn_orphan_tmp_files`` reads them back to tell a
        committed-but-unexternalized orphan (pair-id matches a committed wrap +
        the tmp content hashes to the recorded hash → finish the rename) apart
        from a concurrent loser's debris (no committed wrap recorded this exact
        ``<token12>-<uuid8>`` pair id → safe to discard).

        The same block adds ``unattended`` and ``model``
        (the dreaming primitives; see :meth:`wrap_completed`). It runs from
        ``_init_schema_locked`` on every writable open, before any wrap.

        Both oracle columns are NULLable: legacy wraps and direct ``wrap_completed``
        calls (not routed through the canonical pipeline) leave them NULL, and
        the orphan classifier reads NULL as "no oracle for this wrap" and falls
        back to the conservative manual-provenance path. Safe to call on tables
        that already have the columns (checks first). Additive, no version bump.
        """
        cursor = self._conn.execute("PRAGMA table_info(wraps)")
        existing_cols = {row[1] for row in cursor.fetchall()}

        if "content_hash" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE wraps ADD COLUMN content_hash TEXT"
            )
        if "pair_id" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE wraps ADD COLUMN pair_id TEXT"
            )
        # Dreaming primitives (the operator 10-14): whether each wrap ran unattended, and
        # the model that composed it. NULL / 0 for every
        # wrap written before these columns existed.
        if "unattended" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE wraps ADD COLUMN unattended INTEGER NOT NULL DEFAULT 0"
            )
        if "model" not in existing_cols:
            self._conn.execute("ALTER TABLE wraps ADD COLUMN model TEXT")
        # ``commit=False`` from ``_init_schema_locked``: a commit there
        # releases the writer lock that method holds across the version
        # check and every migration (``spore-773``).
        if commit:
            self._conn.commit()

    def _migrate_team_entries_removal(self, *, commit: bool = True) -> None:
        """Add ``team_entries.removal``: NULL while held, or for a removal by a
        version before the column; ``'auto'`` for a library/MCP delete or a prune;
        ``'operator'`` for a delete the CLI confirmed. Only ``'operator'`` keeps an
        entry a v3 stream enforces out of the store. Additive."""
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(team_entries)")}
        if "removal" not in cols:
            self._conn.execute("ALTER TABLE team_entries ADD COLUMN removal TEXT")
        if commit:
            self._conn.commit()

    def _migrate_episode_origin_key(self, *, commit: bool = True) -> None:
        """Give every episode an immutable ``origin_key`` (P(2), design
        ``project_memory/episode_origin_key_design_1010.md`` r6). Additive, no schema bump: the
        mint and retire triggers keep an older anneal's inserts and deletes keyed.
        The column check is re-read here, under :meth:`_init_schema`'s lock.

        The triggers have STABLE names. :data:`_ORIGIN_TRIGGER_GEN` versions their
        bodies: a build whose generation is above the stored one drops and recreates
        them; an older build only re-creates a missing one (``IF NOT EXISTS``), so it
        never puts back an old body. A body change must therefore stay correct for
        every older writer, which inserts without a key and deletes plainly.
        ``retired_origin_keys.episode_id`` is historical (the id the deleted row had;
        a re-recorded episode can reuse it): nothing may join on it."""
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(episodes)")}
        if "origin_key" not in cols:
            self._conn.execute(
                f"ALTER TABLE episodes ADD COLUMN origin_key TEXT CHECK ({ORIGIN_KEY_CHECK_SQL})"
            )
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_episodes_origin_key ON episodes(origin_key)"
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS retired_origin_keys (
                origin_key TEXT PRIMARY KEY NOT NULL,
                episode_id TEXT NOT NULL,
                effect_id TEXT,
                retired_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')))"""
        )
        row = self._conn.execute(
            "SELECT value FROM metadata WHERE key = 'origin_trigger_gen'"
        ).fetchone()
        try:
            stored_gen = int(row[0]) if row else 0
        except (TypeError, ValueError):
            stored_gen = 0
        if stored_gen < _ORIGIN_TRIGGER_GEN:
            for name in _ORIGIN_TRIGGERS:
                self._conn.execute(f"DROP TRIGGER IF EXISTS {name}")
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES ('origin_trigger_gen', ?)",
                (str(_ORIGIN_TRIGGER_GEN),),
            )
        for statement in _ORIGIN_TRIGGERS.values():
            self._conn.execute(statement)
        # Backfill: keys for rows written before the column, or by a raw writer
        # that bypassed the mint trigger. Index-backed; a no-op once filled.
        self._conn.execute(
            "UPDATE episodes SET origin_key = lower(hex(randomblob(16))) WHERE origin_key IS NULL"
        )
        if commit:
            self._conn.commit()

    # -- Core API --

    def record(
        self,
        content: str,
        episode_type: EpisodeType | str,
        source: str = "agent",
        metadata: dict[str, Any] | None = None,
        timestamp: str | None = None,
        supersedes: list[str] | tuple[str, ...] | None = None,
        state_key: str | None = None,
        trust: str = DEFAULT_TRUST,
        *,
        trust_via: str | None = None,
        derived_from: list[str] | tuple[str, ...] | None = None,
        origin_key: str | None = None,
        idempotency_key: str | None = None,
        model: str | None = None,
    ) -> Episode:
        """Record a new episode.

        Args:
            content: The episode content.
            episode_type: Episode type (EpisodeType enum or string).
            source: Agent/source attribution.
            metadata: Optional JSON-serializable metadata.
            timestamp: Optional ISO 8601 UTC timestamp. Defaults to now.
            supersedes: Ids of older episodes this one replaces (a changed fact).
                Each link is validated before anything is written (see
                :class:`SupersessionError`); the episode and its links commit
                together or not at all. Superseded episodes are kept and are
                hidden from :meth:`recall` by default.
            state_key: The slot this fact fills (CAP-04), e.g. ``"user.home_city"``.
                A slot holds ONE value at a time: of its holders and this episode,
                the newest replaces every other (a backdated episode goes into the
                history). Newest means the instant ``timestamp`` names, so it should
                be when the fact became true: pass ``timestamp=`` for a fact
                recorded late. For a relation with several values (pets, languages)
                put the value in the key (``user.pet/archie``) or do not key it.
                The links are ordinary supersessions made without the lexical floor:
                the shared key is the writer's claim that the facts fill one slot,
                and anneal judges nothing semantic. See :func:`normalize_state_key`,
                :meth:`set_state_key` and :meth:`clear_state_key`.
            trust: Where the content came from (``types.TRUST_LEVELS``):
                ``agent`` (default), ``tool`` (a tool result the agent relays),
                ``external`` (a web page, a document, another party), or
                ``operator``. Content classed ``tool`` or ``external`` is relayed:
                recall marks it as data, not instruction. Stored with the
                episode in one transaction; :meth:`set_trust` changes it later.
                Refused above the Store's ``trust_ceiling``.
            trust_via: How the host's gate vouched for ``trust`` (the CLI passes
                ``cli:operator-terminal`` or ``cli:operator-env``). The host's
                statement, recorded in the audit event as given; the library does
                not check it.
            derived_from: Ids of the episodes this content was derived from (an
                agent's summary of a page it recorded as ``external``). Each must
                exist; on refusal nothing is recorded. Stored with the episode in
                one transaction. The episode counts at most as trusted as its
                most trusted source
                (:meth:`effective_trust_map`).
            origin_key: The episode's immutable key (:mod:`anneal_memory.origin`
                grammar). Omitted, the store mints one. Given and already stored, the
                stored episode is returned and nothing is written, provided
                ``content``, ``type`` and ``source`` match; ``supersedes``, ``trust``,
                ``metadata`` and ``derived_from`` are not compared, so a retry must
                carry them unchanged. The key is checked before any other validation.
            idempotency_key: A request key (generation 3), bound to the hash of
                the whole request (every argument above, the store and the
                operation). The key row commits with the episode. A retry with
                the same key and the same request returns the episode it
                recorded and writes nothing; the same key with any other request
                raises :class:`IdempotencyConflictError`. Checked before
                ``origin_key``. Keys never expire in this generation.
            model: The label of the model that wrote the episode, stored as
                ``metadata["writer_model"]`` and read back as :attr:`Episode.model`. The
                caller's claim, never checked. Omitted or blank, the episode has no
                label: the library guesses none and reads no environment variable
                for it.

        Raises:
            SupersessionError: a ``supersedes`` link failed validation.
            OriginKeyConflict: ``origin_key`` is stored with another payload.
            IdempotencyConflictError: ``idempotency_key`` is stored for another
                request (``request_mismatch``), or the episode it recorded was
                deleted or replaced under the same id (``effect_erased``).
            ValueError: ``origin_key`` is outside the grammar, or belonged to a
                deleted episode (a key is never reused).
            ValueError: ``state_key`` is not a valid key.
            ValueError: ``model`` is not text, or, with a ``model``, ``metadata``
                is not a dict or already names another ``writer_model``.
            ValueError: ``trust`` is not a known trust class, or is above the
                Store's ``trust_ceiling``, or a ``derived_from`` source does not
                exist.

        Returns:
            The recorded Episode.

        Warns:
            UserWarning: if the audit event could not be written. The
                operation still SUCCEEDED — the audit trail is missing
                this event. Also counted on ``status().audit_write_failures``
                and logged; see :meth:`_audit_log_after_commit`.
        """
        if not content or not content.strip():
            raise ValueError("Episode content cannot be empty")
        if origin_key is not None:
            validate_origin_key(origin_key)
        if idempotency_key is not None:
            _validate_idempotency_key(idempotency_key)

        if isinstance(episode_type, str):
            episode_type = EpisodeType(episode_type)

        ts = timestamp or _now_utc()
        if timestamp and state_key is None:
            # Stored in the form every SQL cutoff compares as text (a keyed record
            # is checked more strictly below). An import keeps a timestamp an
            # earlier version stored as given, so an export still imports.
            canonical = _parsed_utc(timestamp)
            if canonical is not None and not _FINER_THAN_STORED.search(timestamp):
                ts = canonical
            elif not self._importing:
                raise ValueError(
                    f"record: timestamp {timestamp!r} is not an ISO 8601 timestamp to "
                    "the microsecond or coarser. Nothing was written.")
        model = _model_label(model)
        if model is not None:
            if metadata is not None and not isinstance(metadata, dict):
                raise ValueError("metadata must be an object to carry a model label")
            given = metadata.get(MODEL_KEY, model) if metadata else model
            if (given.strip() if isinstance(given, str) else given) != model:
                raise ValueError(
                    f"model {model!r} and metadata[{MODEL_KEY!r}] {given!r} differ; "
                    "give one")
            metadata = {**(metadata or {}), MODEL_KEY: model}
        meta_json = json.dumps(metadata) if metadata is not None else None
        old_ids = _normalize_supersedes(supersedes)
        key = normalize_state_key(state_key) if state_key is not None else None
        if key is not None:
            canonical = _canonical_utc(ts)
            if canonical is None:
                raise ValueError(
                    f"state_key needs an ISO 8601 timestamp of at most microsecond "
                    f"precision; {ts!r} is not one")
            ts = canonical
        key_links: list[tuple[str, str]] = []
        if derived_from is not None and not isinstance(derived_from, (list, tuple)):
            raise ValueError(
                f"derived_from must be a list of episode ids, not {type(derived_from).__name__}"
            )
        source_ids: list[str] = []
        for raw in derived_from or ():
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"derived_from: {raw!r} is not an episode id")
            if raw.strip().lower() not in source_ids:
                source_ids.append(raw.strip().lower())
        request_hash = ""
        if idempotency_key is not None:
            request_hash = _idempotency_request_hash("record", _IDEMPOTENCY_SCOPE, self.store_id, {
                "content": content, "type": episode_type.value, "source": source,
                "metadata": metadata, "timestamp": timestamp, "supersedes": old_ids,
                "state_key": key, "trust": trust, "trust_via": trust_via,
                "derived_from": source_ids, "origin_key": origin_key,
            })
            # B3 L3 r1 U5: a committed request is replayed (or refused as another
            # request) before admission validation, so a store opened under
            # another policy (a lower trust ceiling) still returns it. Final
            # outside a transaction; an unused key is re-read under the lock.
            replayed, stored = self._idempotency_replay(idempotency_key, request_hash, "record")
            if replayed:
                return self._record_replay(idempotency_key, stored)
        self._check_trust_ceiling("record", trust)  # before anything is written

        # Retry with incrementing nonce on ID collision (birthday or duplicate content).
        # 10.5c.5 L3 Fix #17: batch-aware commit. If this method is
        # called inside a ``_batch()`` context, skip the commit so
        # the outer pipeline owns the single commit boundary. The
        # canonical 10.5c.5 pipeline does NOT call record() inside
        # a batch, but ``_batch()`` is documented as a general
        # primitive so extending it to new pipelines should not
        # silently break atomicity. L3 contrarian F1.
        #
        # 10.5c.6: the _current_session_id() call ALSO hits SQLite
        # ("SELECT id FROM wraps ORDER BY id DESC LIMIT 1"), so the
        # boundary starts BEFORE it — not just around the insert retry
        # loop — otherwise a DB failure while reading the current
        # session would leak through as bare sqlite3.Error. The whole
        # retry loop + commit is also inside the boundary so any
        # sqlite3.Error that escapes the inner collision-retry handler
        # surfaces as StoreDatabaseError with ``operation="record"``.
        # Transient collisions are still handled by the inner
        # try/except (they never reach the boundary); only genuine
        # errors — or a 3rd consecutive collision that exhausts
        # retries — propagate out.
        #
        # spore-1233: the session read and the INSERT share ONE write transaction.
        # Read in autocommit, the session id could be stale by the time the INSERT
        # ran: a wrap_completed committing in between closes that session, and the
        # episode lands inside a wrap that never saw it, outside every later
        # compression window. BEGIN IMMEDIATE takes the write lock before the read,
        # so the read and the write see the same wraps table.
        max_retries = 3
        boxed = False
        # Inside a _batch() the BEGIN opens the batch's transaction, which the
        # batch's exit commits or rolls back; on any error _db_boundary rolls
        # back what is open.
        with self._db_boundary("record"):
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            session_id = self._current_session_id()
            # The idempotency key decides before everything else, under this write
            # lock; its refusal is raised after the block, like every refusal here.
            idem_status: str = "absent"
            idem_result: str | None = None
            if idempotency_key is not None:
                idem_status, idem_result = self._idempotency_lookup(
                    idempotency_key, request_hash)
            # The key decides first, before the source and supersession checks: a
            # retry of a keyed record whose first call already linked ``old_ids``
            # must get that episode back, not a SupersessionError (design r6 §11.5 item 4).
            # The key alone decides: the caller compares the returned episode with
            # what it meant to record.
            keyed_row = None
            key_retired = False
            if origin_key is not None and idem_status == "absent":
                keyed_row = self._conn.execute(
                    "SELECT * FROM episodes WHERE origin_key = ?", (origin_key,)
                ).fetchone()
                if keyed_row is None:
                    key_retired = self._conn.execute(
                        "SELECT 1 FROM retired_origin_keys WHERE origin_key = ?",
                        (origin_key,),
                    ).fetchone() is not None
                elif idempotency_key is not None and (
                    keyed_row["content"], keyed_row["type"], keyed_row["source"]
                ) == (content, episode_type.value, source):
                    # Deduped through origin_key: the idempotency key is bound to
                    # this episode too, in this transaction, so it cannot later be
                    # reused for another request (B3 r1 T6).
                    self._idempotency_insert(
                        idempotency_key, "record", request_hash,
                        self._record_key_result(keyed_row["id"]))
            missing_sources: list[str] = []
            problem: str | None = None
            minted_key: str | None = None
            if keyed_row is None and not key_retired and idem_status == "absent":
                # Validated under the same write lock as the insert, so a target
                # cannot vanish between the check and the link. ⛔ The refusal is
                # raised AFTER this block (see _db_boundary's docstring).
                missing_sources = [
                    sid for sid in source_ids
                    if self._conn.execute(
                        "SELECT 1 FROM episodes WHERE id = ?", (sid,)
                    ).fetchone() is None
                ]
                # Judged by the effective class the episode will have once its
                # derived_from edges exist (L3 r1 1009+22, run).
                new_trust = self._proposed_trust(
                    trust, [sid for sid in source_ids if sid not in missing_sources])
                problem = next(
                    (p for p in (self._supersession_problem(
                        o, None, content, ts, new_trust=new_trust) for o in old_ids) if p),
                    None,
                )
            if (keyed_row is None and not key_retired and problem is None
                    and not missing_sources and idem_status == "absent"):
                # The key plan needs the inserted row (its rowid breaks a timestamp
                # tie), so a refused key link is undone back to here.
                self._conn.execute("SAVEPOINT record_state_key")
                for nonce in range(max_retries):
                    ep_id = self._minted_episode_id(content, ts, nonce)
                    try:
                        self._conn.execute(
                            """INSERT INTO episodes (id, timestamp, type, content, source, session_id, metadata, origin_key)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                            (ep_id, ts, episode_type.value, content, source, session_id, meta_json, origin_key),
                        )
                        break
                    except sqlite3.IntegrityError:
                        if nonce == max_retries - 1:
                            raise
                        continue
                if trust != DEFAULT_TRUST:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO episode_trust (episode_id, trust) VALUES (?, ?)",
                        (ep_id, trust),
                    )
                # Origin is a fact about this write, fixed in its transaction: the
                # declared class, the sources' origins and the host's runtime
                # context, lowest wins. The caller's own ``trust`` never raises it.
                self._conn.execute(
                    "INSERT OR REPLACE INTO episode_origin (episode_id, origin, rule) "
                    "VALUES (?, ?, ?)",
                    (ep_id, self._record_origin(trust, source_ids),
                     _ORIGIN_RULE_OPERATOR_CLAIM if self._import_operator_claim
                     else ORIGIN_RULE_CONSERVATIVE),
                )
                for old_id in old_ids:
                    self._conn.execute(
                        "INSERT INTO supersessions (old_id, new_id, source) VALUES (?, ?, ?)",
                        (old_id, ep_id, source),
                    )
                # No trust is stored with a live source: it is computed
                # (effective_trust_map), and marked only when the source goes.
                # Written before the key plan, so its check reads this episode's
                # effective class.
                self._conn.executemany(
                    "INSERT OR IGNORE INTO episode_derived "
                    "(episode_id, source_id) VALUES (?, ?)",
                    [(ep_id, sid) for sid in source_ids],
                )
                if key is not None:
                    # Every planned link points at the slot's newest holder, which is
                    # a live chain end and so leads nowhere: no link can close a cycle.
                    plan = self._state_key_plan(ep_id, ts, key)
                    # ⛔ The same check set_state_key runs on each key link (CAP-08
                    # x CAP-04 integration, run): without it a newer external
                    # episode keyed into an operator fact's slot replaced it.
                    # _insert_key_links runs it again and would skip the pair; here
                    # a refusal refuses the write instead.
                    problem, old_id, new_id = next(
                        ((p, o, n) for p, o, n in (
                            (self._supersession_problem(
                                o, n, "", "", check_grounds=False, check_order=False,
                                key_link=True), o, n) for o, n in plan) if p),
                        (None, "", ""),
                    )
                    if problem is None:
                        key_links = self._apply_state_key(ep_id, key, plan, source)
                    else:
                        holder = old_id if new_id == ep_id else new_id
                        # No trailing period: the CLI appends ". Nothing was recorded."
                        problem += (
                            f". To unstick slot {key!r}: take that holder out with "
                            + self._how_to(f"state --unset {holder}",
                                           f"clear_state_key({holder!r})")
                            + " or remove its link with unsupersede; "
                            + self._trust_raise_hint(holder, old_id, new_id)
                            + "or record this episode without state_key"
                        )
                if problem is not None:
                    self._conn.execute("ROLLBACK TO record_state_key")
                else:
                    # The mint trigger's key when the caller gave none.
                    minted_key = self._conn.execute(
                        "SELECT origin_key FROM episodes WHERE id = ?", (ep_id,)
                    ).fetchone()[0]
                    if idempotency_key is not None:
                        self._idempotency_insert(
                            idempotency_key, "record", request_hash,
                            self._record_key_result(ep_id))
                self._conn.execute("RELEASE record_state_key")
            # Integration L3 I3: a keyed record's audit events are
            # ``audit_outbox`` rows in its transaction, so a kill after the
            # commit (which every retry replays) cannot lose them; flushed below.
            # Inside a batch the batch-aware path boxes them already.
            if (idempotency_key is not None and minted_key is not None
                    and not self._defer_commit and self._audit is not None):
                events = self._record_audit_events(
                    ep_id, episode_type, content, source, trust, trust_via,
                    source_ids, old_ids, key, key_links)
                try:  # all boxed or none, so no event is both boxed and emitted
                    json.dumps([payload for _e, payload, _w in events], sort_keys=True)
                except (TypeError, ValueError):
                    pass
                else:
                    for event, payload, what in events:
                        self._box_audit_event(event, payload, {"actor": source},
                                              method="record", committed=what)
                    boxed = True
            # On a refusal this commits an empty transaction (releasing the
            # lock); inside a batch it leaves the batch's writes alone.
            if not self._defer_commit:
                self._conn.commit()
        if idem_status == "conflict":
            self._idempotency_conflict(idempotency_key or "", "record")
        if idem_status == "match":
            return self._record_replay(idempotency_key or "", idem_result)
        if keyed_row is not None:
            if (keyed_row["content"], keyed_row["type"], keyed_row["source"]) != (
                content, episode_type.value, source
            ):
                raise OriginKeyConflict(
                    f"origin_key {origin_key!r} is stored on episode {keyed_row['id']!r} "
                    "with a different content, type or source. Nothing was recorded."
                )
            return self._row_to_episode(keyed_row)
        if key_retired:
            raise ValueError(
                f"origin_key {origin_key!r} belonged to a deleted episode, and a key is "
                "never reused. Nothing was recorded."
            )
        if problem:
            raise SupersessionError(problem)
        if missing_sources:
            raise ValueError(
                f"derived_from: no episode {', '.join(map(repr, missing_sources))}. "
                "Nothing was recorded."
            )

        episode = Episode(
            id=ep_id,
            timestamp=ts,
            type=episode_type,
            content=content,
            source=source,
            session_id=session_id,
            metadata=metadata,
            origin_key=minted_key,
        )

        # ⛔ POST-COMMIT (the INSERT committed above, or is owned by an outer
        # batch — the helper is batch-aware and defers in that case). Measured
        # 2026-09-04: a bare emit raised a raw OSError with the episode already
        # persisted, so the caller was told record() failed and would write it
        # again — a duplicate-episode path. A keyed record boxed its events in
        # its transaction (above); they are logged from the outbox.
        if boxed:
            self._flush_audit_outbox()
            return episode
        for event, payload, what in self._record_audit_events(
                ep_id, episode_type, content, source, trust, trust_via,
                source_ids, old_ids, key, key_links):
            self._audit_log_after_commit(
                event, payload, method="record", committed=what, actor=source)
        return episode

    def _record_audit_events(
        self, ep_id: str, episode_type: EpisodeType, content: str, source: str,
        trust: str, trust_via: str | None, source_ids: list[str], old_ids: list[str],
        key: str | None, key_links: list[tuple[str, str]],
    ) -> list[tuple[str, dict[str, Any], str]]:
        """A recorded episode's audit events, ``(event, payload, committed)``
        in emit order: the record, each supersession it links, each state-key
        link (as :meth:`_audit_state_key_links` emits them)."""
        record_event: dict[str, Any] = {
            "episode_id": ep_id,
            "type": episode_type.value,
            "content_hash": self._content_hash(content),
            "source": source,
        }
        if trust != DEFAULT_TRUST:
            record_event["trust"] = trust  # absent = agent, as in the store
        if trust_via is not None:
            record_event["trust_via"] = trust_via
        if source_ids:
            record_event["derived_from"] = source_ids
        events: list[tuple[str, dict[str, Any], str]] = [
            ("record", record_event, "the episode")]
        events += [("supersede", {"old_id": old_id, "new_id": ep_id, "source": source},
                    "the supersession") for old_id in old_ids]
        events += [("supersede", {"old_id": old_id, "new_id": new_id, "source": source,
                                  "state_key": key}, "the supersession")
                   for old_id, new_id in key_links]
        return events

    def supersede(
        self, *, old_id: str, new_id: str, source: str = "agent",
        team_override: bool = False,
    ) -> bool:
        """Record that episode ``new_id`` replaces the older episode ``old_id``.

        Validated like a citation (see :class:`SupersessionError`). Invalidate,
        never delete: both episodes stay, and :meth:`recall` hides ``old_id`` by
        default. Recording a link that already exists changes nothing, and that
        includes a link a team snapshot owns (:meth:`team_owned`); only
        ``team_override=True`` takes such a link over: it is relabelled
        ``'operator'`` (never a ``team:`` label, so no legacy adoption picks it up
        again) and no snapshot manages it again.

        Returns:
            True if the link was recorded (or taken over), False if it already existed.

        Raises:
            SupersessionError: the link failed validation; nothing was written.
        """
        new_id = _normalize_supersedes([new_id])[0]
        old_id = _normalize_supersedes([old_id])[0]
        with self._db_boundary("supersede"):
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            # ⛔ No raise inside this boundary: it rolls back on any exception,
            # and supersede() runs inside the wrap's _batch() (see record()).
            row = self._conn.execute(
                "SELECT content, timestamp FROM episodes WHERE id = ?", (new_id,)
            ).fetchone()
            exists = row is not None and self._conn.execute(
                "SELECT 1 FROM supersessions WHERE old_id = ? AND new_id = ?",
                (old_id, new_id),
            ).fetchone() is not None
            if row is None:
                problem: str | None = f"supersede: the new episode {new_id!r} does not exist"
            elif exists:
                problem = None
            else:
                problem = self._supersession_problem(
                    old_id, new_id, row["content"], row["timestamp"]
                )
            owned = self._team_owned(old_id, new_id)
            if owned and not team_override and problem is None:
                # A link a team snapshot owns, present or not: only an override
                # changes it (codex L3 1006 r1: a missing owned row was re-inserted
                # as the operator's, making a non-confirmed path final).
                if not self._defer_commit:
                    self._conn.commit()
                return False
            if not exists and problem is None:
                self._conn.execute(
                    "INSERT INTO supersessions (old_id, new_id, source) VALUES (?, ?, ?)",
                    (old_id, new_id, "operator" if owned else source),
                )
            took = exists and owned and team_override
            if took:
                self._conn.execute(
                    "UPDATE supersessions SET source = 'operator' "
                    "WHERE old_id = ? AND new_id = ?", (old_id, new_id))
            if owned and (took or (not exists and problem is None)):
                # The caller's link from now on: no snapshot adds or removes it again.
                self._drop_ownership(old_id, new_id)
                self._conn.execute(
                    "INSERT OR IGNORE INTO team_overrides (old_id, new_id) VALUES (?, ?)",
                    (old_id, new_id))
            if not self._defer_commit:
                self._conn.commit()
        if problem:
            raise SupersessionError(problem)
        if exists and not took:
            return False
        self._audit_log_after_commit("supersede", {
            "old_id": old_id,
            "new_id": new_id,
            "source": source,
        }, method="supersede", committed="the supersession", actor=source)
        return True

    def unsupersede(
        self, *, old_id: str, new_id: str, source: str = "agent",
        team_override: bool = False,
    ) -> bool:
        """Remove a recorded link, the undo for a wrong one. Both episodes are
        untouched; ``old_id`` shows in recall again unless another link still
        hides it. Returns False if no such link existed, and also, changing
        nothing, for a link a team snapshot owns (:meth:`team_owned`) unless
        ``team_override=True``: then the link is removed and recorded as the
        operator's, so no later snapshot adds it back. Audited."""
        old_id = _normalize_supersedes([old_id])[0]
        new_id = _normalize_supersedes([new_id])[0]
        with self._db_boundary("unsupersede"):
            if not self._has_supersessions_table():
                return False
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")  # check and delete under one lock
            if self._team_owned(old_id, new_id):
                if not team_override:
                    if not self._defer_commit:
                        self._conn.commit()
                    return False
                self._conn.execute(
                    "INSERT OR IGNORE INTO team_overrides (old_id, new_id) VALUES (?, ?)",
                    (old_id, new_id))
                self._drop_ownership(old_id, new_id)
            cur = self._conn.execute(
                "DELETE FROM supersessions WHERE old_id = ? AND new_id = ?",
                (old_id, new_id),
            )
            if not self._defer_commit:
                self._conn.commit()
        if cur.rowcount == 0:
            return False
        self._audit_log_after_commit("unsupersede", {
            "old_id": old_id,
            "new_id": new_id,
            "source": source,
        }, method="unsupersede", committed="the link removal", actor=source)
        return True

    def _live_holders(self, key: str, exclude: str | None = None) -> list[Any]:
        """The keyed episodes filling slot ``key`` that no link hides now, newest first
        by the instant their timestamp names, then insertion order. Only keyed episodes
        hold a slot: a keyed episode is replaced only through its key (see
        :meth:`_supersession_problem`), so no outside link reaches into a slot. Runs
        inside the caller's transaction."""
        hide_sql, hide_params = _hidden_by_supersession_sql(None)
        rows = self._conn.execute(
            "SELECT e.rowid AS rn, e.id, e.timestamp FROM state_keys k JOIN episodes e "
            f"ON e.id = k.episode_id WHERE k.key = ? AND e.id != ? AND e.id NOT IN ({hide_sql})",
            [key, exclude or "", *hide_params],
        ).fetchall()
        return sorted(rows, key=lambda r: _instant_key(r["timestamp"], r["rn"]), reverse=True)

    def _state_key_plan(self, ep_id: str, ts: str, key: str) -> list[tuple[str, str]]:
        """The ``(old_id, new_id)`` links that put ``ep_id`` into slot ``key``: of the
        slot's holders plus ``ep_id``, the newest (by the instant a timestamp names, then
        insertion order, so a tie goes to the later write) replaces every other. A
        backdated episode therefore goes under the newest holder, and a slot left with two
        live holders (after an ``unsupersede``) is made whole again. Runs inside the
        caller's write transaction."""
        holders = self._live_holders(key, exclude=ep_id)
        rn = self._conn.execute("SELECT rowid FROM episodes WHERE id = ?", (ep_id,)).fetchone()
        mine = _instant_key(ts, rn[0] if rn else 0)
        everyone = [(mine, ep_id)] + [(_instant_key(r["timestamp"], r["rn"]), r["id"])
                                      for r in holders]
        newest = max(everyone)[1]
        return sorted((i, newest) for _, i in everyone if i != newest)

    def _insert_key_links(
        self, links: list[tuple[str, str]],
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """Insert key links with ``source='state_key'`` (the link's KIND; who asked is in
        the audit event), skipping a pair a team snapshot owns. A wrap-proposed link the
        key confirms is relabelled ``state_key`` (wrap links hide but never serve; a key
        is the writer's claim, so it may).

        ⛔ Every pair passes :meth:`_supersession_problem`'s key-link check here, the
        one place all key links are written (``record``, ``set_state_key``,
        ``clear_state_key``). A refused pair is skipped and both holders stay live (L3
        r1 1009+22, run: ``clear_state_key`` re-formed a slot so an agent episode hid an
        operator one). ``record`` and ``set_state_key`` refuse such a plan before they
        get here; ``clear_state_key`` has already removed rows and cannot.
        Returns ``(written or relabelled, refused)``."""
        made = []
        refused = []
        for old_id, new_id in links:
            if self._team_owned(old_id, new_id):
                continue
            if self._supersession_problem(
                    old_id, new_id, "", "", check_grounds=False, check_order=False,
                    key_link=True):
                refused.append((old_id, new_id))
                continue
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO supersessions (old_id, new_id, source) "
                "VALUES (?, ?, 'state_key')", (old_id, new_id))
            if not cur.rowcount:
                cur = self._conn.execute(
                    "UPDATE supersessions SET source = 'state_key' "
                    "WHERE old_id = ? AND new_id = ? AND source = 'wrap'", (old_id, new_id))
            if cur.rowcount:
                made.append((old_id, new_id))
        return made, refused

    def _apply_state_key(
        self, ep_id: str, key: str, links: list[tuple[str, str]], source: str,
    ) -> list[tuple[str, str]]:
        """Write the key row and the planned links (inside the caller's transaction);
        returns the links actually written."""
        self._conn.execute(
            "INSERT INTO state_keys (episode_id, key) VALUES (?, ?)", (ep_id, key))
        return self._insert_key_links(links)[0]

    def _audit_state_key_links(
        self, key: str | None, links: list[tuple[str, str]], source: str, *, method: str,
    ) -> None:
        for old_id, new_id in links:
            self._audit_log_after_commit("supersede", {
                "old_id": old_id,
                "new_id": new_id,
                "source": source,
                "state_key": key,
            }, method=method, committed="the supersession", actor=source)

    def set_state_key(
        self, episode_id: str, key: str, *, source: str = "agent",
    ) -> list[tuple[str, str]]:
        """Put an existing episode into state slot ``key`` (CAP-04), with the same
        linking rule as ``record(state_key=...)``. Setting the key an episode
        already has changes nothing.

        Returns:
            The ``(old_id, new_id)`` links made (empty when nothing changed).

        Raises:
            ValueError: ``key`` is not a valid key.
            SupersessionError: the episode does not exist, already has a different
                key, or a planned link would close a cycle through links it already
                has. Nothing was written.
        """
        key = normalize_state_key(key)
        episode_id = _normalize_supersedes([episode_id])[0]
        links: list[tuple[str, str]] = []
        problem: str | None = None
        with self._db_boundary("set_state_key"):
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            # ⛔ No raise inside this boundary (see supersede()).
            row = self._conn.execute(
                "SELECT content, timestamp FROM episodes WHERE id = ?", (episode_id,)
            ).fetchone()
            have = self._conn.execute(
                "SELECT key FROM state_keys WHERE episode_id = ?", (episode_id,)
            ).fetchone()
            if row is None:
                problem = f"set_state_key: episode {episode_id!r} does not exist"
            elif have is None and _canonical_utc(row["timestamp"]) != row["timestamp"]:
                problem = (
                    f"set_state_key: {episode_id!r} has timestamp {row['timestamp']!r}, not "
                    "the store's UTC form; a keyed episode needs it so cutoffs and the key "
                    "rule agree on order. Re-record it with state_key="
                )
            elif have is not None and have["key"] != key:
                problem = (
                    f"set_state_key: {episode_id!r} already fills {have['key']!r}; "
                    "unsupersede its links and delete or re-record it to move it"
                )
            elif have is None and self._has_supersessions_table() and self._conn.execute(
                f"SELECT 1 WHERE ? IN ({_hidden_by_supersession_sql(None)[0]})",
                [episode_id, *_hidden_by_supersession_sql(None)[1]],
            ).fetchone():
                problem = (
                    f"set_state_key: {episode_id!r} is already replaced by a newer episode; "
                    "key the current one"
                )
            elif have is None:
                links = self._state_key_plan(episode_id, row["timestamp"], key)
                for old_id, new_id in links:
                    # The key is the grounding and the plan fixed the order (by instant),
                    # so only existence and cycles are checked here.
                    problem = self._supersession_problem(
                        old_id, new_id, "", "", check_grounds=False, check_order=False,
                        key_link=True)
                    if problem:
                        links = []
                        break
                if problem is None:
                    links = self._apply_state_key(episode_id, key, links, source)
            if not self._defer_commit:
                self._conn.commit()
        if problem:
            raise SupersessionError(problem)
        self._audit_state_key_links(key, links, source, method="set_state_key")
        return links

    def clear_state_key(self, episode_id: str, *, source: str = "agent") -> dict[str, Any]:
        """Take an episode OUT of its state slot (CAP-04), the undo for a wrong key:
        its key row goes, every link a key made between it and another holder of the
        same key goes (``source`` ``state_key``, or ``rewired`` through a deleted holder;
        an explicit link and one a team snapshot owns are left), and the slot is
        re-formed so its newest
        live holder replaces the others again. ``unsupersede`` alone does not do this:
        the key row stays, so the next keyed write in that slot hides the episode again.

        A re-formed link the trust rule refuses (the newest holder ranks below an
        older one) is not made: both stay live, listed in ``left_live``.

        Returns:
            ``{"key": <key or None>, "removed": [(old, new), ...], "added": [...],
            "left_live": [...]}``; ``key`` is None (and nothing changed) when the
            episode had no key.
        """
        episode_id = _normalize_supersedes([episode_id])[0]
        out: dict[str, Any] = {"key": None, "removed": [], "added": [], "left_live": []}
        with self._db_boundary("clear_state_key"):
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            have = self._conn.execute(
                "SELECT key FROM state_keys WHERE episode_id = ?", (episode_id,)
            ).fetchone() if self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'state_keys'"
            ).fetchone() else None
            if have is not None:
                key = have["key"]
                out["key"] = key
                for r in self._conn.execute(
                    "SELECT s.old_id, s.new_id FROM supersessions s JOIN state_keys k "
                    "ON k.episode_id = CASE WHEN s.old_id = ? THEN s.new_id ELSE s.old_id END "
                    "WHERE (s.old_id = ? OR s.new_id = ?) AND k.key = ? "
                    "AND s.source IN ('state_key', 'rewired')",
                    (episode_id, episode_id, episode_id, key),
                ).fetchall():
                    if self._team_owned(r["old_id"], r["new_id"]):
                        continue
                    self._conn.execute(
                        "DELETE FROM supersessions WHERE old_id = ? AND new_id = ?",
                        (r["old_id"], r["new_id"]))
                    out["removed"].append((r["old_id"], r["new_id"]))
                self._conn.execute("DELETE FROM state_keys WHERE episode_id = ?", (episode_id,))
                holders = self._live_holders(key)
                if len(holders) > 1:
                    out["added"], out["left_live"] = self._insert_key_links(
                        [(r["id"], holders[0]["id"]) for r in holders[1:]])
            if not self._defer_commit:
                self._conn.commit()
        for old_id, new_id in out["removed"]:
            self._audit_log_after_commit("unsupersede", {
                "old_id": old_id, "new_id": new_id, "source": source, "state_key": out["key"],
            }, method="clear_state_key", committed="the link removal", actor=source)
        self._audit_state_key_links(out["key"], out["added"], source, method="clear_state_key")
        return out

    def state_key_report(self, key: str | None = None) -> list[dict[str, Any]]:
        """Each state key (or just ``key``) with its live holder(s) and the holders
        it has replaced, newest first: the operator's view of what the writer
        claimed (CAP-04). Normally one live holder per key; more than one means a
        link was removed with :meth:`unsupersede`, and the next keyed write in that
        slot replaces them all. Read-only; ``[]`` on a store with no keys."""
        want = normalize_state_key(key) if key is not None else None
        out: list[dict[str, Any]] = []
        with self._db_boundary("state_key_report"), self._read_snapshot():
            if self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'state_keys'"
            ).fetchone() is None:
                return []
            keys = [r[0] for r in self._conn.execute(
                "SELECT DISTINCT key FROM state_keys"
                + (" WHERE key = ?" if want is not None else "") + " ORDER BY key",
                [want] if want is not None else [])]
            for k in keys:
                current = [r["id"] for r in self._live_holders(k)]
                keyed = self._conn.execute(
                    "SELECT e.rowid AS rn, e.id, e.timestamp FROM state_keys s "
                    "JOIN episodes e ON e.id = s.episode_id WHERE s.key = ?", (k,)).fetchall()
                replaced = [r["id"] for r in sorted(
                    keyed, key=lambda r: _instant_key(r["timestamp"], r["rn"]), reverse=True)
                    if r["id"] not in current]
                rows = {}
                want_ids = current + replaced
                for start in range(0, len(want_ids), 500):
                    chunk = want_ids[start:start + 500]
                    rows.update({r["id"]: r for r in self._conn.execute(
                        "SELECT id, timestamp, content FROM episodes WHERE id IN "
                        f"({','.join('?' * len(chunk))})", chunk)})
                out.append({
                    "key": k,
                    "current": [dict(rows[i]) for i in current if i in rows],
                    "replaced": [dict(rows[i]) for i in replaced if i in rows],
                })
        return out

    def _remember_team_entries(self, items: Iterable[tuple[Any, Any, Any]]) -> None:
        """Record ``(entry_id, hash, episode_id)`` in ``team_entries``. The first
        hash recorded for an entry id is kept (the first importer of an id wins);
        a later write with the same hash only moves ``episode_id``. Items whose
        fields are not all strings are skipped. Runs inside the caller's
        transaction."""
        self._conn.executemany(
            "INSERT INTO team_entries (entry_id, hash, episode_id) VALUES (?, ?, ?) "
            "ON CONFLICT(entry_id) DO UPDATE SET episode_id = excluded.episode_id "
            "WHERE team_entries.hash = excluded.hash "
            "AND team_entries.episode_id != excluded.episode_id",
            [t for t in items if all(isinstance(v, str) for v in t)],
        )

    def _remember_chain(self, lines: Iterable[tuple[Any, Any, Any]]) -> None:
        """Record ``(hash, prev, source)`` ledger lines in ``team_chain``; a line whose
        predecessor is not known is left out, never taken for a root, and so is one
        whose ``hash`` or ``prev`` is not a hash. A source that is not
        ``team:<handle>`` is recorded as ``team:``, so no free text enters the table."""
        self._conn.executemany(
            "INSERT OR IGNORE INTO team_chain (hash, prev, source) VALUES (?, ?, ?)",
            [(ln[0], ln[1], ln[2] if isinstance(ln[2], str) and _TEAM_SOURCE.fullmatch(ln[2])
              else "team:")
             for ln in lines if isinstance(ln[0], str) and isinstance(ln[1], str)
             and _LEDGER_HASH.fullmatch(ln[0]) and (not ln[1] or _LEDGER_HASH.fullmatch(ln[1]))])

    def _remember_team_rows(self, rows: Iterable[sqlite3.Row], removal: str = "auto") -> None:
        """Before episodes are removed: record the ledger id of each imported team
        row among them, and how it went (``removal``: ``'operator'`` only for a
        delete the CLI confirmed, else ``'auto'``). A v2 import never brings a
        recorded entry back; a v3 replace brings back an entry its stream enforces
        unless an operator removed it."""
        items = []
        for row in rows:
            if not str(row["source"]).startswith("team:"):
                continue
            try:
                team = json.loads(row["metadata"]).get("team")
            except (TypeError, ValueError, AttributeError):
                continue
            if isinstance(team, dict):
                items.append((team.get("entry_id"), team.get("hash"), row["id"]))
                self._remember_chain([(team.get("hash"), team.get("prev"), row["source"])])
        if items:
            self._remember_team_entries(items)
            # By entry id: the kind is read only once no stored copy of the entry
            # remains, whichever copy team_entries.episode_id last named.
            self._conn.executemany(
                "UPDATE team_entries SET removal = CASE WHEN removal = 'operator' "
                "THEN removal ELSE ? END WHERE entry_id = ?",
                [(removal, t[0]) for t in items if all(isinstance(v, str) for v in t)])

    def import_team_snapshot(
        self,
        records: list[dict[str, Any]],
        *,
        key: str,
        root: str,
        prev_root: str,
        epoch: str,
        repin_n: int,
        pos: int,
        seq: int,
        judged: str,
        complete: bool,
        enforced: dict[str, list[str]],
        honours: list[tuple[str, str]],
        seen: Iterable[tuple[str, str]] = (),
        unmappable: Iterable[dict[str, Any]] = (),
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Import a v3 team stream: the episodes, then, when
        the stream is complete, ``judged == "full"`` and wins on order, REPLACE the
        team state this ``key`` owns with the stream's verdict, in ONE write
        transaction. ``enforced`` maps each enforced ledger id to its hash(es) (two
        hashes = a live twin); ``honours`` lists the honoured pairs as ``(target,
        linker)`` ledger ids; ``seen`` is ``(id, hash)`` of every verified line in any
        envelope; ``unmappable`` the enforced lines the
        reader refused.

        - Order: a key new to the store, or whose ``repin_n`` differs from the one
          stored (bumped, or lower: a restored state), replaces; so does a new
          ``epoch``; otherwise ``(pos, seq)`` must exceed the key's own and the
          ACTIVE key's of this root and epoch.
        - A known key arriving with another ``root`` moves only when ``prev_root`` is
          the root stored for it; any other root change is a key collision
          (``partial_stream``, its rows untouched).
        - Every replace takes over every other key of this root, and every key owning
          a non-rewired row whose linker is a line of this stream by ``(entry_id, hash)``.
        - Inside the replace: owned rows missing while both episodes exist become
          operator overrides; then the episodes import (an enforced entry with no
          episode comes back unless an operator removed it; a stored copy whose hash
          no enforced line carries is replaced: its metadata when the text and
          timestamp are the same (``rehashed``), else by a NEW episode linked
          over it by a link this key owns (``replaced``)); then removals; then
          additions (existence, cycle and trust checks).
        - The first replace on a root with no snapshot adopts each unowned
          ``team:`` row whose target is enforced and whose linker is a line of this
          stream by ``(entry_id, hash)``; rewired rows are never adopted. Wanted
          pairs with no row are added and reported as ``links_added_legacy``.
        - wanted = honoured pairs whose linker is stored with an enforced hash and
          whose target is the one stored episode with that id, minus overrides; an
          owned row stays when wanted, when its target is not enforced, or when a
          pair it stands in for is honoured. Operator rows are never touched.
        """
        if dry_run and self._defer_commit:
            raise ValueError("import_team_snapshot: dry_run cannot run inside a batch")
        seen = set(seen)
        unmappable = list(unmappable)
        rep: dict[str, Any] = {
            "snapshot": "replaced", "links_added": [], "links_added_legacy": [],
            "links_removed": [], "links_refused": [], "links_adopted": 0,
            "overrides_recorded": [], "stream_problems": [], "stream_notes": [],
            "unmappable": [],
            "reimported": [], "rehashed": [], "replaced": [],
        }
        notes: list[tuple[str, str, str]] = []
        with self._db_boundary("import_team_snapshot"):
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            session_id = self._current_session_id()
            mine = self._conn.execute(
                "SELECT * FROM team_snapshot WHERE key = ?", (key,)).fetchone()
            same_root = self._conn.execute(
                "SELECT * FROM team_snapshot WHERE root = ? AND key != ?",
                (root, key)).fetchall()
            moved = mine is not None and mine["root"] != root
            status = None
            if not complete:
                status = "incomplete_stream"
            elif judged != "full":
                status = "partial_stream"
            elif moved and prev_root != mine["root"]:
                status = "partial_stream"
                rep["stream_problems"].append(
                    f"key {key!r} is stored for another ledger root and this stream does "
                    "not name that root as its previous one (a copied or reused state "
                    "file); nothing was replaced")
            elif not self._snapshot_is_newer(mine, same_root, epoch, repin_n, pos, seq):
                status = "stale_stream"
                blockers = [r["key"] for r in same_root if r["active"]
                            and r["epoch"] == epoch and (pos, seq) <= (r["pos"], r["seq"])]
                if blockers:
                    rep["stream_notes"].append(
                        f"not replaced: the active key {blockers[0]!r} holds a later view "
                        f"of this ledger; if that clone is gone or behind a host rewrite, "
                        + self._how_to("team-forget-key "
                                       + ("-- " if blockers[0].startswith("-") else "")
                                       + _shell_word(blockers[0]),
                                       f"team_forget_key({blockers[0]!r})") + " releases it")
            rep["snapshot"] = status or "replaced"
            by_entry, gone = self._team_held()
            if status is None:
                takers = self._snapshot_takeover_keys(key, same_root, by_entry, seen)
                rep["overrides_recorded"] = self._snapshot_operator_removals(
                    [key, *takers] if mine is not None else takers)
                final = {r[0] for r in self._conn.execute(
                    "SELECT entry_id FROM team_entries WHERE removal = 'operator'")}
                ins = self._insert_team_episodes(
                    records, by_entry, gone, session_id, replace=enforced, final=final,
                    root=root, takers=takers, blocked={u["id"] for u in unmappable})
                rep["reimported"] = ins["reimported"]
                rep["rehashed"] = ins["replaced"]
                rep["replaced"] = [{k: item[k] for k in ("id", "old", "new", "revived")}
                                   for item in ins["superseded"]]
                for u in unmappable:
                    twin = by_entry.get(u["id"])
                    stale = twin is not None and u.get("verified", True) \
                        and twin["hash"] != u["hash"] \
                        and twin["hash"] not in enforced.get(u["id"], ()) \
                        and not self._enforced_elsewhere(u["id"], twin["hash"], root, takers)
                    rep["unmappable"].append({**u, **({"stale_twin": twin["ep"]}
                                                      if stale and twin else {})})
                    notes.append(("unmappable", u["id"], u["reason"][:200]))
                    if stale and twin is not None:
                        self._flag_stale_twin(twin)
                self._snapshot_replace(
                    rep, notes, by_entry, key,
                    mine is None and not same_root, takers, enforced, honours,
                    seen, {u["id"] for u in rep["unmappable"]})
                self._conn.execute(
                    "UPDATE team_snapshot SET active = 0 WHERE root = ?", (root,))
                if takers:
                    marks = ",".join("?" * len(takers))
                    self._conn.execute(
                        f"UPDATE team_snapshot SET active = 0 WHERE key IN ({marks})", takers)
                    for table in ("team_snapshot_enforced", "team_snapshot_notes"):
                        self._conn.execute(
                            f"DELETE FROM {table} WHERE key IN ({marks})", takers)
                self._conn.execute(
                    "INSERT OR REPLACE INTO team_snapshot "
                    "(key, root, epoch, repin_n, pos, seq, active) "
                    "VALUES (?, ?, ?, ?, ?, ?, 1)",
                    (key, root, epoch, repin_n, pos, seq),
                )
                self._conn.execute("DELETE FROM team_snapshot_enforced WHERE key = ?", (key,))
                self._conn.executemany(
                    "INSERT OR IGNORE INTO team_snapshot_enforced (key, entry_id, hash) "
                    "VALUES (?, ?, ?)",
                    [(key, e, h) for e, hs in enforced.items() for h in hs])
                self._conn.execute("DELETE FROM team_snapshot_notes WHERE key = ?", (key,))
                self._conn.executemany(
                    "INSERT INTO team_snapshot_notes (key, kind, entry_id, detail) "
                    "VALUES (?, ?, ?, ?)", [(key, *n) for n in notes])
            else:
                ins = self._insert_team_episodes(records, by_entry, gone, session_id)
                rep["unmappable"] = [u for u in unmappable
                                     if not (u["id"] in by_entry
                                             and by_entry[u["id"]]["hash"] == u["hash"])]
            if dry_run:
                self._conn.rollback()
            elif not self._defer_commit:
                self._conn.commit()
        if not dry_run:
            for item in ins["imported"]:
                self._audit_log_after_commit("record", {
                    "episode_id": item["episode"], "type": item["type"],
                    "content_hash": self._content_hash(item["content"]),
                    "source": item["source"],
                }, method="import_team_snapshot", committed="the episode",
                    actor=item["source"])
            for item in ins["replaced_audit"]:
                self._audit_log_after_commit("record", {
                    "episode_id": item["episode"], "type": item["type"],
                    "content_hash": self._content_hash(item["content"]),
                    "source": item["source"],
                }, method="import_team_snapshot", committed="the new hash of an unchanged episode",
                    actor=item["source"])
            for item in ins["superseded"]:
                self._audit_log_after_commit("record", {
                    "episode_id": item["new"], "type": item["type"],
                    "content_hash": self._content_hash(item["content"]),
                    "source": item["source"], "replaces_episode": item["old"],
                    **({"revived": True} if item["revived"] else {}),
                }, method="import_team_snapshot",
                    committed="the entry's move to this episode", actor=item["source"])
            for link in rep["links_added"] + rep["links_added_legacy"]:
                self._audit_log_after_commit("supersede", {
                    "old_id": link["old"], "new_id": link["new"], "source": link["source"],
                }, method="import_team_snapshot", committed="the supersession",
                    actor=link["source"])
            for link in rep["links_removed"]:
                self._audit_log_after_commit("unsupersede", {
                    "old_id": link["old"], "new_id": link["new"],
                    "source": "team-snapshot",
                }, method="import_team_snapshot", committed="the link removal",
                    actor="team-snapshot")
        rep.update({"imported": ins["imported"], "already_present": ins["already"],
                    "conflicts": ins["conflicts"], "already_removed": ins["removed"]})
        return rep

    @staticmethod
    def _snapshot_is_newer(
        mine: sqlite3.Row | None, others: list[sqlite3.Row],
        epoch: str, repin_n: int, pos: int, seq: int,
    ) -> bool:
        """``others``: the OTHER keys stored for this stream's root."""
        if mine is None or mine["repin_n"] != repin_n:
            # A key's FIRST replace, a bumped repin_n (the operator's (a)), or a lower one
            # (its state restored or copied): the clone that exists now takes over.
            return True
        if mine["epoch"] == epoch and (pos, seq) <= (mine["pos"], mine["seq"]):
            return False  # this key already sent this view or a later one (codex L3 r1)
        active = [r for r in others if r["active"]]
        if mine["active"]:
            active.append(mine)
        if all(r["epoch"] != epoch for r in active):
            return True  # a repin or distrust: the new epoch wins
        # Inactive keys export nothing any more: their high-water mark blocks no one.
        return all((pos, seq) > (r["pos"], r["seq"])
                   for r in active if r["epoch"] == epoch and r["key"] != mine["key"])

    def _snapshot_takeover_keys(
        self, key: str, same_root: list[sqlite3.Row],
        by_entry: dict[str, dict[str, Any]], seen: set[tuple[str, str]],
    ) -> list[str]:
        """Keys this replace takes over: every other key of the root, and every key
        owning a NON-rewired row whose physical LINKER is a line of this stream by
        ``(entry_id, hash)`` (a target alone proves nothing: rulings are copied
        between ledgers). A rewired row never takes a key over (the operator 2026-10-06:
        its provenance spiralled through three review rounds; deleted, not guarded)."""
        out = {r["key"] for r in same_root}
        line_of = {v["ep"]: (e, v["hash"]) for e, v in by_entry.items()}
        for r in self._conn.execute(
                "SELECT DISTINCT o.key, o.new_id FROM team_snapshot_rows o "
                "JOIN supersessions s ON s.old_id = o.old_id AND s.new_id = o.new_id "
                "WHERE o.key != ? AND s.source != 'rewired'", (key,)).fetchall():
            if r["key"] not in out and line_of.get(r["new_id"]) in seen:
                out.add(r["key"])
        return sorted(out)

    def _enforced_elsewhere(self, entry_id: str, hash_: Any, root: str,
                            takers: list[str] | None = None) -> bool:
        """True when an ACTIVE key of another ledger root, other than one this replace
        takes over, enforces this exact copy: a stream must never rewrite or flag
        another ledger's current entry."""
        for r in self._conn.execute(
            "SELECT se.key FROM team_snapshot_enforced se JOIN team_snapshot ts "
            "ON ts.key = se.key AND ts.active = 1 AND ts.root != ? "
            "WHERE se.entry_id = ? AND se.hash = ?", (root, entry_id, hash_)
        ).fetchall():
            if r[0] not in (takers or ()):
                return True
        return False

    def _flag_stale_twin(self, twin: dict[str, Any]) -> None:
        """A stored copy of an id whose enforced line cannot be mapped: say so in its
        text, once, so it does not read as the ledger's current entry."""
        mark = _STALE_TWIN_MARK
        row = self._conn.execute(
            "SELECT content FROM episodes WHERE id = ?", (twin["ep"],)).fetchone()
        if row is not None and not str(row["content"]).startswith(mark):
            self._conn.execute("UPDATE episodes SET content = ? WHERE id = ?",
                               (mark + row["content"], twin["ep"]))

    def _snapshot_operator_removals(self, owner_keys: list[str]) -> list[dict[str, str]]:
        """Owned rows that no longer exist while both episodes still do were removed
        by someone (any anneal version): record an override and drop ownership."""
        if not owner_keys:
            return []
        marks = ",".join("?" * len(owner_keys))
        gone_rows = self._conn.execute(
            f"""SELECT DISTINCT o.old_id, o.new_id FROM team_snapshot_rows o
                WHERE o.key IN ({marks})
                AND NOT EXISTS (SELECT 1 FROM supersessions s
                                WHERE s.old_id = o.old_id AND s.new_id = o.new_id)
                AND EXISTS (SELECT 1 FROM episodes e WHERE e.id = o.old_id)
                AND EXISTS (SELECT 1 FROM episodes e WHERE e.id = o.new_id)""",
            owner_keys,
        ).fetchall()
        out = []
        for r in gone_rows:
            self._conn.execute(
                "INSERT OR IGNORE INTO team_overrides (old_id, new_id) VALUES (?, ?)",
                (r["old_id"], r["new_id"]))
            self._drop_ownership(r["old_id"], r["new_id"])
            out.append({"old": r["old_id"], "new": r["new_id"]})
        return out

    def _team_owned(self, old_id: str, new_id: str) -> bool:
        try:
            return self._conn.execute(
                "SELECT 1 FROM team_snapshot_rows WHERE old_id = ? AND new_id = ?",
                (old_id, new_id)).fetchone() is not None
        except sqlite3.OperationalError:  # a read-only open of an older store
            return False

    def team_owned(self, *, old_id: str, new_id: str) -> bool:
        """True when a team snapshot owns the link ``old_id`` <- ``new_id`` (it
        mirrors the team ledger, and library supersede/unsupersede leave it alone)."""
        old_id = _normalize_supersedes([old_id])[0]
        new_id = _normalize_supersedes([new_id])[0]
        with self._db_boundary("supersession_exists"):
            return self._team_owned(old_id, new_id)

    def team_snapshot_status(self) -> dict[str, Any]:
        """The team snapshot keys and what they own; what each key's last stream
        could not mirror (``notes``: unmappable lines, refused cycles, target ids held
        by several episodes); how many team episodes retention keeps for an active
        key; and 'rewired' rows hiding a team episode that no snapshot owns (never
        adopted, so they stay as they are until removed by hand). Read-only."""
        empty = {"keys": [], "overrides": 0, "unmanaged_rewired": 0, "notes": [],
                 "protected_episodes": 0}
        with self._db_boundary("status"), self._read_snapshot():
            try:
                keys = [dict(r) | {"owned": self._conn.execute(
                    "SELECT COUNT(*) FROM team_snapshot_rows WHERE key = ?",
                    (r["key"],)).fetchone()[0]}
                    for r in self._conn.execute(
                        "SELECT key, root, epoch, repin_n, pos, seq, active "
                        "FROM team_snapshot ORDER BY root, key").fetchall()]
                overrides = self._conn.execute(
                    "SELECT COUNT(*) FROM team_overrides").fetchone()[0]
                # Any unowned rewired row that hides a team entry, whatever its
                # linker is (seam doc L3 1006, codex: A(team) -> C(local) was
                # uncounted). A team entry is what the importer treats as one: a
                # ``team:`` source AND metadata carrying a string ``team.entry_id``
                # (L3 1007, codex: a label alone is not one). Checked here in Python,
                # as ``_team_held`` does, so no JSON1 function can fail the query.
                unmanaged = sum(
                    1 for (meta,) in self._conn.execute(
                        """SELECT e.metadata FROM supersessions s
                           JOIN episodes e ON e.id = s.old_id
                           WHERE s.source = 'rewired'
                           AND e.source >= 'team:' AND e.source < 'team;'
                           AND NOT EXISTS (SELECT 1 FROM team_snapshot_rows o
                                           WHERE o.old_id = s.old_id
                                           AND o.new_id = s.new_id)""")
                    if _team_entry_id_of(meta) is not None)
                notes = [dict(r) for r in self._conn.execute(
                    "SELECT key, kind, entry_id, detail FROM team_snapshot_notes "
                    "ORDER BY key, kind, entry_id").fetchall()]
                protected = self._conn.execute(
                    _PROTECTED_TEAM_EPISODES.replace("SELECT te.episode_id",
                                                     "SELECT COUNT(DISTINCT te.episode_id)")
                ).fetchone()[0]
            except sqlite3.OperationalError:
                return empty
        return {"keys": keys, "overrides": overrides, "unmanaged_rewired": unmanaged,
                "notes": notes, "protected_episodes": protected}

    def team_forget_key(self, key: str) -> int:
        """Release a snapshot key: its record and its ownership go; the links stay in
        place, unowned, until another key of the same ledger adopts or drops them.
        Returns how many rows it owned."""
        with self._db_boundary("supersession_repair"):
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            n = self._conn.execute(
                "DELETE FROM team_snapshot_rows WHERE key = ?", (key,)).rowcount
            for table in ("team_snapshot", "team_snapshot_enforced", "team_snapshot_notes"):
                self._conn.execute(f"DELETE FROM {table} WHERE key = ?", (key,))
            if not self._defer_commit:
                self._conn.commit()
        return n

    def _drop_ownership(self, old_id: str, new_id: str) -> None:
        self._conn.execute(
            "DELETE FROM team_snapshot_rows WHERE old_id = ? AND new_id = ?",
            (old_id, new_id))
        self._conn.execute(
            "DELETE FROM rewire_origin WHERE old_id = ? AND new_id = ?", (old_id, new_id))

    def _released_reverse_hint(self, old: str, new: str) -> str:
        """For a refused link ``old`` <- ``new`` between two texts of one entry: when
        the reverse link ``new`` -> ``old`` exists, no key owns it (team-forget-key
        leaves its links so; the operator holds them, the augmentation exception)
        and removing it is what lets this link pass, the one command that ends the
        refusal; else "". Measured, not inferred (L3 r4 1009+30): the removal is
        tried inside a savepoint and rolled back."""
        conn = self._conn
        if not conn.execute("SELECT 1 FROM supersessions WHERE old_id = ? AND new_id = ?",
                            (new, old)).fetchone() or self._team_owned(new, old):
            return ""
        # Undone on the normal path only. An exception propagates as it is: the
        # caller's boundary rolls back the whole transaction, savepoint included,
        # as record_state_key's does (L3 r5 codex, run: a ROLLBACK TO in a finally
        # raised "no such savepoint" over the original error).
        conn.execute("SAVEPOINT released_reverse")
        conn.execute("DELETE FROM supersessions WHERE old_id = ? AND new_id = ?",
                     (new, old))
        content, ts = conn.execute("SELECT content, timestamp FROM episodes "
                                   "WHERE id = ?", (new,)).fetchone()
        clear = self._supersession_problem(old, new, content, ts,
                                           check_grounds=False, check_order=False) is None
        conn.execute("ROLLBACK TO released_reverse")
        conn.execute("RELEASE released_reverse")
        if not clear:
            return ""
        return (f"; the link {new} -> {old} is no key's, and removing it ends this: "
                + self._how_to(f"unsupersede --old {new} --new {old}",
                               f"unsupersede(old_id={new!r}, new_id={old!r})"))

    def _trust_raise_hint(self, holder: str, old_id: str, new_id: str) -> str:
        """For a key link ``old_id -> new_id`` refused: the command that raises
        ``holder``, only when it is the replacing end, the raise is above its stored
        class (never a command that lowers it) and its derivation lets the raised
        class take effect. Otherwise "". Runs inside the caller's transaction."""
        if holder != new_id:
            return ""  # the holder is the one that outranks: raising it helps nothing
        need = self.effective_trust_map([old_id]).get(old_id, DEFAULT_TRUST)
        stored = self.trust_map([holder]).get(holder, DEFAULT_TRUST)
        edges = self.derived_edges([holder]).get(holder, [])
        live = self.effective_trust_map([src for src, gone in edges if gone is None])
        reached = _corroborative_trust(
            need, [gone or live.get(src, DEFAULT_TRUST) for src, gone in edges])
        if trust_rank(need) <= trust_rank(stored) or trust_rank(reached) < trust_rank(need):
            return ""
        return ("the operator can raise it with "
                + self._how_to(f"trust {holder} {need}",
                               f"set_trust({holder!r}, {need!r})")
                + "; ")

    def _how_to(self, command: str, call: str) -> str:
        """An operator's next step for a message: the command line, naming this store,
        or for an in-memory store, which no command can open, the library call."""
        if self._in_memory:
            return f"the library's `store.{call}`"
        from .continuity import _db_arg
        return f"`anneal-memory --db {_db_arg(self)} {command}`"

    def _snapshot_replace(
        self, rep: dict[str, Any], notes: list[tuple[str, str, str]],
        by_entry: dict[str, dict[str, Any]], key: str, legacy: bool,
        takers: list[str], enforced: dict[str, list[str]],
        honours: list[tuple[str, str]], seen: set[tuple[str, str]],
        unmappable_ids: set[str],
    ) -> None:
        conn = self._conn
        if takers:  # one active key per ledger: this key takes over their rows
            marks = ",".join("?" * len(takers))
            conn.execute(
                f"INSERT OR IGNORE INTO team_snapshot_rows (key, old_id, new_id) "
                f"SELECT ?, old_id, new_id FROM team_snapshot_rows WHERE key IN ({marks})",
                [key, *takers])
            conn.execute(f"DELETE FROM team_snapshot_rows WHERE key IN ({marks})", takers)
        ep_entry = {v["ep"]: e for e, v in by_entry.items()}
        line_of = {v["ep"]: (e, v["hash"]) for e, v in by_entry.items()}
        # Rows an entry left for a later copy (slice (A), the operator 2026-10-09): each is
        # hidden by the entry's current episode, derived on every replace like any
        # honoured pair, so a refusal is re-checked and a re-imported head re-linked.
        retired = self._team_retired()

        if legacy:
            adopt = set()
            for r in conn.execute(
                "SELECT s.old_id, s.new_id, s.source FROM supersessions s "
                "WHERE NOT EXISTS (SELECT 1 FROM team_snapshot_rows o "
                "WHERE o.old_id = s.old_id AND o.new_id = s.new_id)"
            ).fetchall():
                if ep_entry.get(r["old_id"]) not in enforced:
                    continue
                # Only a ``team:``-labelled row whose physical linker is a line of
                # this stream by (entry_id, hash), enforced or not. A label alone is
                # a name, not provenance, and an id alone matches a twin. A rewired
                # row is never adopted: it stays unmanaged and team-status counts it.
                if str(r["source"]).startswith("team:") \
                        and line_of.get(r["new_id"]) in seen:
                    adopt.add((r["old_id"], r["new_id"]))
            conn.executemany(
                "INSERT OR IGNORE INTO team_snapshot_rows (key, old_id, new_id) VALUES (?, ?, ?)",
                [(key, o, n) for o, n in adopt])
            rep["links_adopted"] = len(adopt)
        overrides = {(r[0], r[1]) for r in conn.execute(
            "SELECT old_id, new_id FROM team_overrides").fetchall()}
        # The linker maps by (entry_id, hash); the target by id, whatever its hash,
        # unless several stored episodes carry that id. An id
        # enforced with two hashes (a live twin) maps no linker: never pinned.
        linker_ep = {e: v["ep"] for e, v in by_entry.items()
                     if [v["hash"]] == enforced.get(e)}
        honoured = set(honours)
        wanted: dict[tuple[str, str], tuple[str, str]] = {}
        for old_ep, entry in sorted(retired.items()):
            head = linker_ep.get(entry)
            if head is None:
                if entry not in by_entry and not conn.execute(
                        "SELECT 1 FROM supersessions WHERE old_id = ?", (old_ep,)).fetchone():
                    notes.append(("retired_shown", entry,
                                  f"{old_ep} is an earlier text of this entry, which this "
                                  "store no longer holds; it shows in recall"))
                continue
            if by_entry[entry].get("n", 1) > 1:
                notes.append(("several_episodes", entry, f"earlier text {old_ep} stays shown"))
                continue
            if (old_ep, head) not in overrides:
                wanted[(old_ep, head)] = (entry, entry)
        for target, linker in honours:
            if linker not in linker_ep or target not in by_entry:
                continue
            if by_entry[target].get("n", 1) > 1:
                notes.append(("several_episodes", target, f"honoured by {linker}"))
                continue
            pair = (by_entry[target]["ep"], linker_ep[linker])
            if pair not in overrides:
                wanted[pair] = (target, linker)
        owned = {(r[0], r[1]) for r in conn.execute(
            "SELECT old_id, new_id FROM team_snapshot_rows WHERE key = ?", (key,)).fetchall()}
        for old, new in sorted(owned):
            if (old, new) in wanted or (ep_entry.get(old) or retired.get(old)) not in enforced:
                continue
            if ({ep_entry.get(new)} | {r[0] for r in conn.execute(
                    "SELECT standin_new FROM rewire_origin WHERE old_id = ? AND new_id = ?",
                    (old, new)).fetchall()}) & unmappable_ids:
                continue  # its linker's verdict cannot be read: rows it linked stay
            if any((so, sn) in honoured for so, sn in conn.execute(
                    "SELECT standin_old, standin_new FROM rewire_origin "
                    "WHERE old_id = ? AND new_id = ?", (old, new)).fetchall()):
                continue
            conn.execute("DELETE FROM team_snapshot_rows WHERE key = ? AND old_id = ? "
                         "AND new_id = ?", (key, old, new))
            if conn.execute("SELECT 1 FROM team_snapshot_rows WHERE old_id = ? "
                            "AND new_id = ?", (old, new)).fetchone():
                continue  # another key still owns it
            conn.execute("DELETE FROM supersessions WHERE old_id = ? AND new_id = ?",
                         (old, new))
            conn.execute("DELETE FROM rewire_origin WHERE old_id = ? AND new_id = ?",
                         (old, new))
            rep["links_removed"].append({"old": old, "new": new,
                                         "target": ep_entry.get(old),
                                         "linker": ep_entry.get(new)})
        for (old, new), (target, linker) in sorted(wanted.items()):
            if conn.execute(
                    "SELECT 1 FROM team_snapshot_rows WHERE key = ? AND old_id = ? "
                    "AND new_id = ?", (key, old, new)).fetchone():
                continue  # owned and wanted: stays
            row = conn.execute("SELECT 1 FROM supersessions WHERE old_id = ? AND new_id = ?",
                               (old, new)).fetchone()
            if row is not None:
                if conn.execute("SELECT 1 FROM team_snapshot_rows WHERE old_id = ? "
                                "AND new_id = ?", (old, new)).fetchone():
                    conn.execute("INSERT OR IGNORE INTO team_snapshot_rows "
                                 "(key, old_id, new_id) VALUES (?, ?, ?)", (key, old, new))
                continue  # an operator's row: theirs
            lk = by_entry[linker]
            # v3 add-checks: existence and cycle only.
            problem = self._supersession_problem(old, new, lk["content"], lk["ts"],
                                                 check_grounds=False, check_order=False)
            if problem:
                hint = self._released_reverse_hint(old, new) if linker == target else ""
                rep["links_refused"].append({"id": linker, "target": target,
                                             "old": old, "new": new,
                                             "reason": problem + hint})
                notes.append(("refused", linker,
                              f"over {target}: {problem}"[:max(0, 300 - len(hint))] + hint))
                continue
            conn.execute("INSERT INTO supersessions (old_id, new_id, source) VALUES (?, ?, ?)",
                         (old, new, lk["source"]))
            conn.execute("INSERT OR IGNORE INTO team_snapshot_rows (key, old_id, new_id) "
                         "VALUES (?, ?, ?)", (key, old, new))
            rep["links_added_legacy" if legacy else "links_added"].append(
                {"id": linker, "target": target, "old": old, "new": new,
                 "source": lk["source"]})

    def _team_held(self) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
        """Inside the caller's write transaction: ``(by_entry, gone)``. ``by_entry`` maps
        each ledger id a stored ``team:`` episode carries to what the import needs of
        it; ``gone`` maps each ledger id this store imported and no longer holds to its
        first recorded hash. Back-fills ``team_entries`` for rows imported before it."""
        # ';' is the character after ':', so this range is every 'team:*'
        # source and uses idx_episodes_source.
        by_entry: dict[str, dict[str, Any]] = {}
        for row in self._conn.execute(
            "SELECT id, source, timestamp, type, content, metadata FROM episodes "
            "WHERE source >= 'team:' AND source < 'team;' ORDER BY timestamp, id"
        ).fetchall():
            try:
                root = json.loads(row["metadata"])
            except (TypeError, ValueError):
                continue
            team = root.get("team") if isinstance(root, dict) else None
            if isinstance(team, dict) and isinstance(team.get("entry_id"), str):
                kind = team.get("kind")
                owner = team.get("owner")
                n = by_entry.get(team["entry_id"], {}).get("n", 0) + 1
                by_entry[team["entry_id"]] = {
                    "n": n,
                    "ep": row["id"], "hash": team.get("hash"),
                    "kind": kind if isinstance(kind, str) else None,
                    "owner": owner if isinstance(owner, str) else None,
                    "prev": team.get("prev"),
                    "retire": team.get("type") == "retire",
                    "words": str(team.get("words") or "").strip(),
                    "content": row["content"], "ts": row["timestamp"],
                    "source": row["source"], "type": row["type"],
                }
        # Entries imported before 0.9.40 have no team_entries row yet.
        self._remember_team_entries(
            (eid, k["hash"], k["ep"]) for eid, k in by_entry.items()
        )
        # Imported once and no stored team row carries it now (pruned, deleted,
        # or its row altered): ledger id -> first hash. Judged by entry id, never
        # by episode id, which is 32 bits and can be reused by another episode.
        gone: dict[str, str] = {
            r["entry_id"]: r["hash"]
            for r in self._conn.execute(
                "SELECT entry_id, hash FROM team_entries"
            ).fetchall()
            if r["entry_id"] not in by_entry
        }
        return by_entry, gone

    def _insert_team_episodes(
        self, records: list[dict[str, Any]], by_entry: dict[str, dict[str, Any]],
        gone: dict[str, str], session_id: str | None, *,
        replace: dict[str, list[str]] | None = None, final: frozenset[str] | set[str] = frozenset(),
        root: str = "", takers: list[str] | None = None, blocked: set[str] | None = None,
    ) -> dict[str, Any]:
        """Inside the caller's write transaction: insert each record not held, keyed by
        ledger id (a held id with another hash is a conflict; a removed id stays
        removed). Updates ``by_entry`` in place. Returns ``imported``, ``already``,
        ``conflicts``, ``removed``, ``fresh`` (the ledger ids inserted), ``reimported``,
        ``replaced`` (same text, new hash: the row's hash only), ``replaced_audit``
        and ``superseded`` (changed text: a new episode, see below).

        ``replace`` (a v3 replace: the enforced ids and their
        hashes; every record is enforced): a removed id comes back unless it is in
        ``final`` (an operator's delete), and a stored copy whose hash no enforced line
        carries is replaced. While both copies are enforced (a live twin) the stored one
        stays and the conflict is reported.

        ⛔ An episode id names one text (it is derived from it), so a replace that
        changes the text, timestamp, type or source never rewrites the stored row: the
        enforced copy becomes another episode (:meth:`_supersede_team_episode`), which
        :meth:`_snapshot_replace` links over the old one, and the old row keeps its id,
        text, trust, derivations, grounding and links (the operator 2026-10-09, (A); codex L3
        r2 1009+22, run: a save validated against the old text committed grounding on
        an id the import had rewritten)."""
        imported: list[dict[str, str]] = []
        already: list[str] = []
        conflicts: list[dict[str, str]] = []
        removed: list[str] = []
        fresh: set[str] = set()
        reimported: list[str] = []
        replaced: list[str] = []
        replaced_audit: list[dict[str, Any]] = []
        superseded: list[dict[str, Any]] = []
        for rec in records:
            known = by_entry.get(rec["entry_id"])
            if known is not None:
                if known["hash"] == rec["hash"]:
                    already.append(rec["entry_id"])
                    if replace is not None and known.get("n", 1) == 1 \
                            and str(known["content"]).startswith(_STALE_TWIN_MARK):
                        # the copy is current again: the stale-twin flag goes
                        self._conn.execute("UPDATE episodes SET content = ? WHERE id = ?",
                                           (rec["content"], known["ep"]))
                        known["content"] = rec["content"]
                elif (replace is not None and known.get("n", 1) == 1
                      and replace.get(rec["entry_id"]) == [rec["hash"]]
                      and rec["entry_id"] not in (blocked or ())
                      and not self._enforced_elsewhere(rec["entry_id"], known["hash"], root,
                                                       takers)):
                    # one authoritative hash (no unmappable line names the id), and
                    # no other ledger's active key enforces the stored copy
                    text = str(known["content"])
                    if text.startswith(_STALE_TWIN_MARK):
                        text = text[len(_STALE_TWIN_MARK):]
                    if (text, known["ts"], known["type"], known["source"]) == (
                            rec["content"], rec["timestamp"], rec["type"], rec["source"]):
                        self._rehash_team_episode(rec, known)
                        replaced.append(rec["entry_id"])
                        replaced_audit.append({"episode": known["ep"], "type": rec["type"],
                                               "content": rec["content"],
                                               "source": rec["source"]})
                    else:
                        superseded.append(self._supersede_team_episode(
                            rec, known, session_id))
                else:
                    conflicts.append({
                        "id": rec["entry_id"], "stored_hash": str(known["hash"]),
                        "offered_hash": rec["hash"],
                    })
                continue
            back = replace is not None and rec["entry_id"] in gone \
                and rec["entry_id"] not in final
            if rec["entry_id"] in gone and not back:
                if gone[rec["entry_id"]] == rec["hash"]:
                    if rec["entry_id"] not in removed:
                        removed.append(rec["entry_id"])
                else:
                    conflicts.append({
                        "id": rec["entry_id"], "stored_hash": gone[rec["entry_id"]],
                        "offered_hash": rec["hash"],
                    })
                continue
            ep_id, _ = self._store_team_copy(rec, session_id)
            if back:
                # Not an operator's removal, and the stream enforces it: it comes back.
                self._conn.execute(
                    "UPDATE team_entries SET hash = ?, episode_id = ?, removal = NULL "
                    "WHERE entry_id = ?", (rec["hash"], ep_id, rec["entry_id"]))
                reimported.append(rec["entry_id"])
            else:
                self._remember_team_entries([(rec["entry_id"], rec["hash"], ep_id)])
            by_entry[rec["entry_id"]] = {"n": 1, **self._team_held_fields(rec, ep_id)}
            fresh.add(rec["entry_id"])
            imported.append({"id": rec["entry_id"], "episode": ep_id,
                             "source": rec["source"], "type": rec["type"],
                             "content": rec["content"]})
        return {"imported": imported, "already": already, "conflicts": conflicts,
                "removed": removed, "fresh": fresh, "reimported": reimported,
                "replaced": replaced, "replaced_audit": replaced_audit,
                "superseded": superseded}

    @staticmethod
    def _checked_chain(
        chain: list[dict[str, Any]] | None, records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """``chain``, or the records' own lines without one. Raises where
        :meth:`_judge_chain`, one pass in order, would accept a line before it met the
        refused one above it: a record with no line, or a line before its predecessor."""
        own = [{"id": rec["entry_id"], "hash": rec["hash"],
                "prev": (rec["metadata"].get("team") or {}).get("prev"),
                "source": rec["source"]} for rec in records]
        if chain is None:
            chain = own
        given = {(e["id"], e["hash"]) for e in chain}
        bad = [str(e["id"]) for e in own if (e["id"], e["hash"]) not in given]
        if bad:
            raise ValueError(
                "import_team_entries: chain has no line with the id and hash of "
                f"{', '.join(bad)}; it must hold every record's line. Nothing was written.")
        hashes = {e["hash"] for e in chain}
        met: set[str] = set()
        for e in chain:
            if e["prev"] in hashes and e["prev"] not in met:
                raise ValueError(
                    f"import_team_entries: {e['id'] or e['hash']} comes before the entry it "
                    "follows; give the entries in chain order. Nothing was written.")
            met.add(e["hash"])
        return chain

    def _judge_chain(
        self, chain: list[dict[str, Any]], by_entry: dict[str, dict[str, Any]],
        gone: dict[str, str], claims: list[dict[str, Any]], offers: set[str],
    ) -> dict[str, Any]:
        """Inside the caller's transaction: judge the offered ledger lines (chain
        order) against the chain this store took, kept line by line in
        ``team_chain``, and add the accepted ones to it. One rule: after a line the
        store took, only the successor it took is accepted.

        A fork the store already holds (two lines taken after one, by an earlier
        version or before the upgrade) is returned in ``stored_forks`` while two of
        its branches still have a stored episode, and a new line that continues one
        branch of a fork whose other branch has one is refused (the fork is then
        returned too, so the refusal can name what blocks it). So is a line taken
        earlier that would make its episode only now (``offers``, the hashes of the
        records): its timestamp was refused then, say.

        ``claims`` are lines the caller refused: none is taken and none stops a chain
        line, but an id one carries with another hash is ``contested``.

        Returns ``conflicts`` (``{id, stored_hash, offered_hash}``: a stored id under
        another hash), ``ids`` (every id in conflict, one offered with two hashes
        included), ``contested`` (``ids`` and the ids a claim contests: no link may be
        made onto one), ``off`` (hash -> reason: the lines of another chain, which are
        a conflicting line, a fork, and all that follow either) and ``stored_forks``
        (``{source, after, branches}``: ``after`` the entry id, else the hash, of the
        line the branches follow; ``branches`` each ``{offered, entries}``: whether
        this call carries the branch, and its stored entries as ``{id, episode}``;
        ``unplaced`` the source's other stored entries that cannot be placed, because an
        ack above them is not known yet: each may be on any branch, and while there is
        one no branch grows)."""
        # Rows imported before team_chain, or by a v3 stream.
        self._remember_chain((held["hash"], held["prev"], held["source"])
                             for held in by_entry.values())
        taken: dict[str, str] = {}
        after: set[tuple[str, str]] = set()  # (source, hash) with a successor taken
        kids: dict[tuple[str, str], list[str]] = {}
        for row in self._conn.execute("SELECT hash, prev, source FROM team_chain"):
            taken[row["hash"]] = row["prev"]
            after.add((row["source"], row["prev"]))
            if row["prev"]:
                kids.setdefault((row["source"], row["prev"]), []).append(row["hash"])
        # A taken line's hash covers every line above it, so those are taken too (a row
        # from before team_chain brings the acks above it when its ledger comes again).
        # Before the forks are read: a missing ack can be what hides one. A stored row
        # whose metadata names no predecessor gets its own line from the ledger.
        prev_of = {e["hash"]: e["prev"] for e in chain}
        stored = {row["hash"] for row in by_entry.values() if isinstance(row["hash"], str)}
        implied: set[str] = set()
        for e in chain:
            h = (e["prev"] if e["hash"] in taken else
                 e["hash"] if e["hash"] in stored and isinstance(e["prev"], str) else "")
            while h in prev_of and h not in taken and h not in implied:
                implied.add(h)
                h = prev_of[h]
        restored = {e["hash"]: (e["hash"], e["prev"], e["source"])
                    for e in chain if e["hash"] in implied}
        for h, p, source in restored.values():
            taken[h] = p
            after.add((source, p))
            if p:
                kids.setdefault((source, p), []).append(h)
        self._remember_chain(restored.values())
        held_kids, fork_rows, unplaced = self._held_forks(kids, taken, by_entry)
        under_held: dict[str, bool] = {}
        blocking: set[tuple[str, str]] = set()  # the forks a line was refused over

        def continues_held_fork(h: str | None, source: str) -> bool:
            """Whether line ``h`` or a line above it is one branch of a taken fork and
            an episode of the author is, or may be, on another branch of it. ``h`` is
            None where a record names no predecessor: unknown, and not a root (``""``)."""
            if h is None:
                broken = [k for k, on in held_kids.items() if k[0] == source and on]
                blocking.update(broken)
                return bool(broken)
            path: list[str] = []
            while h and h not in under_held:
                path.append(h)
                p = taken.get(h)
                if p is None:  # not known to be off the fork: a call without ``chain``
                    broken = [k for k, on in held_kids.items() if k[0] == source and on]
                    blocking.update(broken)
                    under_held.update(dict.fromkeys(path, bool(broken)))
                    return bool(broken)
                if held_kids.get((source, p), set()) - {h}:
                    under_held.update(dict.fromkeys(path, True))
                    blocking.add((source, p))
                    return True
                h = p
            found = under_held.get(h, False) if h else False
            under_held.update(dict.fromkeys(path, found))
            return found

        reserved: set[str] = set()

        def reserve(h: str, source: str) -> None:
            """Line ``h`` makes an episode in this call: it holds its branch from here."""
            while h and h not in reserved:
                reserved.add(h)
                p = taken.get(h, "")
                if (source, p) in held_kids and h not in held_kids[source, p]:
                    held_kids[source, p].add(h)
                    under_held.clear()
                h = p

        hashes: dict[str, set[str]] = {}
        for e in chain:
            if e["id"] is not None:
                hashes.setdefault(e["id"], set()).add(e["hash"])
        ids = {i for i, hs in hashes.items() if len(hs) > 1}
        conflicts: list[dict[str, str]] = []
        off: dict[str, str] = {}
        accepted: list[tuple[Any, Any, Any]] = []
        frozen = ("it continues one branch of a fork this store already holds, and the "
                  "store holds entries of another branch, or entries whose branch is not "
                  "known")
        for e in chain:
            held = by_entry.get(e["id"])
            if held is not None or e["id"] in gone:
                was = held["hash"] if held is not None else gone[e["id"]]
                if was != e["hash"]:
                    ids.add(e["id"])
                    conflicts.append({"id": e["id"], "stored_hash": str(was),
                                      "offered_hash": e["hash"]})
                    off[e["hash"]] = "its id is in conflict"
                    continue
            if e["id"] in ids:
                off[e["hash"]] = "its id is in conflict"
                if held is None and e["id"] not in gone:
                    conflicts.append({"id": e["id"], "offered_hash": e["hash"],
                                      "reason": "two different entries in this import "
                                                "carry this id"})
            elif e["prev"] in off:
                off[e["hash"]] = "it follows an entry that was refused or is in conflict"
            elif e["hash"] in taken:
                if (held_kids and held is None and e["id"] not in gone
                        and e["hash"] in offers):
                    if continues_held_fork(e["hash"], e["source"]):
                        off[e["hash"]] = frozen
                    else:
                        reserve(e["hash"], e["source"])
            elif e["prev"] and (e["source"], e["prev"]) in after:
                off[e["hash"]] = ("a fork: this store took another entry after the same "
                                  "one, in an earlier import or earlier in this one")
            elif held_kids and continues_held_fork(e["prev"], e["source"]):
                off[e["hash"]] = frozen
            else:
                accepted.append((e["hash"], e["prev"], e["source"]))
                taken[e["hash"]] = e["prev"]
                after.add((e["source"], e["prev"]))
                if held_kids and e["hash"] in offers:
                    reserve(e["hash"], e["source"])
        self._remember_chain(accepted)
        said = {i: set(hs) for i, hs in hashes.items()}
        for c in claims:
            if c["id"] is not None:
                said.setdefault(c["id"], set()).add(c["hash"])
        contested = set(ids)
        for c in claims:
            i = c["id"]
            if i is None or i in ids:
                continue
            known = i in by_entry or i in gone  # a stored row may have no hash
            was = by_entry[i]["hash"] if i in by_entry else gone.get(i)
            if said[i] - {c["hash"]} or (known and was != c["hash"]):
                contested.add(i)
                if was != c["hash"]:
                    conflicts.append({
                        "id": i, "offered_hash": c["hash"],
                        **({"stored_hash": str(was)} if known else {}),
                        "reason": "a line of this import that was refused carries this id "
                                  "with other content, so no link onto it is made in this "
                                  "import; find out which one is right and import "
                                  "again without the other. A link this import lists as "
                                  "refused may need a new entry: its own reason says"})
        # A line offered twice is one conflict.
        once = {(c["id"], c["offered_hash"]): c for c in conflicts}
        offered = {e["hash"] for e in (*chain, *claims)}
        # A planted row's hash may be any JSON value.
        by_hash = {row["hash"]: entry_id for entry_id, row in by_entry.items()
                   if isinstance(row["hash"], str)}
        stored_forks = []
        for (source, prev), on in sorted(held_kids.items(), key=lambda kv: kv[0]):
            # None: an entry whose branch is not known. It is named even when it is the
            # only one left, since it may be on a branch the author does not have.
            if len(on) < 2 and None not in on and (source, prev) not in blocking:
                continue
            shown = [h for h in sorted(kids[source, prev]) if h in on or h in offered]
            branches = [{"offered": h in offered, "entries": fork_rows.get(h, [])}
                        for h in shown]
            named = {r["id"] for h in shown for r in fork_rows.get(h, [])}
            stored_forks.append({
                "source": source, "after": by_hash.get(prev, prev), "branches": branches,
                "unplaced": [r for r in unplaced.get(source, []) if r["id"] not in named]})
        return {"conflicts": list(once.values()), "ids": ids, "contested": contested,
                "off": off, "stored_forks": stored_forks}

    @staticmethod
    def _held_forks(
        kids: dict[tuple[str, str], list[str]], taken: dict[str, str],
        by_entry: dict[str, dict[str, Any]],
    ) -> tuple[dict[tuple[str, str], set[str | None]], dict[str, list[dict[str, str]]],
               dict[str, list[dict[str, str]]]]:
        """For each taken line with two taken successors (a fork the store holds):
        the successors that have a stored episode at or below them, keyed by
        ``(source, line)``, and per such successor those episodes as ``{id, episode}``.
        A stored row that cannot be walked up to its root (``team_chain`` lacks an ack
        above it: it was imported before the table) comes third, by source. It may be on
        any branch, so each fork of its source counts None among its held successors."""
        forks = {k: v for k, v in kids.items() if len(v) > 1}
        if not forks:
            return {}, {}, {}
        fork_kids = {h for v in forks.values() for h in v}
        # Every taken line at or above a stored episode -> the nearest fork successor
        # at or above it (None when there is none); its keys are the held lines.
        nearest: dict[str, str | None] = {}
        rooted: set[str] = {""}  # lines whose walk up ends at a root
        rows: dict[str, list[dict[str, str]]] = {}
        unplaced: dict[str, list[dict[str, str]]] = {}
        for entry_id, row in sorted(by_entry.items()):
            h = row["hash"]
            path: list[str] = []
            while isinstance(h, str) and h in taken and h not in nearest:
                path.append(h)
                h = taken[h]
            if isinstance(h, str) and h in rooted:
                rooted.update(path)
            else:
                unplaced.setdefault(row["source"], []).append(
                    {"id": entry_id, "episode": row["ep"]})
            kid = nearest.get(h) if isinstance(h, str) else None
            for x in reversed(path):
                kid = x if x in fork_kids else kid
                nearest[x] = kid
            kid = nearest.get(row["hash"]) if isinstance(row["hash"], str) else None
            while kid is not None:  # every branch above it, a nested fork's included
                rows.setdefault(kid, []).append({"id": entry_id, "episode": row["ep"]})
                kid = nearest.get(taken[kid])
        held = set(nearest)
        return ({k: {*(h for h in v if h in held), *([None] if k[0] in unplaced else [])}
                 for k, v in forks.items()}, rows, unplaced)

    @staticmethod
    def _team_held_fields(rec: dict[str, Any], ep_id: str) -> dict[str, Any]:
        """What ``by_entry`` keeps of an entry stored as episode ``ep_id``."""
        team_meta = rec["metadata"].get("team") or {}
        owner = team_meta.get("owner")
        return {
            "ep": ep_id, "hash": rec["hash"], "kind": team_meta.get("kind"),
            "owner": owner if isinstance(owner, str) else None,
            "retire": team_meta.get("type") == "retire",
            "words": str(team_meta.get("words") or "").strip(),
            "content": rec["content"], "ts": rec["timestamp"], "source": rec["source"],
            "type": rec["type"],
        }

    def _insert_team_row(self, rec: dict[str, Any], session_id: str | None) -> str:
        """Insert one team record as a new episode; returns its id."""
        meta_json = json.dumps(rec["metadata"])
        # The ledger id is part of the id input, so entries with identical
        # text and timestamp still get distinct episode ids.
        id_input = f"{rec['entry_id']}\0{rec['content']}"
        for nonce in range(64):
            ep_id = _episode_id(id_input, rec["timestamp"], nonce)
            try:
                self._conn.execute(
                    "INSERT INTO episodes (id, timestamp, type, content, source, "
                    "session_id, metadata) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (ep_id, rec["timestamp"], rec["type"], rec["content"],
                     rec["source"], session_id, meta_json),
                )
                self._store_team_origin(ep_id, new_row=True)
                return ep_id
            except sqlite3.IntegrityError:
                if nonce == 63:
                    raise
        raise AssertionError("unreachable")  # the loop returns or raises

    def _rehash_team_episode(self, rec: dict[str, Any], known: dict[str, Any]) -> None:
        """The enforced copy has the stored row's text, timestamp, type and source
        under a new hash: record the hash (and drop a stale-twin mark: the copy is
        current again); the text, and so the id, is the same."""
        self._conn.execute(
            "UPDATE episodes SET content = ?, metadata = ? WHERE id = ?",
            (rec["content"], json.dumps(rec["metadata"]), known["ep"]))
        self._conn.execute(
            "UPDATE team_entries SET hash = ?, episode_id = ?, removal = NULL "
            "WHERE entry_id = ?", (rec["hash"], known["ep"], rec["entry_id"]))
        known.update(self._team_held_fields(rec, known["ep"]))

    def _supersede_team_episode(
        self, rec: dict[str, Any], known: dict[str, Any], session_id: str | None,
    ) -> dict[str, Any]:
        """The enforced copy of a stored entry changes its text, timestamp, type or
        source: store it as another episode and move the entry to it. That episode is
        the stored row this entry once had with exactly this copy, if one is kept
        (a flip back: its id is the one a store that never saw the flip derives),
        else a new one. The row the entry leaves stops naming it (its metadata keeps
        ``team.replaced``), so it is not a twin and removing it later records nothing
        about the entry; nothing else on it changes. The link over it is not made
        here: :meth:`_snapshot_replace` derives it on every replace, with every team
        link's checks. Returns ``{id, old, new, revived}``."""
        old = known["ep"]
        new, revived = self._store_team_copy(rec, session_id)
        self._retire_team_row(old, rec["entry_id"], known["hash"])
        self._conn.execute(
            "UPDATE team_entries SET hash = ?, episode_id = ?, removal = NULL "
            "WHERE entry_id = ?", (rec["hash"], new, rec["entry_id"]))
        known.clear()
        known.update({"n": 1, **self._team_held_fields(rec, new)})
        return {"id": rec["entry_id"], "old": old, "new": new, "revived": revived,
                "type": rec["type"], "content": rec["content"], "source": rec["source"]}

    def _store_team_copy(self, rec: dict[str, Any],
                         session_id: str | None) -> tuple[str, bool]:
        """Every team record that becomes an entry's episode comes through here: the
        stored row this entry once had with exactly this copy, revived (its metadata
        names the entry again), else a new episode. Returns ``(id, revived)``."""
        kept = self._retired_copy(rec)
        if kept is None:
            return self._insert_team_row(rec, session_id), False
        self._conn.execute("UPDATE episodes SET metadata = ? WHERE id = ?",
                           (json.dumps(rec["metadata"]), kept))
        self._store_team_origin(kept, new_row=False)
        return kept, True

    def _retired_copy(self, rec: dict[str, Any]) -> str | None:
        """The id of a stored row this entry left whose text, timestamp, type and
        source are this record's, among every id a fresh import could have given it
        (the lowest such slot)."""
        id_input = f"{rec['entry_id']}\0{rec['content']}"
        slots = [_episode_id(id_input, rec["timestamp"], nonce) for nonce in range(64)]
        rows = {r["id"]: r for r in self._conn.execute(
            f"SELECT id, timestamp, type, content, source, metadata FROM episodes "
            f"WHERE id IN ({','.join('?' * len(slots))})", slots).fetchall()}
        for ep_id in slots:
            row = rows.get(ep_id)
            if row is not None and (row["timestamp"], row["type"], row["content"],
                                    row["source"]) == (
                    rec["timestamp"], rec["type"], rec["content"], rec["source"]) \
                    and _team_replaced_entry_of(row["metadata"]) == rec["entry_id"]:
                return ep_id
        return None

    def _retire_team_row(self, ep_id: str, entry_id: str, hash_: Any) -> None:
        row = self._conn.execute("SELECT metadata FROM episodes WHERE id = ?",
                                 (ep_id,)).fetchone()
        try:
            meta = json.loads(row["metadata"]) if row is not None and row["metadata"] else {}
        except (TypeError, ValueError):
            meta = {}
        team = meta.get("team") if isinstance(meta, dict) else None
        if isinstance(team, dict):
            team.pop("entry_id", None)
            team["replaced"] = {"entry_id": entry_id, "hash": hash_}
            self._conn.execute("UPDATE episodes SET metadata = ? WHERE id = ?",
                               (json.dumps(meta), ep_id))

    def _team_retired(self) -> dict[str, str]:
        """Inside the caller's transaction: each stored ``team:`` row an entry left
        (:meth:`_supersede_team_episode`) -> that entry's ledger id."""
        out: dict[str, str] = {}
        for row in self._conn.execute(
            "SELECT id, metadata FROM episodes "
            "WHERE source >= 'team:' AND source < 'team;'"
        ).fetchall():
            entry = _team_replaced_entry_of(row["metadata"])
            if entry is not None and _team_entry_id_of(row["metadata"]) is None:
                out[row["id"]] = entry
        return out

    def import_team_entries(
        self,
        records: Iterable[dict[str, Any]],
        *,
        dry_run: bool = False,
        link_authority: tuple[str, ...] = (),
        call_owners: tuple[str, ...] = (),
        chain: Iterable[dict[str, Any]] | None = None,
        claims: Iterable[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        """Import verified team-ledger entries as episodes, idempotently, in ONE
        write transaction (so two concurrent imports cannot both insert an entry).

        The caller (:mod:`anneal_memory.team`) has already verified the ledger's
        hash chains and mapped each entry to a record dict with ``entry_id``,
        ``hash``, ``type``, ``source``, ``timestamp``, ``content``, ``metadata``
        (carrying ``metadata["team"]``) and ``supersedes`` (ledger entry ids).

        - An entry id already in the store with the same hash is left alone; the
          same id with a different hash is a CONFLICT, never overwritten. No link
          is made onto an id in conflict in this call: it is returned in
          ``links_refused``.
        - ``chain`` is every line of the input that the caller's chain check accepted,
          in chain order, as ``{id, hash, prev, source}``: the ones left out of
          ``records`` included (acks, entries refused for their content or dropped for
          an id clash), and none of the lines that check refused (a fork, a gap, a
          refused file), which go in ``claims`` alone. Every line of ``chain`` is judged
          as its author's chain, and one that fits is kept in ``team_chain`` as the
          chain this store took. ``id`` is None where the entry may not claim it.
          Default: the records alone, which must then be in chain order, and a fork
          off an entry that makes no record (an ack) is not seen: pass the chain. An
          id is in conflict when the chain carries it with a hash other than the
          stored one, or with two hashes. A ``chain`` without a line for each record
          (its id with its hash), or with a line before its predecessor, is refused
          with ``ValueError`` before anything is written.
        - ``claims`` is the hash-verified lines the caller refused (a fork, a gap, a
          refused file), as ``{id, hash}``, in any order. None is imported or taken,
          and none stops an entry of ``chain``; but when one carries an id with
          another hash than the stored one, the chain's or another claim's, no link is
          made onto that id in this call, and it is returned in ``conflicts``.
        - An entry of another chain than the one this store took (a fork, or an entry
          after a fork or a conflict) is not imported and is returned in
          ``chain_refused`` as ``{id, reason}``. The lines taken are kept in
          ``team_chain``, which outlives the episodes. A row imported before that
          table existed brings only its own line, so a fork off an ack or a refused
          entry above it is not seen until its ledger is imported again. A fork the
          store already holds (taken before then, or by a process running a version
          without the table, which checks no fork) is returned in ``stored_forks`` as
          ``{source, after, branches, unplaced}`` on every call while two of its branches hold
          a stored episode, and a line that continues a branch of it is refused while
          another branch holds one (the fork is then returned too); deleting one
          branch's episodes ends it. Each branch is ``{offered, entries}``: whether
          this call carries it, and its stored ``{id, episode}`` pairs; ``unplaced``
          is the author's stored entries that sit below an ack this store has not seen,
          so on which branch is not known (while there are any, the fork is returned and
          does not grow). An
          earlier version still takes a fork and grows it: upgrade every process that
          imports into the store together.
        - Links are made from the ledger's own ``supersedes`` ids, mapped to
          episode ids through the stored entry ids, and only between team
          entries. Existence, older-than and no-cycle are checked; the
          word-overlap gate of :meth:`supersede` is skipped, because the ledger
          already holds the decider's words and a replacing ruling need not
          share wording.
        - Every imported entry is recorded in ``team_entries`` (ledger id, hash,
          episode id; no content), which outlives the episode. An entry whose episode
          this store pruned or deleted is returned in ``already_removed`` and NOT
          imported again; the same id offered with a different hash is a conflict.
          :meth:`prune` and :meth:`delete` record a team episode's ledger id before
          removing it. A link from an entry
          imported by this call onto a removed entry is returned in
          ``links_to_removed`` (nothing is hidden).
        - A link from one author over ANOTHER author's entry is made only when the
          linking author matches a ``link_authority`` pattern (``fnmatch``, on the
          handle after ``team:``), or when the linking author's handle is EXACTLY in
          ``call_owners`` AND equals the target entry's own ``owner`` (the owner of
          the call). ``lead`` and any owner with a ``:`` (``client:...``; a member
          handle never has one) never match ``call_owners``: they resolve to the team
          owner, whom the caller names in ``link_authority``.
          Otherwise the link is returned in ``links_unauthorized`` and nothing is
          hidden.
        - Links come ONLY from the ``supersedes`` of the verified ``records`` of this
          call, never from stored rows, and only for pairs where the linking entry
          or its target was imported by this call, so a link an operator removed
          with :meth:`unsupersede` stays removed. A target not imported yet leaves
          the link pending: a later call that carries the linking entry again (a
          caller imports the whole ledger each time) evaluates it when the target
          arrives.
        - A ruling is superseded only by a ``retire`` or by an entry that carries the
          decider's own words; anything else is returned in ``links_refused``.
        - Stored rows give identity only (an entry id, its episode, source and
          text). A local writer with :meth:`record` can plant a ``team:`` row that
          claims an entry id: the real entry is then reported as already present or
          in conflict, and a planted row's hash can become the one ``team_entries``
          keeps. A stored team row whose metadata no longer names its entry is
          treated as removed. The store belongs to the engineer, and that writer can
          already delete from it.
        - ``dry_run`` computes everything and writes nothing.
        """
        if dry_run and self._defer_commit:
            raise ValueError("import_team_entries: dry_run cannot run inside a batch")
        # Read more than once below: an iterator would be spent by the first pass.
        records, claims = list(records), list(claims)
        chain = self._checked_chain(None if chain is None else list(chain), records)
        made: list[dict[str, str]] = []
        pending: list[dict[str, str]] = []
        refused: list[dict[str, str]] = []
        unauthorized: list[dict[str, Any]] = []
        to_removed: list[dict[str, str]] = []
        to_removed_seen: set[tuple[str, str]] = set()
        with self._db_boundary("import_team_entries"):
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            session_id = self._current_session_id()
            by_entry, gone = self._team_held()
            judged = self._judge_chain(chain, by_entry, gone, claims,
                                       {rec["hash"] for rec in records})
            off = judged["off"]
            # Not repeated here: a conflict (its own list) and an entry stored now.
            chain_refused = [
                {"id": str(e["id"] or e["hash"]), "reason": off[e["hash"]]} for e in chain
                if e["hash"] in off and e["id"] not in judged["ids"]
                and e["id"] not in by_entry]
            records = [rec for rec in records if rec["hash"] not in off
                       or rec["entry_id"] in by_entry or rec["entry_id"] in gone]
            ins = self._insert_team_episodes(records, by_entry, gone, session_id)
            imported, already, conflicts = ins["imported"], ins["already"], judged["conflicts"]
            removed, fresh = ins["removed"], ins["fresh"]
            for rec in records:
                entry_id = rec["entry_id"]
                if entry_id in gone:
                    continue  # removed here earlier; its links went with it
                new = by_entry[entry_id]
                if new["hash"] != rec["hash"] or rec["hash"] in off:
                    continue  # a conflict, or held but offered here on another chain
                team_meta = rec["metadata"].get("team") or {}
                for target in rec["supersedes"]:
                    if entry_id not in fresh and target not in fresh:
                        continue
                    if target in gone:
                        # nothing left to hide; reported so the ledger's link is not lost
                        if (entry_id, target) not in to_removed_seen:
                            to_removed_seen.add((entry_id, target))
                            to_removed.append({"id": entry_id, "target": target})
                        continue
                    old = by_entry.get(target)
                    if old is None and target not in judged["contested"]:
                        pending.append({"id": entry_id, "target": target})
                        continue
                    if old is not None and self._conn.execute(
                        "SELECT 1 FROM supersessions WHERE old_id = ? AND new_id = ?",
                        (old["ep"], new["ep"]),
                    ).fetchone():
                        continue
                    if old is None or target in judged["contested"]:
                        refused.append({
                            "id": entry_id, "target": target,
                            "reason": "the target id is in conflict in this import, so "
                                      "which entry the link means is not known; "
                                      + ("this store holds no entry under that id, so "
                                         "the link is judged again by an import "
                                         "that brings one in together with this "
                                         "entry, not by one that brings it in "
                                         "alone" if old is None else
                                         "it is not tried again, so once the conflict "
                                         "is settled record a new entry that "
                                         "supersedes the target"),
                        })
                        continue
                    authority = "same_author"
                    if old["source"] != new["source"]:
                        who = str(new["source"])[len("team:"):]
                        call = old.get("owner")
                        if any(fnmatch.fnmatchcase(who, pat) for pat in link_authority):
                            authority = "link_authority"
                        elif (call is not None and call == who and who in call_owners
                              and call != "lead" and ":" not in call):
                            authority = "call_owner"
                        else:
                            unauthorized.append({
                                "id": entry_id, "by": str(new["source"]),
                                "target": target, "target_author": str(old["source"]),
                                "target_owner": call,
                                "target_text": str(old["content"])[:200],
                            })
                            continue
                    problem = self._supersession_problem(
                        old["ep"], new["ep"], new["content"], new["ts"],
                        check_grounds=False,
                    )
                    if problem is None and old["kind"] == "ruling" and not (
                        team_meta.get("type") == "retire"
                        or str(team_meta.get("words") or "").strip()
                    ):
                        problem = (
                            "a ruling is superseded only by a retire or by an entry "
                            "that carries the decider's own words"
                        )
                    if problem:
                        refused.append({"id": entry_id, "target": target,
                                        "reason": problem})
                        continue
                    self._conn.execute(
                        "INSERT INTO supersessions (old_id, new_id, source) VALUES (?, ?, ?)",
                        (old["ep"], new["ep"], new["source"]),
                    )
                    made.append({"id": entry_id, "target": target, "old": old["ep"],
                                 "new": new["ep"], "source": new["source"],
                                 "cross_author": str(old["source"] != new["source"]).lower(),
                                 "authority": authority})
            if dry_run:
                self._conn.rollback()
            elif not self._defer_commit:
                self._conn.commit()
        if not dry_run:
            for item in imported:
                self._audit_log_after_commit("record", {
                    "episode_id": item["episode"], "type": item["type"],
                    "content_hash": self._content_hash(item["content"]),
                    "source": item["source"],
                }, method="import_team_entries", committed="the episode",
                    actor=item["source"])
            for link in made:
                self._audit_log_after_commit("supersede", {
                    "old_id": link["old"], "new_id": link["new"],
                    "source": link["source"],
                }, method="import_team_entries", committed="the supersession",
                    actor=link["source"])
        return {"imported": imported, "already_present": already,
                "conflicts": conflicts, "links_made": made,
                "links_pending": pending, "links_refused": refused,
                "links_unauthorized": unauthorized, "already_removed": removed,
                "links_to_removed": to_removed, "chain_refused": chain_refused,
                "stored_forks": judged["stored_forks"]}

    def supersession_problem(self, *, old_id: str, new_id: str) -> str | None:
        """Why a proposed link would be refused, or None if it would record.
        Read-only; :meth:`supersede` re-checks under its own write lock."""
        old_id = _normalize_supersedes([old_id])[0]
        new_id = _normalize_supersedes([new_id])[0]
        with self._db_boundary("supersession_problem"):
            if not self._has_supersessions_table():
                return "supersede: this store has no supersessions table yet"
            row = self._conn.execute(
                "SELECT content, timestamp FROM episodes WHERE id = ?", (new_id,)
            ).fetchone()
            if row is None:
                return f"supersede: the new episode {new_id!r} does not exist"
            return self._supersession_problem(old_id, new_id, row["content"], row["timestamp"])

    def supersession_links(self) -> list[dict[str, str]]:
        """Every recorded link as stored (``old_id``, ``new_id``, ``recorded_at``,
        ``source``), for export. Unlike ``superseded_by`` this is lossless."""
        with self._db_boundary("supersession_links"):
            if not self._has_supersessions_table():
                return []
            return [
                dict(row) for row in self._conn.execute(
                    "SELECT old_id, new_id, recorded_at, source FROM supersessions"
                    " ORDER BY recorded_at, old_id, new_id"
                )
            ]

    def _repair_dangling_supersessions(self) -> None:
        """At a read-write open: rewire links past any episode that vanished
        without :meth:`_detach_supersessions` (an older anneal-memory's delete or
        prune), so the per-recall direct join stays exact (codex L3: an older
        binary deleting B in A -> B -> C left A visible beside C, while the
        annotation said A -> C). Read-only opens never repair and stay fail-open
        (they show A).

        An unlocked hint keeps the common open free of the write lock; the ids
        acted on are derived AGAIN under ``BEGIN IMMEDIATE``, so a writer that
        restores an episode between the two reads keeps its links (codex L3:
        they were read before the lock). Lock contention leaves the repair to
        the next open; every other database error (corruption, I/O, a full
        disk) raises out of the open (codex L3; the operator ruled 2026-10-02 that it
        raises)."""
        missing_sql = """SELECT id FROM (SELECT old_id AS id FROM supersessions
                                         UNION SELECT new_id FROM supersessions)
                         WHERE id NOT IN (SELECT id FROM episodes)"""
        try:
            with self._db_boundary("supersession_repair"):
                if not self._has_supersessions_table() or self._conn.execute(
                    missing_sql + " LIMIT 1"
                ).fetchone() is None:
                    return
                self._conn.execute("BEGIN IMMEDIATE")
                missing = [row[0] for row in self._conn.execute(missing_sql)]
                removed = self._detach_supersessions(missing)
                self._conn.commit()
        except StoreDatabaseError as exc:
            if not _is_write_lock_contention(exc):
                raise
            _LOG.warning("anneal-memory: supersession link repair deferred to the next "
                         "open (the database is locked): %s", exc)
            return
        if missing:
            _LOG.warning(
                "anneal-memory: repaired %d supersession link(s) naming %d episode(s) "
                "deleted by an older version", removed, len(missing),
            )

    def _detach_supersessions(
        self, ids: list[str], report: list[dict[str, str]] | None = None
    ) -> int:
        """Inside the caller's transaction, before ``ids`` are deleted: link each
        surviving episode past the removed ones to the next surviving episode
        down its chain (A -> B -> C, remove B: A -> C), then drop every link
        touching a removed id. Keeps a chain hiding what it hid, and leaves no
        row that would silently hide a later episode re-recorded under the same
        deterministic id (complement L3). Returns the rows removed; ``report``, when
        given, gets one entry per link carried past a removed id."""
        if not ids or not self._has_supersessions_table():
            return 0
        if self._conn.execute("SELECT 1 FROM supersessions LIMIT 1").fetchone() is None:
            return 0
        removed = 0
        # The rewire binds each chunk four times: 4 x 200 = 800 stays under
        # SQLite's traditional 999-variable limit (still the default on older
        # builds; at 400 a 300-episode prune failed there, reproduced in review).
        for start in range(0, len(ids), 200):
            chunk = ids[start:start + 200]
            marks = ",".join("?" * len(chunk))
            hops = self._conn.execute(
                f"""WITH RECURSIVE r(start, first, cur) AS (
                        SELECT old_id, new_id, new_id FROM supersessions
                        WHERE new_id IN ({marks}) AND old_id NOT IN ({marks})
                        UNION
                        SELECT r.start, r.first, s.new_id FROM r
                        JOIN supersessions s ON s.old_id = r.cur
                        WHERE r.cur IN ({marks})
                    )
                    SELECT DISTINCT start, first, cur FROM r WHERE cur NOT IN ({marks})""",
                [*chunk, *chunk, *chunk, *chunk],
            ).fetchall()
            for hop in hops:
                outcome = self._rewire_one(hop["start"], hop["first"], hop["cur"])
                if report is not None:
                    report.append({"old_id": hop["start"], "past": hop["first"],
                                   "new_id": hop["cur"], "outcome": outcome})
            removed += self._conn.execute(
                f"DELETE FROM supersessions WHERE old_id IN ({marks}) OR new_id IN ({marks})",
                [*chunk, *chunk],
            ).rowcount
            # anneal's own removal is not an operator's: ownership just goes
            for table in ("team_snapshot_rows", "rewire_origin"):
                self._conn.execute(
                    f"DELETE FROM {table} WHERE old_id IN ({marks}) OR new_id IN ({marks})",
                    [*chunk, *chunk])
        return removed

    def _team_entry_of(self, episode_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT source, metadata FROM episodes WHERE id = ?", (episode_id,)).fetchone()
        if row is None or not str(row["source"]).startswith("team:"):
            return None
        return _team_entry_id_of(row["metadata"])

    def _rewire_one(self, start: str, first: str, cur: str) -> str:
        """Link ``start`` past the removed ``first`` .. to ``cur`` (a 'rewired' row),
        recording the pair it stands in for and carrying the team ownership of
        ``(start, first)``. An existing row with no owner is an operator's: untouched.
        Returns ``"created"``, ``"joined"`` (a team-owned row was already there) or
        ``"kept"`` (an existing row left as it was)."""
        conn = self._conn
        existed = conn.execute(
            "SELECT 1 FROM supersessions WHERE old_id = ? AND new_id = ?",
            (start, cur)).fetchone() is not None
        owners = [r[0] for r in conn.execute(
            "SELECT key FROM team_snapshot_rows WHERE old_id = ? AND new_id = ?",
            (start, first)).fetchall()]
        if existed and not conn.execute(
                "SELECT 1 FROM team_snapshot_rows WHERE old_id = ? AND new_id = ?",
                (start, cur)).fetchone():
            # An operator's row, a non-team row, or an UNMANAGED rewired row already
            # there: untouched. A rewired row is never adopted, this way included
            # (seam doc L3 1006, complement: a later rewire made one owned).
            return "kept"
        if not existed:
            conn.execute("INSERT INTO supersessions (old_id, new_id, source) "
                         "VALUES (?, ?, 'rewired')", (start, cur))
        origins = conn.execute(
            "SELECT standin_old, standin_new, standin_source FROM rewire_origin "
            "WHERE old_id = ? AND new_id = ?", (start, first)).fetchall()
        if not origins:
            src = conn.execute("SELECT source FROM supersessions WHERE old_id = ? "
                               "AND new_id = ?", (start, first)).fetchone()
            a, b = self._team_entry_of(start), self._team_entry_of(first)
            origins = [(a or start, b or first, str(src[0]) if src else "")]
        conn.executemany(
            "INSERT OR IGNORE INTO rewire_origin "
            "(old_id, new_id, standin_old, standin_new, standin_source) VALUES (?, ?, ?, ?, ?)",
            [(start, cur, o[0], o[1], o[2]) for o in origins])
        conn.executemany(
            "INSERT OR IGNORE INTO team_snapshot_rows (key, old_id, new_id) VALUES (?, ?, ?)",
            [(k, start, cur) for k in owners])
        return "joined" if existed else "created"

    def superseded_by_map(self, episode_ids: list[str]) -> dict[str, str]:
        """For each id hidden by a supersession, the latest live episode down
        its chain of links (the current one). Ids not hidden are absent."""
        with self._db_boundary("superseded_by_map"), self._read_snapshot():
            if not episode_ids or not self._has_supersessions_table():
                return {}
            return self._live_replacements(list(episode_ids), None)

    def _live_replacements(
        self, ids: list[str], until: str | None, *, servable_only: bool = False,
    ) -> dict[str, str]:
        """``old_id -> the latest live episode reachable down its chain``,
        restricted to replacements at or before ``until``. One recursive query per
        500 ids. ``servable_only`` walks only links recall may serve (not
        ``'wrap'``/``'rewired'``, as :meth:`redirectable_ids` does), so a newer
        wrap-proposed fork off the same episode can't become the head a servable
        path never reaches."""
        out: dict[str, str] = {}
        cut = f" AND {_INSTANT_FUNCTION}(r.timestamp) <= ?" if until else ""
        hide_sql, hide_params = _hidden_by_supersession_sql(until)
        # Hiding (the ordering below) always counts every link; only the walk narrows.
        s_only = " AND source NOT IN ('wrap', 'rewired')" if servable_only else ""
        j_only = " AND s.source NOT IN ('wrap', 'rewired')" if servable_only else ""
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            marks = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"""WITH RECURSIVE chain(old_id, cur) AS (
                        SELECT old_id, new_id FROM supersessions
                        WHERE old_id IN ({marks}){s_only}
                        UNION
                        SELECT c.old_id, s.new_id FROM chain c
                        JOIN supersessions s ON s.old_id = c.cur{j_only}
                    )
                    SELECT c.old_id, c.cur FROM chain c
                    JOIN episodes r ON r.id = c.cur
                    WHERE r.id != c.old_id{cut}
                    ORDER BY (c.cur IN ({hide_sql})) DESC,
                        {_INSTANT_FUNCTION}(r.timestamp) ASC, r.id ASC""",
                [*chunk, *([until] if until else []), *hide_params],
            ).fetchall()
            # Written in order, last wins: a replacement that is NOT itself
            # superseded (the chain's live end) sorts last, then the latest.
            # In A -> B -> C the current fact is C; B is stale. (glm L3 caught
            # "earliest wins"; timestamps alone tie when they are equal.)
            for row in rows:
                out[row["old_id"]] = row["cur"]
        return out

    def supersession_exists(self, *, old_id: str, new_id: str) -> bool:
        """True if ``new_id`` is recorded as superseding ``old_id``."""
        with self._db_boundary("supersession_exists"):
            if not self._has_supersessions_table():
                return False
            return self._conn.execute(
                "SELECT 1 FROM supersessions WHERE old_id = ? AND new_id = ?",
                (old_id.strip().lower(), new_id.strip().lower()),
            ).fetchone() is not None

    def _supersession_problem(
        self, old_id: str, new_id: str | None, new_content: str, new_ts: str,
        *, check_grounds: bool = True, check_order: bool = True,
        key_link: bool = False,
        new_trust: str | None = None,
    ) -> str | None:
        """Why one link fails validation, or None if it passes. Never raises a
        refusal (callers raise outside their ``_db_boundary``). Runs inside the
        caller's write transaction. ``new_id`` is None when the new episode is
        not yet inserted (``record``), which then passes its ``new_trust``: the
        effective class it will have (:meth:`_proposed_trust`). Both sides are
        compared by effective trust (:meth:`effective_trust_map`).

        ⛔ A NEWER EPISODE OF LOWER TRUST CANNOT SUPERSEDE (CAP-08, L1 + L2 r1,
        run): an external episode recorded with ``supersedes=`` hid an operator
        fact from recall and made it uncitable, so a page's text became the
        live fact and the corroboration it needed was gone."""
        if new_id is not None and old_id == new_id:
            return f"supersede: {old_id!r} cannot supersede itself"
        row = self._conn.execute(
            "SELECT content, timestamp FROM episodes WHERE id = ?", (old_id,)
        ).fetchone()
        if row is None:
            return f"supersede: the superseded episode {old_id!r} does not exist"
        if not key_link:
            # CAP-04 bound (L3 r3): a keyed episode is replaced only by the key planner,
            # whatever the link's source or the new episode's key (as Graphiti and
            # MemStrata invalidate only within one slot). A same-key explicit link was
            # allowed in r2 and survived clear_state_key, leaving a keyed episode hidden
            # by an unkeyed one, and a wrap-sourced one hid without serving.
            old_key = self._state_key_of(old_id)
            if old_key is not None:
                return (
                    f"supersede: {old_id!r} fills the state slot {old_key!r}; record its "
                    f"replacement with state_key={old_key!r} instead of a link"
                )
        # By instant, as ``since``/``until`` compare: an earlier release's "…00Z" is
        # not newer than "…00.000000Z", and its offset form may be newer than it reads.
        if check_order and _stored_instant(row["timestamp"]) > _stored_instant(new_ts):
            return (
                f"supersede: {old_id!r} ({row['timestamp']}) is newer than the episode "
                f"replacing it ({new_ts}); only a newer episode can supersede an older one"
            )
        if new_id is not None and self._conn.execute(
            """WITH RECURSIVE down(cur) AS (
                   SELECT new_id FROM supersessions WHERE old_id = ?
                   UNION
                   SELECT s.new_id FROM down d JOIN supersessions s ON s.old_id = d.cur
               )
               SELECT 1 FROM down WHERE cur = ? LIMIT 1""",
            (new_id, old_id),
        ).fetchone():
            # Any length, not only the 2-cycle: equal timestamps pass the order
            # check, and a 3-cycle of them hid all three (reproduced in review).
            return (
                f"supersede: {new_id!r} already leads, through recorded links, to "
                f"{old_id!r}; this link would close a cycle and hide every episode on it"
            )
        # Effective trust (L3 r1 1009+22, run): compared on the stored class, an agent
        # summary derived from an external page hid an agent fact although the summary
        # reads as external.
        eff = self.effective_trust_map([old_id] if new_id is None else [old_id, new_id])
        old_trust = eff.get(old_id, DEFAULT_TRUST)
        if new_trust is None:
            new_trust = eff.get(new_id or "", DEFAULT_TRUST)
        if trust_rank(new_trust) < trust_rank(old_trust):
            return (
                f"supersede: {old_id!r} is {old_trust!r} and the replacing episode is "
                f"{new_trust!r}; a lower-trust episode cannot supersede a higher-trust one"
            )
        if check_grounds and not _supersession_grounds(new_content, row["content"]):
            return (
                f"supersede: the new text shares too little with {old_id!r} to ground as "
                f"an update of it (needs {SUPERSEDE_MIN_OVERLAP_RATIO:.0%} of the shorter "
                f"episode's meaningful words)"
            )
        return None

    def _state_key_of(self, episode_id: str) -> str | None:
        """The state key an episode fills, or None (no key, or no ``state_keys`` table
        on a store an older binary created)."""
        if self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'state_keys'"
        ).fetchone() is None:
            return None
        row = self._conn.execute(
            "SELECT key FROM state_keys WHERE episode_id = ?", (episode_id,)).fetchone()
        return row[0] if row else None

    def _has_supersessions_table(self) -> bool:
        """A read_only Store skips schema init, so a database last opened by an
        older binary has no ``supersessions`` table. Readers check before using it
        rather than fault on the per-turn recall path."""
        return self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'supersessions'"
        ).fetchone() is not None

    def _has_trust_table(self) -> bool:
        """As :meth:`_has_supersessions_table`, for ``episode_trust`` (CAP-08)."""
        return self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'episode_trust'"
        ).fetchone() is not None

    def trust_map(self, episode_ids: Iterable[str]) -> dict[str, str]:
        """Trust class of each listed episode that is NOT the default ``agent``.
        Ids absent from the result are ``agent`` (or do not exist)."""
        # Lowercased like set_trust (glm + complement r1): an id typed in
        # capitals read as agent here while set_trust found its real class.
        ids = sorted({str(i).strip().lower() for i in episode_ids})
        with self._db_boundary("trust_map"), self._read_snapshot():
            if not ids or not self._has_trust_table():
                return {}
            out: dict[str, str] = {}
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" * len(chunk))
                for row in self._conn.execute(
                    f"SELECT episode_id, trust FROM episode_trust WHERE episode_id IN ({marks})",
                    chunk,
                ):
                    out[row[0]] = row[1]
            return out

    def effective_trust_map(
        self, episode_ids: Iterable[str], *, missing: str | None = None,
        missing_for: Iterable[str] | None = None,
    ) -> dict[str, str]:
        """As :meth:`trust_map`, but each episode's class is the lower of its own
        and the highest class among the episodes it was derived from
        (``record(derived_from=)``), through every level of derivation (CAP-08
        D3). An agent summary of an external page reads ``external``. Absent =
        ``agent``.

        ⛔ A FIXED POINT, NOT A WALK (D3 redesign R1, 1008+11). ``eff(e) =
        min(own(e), max over sources s of src(e, s))``, where ``src`` is ``eff(s)``
        while the source lives and the edge's ``gone_trust`` once it was removed
        (an edge to a source that is absent with no marker reads ``external``).
        Every episode reachable from the queried ids starts at its own class and is
        only ever lowered, by a worklist, until nothing changes: the greatest fixed
        point of a monotone function on a finite lattice, so the answer for an id
        is the same whatever else was asked and whatever the visit order, and a
        cycle gets the meet of its members' contributions. A depth-first walk that
        skipped the source on its path answered by query set and id order, and
        trusted a relayed claim (lane B, ``p1d.py``).

        ``missing``: the class an id with NO episode reads as (default: the same
        ``agent`` absence reads as), for the ids in ``missing_for`` (default: all
        of them). A caller judging grounding passes ``"external"`` so a deleted
        episode is a failed ground, not a default one (codex r3 #1)."""
        wanted = {str(i).strip().lower() for i in episode_ids}
        if not wanted:
            return {}
        # episode -> [(live source id, None) | (None, the class the edge fixes)]
        sources: dict[str, list[tuple[str | None, str | None]]] = {}
        closure: set[str] = set()
        absent: set[str] = set()
        with self._db_boundary("trust_map"), self._read_snapshot():
            if missing is not None:
                ordered = sorted(
                    wanted if missing_for is None
                    else wanted & {str(i).strip().lower() for i in missing_for}
                )
                for start in range(0, len(ordered), 500):
                    chunk = ordered[start:start + 500]
                    marks = ",".join("?" * len(chunk))
                    live_ids = {r[0] for r in self._conn.execute(
                        f"SELECT id FROM episodes WHERE id IN ({marks})", chunk)}
                    absent.update(set(chunk) - live_ids)
            closure = wanted - absent
            has_derived = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'episode_derived'"
            ).fetchone() is not None
            frontier = sorted(closure) if has_derived else []
            while frontier:
                found: set[str] = set()
                for start in range(0, len(frontier), 500):
                    chunk = frontier[start:start + 500]
                    marks = ",".join("?" * len(chunk))
                    for ep_id, src, gone, live in self._conn.execute(
                        f"SELECT d.episode_id, d.source_id, d.gone_trust, "
                        f"e.id IS NOT NULL FROM episode_derived d "
                        f"LEFT JOIN episodes e ON e.id = d.source_id "
                        f"WHERE d.episode_id IN ({marks})", chunk,
                    ):
                        if gone is not None:
                            sources.setdefault(ep_id, []).append((None, gone))
                        elif live:
                            sources.setdefault(ep_id, []).append((src, None))
                            found.add(src)
                        else:
                            sources.setdefault(ep_id, []).append((None, "external"))
                frontier = sorted(found - closure)
                closure |= found
            own = self.trust_map(closure)

        val = {n: own.get(n, DEFAULT_TRUST) for n in closure}
        dependents: dict[str, set[str]] = {}
        for ep_id, srcs in sources.items():
            for src, _fixed in srcs:
                if src is not None:
                    dependents.setdefault(src, set()).add(ep_id)
        work = deque(sorted(sources))
        queued = set(work)
        while work:
            node = work.popleft()
            queued.discard(node)
            new = _corroborative_trust(
                val[node],
                [val[src] if src is not None else (fixed or "external")
                 for src, fixed in sources[node]],
            )
            if new != val[node]:
                val[node] = new
                for dep in sorted(dependents.get(node, ())):
                    if dep not in queued:
                        work.append(dep)
                        queued.add(dep)

        out: dict[str, str] = {}
        for ep_id in wanted:
            level = missing if ep_id in absent else val[ep_id]
            if level is not None and level != DEFAULT_TRUST:
                out[ep_id] = level
        return out

    def _proposed_trust(self, trust: str, source_ids: Iterable[str]) -> str:
        """The effective class an episode not yet inserted will have, given its own
        ``trust`` and its ``derived_from`` sources: :func:`_corroborative_trust` over the
        sources' effective classes, as :meth:`effective_trust_map` will compute it
        once the edges exist."""
        ids = list(source_ids)
        eff = self.effective_trust_map(ids)
        return _corroborative_trust(trust, [eff.get(i, DEFAULT_TRUST) for i in ids])

    def _derivation_descendants(self, episode_ids: Iterable[str]) -> set[str]:
        """The listed episodes plus every live episode derived from them, at any
        depth (the reverse derivation closure): the episodes whose effective trust a
        change to theirs can move. Runs inside the caller's transaction."""
        ids = {str(i).strip().lower() for i in episode_ids}
        if not ids or self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'episode_derived'"
        ).fetchone() is None:
            return ids
        out = set(ids)
        frontier = sorted(ids)
        while frontier:
            found: set[str] = set()
            for start in range(0, len(frontier), 500):
                chunk = frontier[start:start + 500]
                marks = ",".join("?" * len(chunk))
                found.update(r[0] for r in self._conn.execute(
                    f"SELECT episode_id FROM episode_derived WHERE source_id IN ({marks}) "
                    f"AND gone_trust IS NULL", chunk))
            frontier = sorted(found - out)
            out |= found
        return out

    def derived_edges(
        self, episode_ids: Iterable[str],
    ) -> dict[str, list[tuple[str, str | None]]]:
        """``{episode id: [(source id, gone_trust), ...]}`` for each listed episode
        derived from others (``record(derived_from=)``). ``gone_trust`` is None
        while the source lives, else the class the edge was marked with when the
        source was removed. Read-only; what an export carries (codex r3 #3)."""
        ids = sorted({str(i).strip().lower() for i in episode_ids})
        out: dict[str, list[tuple[str, str | None]]] = {}
        with self._db_boundary("derived_edges"), self._read_snapshot():
            if not ids or self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'episode_derived'"
            ).fetchone() is None:
                return out
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" * len(chunk))
                for ep_id, src, gone in self._conn.execute(
                    f"SELECT episode_id, source_id, gone_trust FROM episode_derived "
                    f"WHERE episode_id IN ({marks}) ORDER BY episode_id, source_id",
                    chunk,
                ):
                    out.setdefault(ep_id, []).append((src, gone))
        return out

    def trust_counts(self) -> dict[str, int]:
        """Number of live episodes in each trust class, every class listed."""
        with self._db_boundary("trust_counts"), self._read_snapshot():
            total = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            counts = {t: 0 for t in reversed(TRUST_LEVELS)}
            if self._has_trust_table():
                for row in self._conn.execute(
                    """SELECT t.trust, COUNT(*) FROM episode_trust t
                       JOIN episodes e ON e.id = t.episode_id GROUP BY t.trust"""
                ):
                    counts[row[0]] = counts.get(row[0], 0) + row[1]
            counts[DEFAULT_TRUST] = total - sum(
                n for t, n in counts.items() if t != DEFAULT_TRUST
            )
            return counts

    @contextmanager
    def runtime_context(
        self, *, tainted_by: Iterable[str] = (), floor: str | None = None,
    ) -> Iterator[None]:
        """Bind a ceiling on the ORIGIN of every episode recorded through this
        Store while the block is active. For the HOST: the runtime that mediates
        tool results, which knows what the model has just read; the model's own
        declaration (``record(trust=)``) cannot know that, and cannot undo it.

        An episode recorded inside gets an origin no higher than the lowest
        class among ``floor`` and the origins of the ``tainted_by`` episodes,
        whatever ``trust`` the caller declares. A ``derived_from`` the caller
        declares can only lower it further. Contexts nest by taking the lower
        origin, so an inner block never raises what an outer one set. State is
        per Store instance and restored on exit, even by an exception.

        Origin is a separate axis from authority (``trust_ceiling``: what a
        principal may assert, refused above) and from corroboration (the
        effective trust read, ``trust-corroborative-v1``). This changes only the
        origin that is stored and read (:meth:`origin_map`); a wrap labels its inputs
        from that origin, but no authority is granted by it.

        ``floor`` unknown to ``types.TRUST_LEVELS`` raises ``ValueError``, as every
        other trust check does. A ``tainted_by`` id that names no episode counts
        as ``external``: the same reading a deleted ground gets when trust judges
        grounding, so a taint the store cannot find fails closed rather than
        lifting the cap. The ids are resolved when an episode is recorded, not
        when the block is entered."""
        if floor is not None:
            trust_rank(floor)
        if isinstance(tainted_by, (str, bytes)):
            raise TypeError("tainted_by must be an iterable of episode ids, not a string")
        wanted: set[str] = set()
        for i in tainted_by:
            # Refused, not coerced: str() of an Episode or a bytes id is a string
            # no episode has, which would fail closed silently to external and
            # hide the host's bug (L1 r1).
            if not isinstance(i, str):
                raise TypeError(
                    f"tainted_by must hold episode id strings, not {type(i).__name__}")
            wanted.add(i.strip().lower())
        ids = tuple(sorted(wanted))
        frame = (floor, ids)
        self._runtime_contexts.append(frame)
        try:
            yield
        finally:
            # By identity, so an exit out of order still removes its own frame.
            for pos in range(len(self._runtime_contexts) - 1, -1, -1):
                if self._runtime_contexts[pos] is frame:
                    del self._runtime_contexts[pos]
                    break

    def _origin_cap_in_force(self) -> str | None:
        """The lowest class the active runtime contexts allow, or None with none
        active. Reads the tainted episodes in the caller's transaction or snapshot."""
        if not self._runtime_contexts:
            return None
        levels = [f for f, _ in self._runtime_contexts if f is not None]
        tainted = sorted({i for _, ids in self._runtime_contexts for i in ids})
        if tainted:
            known = self._origin_map_locked(tainted)
            levels.extend(known.get(i, "external") for i in tainted)
        return _lowest_class(levels)

    def _record_origin(self, trust: str, source_ids: Iterable[str]) -> str:
        """The origin a new episode gets: lowest of its declared ``trust``, the
        origins of its declared sources, and the runtime-context cap. Runs in
        ``record``'s write transaction."""
        ids = list(source_ids)
        levels = [trust]
        if ids:
            known = self._origin_map_locked(ids)
            levels.extend(known.get(i, "external") for i in ids)
        cap = self._origin_cap_in_force()
        if cap is not None:
            levels.append(cap)
        lowest = _lowest_class(levels)
        assert lowest is not None
        return lowest

    def _store_team_origin(self, ep_id: str, *, new_row: bool) -> None:
        """The origin row of a team-imported episode, in the import's write
        transaction. Team content is another principal's: ``external`` by
        construction. ``new_row``: the import inserted the episode just now
        (written as ``record`` writes it); otherwise it revived a row it left
        earlier, which keeps the row it has, since origin is written once and
        ``external`` is already the floor."""
        # No runtime-context cap is read here (L3 r1): ``external`` is the bottom
        # class, so the lowest of it and any cap is always ``external``, and the
        # cap read cost a tainted-id query per team insert. A class added below
        # ``external`` would need this revisited, to apply the cap again.
        self._conn.execute(
            f"INSERT OR {'REPLACE' if new_row else 'IGNORE'} INTO episode_origin "
            "(episode_id, origin, rule) VALUES (?, ?, ?)",
            (ep_id, "external", ORIGIN_RULE_CONSERVATIVE),
        )

    def _backfill_episode_origin(self) -> None:
        """Generation-3 migration (B4): give every existing episode its origin row,
        computed once, now, by the conservative rule (:meth:`origin_map`), so a
        later ``set_trust`` cannot raise what an episode recorded before origin
        was stored reads. Runs in the open's schema transaction, once per store
        (the caller sets ``_ORIGIN_BACKFILL_KEY`` in that transaction), only for
        episodes with no row, and ``INSERT OR IGNORE``, so it is idempotent;
        never commits."""
        ids = [r[0] for r in self._conn.execute(
            "SELECT e.id FROM episodes e LEFT JOIN episode_origin o "
            "ON o.episode_id = e.id WHERE o.episode_id IS NULL")]
        if not ids:
            return
        origins = self._origin_map_locked(ids)
        self._conn.executemany(
            "INSERT OR IGNORE INTO episode_origin (episode_id, origin, rule) "
            "VALUES (?, ?, ?)",
            [(ep_id, origin, ORIGIN_RULE_BACKFILL) for ep_id, origin in origins.items()],
        )

    def origin_map(self, episode_ids: Iterable[str]) -> dict[str, str]:
        """``{id: origin}`` for each listed episode that exists, every class
        listed, ``agent`` included. Every episode has a stored row once its store
        has been opened by a build with the backfill: written with the episode,
        or, for an episode that predates origin storage, by that open's backfill
        (:meth:`_backfill_episode_origin`). That row is a provenance fact: later
        trust changes do not move it.

        An episode with no row reads ``origin-conservative-v1`` computed now:
        the lowest class among its own trust and every declared source, through
        every level (an edge to a removed source reads its marker, or
        ``external`` with none), and a team-imported row (``team:`` source)
        counts as ``external``. After the migration this is only for a
        straggler: an episode an older build wrote into the same file, which
        has no row. Computed from today's trust, so a later ``set_trust`` can
        still move a straggler's reading; the backfill exists so that no
        episode the migration saw is in that position."""
        # Known edges, reviewed against the reachability line at L3 r1 and
        # closed without a build:
        # (a) A hand-edited JSON export with ``origin`` deleted or null imports
        #     as a record from before origin was exported: its trust was already
        #     capped to agent on import, and the file is operator-supplied.
        # (b) A rowless straggler that an older build wrote into a gen-3 file
        #     reads origin through its edges; once its source is pruned, the
        #     edge's gone_trust marker stands in for that source.
        # (d) An id re-minted between two separate reads can pair one read's
        #     episode with another's origin; L3 r1 gave the JSON export one
        #     snapshot across its reads and left other callers as they were.
        with self._db_boundary("origin_map"), self._read_snapshot():
            return self._origin_map_locked(episode_ids)

    def _operator_claims_locked(self, ids: list[str]) -> set[str]:
        """Imported operator claims for live ids in the caller's read snapshot.

        Written with the origin, so the same delete trigger retires both. An
        older database opened read-only may not have origin rows at all.
        """
        if not ids or not _conn_has_table(self._conn, "episode_origin"):
            return set()
        claims: set[str] = set()
        for start in range(0, len(ids), 500):
            part = ids[start:start + 500]
            marks = ",".join("?" * len(part))
            claims.update(r[0] for r in self._conn.execute(
                f"SELECT episode_id FROM episode_origin WHERE episode_id IN ({marks}) "
                "AND rule = ?", (*part, _ORIGIN_RULE_OPERATOR_CLAIM)))
        return claims

    def _origin_map_locked(self, episode_ids: Iterable[str]) -> dict[str, str]:
        """:meth:`origin_map` in the caller's transaction or snapshot."""
        wanted = sorted({str(i).strip().lower() for i in episode_ids})
        if not wanted:
            return {}
        conn = self._conn

        def has(table: str) -> bool:
            return conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,)).fetchone() is not None

        def chunks(items: list[str]) -> Iterator[tuple[list[str], str]]:
            for start in range(0, len(items), 500):
                part = items[start:start + 500]
                yield part, ",".join("?" * len(part))

        # Probed once: stored_of runs once per walk level (L3 r1).
        has_origin = has("episode_origin")

        def stored_of(items: list[str]) -> dict[str, str]:
            got: dict[str, str] = {}
            if has_origin:
                for part, marks in chunks(items):
                    got.update(
                        (r[0], r[1]) for r in conn.execute(
                            f"SELECT episode_id, origin FROM episode_origin "
                            f"WHERE episode_id IN ({marks})", part))
            return got

        live: set[str] = set()
        for part, marks in chunks(wanted):
            live.update(r[0] for r in conn.execute(
                f"SELECT id FROM episodes WHERE id IN ({marks})", part))
        out = stored_of(sorted(live))
        pending = sorted(live - set(out))
        if not pending:
            return out

        # No row: walk the declared sources. A source that has a row is a leaf
        # carrying its stored origin (that already folded its own sources in).
        edges: dict[str, list[tuple[str | None, str | None]]] = {}
        leaf: dict[str, str] = {}
        walked: set[str] = set(pending)
        frontier = list(pending)
        has_derived = has("episode_derived")
        while frontier and has_derived:
            found: set[str] = set()
            for part, marks in chunks(frontier):
                for ep_id, src, gone, src_live in conn.execute(
                    f"SELECT d.episode_id, d.source_id, d.gone_trust, e.id IS NOT NULL "
                    f"FROM episode_derived d LEFT JOIN episodes e ON e.id = d.source_id "
                    f"WHERE d.episode_id IN ({marks})", part):
                    if gone is not None:
                        edges.setdefault(ep_id, []).append((None, gone))
                    elif src_live:
                        edges.setdefault(ep_id, []).append((src, None))
                        found.add(src)
                    else:
                        edges.setdefault(ep_id, []).append((None, "external"))
            found -= walked
            leaf.update(stored_of(sorted(found)))
            walked |= found
            frontier = sorted(found - set(leaf))
        inner = sorted(walked - set(leaf))
        own = self.trust_map(inner)
        # A team-imported row is another principal's content: external, as the
        # import path stores it (_store_team_origin). Matched by the source
        # namespace, which only lowers: a row that merely claims it reads lower.
        for part, marks in chunks(inner):
            own.update((r[0], "external") for r in conn.execute(
                f"SELECT id FROM episodes WHERE id IN ({marks}) "
                f"AND source >= 'team:' AND source < 'team;'", part))
        # The lowest class reachable from each node, by propagating lows along the
        # edges to a fixed point: each value only falls, through four classes, so
        # the work is linear in the edges. (A walk per episode was quadratic on a
        # long derivation chain, and the migration's backfill runs this over
        # every episode in the store.)
        val: dict[str, str] = dict(leaf)
        dependents: dict[str, list[str]] = {}
        for node in inner:
            levels = [own.get(node, DEFAULT_TRUST)]
            for src, fixed in edges.get(node, ()):
                if src is None:
                    levels.append(fixed or "external")
                else:
                    dependents.setdefault(src, []).append(node)
            lowest = _lowest_class(levels)
            assert lowest is not None
            val[node] = lowest
        work = deque(val)
        while work:
            node = work.popleft()
            for child in dependents.get(node, ()):
                if trust_rank(val[node]) < trust_rank(val[child]):
                    val[child] = val[node]
                    work.append(child)
        for ep in pending:
            out[ep] = val[ep]
        return out

    def origin_counts(self) -> dict[str, int]:
        """Number of live episodes at each origin, every class listed. One read
        snapshot; an episode with no stored origin counts by the conservative
        read-time rule (:meth:`origin_map`)."""
        with self._db_boundary("origin_counts"), self._read_snapshot():
            return self._origin_counts_locked()

    def _origin_counts_locked(self) -> dict[str, int]:
        """:meth:`origin_counts` in the caller's transaction or snapshot."""
        counts = {t: 0 for t in reversed(TRUST_LEVELS)}
        has_table = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'episode_origin'").fetchone() is not None
        if has_table:
            for origin, n in self._conn.execute(
                """SELECT o.origin, COUNT(*) FROM episode_origin o
                   JOIN episodes e ON e.id = o.episode_id GROUP BY o.origin"""
            ):
                counts[origin] += n
            rows = self._conn.execute(
                """SELECT e.id FROM episodes e
                   LEFT JOIN episode_origin o ON o.episode_id = e.id
                   WHERE o.episode_id IS NULL""").fetchall()
        else:
            rows = self._conn.execute("SELECT id FROM episodes").fetchall()
        for origin in self._origin_map_locked(r[0] for r in rows).values():
            counts[origin] += 1
        return counts

    @property
    def trust_ceiling(self) -> str:
        """The highest trust class a write through this Store may carry, set by
        whoever constructed it (CAP-08)."""
        return self._trust_ceiling

    def _ceiling_problem(self, operation: str, trust: str) -> str | None:
        """The refusal text when ``trust`` is above the ceiling, else None."""
        if trust_rank(trust) > trust_rank(self._trust_ceiling):
            return (
                f"{operation}: trust {trust!r} is above this store's ceiling "
                f"{self._trust_ceiling!r}; only the code that opens the Store sets "
                f"the ceiling (Store(..., trust_ceiling=...)). Nothing was written."
            )
        return None

    def _check_trust_ceiling(self, operation: str, trust: str) -> int:
        """Rank of ``trust``; ValueError when it is unknown or above the ceiling."""
        rank = trust_rank(trust)
        problem = self._ceiling_problem(operation, trust)
        if problem:
            raise ValueError(problem)
        return rank

    def set_trust(
        self, episode_id: str, trust: str, *, actor: str = "agent",
        expect: str | None = None,
    ) -> str:
        """Change an episode's trust class; returns the class it had.

        Any class up to this Store's ``trust_ceiling`` may be set, lowering or
        raising; above it is refused. So raising anything above ``agent`` needs
        a Store the host opened with ``trust_ceiling="operator"`` (the CLI does
        only after its operator gate; the MCP server never does). Setting the
        class the episode already has writes nothing and succeeds, whatever the
        ceiling. ``actor`` is the host's statement of who asked, recorded as
        given. Audited as ``trust_set``. A supersession link the change makes
        invalid (the replacing episode now ranks below the one it hides, by
        effective trust, on this episode or anything derived from it) is
        removed in the same transaction and named in the audit event, unless a
        team snapshot owns it.

        ``expect``: the class the caller read before deciding this change was
        allowed. If the episode's class is no longer that one when the write
        transaction reads it, nothing is changed and ``ValueError`` names the
        conflict (a gate decided on a stale read must not be applied).

        What was derived from this episode (``derived_from``) follows the change
        with no pass of its own: its trust is computed from this one
        (:meth:`effective_trust_map`), never stored while this episode lives.

        Raises:
            ValueError: unknown ``trust``, ``trust`` above the ceiling, no such
                episode, or ``expect`` no longer matches.
        """
        trust_rank(trust)
        if expect is not None:
            trust_rank(expect)
        episode_id = str(episode_id).strip().lower()
        problem: str | None = None
        old = DEFAULT_TRUST
        removed: list[dict[str, str]] = []
        team_left: list[dict[str, str]] = []
        # Refusals are computed inside and raised after the block: the boundary
        # rolls back on any exception, which inside a caller's batch would
        # discard its earlier writes (see _db_boundary).
        with self._db_boundary("set_trust"):
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            if self._conn.execute(
                "SELECT 1 FROM episodes WHERE id = ?", (episode_id,)
            ).fetchone() is None:
                problem = f"set_trust: no episode {episode_id!r}"
            else:
                row = self._conn.execute(
                    "SELECT trust FROM episode_trust WHERE episode_id = ?", (episode_id,)
                ).fetchone()
                old = row[0] if row is not None else DEFAULT_TRUST
                if expect is not None and old != expect:
                    problem = (
                        f"set_trust: {episode_id!r} is {old!r} now, not the "
                        f"{expect!r} the change was decided on. Nothing was changed."
                    )
                elif old != trust and self._ceiling_problem("set_trust", trust):
                    problem = self._ceiling_problem("set_trust", trust)
                elif old != trust:
                    if trust == DEFAULT_TRUST:
                        self._conn.execute(
                            "DELETE FROM episode_trust WHERE episode_id = ?",
                            (episode_id,),
                        )
                    else:
                        self._conn.execute(
                            "INSERT OR REPLACE INTO episode_trust "
                            "(episode_id, trust) VALUES (?, ?)",
                            (episode_id, trust),
                        )
                    # Its derivation descendants' effective trust moved with it, so
                    # their links are re-checked too (L3 r1 1009+22).
                    removed, team_left = self._drop_links_trust_invalidated(
                        self._derivation_descendants([episode_id]))
            if not self._defer_commit:
                self._conn.commit()
        if problem:
            raise ValueError(problem)
        if old != trust:
            event: dict[str, Any] = {"episode_id": episode_id, "from": old, "to": trust}
            if removed:
                event["supersessions_removed"] = removed
            if team_left:
                event["team_supersessions_left"] = team_left
            self._audit_log_after_commit(
                "trust_set", event, method="set_trust",
                committed="the trust change", actor=actor,
            )
        return old

    def _drop_links_trust_invalidated(
        self, episode_ids: Iterable[str]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """After a trust change, remove each link touching one of ``episode_ids`` in
        which the replacing episode now ranks below the one it hides by effective
        trust (codex r1 #5, run: lowering the newer episode to ``external`` left it
        hiding an agent fact). Callers pass the changed episode's
        :meth:`_derivation_descendants`, whose effective trust moved with it. The
        rule is :meth:`_supersession_problem`'s, re-checked for links already on
        record. A link a team snapshot owns stays: the ledger rules it, and the
        caller hears it in the audit. Runs inside the caller's transaction.
        Returns ``(removed, team_owned_left)``."""
        removed: list[dict[str, str]] = []
        team_left: list[dict[str, str]] = []
        ids = sorted({str(i).strip().lower() for i in episode_ids})
        if not ids or not self._has_supersessions_table():
            return removed, team_left
        pairs: set[tuple[str, str]] = set()
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            marks = ",".join("?" * len(chunk))
            pairs.update((r[0], r[1]) for r in self._conn.execute(
                f"SELECT old_id, new_id FROM supersessions "
                f"WHERE old_id IN ({marks}) OR new_id IN ({marks})", [*chunk, *chunk]))
        eff = self.effective_trust_map({i for pair in pairs for i in pair})
        for old_id, new_id in sorted(pairs):
            if trust_rank(eff.get(new_id, DEFAULT_TRUST)) >= trust_rank(
                eff.get(old_id, DEFAULT_TRUST)
            ):
                continue
            link = {"old_id": old_id, "new_id": new_id}
            if self._team_owned(old_id, new_id):
                team_left.append(link)
                continue
            self._conn.execute(
                "DELETE FROM supersessions WHERE old_id = ? AND new_id = ?",
                (old_id, new_id),
            )
            removed.append(link)
        return removed, team_left

    def get(self, episode_id: str) -> Episode | None:
        """Get a single episode by ID.

        Args:
            episode_id: The 8-char hex episode ID.

        Returns:
            The Episode, or None if not found.
        """
        with self._db_boundary("get"):
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE id = ?", (episode_id,)
            ).fetchone()
        if not row:
            return None
        return self._row_to_episode(row)

    def delete(self, episode_id: str, *, team_operator: bool = False) -> bool:
        """Delete a single episode by ID.

        For corrections, mistakes, or privacy (right to erasure). The row is
        removed and, under ``secure_delete`` (set on every connection this
        package opens), its bytes are overwritten in the database file; a
        TRUNCATE checkpoint then empties the WAL, best effort (another
        connection reading at that moment defers it; see
        :meth:`_clear_wal_after_erasure`). If ``keep_tombstones`` is enabled
        (default), a tombstone row is inserted recording the episode ID,
        original timestamp, episode type, and a content hash keyed by the
        store's salt (``hmac-sha256:...``); the audit trail's events carry the
        same hash, and an episode :meth:`record` minted has an id keyed by the
        salt too (the id outlives the delete in both). Without the salt, which is
        in the database and never in the audit trail, a guess at short content
        cannot be checked against them; whoever holds the database file holds
        the salt too. Tombstones and audit events written before this store had
        a salt carry a bare unsalted sha256, and episodes recorded before it, or
        imported from a team ledger, carry an unkeyed id.
        An imported team entry's ledger id and hash stay in ``team_entries`` either
        way, so a later v2 team import does not bring it back, and, where the line
        was recorded in the chain, ``team_chain`` keeps the ledger line's hash, its
        predecessor's hash and the author's ``team:<handle>``. A v3 replace brings
        back an entry its stream enforces unless ``team_operator=True``: only the
        CLI sets it, after a confirm on a terminal or with ANNEAL_TEAM_OVERRIDE=1.
        Like ``supersede(team_override=)`` it is a TRUSTED flag, friction rather than
        a boundary: a library or MCP caller that leaves it unset can never
        permanently un-hide what the ledger hides; one that sets it is asserting
        the operator's say.

        Args:
            episode_id: The 8-char hex episode ID.
            team_operator: the removal is the operator's own (CLI only).

        Returns:
            True if the episode was found and deleted, False if not found.

        Warns:
            UserWarning: if the audit event could not be written. The
                operation still SUCCEEDED — the audit trail is missing
                this event. Also counted on ``status().audit_write_failures``
                and logged; see :meth:`_audit_log_after_commit`.
        """
        with self._db_boundary("delete"):
            # The write lock is taken before any read (L3 r3 1009+22, codex): the
            # descendant set below must be the one the DELETE's trigger lowers, so
            # no writer may record a new derivation from this episode in between.
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE id = ?", (episode_id,)
            ).fetchone()
            if not row:
                if not self._defer_commit:
                    self._conn.commit()
                return False

            effects = self._delete_row_locked(row, team_operator=team_operator)
            links_removed = effects.links_removed
            trust_removed, team_left = effects.trust_removed, effects.team_left
            # 10.5c.5 L4 Fix: batch-aware commit for consistency with
            # record() and the other write-path methods. No current
            # caller invokes delete() inside a _batch(), but making it
            # batch-safe removes a forward-looking misuse hazard and
            # matches the rest of the batch-aware method set.
            if not self._defer_commit:
                self._conn.commit()

        # ⛔ POST-COMMIT: the row is DELETED. A bare emit raised a raw OSError
        # with the episode already gone (measured 2026-09-04) — the caller is
        # told the delete failed while the content is unrecoverable.
        # Before the audit emit: an on_audit_event callback must not find the
        # erased text still in the WAL (L3 r1 codex).
        self._clear_wal_after_erasure()
        self._audit_log_after_commit("delete", {
            "episode_id": row["id"],
            "type": row["type"],
            "content_hash": self._content_hash(row["content"]),
            **({"supersession_links_removed": links_removed} if links_removed else {}),
            **({"supersessions_removed": trust_removed} if trust_removed else {}),
            **({"team_supersessions_left": team_left} if team_left else {}),
        }, method="delete", committed="the deletion")

        return True

    def _delete_row_locked(self, row: sqlite3.Row, *, team_operator: bool) -> DeleteResult:
        """The deletion itself, inside the caller's write transaction: tombstone,
        supersession detach (rewires reported), team removal record, the DELETE
        (its triggers mark citing rows external and retire the origin key), then
        the trust re-check of the descendants. Shared by :meth:`delete` and
        :meth:`delete_by_origin_key`. Returns the effects as a ``"deleted"`` result."""
        if self._keep_tombstones:
            self._conn.execute(
                """INSERT OR IGNORE INTO tombstones
                   (id, timestamp, type, content_hash)
                   VALUES (?, ?, ?, ?)""",
                (row["id"], row["timestamp"], row["type"], self._content_hash(row["content"])),
            )

        linker_of = self._conn.execute(
            "SELECT COUNT(DISTINCT old_id) FROM team_snapshot_rows WHERE new_id = ?",
            (row["id"],)).fetchone()[0]
        if linker_of:
            _LOG.warning(
                "anneal-memory: delete of %s removes the team link(s) it makes over "
                "%d entr(ies) the team ledger still hides; they show in recall again",
                row["id"], linker_of)
        rewires: list[dict[str, str]] = []
        links_removed = self._detach_supersessions([row["id"]], rewires)
        self._remember_team_rows([row], "operator" if team_operator else "auto")
        # Read before the DELETE: the trigger below stops the closure walk at it.
        descendants = self._derivation_descendants([row["id"]]) - {row["id"]}
        # The episode_gone_marks_rows trigger marks every row that cited it
        # external: a deletion is a failed ground (CAP-08 D3 R3).
        self._conn.execute("DELETE FROM episodes WHERE id = ?", (row["id"],))
        # That lowered its descendants' effective trust, so their links are
        # re-checked after it, as set_trust does (L3 r2 1009+22).
        trust_removed, team_left = self._drop_links_trust_invalidated(descendants)
        return DeleteResult(
            outcome="deleted", episode_id=row["id"], links_removed=links_removed,
            rewires=rewires, trust_removed=trust_removed, team_left=team_left)

    # -- Origin keys (P(2), design project_memory/episode_origin_key_design_1010.md r6) --

    def _require_origin_key_column(self, operation: StoreOperation) -> None:
        # Checked per call, never cached: a read-only handle opened before the
        # migration sees the column as soon as a write-capable open adds it.
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(episodes)")}
        if "origin_key" not in cols:
            raise StoreError(
                "this store has no episode origin keys yet: open it once with a "
                "write-capable handle of this anneal-memory version or later",
                operation=operation, path=str(self._path))

    def _episode_version_locked(self, episode_id: str) -> str:
        """SHA-256 over the rows that name ``episode_id`` in every
        :data:`_EPISODE_VERSION_COVERED` table, each table's rows sorted. Runs in
        the caller's transaction or snapshot. The one computation behind
        :meth:`read_episode_versioned` and :meth:`delete_by_origin_key`'s check."""
        doc: dict[str, list[list[Any]]] = {}
        for table, (id_cols, value_cols) in _EPISODE_VERSION_COVERED.items():
            where = " OR ".join(f"{c} = ?" for c in id_cols)
            rows = self._conn.execute(
                f"SELECT {', '.join(value_cols)} FROM {table} WHERE {where}",
                [episode_id] * len(id_cols)).fetchall()
            doc[table] = sorted(
                (list(r) for r in rows), key=lambda r: json.dumps(r, sort_keys=True))
        blob = json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get_by_origin_key(self, origin_key: str) -> Episode | None:
        """The live episode carrying ``origin_key``, or ``None``."""
        validate_origin_key(origin_key)
        with self._db_boundary("get_by_origin_key"), self._read_snapshot():
            self._require_origin_key_column("get_by_origin_key")
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE origin_key = ?", (origin_key,)).fetchone()
        return self._row_to_episode(row) if row else None

    def read_episode_versioned(self, origin_key: str) -> tuple[Episode, str] | None:
        """The live episode carrying ``origin_key`` and its version, read in ONE
        snapshot, so the version describes exactly the episode returned. Pass the
        version to :meth:`delete_by_origin_key` as ``expected_version``.

        The version covers what an operator is shown: the episode's own rows and
        every row that names it (:data:`_EPISODE_VERSION_COVERED`). It does not
        cover a deletion's cascade (links carried past the episode, descendants'
        links the trust re-check removes): that is the rule's, and
        :class:`DeleteResult` reports it."""
        validate_origin_key(origin_key)
        with self._db_boundary("read_episode_versioned"), self._read_snapshot():
            self._require_origin_key_column("read_episode_versioned")
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE origin_key = ?", (origin_key,)).fetchone()
            if row is None:
                return None
            version = self._episode_version_locked(row["id"])
        return self._row_to_episode(row), version

    def origin_key_status(self, origin_key: str) -> OriginKeyStatus:
        """Whether ``origin_key`` names a live episode, a deleted one, or nothing."""
        validate_origin_key(origin_key)
        with self._db_boundary("origin_key_status"), self._read_snapshot():
            self._require_origin_key_column("origin_key_status")
            live = self._conn.execute(
                "SELECT id FROM episodes WHERE origin_key = ?", (origin_key,)).fetchone()
            if live:
                return OriginKeyStatus(state="live", episode_id=live[0])
            gone = self._conn.execute(
                "SELECT episode_id, retired_at, effect_id FROM retired_origin_keys "
                "WHERE origin_key = ?", (origin_key,)).fetchone()
        if gone:
            return OriginKeyStatus(state="retired", episode_id=gone[0],
                                   retired_at=gone[1], effect_id=gone[2])
        return OriginKeyStatus(state="unknown")

    def delete_by_origin_key(
        self,
        origin_key: str,
        *,
        expected_version: str,
        effect_id: str,
        team_operator: bool = False,
    ) -> DeleteResult:
        """Delete the episode carrying ``origin_key`` if its version is still
        ``expected_version`` (from :meth:`read_episode_versioned`), recording
        ``effect_id`` on the retired key so a retry is recognised.

        Idempotent per ``effect_id``: a retry after the delete committed returns
        ``"already_applied"``. ``team_operator`` is :meth:`delete`'s: ``True``
        records the removal as the operator's, so a team replay does not bring the
        entry back; a caller passes it only after its own consent check.
        The deletion is :meth:`delete`'s, and the result reports its cascade."""
        validate_origin_key(origin_key)
        validate_origin_key(effect_id, what="effect_id")
        result: DeleteResult
        row = None
        with self._db_boundary("delete_by_origin_key"):
            self._require_origin_key_column("delete_by_origin_key")
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE origin_key = ?", (origin_key,)).fetchone()
            if row is None:
                gone = self._conn.execute(
                    "SELECT episode_id, effect_id FROM retired_origin_keys WHERE origin_key = ?",
                    (origin_key,)).fetchone()
                if gone is None:
                    result = DeleteResult(outcome="unknown")
                elif gone[1] == effect_id:
                    result = DeleteResult(outcome="already_applied", episode_id=gone[0])
                else:
                    result = DeleteResult(outcome="deleted_by_other", episode_id=gone[0])
            else:
                current = self._episode_version_locked(row["id"])
                if current != expected_version:
                    result = DeleteResult(outcome="version_mismatch",
                                          episode_id=row["id"], version=current)
                else:
                    result = self._delete_row_locked(row, team_operator=team_operator)
                    self._conn.execute(
                        "UPDATE retired_origin_keys SET effect_id = ? "
                        "WHERE origin_key = ? AND effect_id IS NULL",
                        (effect_id, origin_key))
            if not self._defer_commit:
                self._conn.commit()
        if result.outcome == "deleted" and row is not None:
            # ⛔ POST-COMMIT, as delete()'s: the row is gone; an audit failure warns.
            self._clear_wal_after_erasure()  # before the audit emit (L3 r1 codex)
            self._audit_log_after_commit("delete", {
                "episode_id": row["id"],
                "type": row["type"],
                "content_hash": self._content_hash(row["content"]),
                "origin_key": origin_key,
                "effect_id": effect_id,
                **({"supersession_links_removed": result.links_removed} if result.links_removed else {}),
                **({"supersessions_rewired": result.rewires} if result.rewires else {}),
                **({"supersessions_removed": result.trust_removed} if result.trust_removed else {}),
                **({"team_supersessions_left": result.team_left} if result.team_left else {}),
            }, method="delete_by_origin_key", committed="the deletion")
        return result

    def recall(
        self,
        since: str | None = None,
        until: str | None = None,
        episode_type: EpisodeType | str | None = None,
        source: str | None = None,
        keyword: str | None = None,
        limit: int = 100,
        offset: int = 0,
        include_superseded: bool = False,
        order: str = "newest",
        *,
        tags: str | Sequence[str] | None = None,
        model: str | None = None,
    ) -> RecallResult:
        """Query episodes with filters.

        Args:
            since: ISO 8601 timestamp — episodes after this time.
            until: ISO 8601 timestamp — episodes before this time.
            episode_type: Filter by episode type.
            source: Filter by source/agent.
            keyword: Search content (LIKE %keyword%). Wildcards % and _ are escaped.
            limit: Max episodes to return.
            offset: Skip first N matching episodes.
            include_superseded: Also return episodes a newer episode was
                recorded as replacing, each with ``superseded_by`` set. By
                default they are left out (and out of ``total_matching``).
            order: ``"newest"`` (timestamp, newest first) or ``"relevance"``: with a
                ``keyword``, the same matches ranked by how much each is about the
                keyword (how often it occurs, relative to the episode's length, and
                whether it is in the opening), newest first among equals. Ranking
                only reorders: ``total_matching`` and the set paged through with
                ``offset`` are the same under both, and a score depends only on its
                own episode, so a write that does not match moves no match (a new
                match shifts later pages under either order). Without a keyword there is
                nothing to rank by, and the order is newest first.
            tags: Only episodes that carry this tag, or every one of these tags
                (``metadata["tags"]``). Matched whole, case included.
            model: Only episodes labelled with this model (:attr:`Episode.model`).
                Matched whole, case included; an episode with no label never matches.

        Returns:
            RecallResult with matching episodes and total count.
        """
        if order not in RECALL_ORDERS:
            raise ValueError(f"order must be one of {RECALL_ORDERS}, not {order!r}")
        since, until = _recall_cutoff(since, "since"), _recall_cutoff(until, "until")
        if episode_type is not None and isinstance(episode_type, str):
            episode_type = EpisodeType(episode_type)
        wanted_tags = _tag_filter(tags)
        model = _model_label(model)

        with self._db_boundary("recall"), self._read_snapshot():
            conditions, params, has_links = self._recall_conditions(
                since=since, until=until, episode_type=episode_type, source=source,
                include_superseded=include_superseded, tags=wanted_tags, model=model,
            )
            if keyword:
                conditions.append(_keyword_like_sql(keyword))
                params.append(_keyword_like_pattern(keyword))
            where = " AND ".join(conditions) if conditions else "1=1"

            # The count and the page are read in one snapshot (_read_snapshot), so a
            # concurrent writer cannot make total_matching disagree with the rows.
            count_row = self._conn.execute(
                f"SELECT COUNT(*) FROM episodes WHERE {where}", params
            ).fetchone()
            total = count_row[0]

            # Past the total a limit or offset means nothing, and 2**63 does not fit
            # SQLite's integer.
            skip = min(max(offset, 0), total)
            take = -1 if limit < 0 else min(limit, total)
            ranked = order == "relevance" and bool(keyword)
            if ranked and total and keyword:
                rank_sql, rank_params = _keyword_rank_sql(keyword)
                # id last: equal score and timestamp still page in one fixed order.
                rows = self._conn.execute(
                    f"""SELECT * FROM episodes WHERE {where}
                        ORDER BY {rank_sql} DESC, {_INSTANT_FUNCTION}(timestamp) DESC, id
                        LIMIT ? OFFSET ?""",
                    [*params, *rank_params, take, skip],
                ).fetchall()
            else:
                rows = self._newest_page(where, params, take, skip, total)

            replaced_by: dict[str, str] = {}
            if has_links and include_superseded and rows:
                replaced_by = self._live_replacements(
                    [row["id"] for row in rows], until
                )

        episodes = [self._row_to_episode(row) for row in rows]
        if replaced_by:
            episodes = [
                dataclasses.replace(ep, superseded_by=replaced_by[ep.id])
                if ep.id in replaced_by else ep
                for ep in episodes
            ]

        return RecallResult(
            episodes=episodes,
            total_matching=total,
            query_params={
                k: v
                for k, v in {
                    "since": since,
                    "until": until,
                    "type": episode_type.value if isinstance(episode_type, EpisodeType) else episode_type,
                    "source": source,
                    "tags": wanted_tags or None,
                    "model": model,
                    "keyword": keyword,
                    "limit": limit,
                    "offset": offset,
                    "include_superseded": include_superseded or None,
                    "order": "relevance" if order == "relevance" and keyword else None,
                }.items()
                if v is not None
            },
        )

    def _newest_page(
        self, where: str, params: list[Any], limit: int, offset: int, total: int,
    ) -> list[Any]:
        """The ``total`` rows ``where`` selects, newest instant first (equal instants:
        last written first), ``LIMIT limit OFFSET offset`` as SQLite reads them. Rows in
        the stored form come from the timestamp index in order; the odd rows an earlier
        release wrote are merged in by their instant. Only odd rows from
        :func:`_odd_floor` of the page's oldest stored row up can belong on the page, so
        with none there it costs one short index range. The merge reads id and
        timestamp only, then the page's rows whole."""
        offset = max(offset, 0)
        want = total if limit < 0 else min(offset + limit, total)
        if offset >= want:
            return []
        # rowid last in both queries and in the merge: one fixed order for equal
        # instants, the one the index walk gives (a row's rowid follows its write).
        stored = (f"FROM episodes WHERE ({where}) AND {_IS_STORED_SQL} "
                  "ORDER BY timestamp DESC, rowid DESC")
        last = self._conn.execute(
            f"SELECT timestamp {stored} LIMIT 1 OFFSET ?", [*params, want - 1]).fetchone()
        floor = _odd_floor(last[0]) if last is not None and isinstance(last[0], str) else ""
        odd = self._conn.execute(
            f"SELECT rowid, timestamp, id FROM episodes WHERE ({where}) AND {_IS_ODD_SQL}"
            + (" AND timestamp >= ?" if floor else ""),
            [*params, *([floor] if floor else [])])
        first = odd.fetchone()
        if first is None:
            return self._conn.execute(
                f"SELECT * {stored} LIMIT ? OFFSET ?",
                [*params, want - offset, offset]).fetchall()
        # Streamed: the merge holds at most offset + limit rowids, timestamps and ids,
        # so a page near the top never holds every odd row (a deep offset can).
        picks = self._conn.execute(
            f"SELECT rowid, timestamp, id {stored} LIMIT ?", [*params, want]).fetchall()
        page = [r[2] for r in heapq.nlargest(
            want, itertools.chain(picks, [first], odd),
            key=lambda r: (_instant_sort_key(r[1]), r[0]))[offset:]]
        rows: dict[str, Any] = {}
        for start in range(0, len(page), 500):
            chunk = page[start:start + 500]
            for r in self._conn.execute(
                    f"SELECT * FROM episodes WHERE id IN ({','.join('?' * len(chunk))})",
                    chunk):
                rows[r["id"]] = r
        return [rows[i] for i in page]

    @contextmanager
    def _read_snapshot(self) -> Iterator[None]:
        """Run the block's reads in one transaction, so they see one committed
        state. Inside a caller's open transaction (a ``_batch``) it adds nothing:
        that transaction already gives one view. Use inside ``_db_boundary``,
        which reports a database error; this rolls back its own transaction on any
        exception either way."""
        if self._conn.in_transaction:
            yield
            return
        self._conn.execute("BEGIN")
        try:
            yield
        except BaseException:
            if self._conn.in_transaction:
                self._conn.rollback()
            raise
        if self._conn.in_transaction:
            self._conn.execute("COMMIT")

    def _recall_conditions(
        self,
        *,
        since: str | None,
        until: str | None,
        episode_type: EpisodeType | None,
        source: str | None,
        include_superseded: bool,
        tags: list[str],
        model: str | None,
    ) -> tuple[list[str], list[Any], bool]:
        """The WHERE conditions (and params) :meth:`recall`'s filters select, plus
        whether the supersession table exists. Call inside ``_db_boundary``."""
        conditions: list[str] = []
        params: list[Any] = []
        if since:
            conditions.append(f"{_INSTANT_FUNCTION}(timestamp) >= ?")
            params.append(since)
        if until:
            conditions.append(f"{_INSTANT_FUNCTION}(timestamp) <= ?")
            params.append(until)
        if episode_type is not None:
            conditions.append("type = ?")
            params.append(episode_type.value)
        if source:
            conditions.append("source = ?")
            params.append(source)
        # As bytes: metadata that is not valid UTF-8 would fail the call itself.
        for tag in tags:
            conditions.append(f"{_HAS_TAG_FUNCTION}(CAST(metadata AS BLOB), typeof(metadata), CAST('{{' AS BLOB), ?)")
            params.append(tag)
        if model is not None:
            conditions.append(f"{_MODEL_FUNCTION}(CAST(metadata AS BLOB), typeof(metadata), CAST('{{' AS BLOB)) = ?")
            params.append(model)
        has_links = self._has_supersessions_table()
        if has_links and not include_superseded:
            hide_sql, hide_params = _hidden_by_supersession_sql(until)
            conditions.append(f"id NOT IN ({hide_sql})")
            params.extend(hide_params)
        return conditions, params, has_links

    def keyword_candidates(
        self,
        keywords: list[str],
        *,
        limit_per_keyword: int,
        since: str | None = None,
        until: str | None = None,
        episode_type: EpisodeType | str | None = None,
        source: str | None = None,
        include_superseded: bool = False,
        tags: str | Sequence[str] | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Episode], dict[str, int], int]:
        """Several :meth:`recall` keyword queries answered by one scan.

        Returns ``(episodes, doc_freq, corpus_n)``: the union of each keyword's
        newest ``limit_per_keyword`` matches (by id), each keyword's
        ``total_matching``, and the number of episodes the filters select with no
        keyword. A keyword matches as in :meth:`recall`. All three are read in one
        snapshot, so a concurrent writer cannot make the counts disagree with each
        other or with the episodes.

        Equal to ``recall(keyword=kw, limit=limit_per_keyword, ...)`` per keyword
        plus ``recall(limit=0, ...)``, except that among episodes with an identical
        timestamp at a keyword's cutoff the one kept may differ (SQL gives no
        order there either).
        """
        return self._keyword_scan(
            keywords, frozenset(), limit_per_keyword=limit_per_keyword, since=since,
            until=until, episode_type=episode_type, source=source,
            include_superseded=include_superseded, tags=tags, model=model,
        )

    def _keyword_scan(
        self,
        keywords: list[str],
        words: frozenset[str],
        *,
        limit_per_keyword: int,
        since: str | None = None,
        until: str | None = None,
        episode_type: EpisodeType | str | None = None,
        source: str | None = None,
        include_superseded: bool = False,
        tags: str | Sequence[str] | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Episode], dict[str, int], int]:
        """:meth:`keyword_candidates`, with the keywords in ``words`` matched as whole
        words (:func:`_keyword_found`): an episode that holds such a keyword only inside
        another word is neither a candidate for it nor counted in its ``doc_freq``. The
        word search (``search_episodes``) passes the three-letter words of its query."""
        if episode_type is not None and isinstance(episode_type, str):
            episode_type = EpisodeType(episode_type)
        if limit_per_keyword < 0:
            raise ValueError("keyword_candidates: limit_per_keyword must be >= 0")
        since, until = _recall_cutoff(since, "since"), _recall_cutoff(until, "until")
        kws = list(dict.fromkeys(keywords))
        with self._db_boundary("keyword_candidates"), self._read_snapshot():
            conditions, params, has_links = self._recall_conditions(
                since=since, until=until, episode_type=episode_type, source=source,
                include_superseded=include_superseded, tags=_tag_filter(tags),
                model=_model_label(model),
            )
            base = " AND ".join(conditions) if conditions else "1=1"
            corpus_n = self._conn.execute(
                f"SELECT COUNT(*) FROM episodes WHERE {base}", params
            ).fetchone()[0]
            doc_freq = {kw: 0 for kw in kws}
            kept: dict[str, str] = {}  # id -> timestamp, for the newest-first union
            rows: list[Any] = []
            # Keywords are scanned in groups: one OR chain of LIKEs per group keeps the
            # expression under SQLite's depth limit for any number of keywords (one chain
            # of 1,100 failed "Expression tree is too large" in review, 2026-10-04).
            for g in range(0, len(kws), _KEYWORD_SCAN_GROUP):
                group = kws[g:g + _KEYWORD_SCAN_GROUP]
                patterns = [_keyword_like_pattern(kw) for kw in group]
                flags = ", ".join(_keyword_like_sql(kw) for kw in group)
                any_kw = " OR ".join(_keyword_like_sql(kw) for kw in group)
                # A whole word's LIKE match is checked again in Python, only on the
                # rows where that LIKE matched.
                whole = [kw in words for kw in group]
                content = ", content" if any(whole) else ""
                hits = self._conn.execute(
                    f"""SELECT id, timestamp, {flags}{content} FROM episodes
                        WHERE {base} AND ({any_kw})
                        ORDER BY {_INSTANT_FUNCTION}(timestamp) DESC""",
                    [*patterns, *params, *patterns],
                )
                for row in hits:
                    lowered: str | None = None
                    for i, kw in enumerate(group):
                        if row[2 + i] and whole[i]:
                            if lowered is None:
                                lowered = _lowered(row[2 + len(group)] or "")
                            if not _keyword_found(kw, lowered, True):
                                continue
                        if row[2 + i]:
                            doc_freq[kw] += 1
                            if doc_freq[kw] <= limit_per_keyword:
                                kept[row[0]] = row[1]
            keep = dict.fromkeys(
                sorted(kept, key=lambda i: _instant_sort_key(kept[i]), reverse=True)
            )
            if keep:
                ids = list(keep)
                for start in range(0, len(ids), 500):
                    chunk = ids[start:start + 500]
                    rows.extend(self._conn.execute(
                        f"SELECT * FROM episodes WHERE id IN ({','.join('?' * len(chunk))})",
                        chunk,
                    ).fetchall())
            replaced_by: dict[str, str] = {}
            if has_links and include_superseded and rows:
                replaced_by = self._live_replacements(
                    [row["id"] for row in rows], until
                )
        by_id = {}
        for row in rows:
            ep = self._row_to_episode(row)
            if ep.id in replaced_by:
                ep = dataclasses.replace(ep, superseded_by=replaced_by[ep.id])
            by_id[ep.id] = ep
        return {i: by_id[i] for i in keep if i in by_id}, doc_freq, corpus_n

    def has_supersessions(self) -> bool:
        """True when this store has at least one supersession link (cheap; recall's
        CAP-04 redirect runs only then)."""
        with self._db_boundary("keyword_candidates"):
            return self._has_supersessions_table() and self._conn.execute(
                "SELECT 1 FROM supersessions LIMIT 1").fetchone() is not None

    def redirectable_ids(
        self, ids: Iterable[str], until: str | None = None,
    ) -> dict[str, Episode]:
        """``{replaced_id: the live head EPISODE recall may SERVE for it}`` (CAP-04): the head is
        computed over the links a wrap did not propose (``source='wrap'``) and a delete did
        not rewire (``'rewired'``, whose origin may have been a wrap link) ONLY, so every
        serving path (recall's swap, :meth:`replaced_matches`) shares this one head. Those
        links still hide (that ordering is :meth:`_live_replacements`' all-links one); they
        never serve. An id with no servable path, or whose servable end is itself hidden
        (a wrap link supersedes it), is absent. The head rows are read in the same snapshot
        as the walk and the hidden test, so the head is chosen and read in one state and a
        caller needs no second read (a later one could see a state the choice never did).
        ``until`` is recall's cutoff
        (``exclude_recent_minutes``): only replacements at or before it exist, for the head
        and for the hidden test alike, so an excluded episode is never served. Among
        equal-timestamp ends the greater id is the head (the walk orders by
        ``timestamp, id`` and the last wins)."""
        want = list(ids)
        until = _recall_cutoff(until, "until")
        with self._db_boundary("redirectable_ids"), self._read_snapshot():
            if not want or not self._has_supersessions_table():
                return {}
            heads = self._live_replacements(want, until, servable_only=True)
            hide_sql, hide_params = _hidden_by_supersession_sql(until)
            ends = sorted(set(heads.values()))
            hidden: set[str] = set()
            for start in range(0, len(ends), 500):
                chunk = ends[start:start + 500]
                hidden.update(r[0] for r in self._conn.execute(
                    f"SELECT id FROM episodes WHERE id IN ({','.join('?' * len(chunk))}) "
                    f"AND id IN ({hide_sql})", [*chunk, *hide_params]))
            keep = sorted({h for h in heads.values() if h not in hidden})
            rows: dict[str, Episode] = {}
            for start in range(0, len(keep), 500):
                chunk = keep[start:start + 500]
                for r in self._conn.execute(
                        f"SELECT * FROM episodes WHERE id IN ({','.join('?' * len(chunk))})",
                        chunk):
                    rows[r["id"]] = self._row_to_episode(r)
            return {o: rows[h] for o, h in heads.items() if h in rows}

    def replaced_matches(
        self, phrase: str, *, max_heads: int, max_olds: int = 5,
    ) -> "ReplacedMatches":
        """Episodes a supersession hides whose content contains ``phrase`` (matched as
        :meth:`recall` matches a keyword) and that :meth:`redirectable_ids` would serve a
        replacement for, grouped by that live replacement (``superseded_by``).

        Servability is a SQL predicate on the scan (the episode's own first link is not
        wrap-proposed or rewired), so an unservable hidden match is never read or counted,
        and the exact test (the head is reached through servable links only) runs per
        page. The scan has NO row budget: it reads every servable candidate, which is the
        work asked for. It returns the ``max_heads`` heads that are most current (newest
        timestamp first), each with its newest ``max_olds`` matches, newest first; what
        that cut leaves out is COUNTED in the result (``more_heads``, ``more_olds``) for
        the caller to show (L3 r5: a row budget had dropped a valid redirect silently)."""
        if max_heads < 1 or max_olds < 1:
            raise ValueError("replaced_matches: max_heads and max_olds must be >= 1")
        kept_by_head: dict[str, list[Any]] = {}
        head_eps: dict[str, Episode] = {}
        count_by_head: dict[str, int] = {}
        with self._db_boundary("keyword_candidates"), self._read_snapshot():
            if not phrase or not self._has_supersessions_table():
                return ReplacedMatches([], 0, 0, {}, {})
            hide_sql, hide_params = _hidden_by_supersession_sql(None)
            pattern = _keyword_like_pattern(phrase)
            page = 500
            after: tuple[str, str] | None = None
            while True:
                cursor = "" if after is None else " AND (timestamp, id) < (?, ?)"
                rows = self._conn.execute(
                    f"SELECT * FROM episodes WHERE id IN ({hide_sql}) AND "
                    f"{_keyword_like_sql(phrase)} AND EXISTS (SELECT 1 FROM supersessions q "
                    f"WHERE q.old_id = episodes.id AND q.source NOT IN ('wrap', 'rewired')){cursor} "
                    "ORDER BY timestamp DESC, id DESC LIMIT ?",
                    [*hide_params, pattern, *(after or ()), page]).fetchall()
                heads = self.redirectable_ids([r["id"] for r in rows])
                for r in rows:
                    head_ep = heads.get(r["id"])
                    if head_ep is None:
                        continue
                    head = head_ep.id
                    head_eps[head] = head_ep
                    count_by_head[head] = count_by_head.get(head, 0) + 1
                    kept = kept_by_head.setdefault(head, [])
                    kept.append(r)
                    if len(kept) > max_olds:  # the scan is by text: keep by instant
                        kept.sort(key=lambda k: (_instant_sort_key(k["timestamp"]), k["id"]),
                                  reverse=True)
                        del kept[max_olds:]
                if len(rows) < page:
                    break
                after = (rows[-1]["timestamp"], rows[-1]["id"])
            for kept in kept_by_head.values():
                kept.sort(key=lambda k: (_instant_sort_key(k["timestamp"]), k["id"]),
                          reverse=True)
            order = sorted(count_by_head,
                           key=lambda h: (_instant_sort_key(head_eps[h].timestamp), h),
                           reverse=True)
            chosen = order[:max_heads]
            head_rows = {h: head_eps[h] for h in chosen}
            trust = self.effective_trust_map(
                [*chosen, *(r["id"] for h in chosen for r in kept_by_head[h])])
        out = [dataclasses.replace(self._row_to_episode(r), superseded_by=h)
               for h in chosen for r in kept_by_head[h]]
        return ReplacedMatches(
            out, len(order) - len(chosen),
            sum(count_by_head[h] - len(kept_by_head[h]) for h in chosen), head_rows, trust)

    def episodes_since_wrap(self) -> list[Episode]:
        """Get all episodes since the last completed wrap.

        This is the compression window — what the LLM needs to see
        when producing the next continuity file.

        Uses session IDs (not timestamps) for precision — avoids
        same-second boundary issues.
        """
        with self._db_boundary("episodes_since_wrap"), self._read_snapshot():
            last_wrap = self._conn.execute(
                "SELECT id FROM wraps ORDER BY id DESC LIMIT 1"
            ).fetchone()

            if last_wrap:
                # Episodes with session_id > last wrap's ID are post-wrap.
                # Also include any with NULL session_id (shouldn't happen, but safe).
                rows = self._conn.execute(
                    f"""SELECT * FROM episodes
                       WHERE CAST(session_id AS INTEGER) > ? OR session_id IS NULL
                       ORDER BY {_INSTANT_FUNCTION}(timestamp) ASC, rowid ASC""",
                    (last_wrap["id"],),
                ).fetchall()
            else:
                # No wraps yet — all episodes are in the compression window
                rows = self._conn.execute(
                    f"SELECT * FROM episodes ORDER BY {_INSTANT_FUNCTION}(timestamp) ASC, rowid ASC"
                ).fetchall()

        return [self._row_to_episode(row) for row in rows]

    def status(self) -> StoreStatus:
        """Get store status snapshot. The database fields (counts, wrap and
        audit-health metadata) are one snapshot; the continuity size and audit
        stats come from files and are read after it."""
        # One read snapshot: the counts below must describe one committed state,
        # not one per statement (0.9.32 CHANGELOG has the measured failure).
        with self._db_boundary("status"), self._read_snapshot():
            total = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            since_wrap = self._count_episodes_since_wrap()
            total_wraps = self._conn.execute("SELECT COUNT(*) FROM wraps").fetchone()[0]
            tombstone_count = self._conn.execute(
                "SELECT COUNT(*) FROM tombstones"
            ).fetchone()[0]

            last_wrap_row = self._conn.execute(
                "SELECT wrapped_at FROM wraps ORDER BY id DESC LIMIT 1"
            ).fetchone()
            last_wrap_at = last_wrap_row["wrapped_at"] if last_wrap_row else None

            wrap_started = self._get_metadata("wrap_started_at")
            wrap_in_progress = bool(wrap_started)

            # Episodes by type
            type_rows = self._conn.execute(
                "SELECT type, COUNT(*) as count FROM episodes GROUP BY type"
            ).fetchall()
            episodes_by_type = {row["type"]: row["count"] for row in type_rows}

            # The health fields read metadata rows too: keep them in the snapshot.
            audit_failures = self._current_audit_failures()
            audit_last_failure = self._current_audit_last_failure()
            requires_baton = self.consolidate_requires_baton()
            origin_counts = self._origin_counts_locked()

        # Continuity file size — file read, outside the DB boundary.
        # AM-STATUS-HARDEN (spore-084): guard the read. A corrupt / non-UTF8
        # continuity (or a delete/permission race after the exists() check) must
        # NOT fault status() ITSELF — this is a convenience char-count, and
        # status() is a health surface read by dashboards/consumers that
        # must degrade gracefully. None = "couldn't
        # measure" (already the value when the file is absent), not a crash.
        # Generation 3: the latest version's length; the file only with no row.
        continuity_path = self.continuity_path
        continuity_chars = None
        try:
            with self._db_boundary("status"):
                latest_identity = self._latest_identity()
        except StoreError:
            latest_identity = None  # a locked or corrupt DB: measure the file

        if latest_identity is not None:
            continuity_chars = len(latest_identity["text"])
        elif continuity_path.exists():
            try:
                continuity_chars = len(continuity_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, OSError):
                continuity_chars = None

        # Audit health snapshot (Diogenes ARCH finding, Apr 13 2026).
        # Cheap visibility — lazy init inside stats() if needed, no chain
        # walk. Defaults below keep the fields backward-compatible when
        # audit is disabled.
        audit_enabled = self._audit is not None
        audit_log_path: str | None = None
        audit_entry_count: int | None = None
        audit_retention_days: int | None = None
        if self._audit is not None:
            try:
                audit_stats = self._audit.stats()
            except (OSError, UnicodeError):
                # Audit layer is enabled but its files are unreadable
                # (permissions, disk issue, etc.). Surface enabled=True
                # with None fields so the operator sees the state without
                # status() itself raising.
                #
                # ⛔ ``UnicodeError`` IS NOT AN ``OSError``, AND IT BECAME
                # REACHABLE HERE ON 2026-09-07 WITHOUT THIS LINE BEING
                # TOUCHED. ``_read_last_valid_entry`` used to swallow
                # ``UnicodeDecodeError``; it now propagates, deliberately,
                # so a FAILED scan cannot be mistaken for an EMPTY one.
                # ``stats()`` calls that scan, so an active audit file
                # holding invalid UTF-8 now crashes the health endpoint
                # instead of degrading it. Found by codex (L3 round 2,
                # 2026-09-07) as a CROSS-MODULE consequence of an
                # audit.py-local fix.
                # ⚡ The general shape: widening what a callee raises is an
                # API change for every caller's except clause, and the
                # callers do not appear in the diff that makes it.
                pass
            else:
                audit_log_path = audit_stats["log_path"]
                audit_entry_count = audit_stats["entry_count"]
                audit_retention_days = audit_stats["retention_days"]

        return StoreStatus(
            total_episodes=total,
            episodes_since_wrap=since_wrap,
            total_wraps=total_wraps,
            last_wrap_at=last_wrap_at,
            wrap_in_progress=wrap_in_progress,
            tombstone_count=tombstone_count,
            continuity_chars=continuity_chars,
            episodes_by_type=episodes_by_type,
            audit_enabled=audit_enabled,
            audit_log_path=audit_log_path,
            audit_entry_count=audit_entry_count,
            audit_retention_days=audit_retention_days,
            audit_write_failures=audit_failures,
            audit_last_failure=audit_last_failure,
            prune_failures=self._prune_failures,
            prune_last_failure=self._prune_last_failure,
            prune_behind=self._prune_behind,
            consolidate_requires_baton=requires_baton,
            origin_counts=origin_counts,
        )

    # -- Wrap lifecycle --

    def wrap_started(
        self,
        *,
        token: str,
        episode_ids: list[str],
        allow_restart: bool = False,
        gated_session_id: str | None = None,
        expect_last_wrap_id: int | None = None,
        token_bound: bool = False,
        today: str | None = None,
        max_chars: int | None = None,
        expect_continuity_sha256: str | None = None,
        lease_token: str | None = None,
        idempotency: tuple[str, str, str] | None = None,
        prepare_id: str | None = None,
    ) -> None:
        """Mark that a wrap has been initiated (prepare_wrap called).

        Both ``token`` and ``episode_ids`` are required keyword-only
        arguments. v0.3.0 removed the legacy no-arg form that produced
        a partial wrap-in-progress state (``wrap_started_at`` set but
        ``wrap_token`` empty) — Python now enforces the contract at
        the call site rather than at runtime via a DeprecationWarning.

        **Single-writer guard (AM-PREPARE-GUARD, 0.4.2).** Refuses to
        overwrite an in-flight wrap. If ``wrap_started_at`` is already
        set this raises :class:`WrapInProgressError` rather than
        clobbering the existing token + episode snapshot (which would
        strand the open wrap's compression — only the save-side CAS
        caught it before). The block opens with ``BEGIN IMMEDIATE``, so
        the guard read takes the write lock and the check-and-set is
        atomic ACROSS CONNECTIONS: a second ``wrap_started`` cannot slip
        between the check and the INSERTs.

        ⚠ THIS DOCSTRING WAS FALSE BEFORE THE ``BEGIN IMMEDIATE``, and the
        way it was false is worth keeping. It said the check read
        ``wrap_started_at`` *"inside the SAME transaction as the writes"*.
        It did not: a bare SELECT opens no transaction under
        ``isolation_level=""``, which the inline comment at the guard
        stated correctly while this paragraph — the one a caller actually
        reads — asserted the opposite. Measured 2026-09-03,
        ``in_transaction`` was ``False`` at the guard read. The fallback
        the comment offered does not cover this path either:
        ``continuity_lock`` is taken inside
        :func:`validated_save_continuity` only, never in
        :func:`prepare_wrap`, which is what calls this method. :func:`prepare_wrap` guards
        earlier and so reaches this method with an empty flag; this is
        the structural backstop that protects every other direct caller
        and closes ``prepare_wrap``'s own check→write window. Pass
        ``allow_restart=True`` to deliberately DISCARD the in-progress
        wrap and start fresh (equivalent to :meth:`wrap_cancelled` then
        a new wrap, but without the separate cancel audit event). It
        discards a gated or token-bound wrap too: neither bound applies.

        Writes the ``wrap_started_at`` flag, the session-handshake
        token and the frozen episode-ID snapshot, so
        :meth:`validated_save_continuity` can verify the token and filter its
        re-fetched episode set to exactly the frozen list. (4.0: the section
        schema and re-derive roots are gone; their metadata keys are reset to
        empty so a restart over a 3.x wrap leaves no stale value.)

        The wrap-lifecycle metadata writes happen inside a single SQL transaction
        (one ``INSERT OR REPLACE`` per key, one commit at the end) so a
        crash mid-write cannot leave the store with a timestamp but no
        token or a token but no episode list.

        Args:
            token: Session-handshake token (uuid4().hex from
                :func:`prepare_wrap`). Must be non-empty.
            episode_ids: Frozen list of 8-char episode IDs the agent
                was shown for compression. Empty list is valid
                (caller explicitly starting a wrap with no snapshot
                content). Stored JSON-encoded in the
                ``wrap_episode_ids`` metadata key. A direct call freezes the rows
                under this call's write lock, not at your earlier read. Use
                :func:`prepare_wrap` to check for replacements since the prompt
                was built as well.
            expect_continuity_sha256: SHA-256 of the continuity text the caller
                composed from (:meth:`load_continuity`, ``""`` for no file).
                Compared under this call's write lock, which every identity
                write also holds, so an edit
                that landed after the caller's read refuses the start
                (:class:`WrapContinuityMovedError`). ``None`` skips the check.
            token_bound: The token was supplied by the caller
                (``prepare_wrap(wrap_token=...)``), so :meth:`wrap_cancelled`
                refuses to end this wrap without ``expect_token`` or ``force``
                (:class:`WrapCancelBoundError`). Must be a bool.
            max_chars: The memory-file size limit the step's prompt states, kept with
                the wrap (:meth:`wrap_max_chars`) so the save enforces the same one.
                ``None`` records none (the save then uses the default).
            lease_token: Prepare under the consolidation lease this fencing
                token names (generation 3, :meth:`lease_acquire`): under this
                call's write lock, the token's hash, the live lease's epoch and
                the latest identity version are recorded with the wrap
                (:meth:`wrap_lease_fence`), and the save is admitted only when it
                presents the same token and all three still hold. A token that is
                not the live lease's raises :class:`LeaseFencedError`; nothing is
                written. Without it, an unexpired lease refuses the start
                (``lease_held``); either way the latest identity version is
                recorded, and the wrap's save is refused when it moved.
            idempotency: ``(key, request_hash, result_json)`` from
                ``prepare_wrap(idempotency_key=...)``: the key row is inserted in
                this transaction. The unlocked guard reads the open wrap first and
                the key after it; under the lock the key is read first. Either way
                the key is decided before a wrap in progress refuses, so a retry
                racing its own first call is a replay, not a
                :class:`WrapInProgressError`: a key already committed for the same
                request raises ``_IdempotentReplay`` (its stored result, the wrap
                token); for another request, :class:`IdempotencyConflictError`.
            prepare_id: An id new for this wrap (``prepare_wrap`` mints one per
                wrap and returns it), recorded with the token and the start time
                written here. The save given it refuses unless it is the open
                wrap's (see ``validated_save_continuity(prepare_id=...)``), so a
                reply written for a wrap that was cancelled and prepared again
                under the same token cannot be saved against the new one. ``None``
                records none. Must be a non-empty str.

        Raises:
            ValueError: If ``token`` is empty. The canonical pipeline
                always mints a non-empty token via ``uuid.uuid4().hex``;
                an empty token is a contract violation. Also if ``token``
                already started a wrap on this store (since 4.0.7, which
                records each one): a token names one wrap only, so a reply
                written for an earlier wrap (saved or cancelled) can never be
                saved against this one. ``allow_restart`` does not lift it.
                Nothing is written.
            TypeError: If ``episode_ids`` is not a ``list``, or is a
                list containing a non-``str`` element. Both checks run
                at the entry point — before any SQL write — so a
                caller type error surfaces here rather than later as a
                store-integrity ``StoreError`` at
                :meth:`load_wrap_snapshot`.
            WrapInProgressError: If a wrap is already in progress
                (``wrap_started_at`` set) and ``allow_restart`` is
                ``False``. Raised inside the write transaction, before
                any metadata is mutated, so a refused call leaves the
                in-flight wrap's token and snapshot untouched.

        Warns:
            UserWarning: if the audit event could not be written. The
                operation still SUCCEEDED — the audit trail is missing
                this event. Also counted on ``status().audit_write_failures``
                and logged; see :meth:`_audit_log_after_commit`.
        """
        self._wrap_started(
            token=token, episode_ids=episode_ids, allow_restart=allow_restart,
            gated_session_id=gated_session_id, expect_last_wrap_id=expect_last_wrap_id,
            token_bound=token_bound, today=today, max_chars=max_chars,
            expect_continuity_sha256=expect_continuity_sha256, lease_token=lease_token,
            idempotency=idempotency, prepare_id=prepare_id, sources=None,
        )

    def _wrap_started(
        self,
        *,
        sources: tuple[str, ...] | None,
        origin_keys: dict[str, str | None] | None = None,
        token: str,
        episode_ids: list[str],
        allow_restart: bool = False,
        gated_session_id: str | None = None,
        expect_last_wrap_id: int | None = None,
        token_bound: bool = False,
        today: str | None = None,
        max_chars: int | None = None,
        expect_continuity_sha256: str | None = None,
        lease_token: str | None = None,
        idempotency: tuple[str, str, str] | None = None,
        prepare_id: str | None = None,
    ) -> None:
        # Only prepare_wrap knows the inputs it actually showed. Freeze their
        # classes with its prepare id, not on the handle or in a second commit.
        if not isinstance(token_bound, bool):  # "false" is truthy: never infer it
            raise TypeError(
                f"wrap_started: token_bound must be a bool, got {type(token_bound).__name__}"
            )
        if not token:
            raise ValueError(
                "wrap_started: token must be non-empty. The canonical "
                "pipeline mints a token via uuid.uuid4().hex in "
                "prepare_wrap()."
            )
        # v0.3.0 review-pass: explicit isinstance guard. The type
        # hint ``list[str]`` is documentation; without runtime
        # enforcement, callers passing strings, tuples, or generators
        # would hit failure modes downstream — particularly the
        # generator case, where ``list(episode_ids)`` exhausts the
        # generator and ``len(episode_ids)`` in the audit-log payload
        # later would raise ``TypeError`` AFTER the SQL writes have
        # already committed (partial state — token + ids written,
        # audit fails). Catching at the entry point keeps the error
        # surface consistent with the empty-token guard above.
        if not isinstance(episode_ids, list):
            raise TypeError(
                "wrap_started: episode_ids must be a list[str], "
                f"got {type(episode_ids).__name__}. The canonical "
                "pipeline always passes a list (possibly empty)."
            )
        # v0.3.1 review-pass (Diogenes LOW): validate element types at
        # the entry point too. A list with a non-str element passes the
        # isinstance guard above, JSON-encodes without error, gets
        # committed, and only fails LATER at load_wrap_snapshot() as a
        # store-integrity StoreError — making a caller type bug look
        # like store corruption. Catch it here so the error surface
        # matches the empty-token and non-list guards: fail fast at the
        # write boundary, before any SQL touches the store. Short-
        # circuits on the first bad element (episode lists are tiny).
        for episode_id in episode_ids:
            if not isinstance(episode_id, str):
                raise TypeError(
                    "wrap_started: episode_ids must be a list[str]; "
                    "got a non-str element of type "
                    f"{type(episode_id).__name__}. The canonical "
                    "pipeline always passes a list of episode ID "
                    "strings."
                )

        # Materialize the JSON encoding once, before the SQL
        # transaction. Keeps the audit-log path and the SQL path
        # consistent on the same in-memory snapshot — even if a
        # future refactor accidentally accepts a generator at the
        # signature, both code paths see the same materialized list.
        if gated_session_id is not None and (
            not isinstance(gated_session_id, str) or not gated_session_id
        ):
            raise ValueError(
                "wrap_started: gated_session_id must be None or a non-empty str, "
                f"got {gated_session_id!r}."
            )
        if prepare_id is not None and (not isinstance(prepare_id, str) or not prepare_id):
            raise ValueError(
                f"wrap_started: prepare_id must be None or a non-empty str, got {prepare_id!r}."
            )
        ids_list = list(episode_ids)
        ids_json = json.dumps(ids_list)
        # Batch the wrap-lifecycle metadata writes into a single commit so a
        # crash mid-write cannot leave the store with a partial
        # snapshot (e.g. timestamp set but token blank, which would
        # look like legacy skipped_prepare state and silently bypass
        # the frozen-snapshot filter at save time — a state
        # ``load_wrap_snapshot`` still treats as an integrity failure
        # as belt-and-suspenders defense even though the v0.3.0
        # signature tightening removed the API path that produced it).
        # ⚡ FAST REFUSAL BEFORE THE LOCK — refusal-only, never permission.
        # ⚠ It sits INSIDE ``_db_boundary`` and BEFORE ``BEGIN IMMEDIATE``, which
        # is the only placement that works: the boundary opens no transaction, so
        # the refusal still costs no lock, while a SQLite failure on this read
        # still surfaces as StoreDatabaseError. The first cut put it above the
        # boundary and ``test_wrap_started_wraps_sqlite_error`` caught it —
        # a raw sqlite3.OperationalError escaped, breaking the caller-consistency
        # primitive ("EVERY store failure surfaces through StoreError") that
        # boundary exists for. An optimisation outside the error boundary is a
        # hole in the boundary.
        # Taking BEGIN IMMEDIATE below made the guard cross-connection atomic,
        # but it also put the WRITE lock in front of a question that needs no
        # lock to answer: "is a wrap already in progress" is a READ, and WAL
        # readers never block. Without this, a caller whose correct answer is
        # WrapInProgressError instead waited out busy_timeout (5s by default)
        # behind an unrelated writer and got StoreDatabaseError — told the
        # DATABASE was broken when the true answer was available instantly.
        # Measured 2026-09-04: 0.85s at busy_timeout=800ms, wrong error class.
        # Flagged by the L1 seat as the one behavioural edge of the lock change.
        #
        # ⛔ WHY THIS IS SAFE, AND IT TURNS ENTIRELY ON THE DIRECTION IT CAN ERR.
        # This check can ONLY refuse; it never grants permission to write. The
        # authoritative check is still the one inside the transaction below.
        #   · stale "no wrap in progress" -> falls through, takes the lock, and
        #     the real check refuses. No clobber.
        #   · stale "wrap in progress" (it completed microseconds ago) -> a
        #     spurious refusal, which is safe and is exactly what this method
        #     did before the lock existed. The caller retries.
        # A double-check is only sound when the fast path errs toward the safe
        # answer, and here the safe answer is REFUSE.
        with self._db_boundary("wrap_started"):
            # A committed key is final outside a transaction (its row is never
            # rewritten), so a keyed retry is answered before the refusal below. The key
            # is read after the wrap: a first call that commits between the two reads
            # is then a replay, where the other order refused it for its own wrap.
            refusal = None if allow_restart else self._open_wrap_refusal(
                gated_session_id, "wrap_started")
            if idempotency is not None:
                self._wrap_started_idempotency(idempotency)
            if refusal is not None:
                raise refusal

            # AM-PREPARE-GUARD (0.4.2): single-writer refusal at the true
            # write-point. BEGIN IMMEDIATE takes the write lock BEFORE the
            # guard read, so the check (read wrap_started_at) and the set
            # (the INSERTs below) really are one transaction and the
            # read→decide→write is atomic ACROSS connections.
            #
            # ⚠ Until 2026-09-03 this comment ended "closing it here would
            # need BEGIN IMMEDIATE" and correctly said the SELECT took no
            # write lock — while the DOCSTRING above claimed the check and
            # the writes already shared a transaction. Both described the
            # same code; only one was true. The deferral rested on the
            # competing writer being "excluded by the flock by design", and
            # that is not so for this path: continuity_lock is taken in
            # validated_save_continuity only, never in prepare_wrap, which
            # is this method's caller. So the lock is taken here instead.
            self._conn.execute("BEGIN IMMEDIATE")
            # (This is a transactional read-then-write, NOT the
            # single-statement compare-and-swap UPDATE wrap_completed uses.)
            # ``_get_metadata`` is a bare SELECT on self._conn — calling
            # it inside the boundary is the established pattern (see
            # wrap_cancelled, which reads the same key here). Refuse to
            # clobber an in-flight wrap's token + snapshot unless the
            # caller explicitly opts into discarding it. A keyed retry whose first
            # call committed meanwhile is a replay, decided first (B3 r1 T3).
            if idempotency is not None:
                self._wrap_started_idempotency(idempotency)
            if not allow_restart:
                refusal = self._open_wrap_refusal(gated_session_id, "wrap_started")
                if refusal is not None:
                    raise refusal
            # A token names one wrap. The save checks the reply's token against the
            # open wrap's, so a token reused for a later wrap would let a reply
            # written for the earlier one commit against it, marking episodes it
            # never saw as handled. A token used before 4.0.7 is not recorded.
            used_key = _USED_WRAP_TOKEN_PREFIX + hashlib.sha256(token.encode("utf-8")).hexdigest()
            if self._conn.execute(
                    "SELECT 1 FROM metadata WHERE key = ?", (used_key,)).fetchone() is not None:
                # Raised under the write lock, as WrapInProgressError is above: the
                # boundary rolls the transaction back, so nothing is written.
                raise ValueError(
                    "wrap_started: this token already started a wrap on this store "
                    "(saved or cancelled since, or open now). A token names one wrap only, "
                    "so a reply written for that wrap can never be saved against a new one. "
                    "Nothing was written. Prepare with a new token: omit wrap_token to have "
                    "one minted, or pass a fresh uuid.uuid4().hex."
                )
            if expect_last_wrap_id is not None:
                # spore-1233: under the same write lock, refuse a window that a
                # wrap completed after the caller read it.
                actual = self._last_wrap_id()
                if actual != expect_last_wrap_id:
                    raise WrapWindowMovedError(expect_last_wrap_id, actual)
            if expect_continuity_sha256 is not None:
                now_text = self.load_continuity() or ""
                if hashlib.sha256(now_text.encode("utf-8")).hexdigest() != expect_continuity_sha256:
                    raise WrapContinuityMovedError()
            # Only prepare_wrap can compare with the actual prompt. Direct callers
            # still get a snapshot here, even without a prepare id. As before, they
            # can name missing ids, but those can never pass the save's check.
            live_keys = self._wrap_origin_keys_locked(ids_list)
            if origin_keys is not None and (
                len(live_keys) != len(set(ids_list)) or live_keys != origin_keys
            ):
                raise _WrapEpisodesMovedError("wrap_started: episodes changed; retry prepare_wrap")
            # Every wrap records the identity version it was prepared on, the
            # save's precondition leased or not (B3 L3 r1 U1). Without a token, a
            # live lease refuses the prepare (``lease_held``): a tokenless caller
            # never opens the global wrap under another's tenure.
            lease_json = ""
            if lease_token is not None:
                lease_json = json.dumps({"token": token, **self._lease_prepare(lease_token)})
            elif self._identity_table_present():
                self._lease_gate("prepare_wrap", None, None)
                lease_json = json.dumps({
                    "token": token, "identity_version": self._latest_identity_version()})
            started_now = _now_utc()
            self._conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?)", (used_key, started_now))
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_started_at", started_now),
            )
            # Bound to this wrap's token and start time (see _wrap_prepare_id).
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_prepare_id", json.dumps({
                    "id": prepare_id, "token": token, "started_at": started_now,
                    "sources": sources, "origin_keys": live_keys,
                })),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_token", token),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_episode_ids", ids_json),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_section_schema", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_gated_session", gated_session_id or ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_derive_roots", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_bound_token", token if token_bound else ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_today", today or ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_max_chars", str(max_chars) if max_chars is not None else ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_lease", lease_json),
            )
            started_event = {
                "wrap_token": token,
                "wrap_episode_count": len(ids_list),
                "wrap_episode_ids": ids_list,
                # Who prepared the wrap under the consolidate gate (None when
                # ungated): the chain of custody for who may commit it.
                "wrap_gated_session": gated_session_id,
                # The token came from the caller, so a tokenless cancel is refused.
                "wrap_token_bound": token_bound,
            }
            boxed = False
            if idempotency is not None:
                self._idempotency_insert(
                    idempotency[0], "wrap_started", idempotency[1], idempotency[2])
                # Integration L3 I3: a keyed prepare's retry replays and never
                # re-emits, so its event is an ``audit_outbox`` row in this
                # transaction (flushed below), never a post-commit emit alone.
                boxed = self._audit is not None and self._box_audit_event(
                    "wrap_started", started_event, {}, method="wrap_started",
                    committed="the wrap start")
            self._conn.commit()

        if boxed:
            self._flush_audit_outbox()
        elif self._audit is not None:
            # Record both the count (for fast integrity scans) and
            # the full ID list (for forensic reconstruction). The
            # audit trail is the tamper-evident record, so logging
            # the full list is load-bearing for chain-of-custody —
            # with these fields the audit alone can answer "which
            # episodes were shown to the agent for wrap #N" without
            # joining against the wraps + episodes tables. Key
            # names mirror the metadata keys for vocabulary
            # consistency (Layer 2 NIT-2).
            #
            # v0.3.0: always log episode_count + episode_ids even
            # when ``episode_ids=[]``. Pre-v0.3.0 the empty case was
            # omitted (because the no-arg legacy form passed None
            # and an empty list looked like the legacy default).
            # With the canonical signature requiring an explicit
            # list, ``[]`` means "agent explicitly started a wrap
            # with no snapshot content" and is forensically distinct
            # from "audit entry from a legacy version that didn't
            # log these fields." Always-on logging restores that
            # discrimination.
            # ⛔ POST-COMMIT: the wrap-lifecycle metadata writes above are COMMITTED.
            # Routed through the after-commit helper, which owns the swallow +
            # warn policy. Before 2026-09-04 this was a bare ``self._audit.log``
            # OUTSIDE ``_db_boundary``: a sink failure escaped as a raw OSError
            # with wrap_started_at and wrap_token already committed, so the
            # caller was told the wrap FAILED while the wrap was LIVE and it
            # held no token to cancel with — the stuck-wrap lockout, reachable
            # through the very release that closed it.
            self._audit_log_after_commit(
                "wrap_started",
                started_event,
                method="wrap_started",
                committed="the wrap start",
                # Commits unconditionally above (no _defer_commit guard), so
                # its audit must not be queued behind a batch that may roll
                # back — same reasoning as prune/save_continuity.
                batch_aware=False,
            )

    def _wrap_cancel_lease_gate(
        self, cancelled_token: str | None, lease_token: str | None,
    ) -> None:
        """:meth:`wrap_cancelled`'s fence, inside its write transaction: when
        the open wrap's lease record (bound to its token) carries a
        ``token_hash`` and a lease is live, the token presented must be that
        hash's or the live lease's; else :class:`LeaseFencedError`
        (``token_mismatch``). An unreadable record is not a leased wrap here: a
        cancel is the recovery path, and must not be stranded by it.

        Known edge, kept (1024+7 head, integration L3 r2 I4): a former holder
        whose tenure lapsed can still cancel the wrap IT opened, with its old
        token. One wrap is open at a time, so that is only its own leftover,
        never the live holder's wrap; the live holder can cancel it too."""
        if not cancelled_token:
            return
        try:
            fence = json.loads(self._get_metadata("wrap_lease") or "null")
        except ValueError:
            return
        if (not isinstance(fence, dict) or fence.get("token") != cancelled_token
                or fence.get("token_hash") is None):
            return
        row = self._lease_row()
        if row is None or not row["expires_at"] > _now_utc():
            return
        presented = None if lease_token is None else self._lease_token_hash(lease_token)
        if presented is None or presented not in (fence["token_hash"], row["token_hash"]):
            raise self._lease_fenced(row, "token_mismatch", "wrap_cancelled")

    def wrap_cancelled(
        self,
        *,
        expect_token: str | None = None,
        session_id: str | None = None,
        force: bool = False,
        expect_partial: bool = False,
        lease_token: str | None = None,
        prepare_id: str | None = None,
    ) -> "WrapCancelReceipt":
        """Clear wrap-in-progress flag without recording a completed wrap.

        Use when a wrap is abandoned (no episodes, LLM failure, validation
        failure with fallback). Prevents stale-wrap detection from false-firing.

        Clears the wrap-in-progress metadata keys (``wrap_started_at``,
        ``wrap_token``, ``wrap_episode_ids``, the frozen
        ``wrap_section_schema`` and ``wrap_gated_session``) in a single SQL transaction, matching
        the batched-write invariant :meth:`wrap_started` establishes.

        Args:
            expect_token: If given, clear the wrap ONLY IF the store's current
                ``wrap_token`` is exactly this — otherwise raise
                :class:`WrapOwnershipError` and change nothing. The comparison
                happens inside this method's ``BEGIN IMMEDIATE``, so it is a
                true compare-and-swap across connections. Omitting it keeps the
                pre-0.9.9 behaviour (clear whatever is current) EXCEPT for a
                gated wrap (see ``session_id`` and ``force``) and a wrap opened
                with a caller-supplied token, which raises
                :class:`WrapCancelBoundError` unless ``force`` is set.
            session_id: The caller's session. Without ``expect_token``, a
                coherent wrap prepared under the consolidate gate
                (:meth:`wrap_gated_session`) is cleared only when this equals the
                session that prepared it; otherwise
                :class:`WrapCancelGatedError` is raised and nothing changes. The
                check runs inside the same ``BEGIN IMMEDIATE`` as the clear.
            force: Clear a gated wrap without its token or session (the holder is
                gone). Must be the literal ``True``. Ignored when ``expect_token``
                is given, since the token is the stronger proof.
            expect_partial: Clear ONLY if the lifecycle state is still partial
                (corrupt, no usable token) when the write lock is taken. The
                compare-and-swap for a caller that observed partial state and has
                no token to name: if a coherent wrap replaced it meanwhile, raise
                :class:`WrapOwnershipError` with ``actual`` = that wrap's token;
                if the store went idle, raise it with ``actual=None``. Nothing is
                changed in either case. Cannot be combined with ``expect_token``;
                ``session_id`` and ``force`` do not affect it (a partial state is
                never gated).
            lease_token: Required when the open wrap was prepared under a
                consolidation lease and a lease is live (integration L3 I4): the
                token the wrap was prepared under, or the live lease's (its holder
                may clear a lapsed tenure's wrap); else
                :class:`LeaseFencedError` (``token_mismatch``) and nothing
                changes, ``force`` included. A wrap prepared without a lease, or
                any wrap while no lease is live, cancels as before.
            prepare_id: The ``prepare_id`` the wrap's ``prepare_wrap`` returned (since
                4.2.0; :meth:`wrap_status_snapshot` reads the open wrap's), named as
                the save names it. Needs ``expect_token``. Given, the wrap is cleared
                only if its prepare id is this one, compared under the same write lock
                as the token: a wrap prepared again under the caller's token (a process
                before 4.0.7 can do that) raises :class:`WrapOwnershipError` with
                ``actual == expected`` and ``actual_prepare_id`` set to the open wrap's
                id, or ``None`` when it has none, and nothing changes. ``None`` (the
                default) compares the token alone, as before 4.2.0.

        Returns a :class:`WrapCancelReceipt` describing **what this call
        actually cleared**, read inside the same transaction as the clear —
        see the ``BEGIN IMMEDIATE`` paragraph below, which is what makes that
        true rather than aspirational.

        ⚠ THE RETURN VALUE IS A CONCURRENCY FIX, NOT A CONVENIENCE (0.9.8).
        It returned ``None``, so every caller wanting to report what it
        cancelled had to ``load_wrap_snapshot()`` first and then clear — two
        reads with a gap in between. In that gap a peer session can complete
        the wrap the caller saw and start a NEW one, and the unconditional
        clear below then destroys the new wrap while the caller reports the
        old token. The operator is told they cleaned up a corpse when they
        killed a live peer. The block opens with ``BEGIN IMMEDIATE`` so the
        reads take the write lock; read-and-clear is therefore atomic ACROSS
        CONNECTIONS and the window is removed rather than narrowed. Found by
        codex + glm at L3.

        ⛔ SCOPE, SO NOBODY COMPRESSES THIS INTO SOMETHING FALSE: the fix makes
        the TELLING honest, not the KILLING safe. The clear is still
        UNCONDITIONAL — a peer wrap installed before this call takes the lock is
        still destroyed; what changed is that the receipt now names the wrap
        that was actually cleared instead of an earlier one. Checking ``status``
        first (which is why the tool description says to) remains the only
        mitigation for cancelling a live peer. ``wrap_cancel`` is NOT "safe
        against live peers" and this paragraph does not say it is.

        ⚠ ``BEGIN IMMEDIATE`` IS LOAD-BEARING, NOT DECORATION.
        0.9.8 shipped the sentence above while the statement was absent, and
        the claim was false from the moment it shipped. Under the store's default
        ``isolation_level=""`` the implicit ``BEGIN`` fires before DML only,
        never before a SELECT (:meth:`_batch` documents this), so without the
        statement the three metadata reads below run in autocommit and a peer
        can replace the wrap between the last read and the first INSERT.
        Measured 2026-09-03 and driven to completion: the caller returned the
        OLD token with ``partial_state=False`` while the peer's live wrap was
        destroyed — verbatim the outcome this paragraph calls impossible.
        The flock does NOT cover this path: ``continuity_lock`` guards the
        continuity FILE, its own docstring says it does not span the wrap
        lifecycle, and none of the three ``wrap_cancelled()`` call sites takes
        it. :meth:`wrap_started` reached the same conclusion for the same
        reason and takes the lock too, so neither method rests on that
        exclusion any more. ⚠ This sentence read "so unlike
        :meth:`wrap_started`, this method cannot rest on that exclusion" until
        the sibling was fixed 2026-09-03, at which point it silently became a
        false claim ABOUT ANOTHER METHOD — the land-somewhere-not-everywhere
        shape, committed inside the change set written to close it (L1 seat). Removing the statement makes
        ``test_a_peer_installed_between_read_and_clear_is_not_destroyed`` fail.

        The receipt is additive: existing callers that ignore the return value
        are unaffected.

        Warns:
            UserWarning: if the audit event could not be written. The
                operation still SUCCEEDED — the audit trail is missing
                this event. Also counted on ``status().audit_write_failures``
                and logged; see :meth:`_audit_log_after_commit`.
        """
        # Capture all three wrap-lifecycle keys before we clear them,
        # so the audit entry records the full chain-of-custody
        # context for the abandoned wrap. Layer 1 M3 flagged that
        # cancelled wraps were previously logging only the token,
        # forcing auditors to cross-join against the wrap_started
        # event to see which episodes were abandoned. Logging the
        # ids inline on the cancel event removes that join.
        #
        # We read ``wrap_started_at`` too so partial-state cancels
        # (the recovery scenario wrap_cancelled most exists to
        # handle) still emit a forensic trail. Pre-10.5c.5 the
        # partial-state cancel emitted NO audit event at all —
        # silent_error_swallowing inside the very tool that exists
        # to recover from silent error states. 10.5c.5 L1 MEDIUM.
        if not isinstance(expect_partial, bool):  # "false" is truthy: never infer it
            raise TypeError(
                f"wrap_cancelled: expect_partial must be a bool, got {type(expect_partial).__name__}"
            )
        if expect_partial and expect_token is not None:
            raise ValueError("wrap_cancelled: expect_partial and expect_token are exclusive.")
        if prepare_id is not None:
            if not isinstance(prepare_id, str) or not prepare_id:
                raise ValueError("wrap_cancelled: prepare_id must be None or a non-empty str")
            if expect_token is None:
                raise ValueError(
                    "wrap_cancelled: prepare_id needs expect_token: a prepare id names a "
                    "wrap together with the token its prepare_wrap returned.")
        if lease_token is not None and (not isinstance(lease_token, str) or not lease_token):
            raise ValueError("wrap_cancelled: lease_token must be a non-empty str")
        with self._db_boundary("wrap_cancelled"):
            # Take the write lock BEFORE the reads so no peer connection can
            # replace the wrap between what we report and what we clear. See
            # the docstring's BEGIN IMMEDIATE paragraph — the bare SELECTs
            # below do NOT open a transaction on their own. _db_boundary rolls
            # back on any exception, so the lock is released on failure.
            self._conn.execute("BEGIN IMMEDIATE")
            cancelled_started_at = self._get_metadata("wrap_started_at")
            cancelled_token = self._get_metadata("wrap_token")
            cancelled_ids_raw = self._get_metadata("wrap_episode_ids")
            cancelled_schema_raw = self._get_metadata("wrap_section_schema")
            cancelled_gated_raw = self._get_metadata("wrap_gated_session")
            cancelled_roots_raw = self._get_metadata("wrap_derive_roots")
            cancelled_bound_raw = self._get_metadata("wrap_bound_token")
            # Read under the same lock as the clear, like the token: the id itself,
            # not only the start time it is bound to, since two wraps can share a
            # clock tick (the save compares it the same way).
            cancelled_prepare_id = self._wrap_prepare_id()

            # ⚠ PARSE AND CLASSIFY BEFORE THE COMMIT, NOT AFTER. This ran
            # after the clear at first, and codex reproduced the consequence:
            # `wrap_episode_ids` holding an invalid-UTF-8 BLOB raises
            # UnicodeDecodeError — not JSONDecodeError — while building the
            # receipt, so the wrap was ALREADY CLEARED and the caller got an
            # exception with no receipt and no audit event. A 5,000-digit JSON
            # integer raises ValueError the same way. ⛔ THE RULE THIS ENCODES:
            # no receipt-building step after a destructive commit may be able to
            # fail. Everything that can raise now happens while the transaction
            # is still open, so a failure rolls back and clears nothing.
            decoded_ids: Any = None
            if cancelled_ids_raw:
                try:
                    decoded_ids = json.loads(cancelled_ids_raw)
                except (ValueError, TypeError, UnicodeDecodeError, RecursionError):
                    # Every parse failure is the SAME fact — the frozen list is
                    # unreadable — so it classifies as partial state rather than
                    # propagating. JSONDecodeError subclasses ValueError.
                    decoded_ids = None

            episode_ids: list[str] | None = None
            if isinstance(decoded_ids, list) and all(
                isinstance(x, str) for x in decoded_ids
            ):
                episode_ids = decoded_ids

            had_any = bool(
                cancelled_started_at
                or cancelled_token
                or cancelled_ids_raw
                or cancelled_schema_raw
                or cancelled_gated_raw
                # A frozen root map alone is not wrap state: a binary that does
                # not know the key leaves it behind on an idle store (complement
                # L3 r1). It is still cleared below.
            )
            complete = bool(
                cancelled_started_at and cancelled_token and episode_ids is not None
            )
            partial_state = had_any and not complete
            # Bound only while the key equals the live token: a value an older
            # binary's terminal path left behind never matches a later wrap.
            bound = complete and bool(cancelled_bound_raw) and cancelled_bound_raw == cancelled_token

            # AM-WRAPCANCEL-CAS: compare INSIDE the write lock, so no peer can
            # replace the token between this check and the clear below. That is
            # what makes it a compare-and-swap rather than a read-compare-write
            # with a window — and it is only true because of the BEGIN IMMEDIATE
            # above. Raising here rolls back via _db_boundary, releasing the lock
            # with NOTHING cleared. a field report's A3.
            #
            # ⛔ THE STATE IS THREE-WAY, NOT TWO. The first cut collapsed
            # "nothing here" and "something here but no token" into
            # ``actual=None`` via ``cancelled_token or None``, so a partial store
            # (``wrap_started_at`` set, ``wrap_token`` empty — a crash or a hand
            # edit) told the operator NO WRAP IS IN PROGRESS while
            # ``wrap_started_at`` survived the rollback. The next prepare_wrap
            # then failed with WrapInProgressError and the store looked
            # permanently stuck: the original three-day lockout, reachable
            # through the guard written to prevent it. Both L3 seats caught it
            # (glm HIGH, codex MED). ``actual is None`` now means IDLE and
            # nothing else.
            if expect_partial and not partial_state:
                # Observed partial, now coherent (a peer's fresh wrap) or idle:
                # the state this caller judged is gone, so it clears nothing.
                raise WrapOwnershipError(
                    expected="(partial state)",
                    expect_partial=True,
                    actual=(cancelled_token or None) if complete else None,
                    partial_state=False,
                    actual_prepare_id=cancelled_prepare_id,
                )
            if expect_token is not None and cancelled_token != expect_token:
                raise WrapOwnershipError(
                    expected=expect_token,
                    actual=cancelled_token or None,
                    partial_state=partial_state if had_any else False,
                    gated_session=(cancelled_gated_raw or None) if complete else None,
                    session_id=session_id,
                    force=force is True,
                    bound=bound,
                    prepare_id=prepare_id,
                    actual_prepare_id=cancelled_prepare_id,
                )
            if prepare_id is not None and cancelled_prepare_id != prepare_id:
                # The token matched but the wrap is not the one the caller prepared:
                # it was ended and another prepared under the same token.
                raise WrapOwnershipError(
                    expected=expect_token or "",
                    actual=cancelled_token or None,
                    partial_state=partial_state,
                    gated_session=(cancelled_gated_raw or None) if complete else None,
                    session_id=session_id,
                    force=force is True,
                    bound=bound,
                    prepare_id=prepare_id,
                    actual_prepare_id=cancelled_prepare_id,
                )

            # A wrap opened with a caller-supplied token ends only by that token or
            # by force, whatever session_id says: a tokenless cancel cannot tell it
            # from a peer's wrap. Checked under the same write lock as the clear.
            if expect_token is None and force is not True and bound:
                raise WrapCancelBoundError(session_id=session_id)

            # spore-699 bound: a tokenless cancel may not end a coherent gated wrap
            # unless the caller is the session that prepared it, or forces it. Read
            # under the same write lock as the clear, so the gate and the clear see
            # one state. A partial lifecycle is not gated (no valid wrap to protect).
            if (
                expect_token is None
                and force is not True
                and complete
                and cancelled_gated_raw
                and session_id != cancelled_gated_raw
            ):
                raise WrapCancelGatedError(
                    gated_session=cancelled_gated_raw, session_id=session_id
                )

            # Integration L3 I4: a leased wrap under a live lease is cancelled only
            # by a token that owns it, read under the same write lock as the clear.
            self._wrap_cancel_lease_gate(cancelled_token, lease_token)

            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_started_at", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_token", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_episode_ids", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_gated_session", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_derive_roots", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_bound_token", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_today", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_max_chars", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_lease", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_prepare_id", ""),
            )
            # Clear the 3.x frozen schema key alongside the rest of the
            # wrap-in-progress state (a wrap opened on 3.x may still be open).
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_section_schema", ""),
            )
            self._conn.commit()

        # ⚠ ONE parse, ONE predicate, feeding BOTH the audit payload and the
        # receipt — computed above, INSIDE the transaction. 0.9.8 computed "is
        # this partial state" twice, eleven lines apart: the audit half from the
        # RAW metadata string, the receipt half from the PARSED value. They
        # agreed everywhere EXCEPT unreadable JSON, which is precisely the
        # recovery case the audit marker exists to flag, so the receipt said
        # partial_state while the tamper-evident record logged a routine
        # abandonment. Diogenes 2026-09-03 MEDIUM.
        #
        # ⚠ DELIBERATE WIDENING vs 0.9.8's audit half: valid JSON of the wrong
        # SHAPE (e.g. ``[1, 2]``) is partial too. It was "healthy" to the old
        # raw-string test purely because the string was non-empty, and a list
        # the receipt refuses to hand back is not a readable episode list.
        # ⚠ Every lifecycle key cleared here counts as "there was
        # state". ``wrap_section_schema`` was omitted, so a store holding only a
        # stray frozen schema reported "no wrap was in progress" and emitted NO
        # audit event — state discarded with no record. It is deliberately NOT
        # part of ``complete``: pre-AM-SCHEMASNAPSHOT wraps have no frozen schema
        # and are otherwise healthy. codex L3.
        if self._audit is not None:
            # Three cases:
            # 1. Healthy cancel — all three keys were set. Log full
            #    chain-of-custody with token + episode list.
            # 2. Partial state — at least one of the three keys was
            #    set but not all three. Log what we DID find plus a
            #    ``partial_state: true`` marker so auditors can
            #    distinguish "operator cleaned up a broken store"
            #    from "operator abandoned a healthy wrap."
            # 3. Clean store — none of the lifecycle keys was set. No
            #    audit event (there was nothing to cancel).
            #    ⚠ Said "three" until 2026-09-04 while ``had_any`` above
            #    checked four: a comment disagreeing with correct code.
            if had_any:
                payload: dict[str, Any] = {}
                if cancelled_token:
                    payload["wrap_token"] = cancelled_token
                if cancelled_started_at:
                    payload["wrap_started_at"] = cancelled_started_at
                # Audit is best-effort: corrupt JSON must not prevent the
                # cancellation being recorded, so log whatever list parsed.
                if isinstance(decoded_ids, list):
                    payload["wrap_episode_ids"] = decoded_ids
                    payload["wrap_episode_count"] = len(decoded_ids)
                # Tag partial state so operators reviewing the audit trail
                # know this was recovery, not routine abandonment — from the
                # SAME predicate the receipt reports, never a second one.
                if partial_state:
                    payload["partial_state"] = True
                # A bound wrap ended here was ended by its own token or by force.
                if bound:
                    payload["wrap_token_bound"] = True
                # ⛔ THE FROZEN SCHEMA COUNTS TOWARD ``had_any`` AND WAS ABSENT
                # HERE. A store carrying ONLY a stray ``wrap_section_schema``
                # (a crash between wrap_started's schema INSERT and its token
                # INSERT) fired this event with an EMPTY payload plus
                # partial_state — a forensic record saying "something was
                # cleared" without saying what, on the exact recovery case the
                # marker exists to flag. Recorded by PRESENCE, not content: the
                # raw value can be arbitrarily large and the audit payload is
                # not the place for it. (glm L3, 2026-09-04, confirmed on disk.)
                if cancelled_schema_raw:
                    payload["wrap_section_schema_cleared"] = True
                # Who prepared the wrap under the consolidate gate, when it was gated:
                # the chain of custody for whose compression was abandoned.
                if cancelled_gated_raw:
                    payload["wrap_gated_session"] = cancelled_gated_raw
                if cancelled_roots_raw:
                    payload["wrap_derive_roots_cleared"] = True
                # ⛔ POST-COMMIT: the metadata clear above is COMMITTED, and the
                # receipt below is the only correct outcome. The swallow + warn
                # policy this site introduced on 2026-09-03 now lives in
                # :meth:`_audit_log_after_commit` — it reached ONE of SIXTEEN
                # post-commit emit sites while it lived here as a comment
                # (15 in this file + validated_save_continuity; counted
                # mechanically over the routed call sites, not by hand).
                self._audit_log_after_commit(
                    "wrap_cancelled",
                    payload,
                    method="wrap_cancelled",
                    committed="the cancellation",
                    batch_aware=False,
                )

        return WrapCancelReceipt(
            token=cancelled_token or None,
            started_at=cancelled_started_at or None,
            episode_ids=episode_ids,
            partial_state=partial_state,
        )

    def get_wrap_started_at(self) -> str | None:
        """Return the wrap-in-progress timestamp, or None if no wrap is pending.

        Thin accessor for operator tooling (``wrap-status`` CLI
        subcommand) that needs to display *when* a wrap was started
        alongside the snapshot contents. Kept separate from
        :meth:`load_wrap_snapshot` so operator display code doesn't pay
        the partial-state integrity checks that TOCTOU callers need,
        and so the ``WrapSnapshot`` TypedDict stays minimal for its
        critical-path use.

        Returns:
            ISO 8601 UTC timestamp string (as persisted by
            :meth:`wrap_started`) if a wrap is in progress, else
            ``None``.
        """
        with self._db_boundary("get_wrap_started_at"):
            started = self._get_metadata("wrap_started_at")
        return started if started else None

    def _wrap_origin_keys_locked(
        self, episode_ids: Iterable[str], *, refuse_retired: bool = False,
    ) -> dict[str, str]:
        """Live rows only, in the caller's snapshot or write transaction. For
        old steps return an empty map on any retired id: retirement is
        evidence of reuse, not of *when* the id was reused."""
        ids = list(dict.fromkeys(episode_ids))
        live: dict[str, str] = {}
        if ids:
            step = len(ids) if json_each_available(self._conn) else self._MAX_SQL_VARS_IN_CLAUSE
            for i in range(0, len(ids), step):
                frag, params = key_list(self._conn, ids[i:i + step])
                if refuse_retired and self._conn.execute(
                    f"SELECT 1 FROM retired_origin_keys WHERE episode_id IN {frag} LIMIT 1", params
                ).fetchone() is not None:
                    return {}
                for row in self._conn.execute(
                    f"SELECT id, origin_key FROM episodes WHERE id IN {frag}", params
                ):
                    if row["origin_key"]:
                        live[row["id"]] = row["origin_key"]
        return live

    def _wrap_episodes_match_locked(
        self, episode_ids: Iterable[str], prepare_record: dict[str, Any],
    ) -> bool:
        """A JSON re-import can keep the id and even the text, but never the origin key."""
        ids = set(episode_ids)
        live = self._wrap_origin_keys_locked(ids, refuse_retired="origin_keys" not in prepare_record)
        return len(live) == len(ids) and prepare_record.get("origin_keys", live) == live

    def wrap_today(self) -> str | None:
        """The date (``YYYY-MM-DD``) recorded with the wrap in progress, or ``None``
        when no wrap is in progress or it was started without one (4.0's
        ``prepare_wrap`` records none; only a 3.x wrap that is still open has one)."""
        with self._db_boundary("wrap_today"):
            if not self._get_metadata("wrap_started_at"):
                return None
            return self._get_metadata("wrap_today") or None

    def wrap_max_chars(self) -> int | None:
        """The memory-file size limit the open wrap's prompt stated, or ``None`` when no
        wrap is in progress or it was opened without one (the save then uses
        :data:`anneal_memory.rolling.DEFAULT_MAX_CHARS`)."""
        with self._db_boundary("wrap_max_chars"):
            if not self._get_metadata("wrap_started_at"):
                return None
            raw = self._get_metadata("wrap_max_chars")
        try:
            value = int(raw) if raw else 0
        except ValueError:
            return None
        return value if value > 0 else None

    def wrap_gated_session(self) -> str | None:
        """The ``session_id`` that prepared the wrap in progress under the consolidate
        gate, or ``None`` when no wrap is in progress or it was prepared ungated (no
        ``session_id``). ``validated_save_continuity`` commits a gated wrap only for
        exactly that session. A key left behind with no wrap in progress (an older
        binary's cancel, hand editing) reads as ``None``."""
        with self._db_boundary("wrap_gated_session"):
            if not self._get_metadata("wrap_started_at"):
                return None
            return self._get_metadata("wrap_gated_session") or None

    def wrap_status_snapshot(self) -> "WrapStatusSnapshot":
        """The wrap lifecycle as one committed state: ``started_at``
        (:meth:`get_wrap_started_at`), ``snapshot`` (:meth:`load_wrap_snapshot`, or
        ``None`` with ``partial_error`` set when the state is partial), ``gated_session``
        (:meth:`wrap_gated_session`), ``bound_token`` (:meth:`wrap_bound_token`) and
        ``prepare_id``, the open wrap's prepare id (``None`` when idle or when the wrap
        has none: a process before 4.2.0 prepared it, or it was opened without
        ``prepare_wrap``); a caller who lost the prepare reply can cancel the wrap with
        it. It does not show which prompt a reply answers: save a reply with the id
        that came with its prompt. Read in one transaction, so a wrap that completes and is replaced meanwhile
        cannot lend one wrap's fields to another's."""
        with self._db_boundary("wrap_status_snapshot"), self._read_snapshot():
            started_at = self.get_wrap_started_at()
            partial_error: StoreError | None = None
            try:
                snapshot = self.load_wrap_snapshot()
            except StoreDatabaseError:
                raise
            except StoreError as exc:
                snapshot, partial_error = None, exc
            gated = self.wrap_gated_session()
            bound = self.wrap_bound_token()
            prepare_id = self._wrap_prepare_id()
        status = WrapStatusSnapshot(started_at, snapshot, partial_error, gated, bound)
        status.prepare_id = prepare_id
        return status

    def _open_wrap_state(
        self, operation: StoreOperation = "get_wrap_started_at",
    ) -> tuple[str | None, str | None]:
        """``(started_at, held)`` for the wrap in progress, read in one snapshot:
        ``held`` is ``"partial"`` when its state is partial (:meth:`load_wrap_snapshot`
        refuses it), else ``"gated"`` or ``"bound"`` (see :class:`WrapInProgressError`),
        else ``None``. One snapshot, so a wrap replaced between the reads cannot lend
        its kind to another's refusal. Inside a caller's transaction it reads that."""
        with self._db_boundary(operation), self._read_snapshot():
            started = self._get_metadata("wrap_started_at") or None
            if not started:
                return None, None
            try:
                self.load_wrap_snapshot()
            except StoreDatabaseError:
                raise
            except StoreError:
                return started, "partial"
            if self.wrap_gated_session():
                return started, "gated"
            if self.wrap_bound_token():
                return started, "bound"
            return started, None

    def _open_wrap_refusal(
        self, session_id: str | None, operation: StoreOperation = "get_wrap_started_at",
    ) -> WrapInProgressError | None:
        """The refusal for a prepare by ``session_id`` while a wrap is in progress, or
        ``None`` when none is. Its kind, session, token and prepare id are read in one
        snapshot, so the cancel it may name is of the wrap it describes.

        Only a gated wrap's own session is told that cancel, by the test the gate uses:
        an equal ``session_id``, which already cancels the wrap without its token. Left
        out: a wrap opened with a token its preparer holds (there the session id alone
        cancels nothing), one with no prepare id (a cancel by token alone can end a wrap
        prepared again under it), and one prepared under a lease (its cancel can need
        the lease token)."""
        with self._db_boundary(operation), self._read_snapshot():
            started, held = self._open_wrap_state(operation)
            if not started:
                return None
            if (held == "gated" and session_id is not None
                    and session_id == self.wrap_gated_session()):
                try:
                    leased = self.wrap_lease_fence() is not None
                except LeaseFencedError:  # an unreadable lease record
                    leased = True
                token = self._get_metadata("wrap_token")
                prepare_id = self._wrap_prepare_id()
                if token and prepare_id and not leased and not self.wrap_bound_token():
                    from .continuity import _wrap_cancel_command
                    return WrapInProgressError._for_preparing_session(
                        started, session_id,
                        _wrap_cancel_command(self, token, prepare_id))
            return WrapInProgressError(started_at=started, held=held)

    def _wrap_prepare_id(self) -> str | None:
        return self._wrap_prepare_record().get("id")

    def _wrap_prepare_record(self) -> dict[str, Any]:
        """The prepare record of the wrap in progress (including its source classes), or
        an empty dict: idle, a wrap opened without one (e.g. by a binary before 4.2.0),
        or a recorded id whose token or start time is not the open
        wrap's. A binary that predates the key cancels, saves and prepares again without
        touching it, but every one of those rewrites ``wrap_started_at``, so the id it
        leaves behind names no wrap. An unreadable value names none either. One SELECT,
        so the three keys come from one committed state; inside a caller's transaction
        it reads that."""
        with self._db_boundary("load_wrap_snapshot"):
            rows = self._conn.execute(
                "SELECT key, value FROM metadata WHERE key IN (?, ?, ?)",
                ("wrap_started_at", "wrap_token", "wrap_prepare_id"),
            ).fetchall()
        meta = {row["key"]: row["value"] for row in rows}
        try:
            record = json.loads(meta.get("wrap_prepare_id") or "null")
        except (ValueError, TypeError, RecursionError):
            return {}
        if not isinstance(record, dict):
            return {}
        pid = record.get("id")
        # Direct wrap_started can freeze rows without naming a prepare id.
        direct = ("id" in record and pid is None and record.get("sources") is None
                  and isinstance(record.get("origin_keys"), dict))
        if ((direct or (isinstance(pid, str) and pid)) and meta.get("wrap_started_at")
                and record.get("started_at") == meta.get("wrap_started_at")
                and record.get("token") == meta.get("wrap_token")):
            return record
        return {}

    def wrap_bound_token(self) -> str | None:
        """The token of the wrap in progress when it was opened with a
        caller-supplied token (``prepare_wrap(wrap_token=...)``), else ``None``
        (idle, or the token was minted by anneal). Such a wrap is cancelled only
        by that token or by ``force`` (:class:`WrapCancelBoundError`)."""
        with self._db_boundary("wrap_bound_token"):
            # One SELECT, so the three keys come from one committed state.
            rows = self._conn.execute(
                "SELECT key, value FROM metadata WHERE key IN (?, ?, ?)",
                ("wrap_started_at", "wrap_token", "wrap_bound_token"),
            ).fetchall()
        meta = {row["key"]: row["value"] for row in rows}
        bound = meta.get("wrap_bound_token") or ""
        if meta.get("wrap_started_at") and bound and bound == meta.get("wrap_token"):
            return bound
        return None

    @property
    def created(self) -> bool:
        """True when this open created the store; False when it opened an
        existing one (or opened read-only). A store exists when its file holds
        anneal's ``episodes`` table, so opening a database file without one
        (empty, or another program's) creates the store in it.

        Decided under the writer lock that creates the schema, so of two
        processes opening one new path at once, exactly one sees True. A
        caller that must not act on a store it did not create (``init``) reads
        this, never a file-size or existence check made before the open."""
        return self._created

    def consolidate_requires_baton(self) -> bool:
        """Does this store require the consolidate baton for EVERY consolidate?

        A per-store policy, off unless someone sets it with
        :meth:`set_consolidate_requires_baton`. When on, ``prepare_wrap``
        downgrades a caller that passes no ``session_id`` (it cannot hold the
        baton), ignores ``allow_sole_live``, and ``validated_save_continuity``
        refuses a save that does not round-trip the prepare ``wrap_token``.
        It exists so a consumer that calls the library directly, without
        opting into the session gate, cannot recompose the felt layer of a
        store its operator has protected.

        ⚠ Enforced only by anneal versions that know this key; an older
        anneal opening the same store ignores it. The JSON export records it
        and ``import`` warns when it would be lost, but never sets it on the
        target. Deliberate bypasses remain, by design: the raw
        :meth:`save_continuity` file write, the raw wrap-lifecycle methods
        (:meth:`wrap_started` / :meth:`wrap_completed`) called directly, a
        caller that passes the holder's ``session_id`` as its own, and
        :meth:`set_consolidate_requires_baton` itself (ungated, audited).
        A save that names a ``session_id`` holds the baton lock across its
        commit, so a take or release waits for it. Two windows stay open:
        where the platform or filesystem has no ``flock`` the lock is a no-op,
        and a ``allow_sole_live`` save reads the session registry, which
        registering a session does not lock.

        Fails CLOSED: a stored value other than ``"1"`` or ``"0"`` reads as
        required, so a corrupted policy row never silently drops the guard.
        """
        with self._db_boundary("consolidate_requires_baton"):
            raw = self._get_metadata(_CONSOLIDATE_REQUIRES_BATON_KEY)
        return raw not in ("", "0")

    def set_consolidate_requires_baton(self, required: bool) -> None:
        """Turn the require-baton consolidate policy on or off for this store.

        See :meth:`consolidate_requires_baton` for what it enforces. The
        change is committed immediately and audited as
        ``consolidate_policy_set``. Refused inside ``_batch()``, where a
        commit would publish the batch's uncommitted work.

        Warns:
            UserWarning: if the audit event could not be written. The
                operation still SUCCEEDED — the audit trail is missing
                this event. Also counted on ``status().audit_write_failures``
                and logged; see :meth:`_audit_log_after_commit`.
        """
        if not isinstance(required, bool):
            raise TypeError(
                "set_consolidate_requires_baton: required must be a bool, "
                f"got {type(required).__name__}"
            )
        if self._defer_commit:
            raise StoreError(
                "Cannot set_consolidate_requires_baton() while inside _batch() context",
                operation="set_consolidate_requires_baton",
            )
        # Serialized against a save by SQLite itself: the save re-reads this key inside its
        # write transaction, after its own DML, so this write lands before that read or waits
        # for the save to finish (continuity._check_save_authority).
        with self._db_boundary("set_consolidate_requires_baton"):
            # BEGIN IMMEDIATE before the read: two connections changing the policy must
            # serialize, or both read the same ``was`` and one audits a no-op for a real
            # change. _db_boundary rolls back on failure, releasing the lock.
            self._conn.execute("BEGIN IMMEDIATE")
            was = self._get_metadata(_CONSOLIDATE_REQUIRES_BATON_KEY) not in ("", "0")
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                (_CONSOLIDATE_REQUIRES_BATON_KEY, "1" if required else "0"),
            )
            self._conn.commit()
        self._audit_log_after_commit("consolidate_policy_set", {
            "requires_baton": required,
            "was": was,
        }, method="set_consolidate_requires_baton",
            committed="the consolidate policy change", batch_aware=False)

    def load_wrap_snapshot(self) -> WrapSnapshot | None:
        """Return the frozen wrap-in-progress snapshot, or None if idle.

        Used by :func:`validated_save_continuity` to filter the
        re-fetched episode set down to exactly what the agent was
        shown at prepare time, and to verify any caller-provided
        token.

        Returns ``None`` only when there is no wrap in progress —
        ``wrap_started_at`` metadata is empty. This is the idle
        state: no ``prepare_wrap`` has run, or the last wrap already
        completed (``wrap_completed`` clears the snapshot). As of
        v0.3.1 :func:`validated_save_continuity` treats a ``None``
        here as a hard error — saving with no wrap in progress is
        refused rather than silently re-fetching the full episode set.

        Returns:
            :class:`WrapSnapshot` with ``token`` and ``episode_ids`` if
            a snapshot is stored, ``None`` if no wrap is in progress.

        Raises:
            StoreError: If the wrap-in-progress metadata is in a
                partial state (``wrap_started_at`` set but
                ``wrap_token`` empty, or ``wrap_token`` set but
                ``wrap_episode_ids`` metadata stored as the empty
                string — the legacy v0.1.x default). v0.3.0
                tightened ``Store.wrap_started()`` to require both
                ``token`` and ``episode_ids``, so the API can no
                longer produce these partial states; this guard
                remains as belt-and-suspenders defense for
                mid-upgrade v0.1.x databases or manual metadata
                edits. **Note:** the canonical encoding for an
                empty episode list is the JSON string ``"[]"`` (two
                characters) — that is accepted as a valid empty
                snapshot, not flagged as partial state.
                ``operation`` is ``"load_wrap_snapshot"``, ``path``
                is the store's DB file.
            StoreError: If the ``wrap_episode_ids`` metadata key is
                populated but its JSON fails to decode, or decodes
                to an unexpected shape (anything other than a list
                of strings) — treated as a store-integrity failure,
                not silently recovered. ``operation`` is
                ``"load_wrap_snapshot"``, ``path`` is the store's
                DB file.
        """
        # Codex Layer 3 MEDIUM: batch the three metadata reads into
        # a single query so concurrent writers can't interleave
        # between them. Prior pattern called _get_metadata three
        # times, which is itself TOCTOU-prone inside the TOCTOU
        # fix. One SELECT reads all three keys atomically.
        with self._db_boundary("load_wrap_snapshot"):
            rows = self._conn.execute(
                "SELECT key, value FROM metadata WHERE key IN (?, ?, ?)",
                ("wrap_started_at", "wrap_token", "wrap_episode_ids"),
            ).fetchall()
        meta = {row["key"]: row["value"] for row in rows}

        wrap_started = meta.get("wrap_started_at", "")
        if not wrap_started:
            return None

        token = meta.get("wrap_token", "")
        if not token:
            # wrap_started_at is set but wrap_token is empty — a
            # partial wrap-in-progress state. The canonical path
            # ``prepare_wrap → store.wrap_started(token=..., episode_ids=...)``
            # writes all three keys atomically; v0.3.0 tightened the
            # signature so the no-arg form that previously could
            # produce this state is gone. The only ways to reach
            # "timestamp present, token empty" now are (a) a
            # mid-upgrade v0.1.x database with a pre-existing stale
            # flag, or (b) a manual metadata edit. Surfacing as
            # StoreError is the right move: the canonical pipeline
            # has one valid state machine, and partial states are
            # integrity failures, not "try to recover silently."
            raise StoreError(
                "wrap_started_at is set but wrap_token is empty — "
                "store metadata is in a partial wrap-in-progress state. "
                "Possible causes: a v0.1.x database mid-upgrade with a "
                "stale legacy flag, or a manual metadata edit. "
                f"To clear the stale flag, {_WRAP_PARTIAL_CANCEL_PATHS}, "
                "then re-run prepare_wrap for a clean snapshot.",
                operation="load_wrap_snapshot",
                path=str(self.path),
            )

        ids_raw = meta.get("wrap_episode_ids", "")
        if not ids_raw:
            # Token without episode IDs is a malformed state — the
            # batched write in wrap_started() should have set both or
            # neither. Surface as store integrity rather than guess.
            raise StoreError(
                "wrap_token is set but wrap_episode_ids is empty — "
                "store metadata is inconsistent. This indicates a "
                "wrap-lifecycle state machine bug or manual metadata "
                f"edit. Either {_WRAP_PARTIAL_CANCEL_PATHS} "
                "— or restore the episode ID list.",
                operation="load_wrap_snapshot",
                path=str(self.path),
            )

        try:
            episode_ids = json.loads(ids_raw)
        except (ValueError, TypeError, RecursionError) as exc:
            # What wrap_cancelled classifies as partial: undecodable bytes and an
            # over-long integer raise here too, not as JSONDecodeError.
            raise StoreError(
                f"wrap_episode_ids metadata is not valid JSON: {exc}. "
                f"Either {_WRAP_PARTIAL_CANCEL_PATHS} "
                "— or restore the snapshot.",
                operation="load_wrap_snapshot",
                path=str(self.path),
            ) from exc

        if not isinstance(episode_ids, list) or not all(
            isinstance(x, str) for x in episode_ids
        ):
            raise StoreError(
                "wrap_episode_ids metadata decoded to an unexpected "
                f"shape ({type(episode_ids).__name__}); expected a "
                f"list of episode ID strings. Either "
                f"{_WRAP_PARTIAL_CANCEL_PATHS} — or restore the snapshot.",
                operation="load_wrap_snapshot",
                path=str(self.path),
            )

        return WrapSnapshot(token=token, episode_ids=episode_ids)

    # SQLite default SQLITE_MAX_VARIABLE_NUMBER is 999 (raised to 32766
    # in SQLite 3.32.0 from 2020, but many platform builds still ship
    # the older limit). The 10.5c.4 ``wrap_completed`` builds a
    # dynamic IN clause from the frozen episode IDs with no chunking,
    # so we guard against the limit explicitly rather than letting a
    # bare ``sqlite3.OperationalError: too many SQL variables`` fall
    # out through the transport. The limit is documented as a
    # compile-time constant so there's no runtime query for it; we
    # leave room for the most other parameters any statement binds beside
    # the IDs: the spore-1233 carry-over UPDATE binds three (the new session
    # id and two range bounds), so 999 - 3. Pinned by
    # tests/test_wrap_strand.py::test_snapshot_at_the_variable_guard_fits_every_statement.
    # It binds only on a SQLite library without JSON1: with JSON1 the
    # snapshot travels as one parameter (``_sqlkeys.key_list``).
    _MAX_SQL_VARS_IN_CLAUSE = 996

    def wrap_completed(
        self,
        episodes_compressed: int,
        continuity_chars: int,
        *,
        episode_ids: list[str] | None = None,
        wrap_token: str | None = None,
        content_hash: str | None = None,
        pair_id: str | None = None,
        unattended: bool = False,
        model: str | None = None,
    ) -> WrapResult:
        """Record a completed wrap and clear the in-progress flag.

        ``unattended`` marks a wrap no operator watched, and ``model`` names the
        model that composed it; both are stored on the wraps row. Nothing reads
        them back yet: they are recorded for an unattended consolidation to be
        reviewed from.

        Args:
            episode_ids: The exact set of episode IDs that participated
                in this wrap. When provided, only those episodes get
                their ``session_id`` stamped with the new wrap's ID —
                any episode with ``session_id IS NULL`` that is NOT in
                the list stays null, so it naturally falls into the
                next wrap's compression window. This is the fix for
                the 10.5c.4 TOCTOU window: episodes recorded between
                ``prepare_wrap`` and ``validated_save_continuity`` are
                preserved for the next wrap instead of being silently
                absorbed into this one. An episode stamped with the
                closing session (anything recorded after the first wrap)
                that is NOT in the list is moved to the next session, for
                the same reason (spore-1233); with an empty list that is
                every episode of the closing session. When ``None`` (a direct
                ``wrap_completed`` call not routed through the
                canonical ``validated_save_continuity`` pipeline), the
                UPDATE falls back to the pre-10.5c.4 behavior of
                stamping every episode with a NULL ``session_id``.
            wrap_token: The session-handshake token from the prepare
                event this completion is committing. Passed through
                to the audit payload as the chain-of-custody link
                between ``wrap_started`` and ``wrap_completed``
                events. When ``None`` (a direct ``wrap_completed``
                call), no token field is added to the audit entry.
                Passed as an explicit parameter rather than re-read
                from metadata because the 10.5c.4 canonical caller
                already has the token in hand from ``load_wrap_snapshot``
                — removes a read and removes a within-method
                read-before-clear sequence that Layer 1 flagged.
            content_hash: AM-SNAPSHOT ① recovery oracle — the sha256 hex of
                the continuity content this wrap externalizes. Persisted in
                the wraps row inside this method's Phase-2 ``_db_boundary`` so
                it is durable the instant the wrap commits, BEFORE the Phase-3
                rename and BEFORE Phase 4's ``continuity_saved`` audit event.
                That closes the crash-before-rename blind spot: orphan-tmp
                recovery can hash an orphan and prove it holds THIS wrap's
                committed content even though no audit event fired. NULL when
                the caller is a direct ``wrap_completed`` (no continuity write).
            pair_id: AM-SNAPSHOT ① recovery oracle — the ``<token12>-<uuid8>``
                tmp pair id this wrap's continuity/meta sidecars were written
                under. Persisted alongside ``content_hash`` so recovery can
                match an orphan tmp's filename suffix to a committed wrap. The
                per-attempt ``<uuid8>`` is the discriminator: a CAS loser's
                crashed tmp shares the winner's token PREFIX but has a different
                full pair id, so it never matches a committed wrap row → it is
                correctly classified as debris, not blessed. NULL for direct
                ``wrap_completed`` calls.

        Returns:
            WrapResult with the wrap metrics.

        Raises:
            StoreError: If ``episode_ids`` exceeds the SQLite variable
                guard ``_MAX_SQL_VARS_IN_CLAUSE`` on a SQLite library
                without JSON1. This is a hard guard, not a silent
                truncation.

        Warns:
            UserWarning: if the audit event could not be written. The
                operation still SUCCEEDED — the audit trail is missing
                this event. Also counted on ``status().audit_write_failures``
                and logged; see :meth:`_audit_log_after_commit`.
            UserWarning: if the auto-prune (``retention_days`` set) failed
                after the wrap committed. The wrap is still recorded and
                ``pruned_count`` is reported as 0. Logged instead when the
                warning itself raises.
        """
        if (
            episode_ids is not None
            and not json_each_available(self._conn)
            and len(episode_ids) > self._MAX_SQL_VARS_IN_CLAUSE
        ):
            raise StoreError(
                f"wrap_completed: episode_ids has {len(episode_ids)} "
                f"entries, which exceeds the SQLite IN-clause limit "
                f"of {self._MAX_SQL_VARS_IN_CLAUSE} (platform-dependent "
                f"default). Chunking large wraps is scheduled for "
                f"10.5c.5+; as a workaround, compress in two passes "
                f"with fewer episodes per wrap.",
                operation="wrap_completed",
                path=str(self.path),
            )

        # AM-SNAPSHOT ① (codex L3 LOW): content_hash + pair_id are the recovery
        # ORACLE PAIR — a row with one but not the other is meaningless (a pair
        # id with no hash can't integrity-verify; a hash with no pair id can't be
        # matched to an orphan). The canonical pipeline always passes both; reject
        # a half-oracle at the public boundary rather than persisting a row that
        # would confuse orphan classification later. Both-or-neither.
        if (content_hash is None) != (pair_id is None):
            raise StoreError(
                "wrap_completed: content_hash and pair_id are the recovery "
                "oracle pair — pass BOTH (a canonical pipeline wrap) or NEITHER "
                "(a direct wrap_completed). A half-oracle row cannot be "
                "classified at recovery time.",
                operation="wrap_completed",
                path=str(self.path),
            )

        # Replay-race closure: if the caller passed a wrap_token (i.e.
        # they came through the canonical pipeline with a verified
        # snapshot at save time), re-verify the token inside the write
        # transaction using a compare-and-swap UPDATE. The CAS UPDATE
        # is the first DML in this method, which opens SQLite's
        # deferred transaction and acquires the reserved write lock.
        # If the UPDATE affects zero rows, the token has changed
        # (another process ran prepare_wrap / wrap_cancelled /
        # wrap_completed between validated_save_continuity's earlier
        # token check and now) — raise and rollback so no partial
        # wraps row gets inserted.
        #
        # Codex Layer 3 HIGH finding: without this CAS, two concurrent
        # save_continuity calls using the same valid token could both
        # pass their earlier verification at continuity.py:700 and
        # both proceed to insert separate wraps rows. In the current
        # single-process model that race is theoretical, but the
        # whole point of the 10.5c.4 fix is "TOCTOU structurally
        # impossible" — leaving a second race open contradicts the
        # thesis. Closing it costs ~10 lines and one test.
        # 10.5c.6: wrap the entire SQL section of wrap_completed in a
        # single db boundary so any sqlite3.Error — from the CAS UPDATE,
        # the wraps INSERT, the session-id UPDATE, the metadata clears,
        # or the final commit — surfaces as StoreDatabaseError with
        # ``operation="wrap_completed"``. The ValueError raised on CAS
        # mismatch is NOT a database error and propagates through the
        # boundary unchanged.
        with self._db_boundary("wrap_completed"):
            if wrap_token is not None:
                cas_cursor = self._conn.execute(
                    "UPDATE metadata SET value = '' "
                    "WHERE key = 'wrap_token' AND value = ?",
                    (wrap_token,),
                )
                if cas_cursor.rowcount != 1:
                    # Roll back the implicit transaction the CAS opened
                    # (legacy path) OR let the outer ``_batch.__exit__``
                    # handle rollback (batched path). In batched mode the
                    # enclosing transaction may contain the save's other
                    # uncommitted DML that must be discarded together with the failed CAS
                    # — that's exactly what ``_batch.__exit__`` does on
                    # exception. Double-rolling back would be harmless but
                    # semantically muddled; 10.5c.5 L2 review flagged the
                    # ownership confusion. Fix: rollback here only for the
                    # legacy (non-batched) caller, which is still a valid
                    # path for library users managing their own wrap
                    # lifecycle. The caller sees a ValueError that's
                    # distinguishable from the earlier mismatch at
                    # continuity.py (different message) so an operator
                    # knows a concurrent process interfered versus a
                    # client-side stale-token bug.
                    if not self._defer_commit:
                        self._conn.rollback()
                    raise ValueError(
                        f"wrap_completed: wrap_token has been cleared or "
                        f"replaced during save. The persisted token no "
                        f"longer matches '{wrap_token[:8]}…' — a concurrent "
                        f"process probably ran prepare_wrap, wrap_cancelled, "
                        f"or wrap_completed between this session's token "
                        f"verification and the save commit. Re-run "
                        f"prepare_wrap to start a fresh wrap."
                    )

            wrap_row_id = self._conn.execute(
                """INSERT INTO wraps
                   (wrapped_at, episodes_compressed, continuity_chars, graduations_validated,
                    graduations_demoted, citation_reuse_max, patterns_extracted,
                    associations_formed, associations_strengthened, associations_decayed,
                    content_hash, pair_id, unattended, model)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    _now_utc(),
                    episodes_compressed,
                    continuity_chars,
                    0, 0, 0, 0, 0, 0, 0,  # the 3.x graduation/association counts: always 0 now
                    content_hash,
                    pair_id,
                    1 if unattended else 0,
                    model,
                ),
            ).lastrowid
            # Update session_id for episodes in this wrap cycle.
            #
            # Pre-10.5c.4 behavior: stamp every NULL-session_id episode
            # with the new wrap's ID. This still runs when a direct
            # ``wrap_completed`` call passes ``episode_ids=None``.
            #
            # 10.5c.4 behavior: when the caller provides the frozen
            # snapshot ID list, restrict the UPDATE to exactly those IDs.
            # Any NULL-session_id episodes recorded AFTER prepare_wrap
            # (the TOCTOU window) are NOT in the list, so they stay NULL
            # and land in the next wrap's ``episodes_since_wrap()`` result.
            # That covers only NULL (pre-first-wrap) episodes; the spore-1233
            # carry-over UPDATE carries the session-stamped ones over the same way.
            last_wrap = self._conn.execute(
                "SELECT id FROM wraps ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if last_wrap:
                session_id = str(last_wrap["id"])
                if episode_ids is not None:
                    # spore-1233: an episode recorded after the first wrap is stamped
                    # with the open session's id (last wrap + 1), not NULL, so the
                    # NULL-only stamp does not cover it. Once this wraps row
                    # exists, that id counts as wrapped, and an episode the frozen
                    # snapshot never saw would fall outside every later window.
                    # Move each such episode to the next session in this same
                    # transaction, so it is the next wrap's to compress.
                    prev_row = self._conn.execute(
                        "SELECT MAX(id) AS id FROM wraps WHERE id < ?",
                        (last_wrap["id"],),
                    ).fetchone()
                    prev_id = prev_row["id"] if prev_row["id"] is not None else 0
                    # A big day's snapshot can carry more ids than SQLite
                    # binds per statement: the list goes through key_list.
                    snap_in, snap_params = key_list(self._conn, episode_ids)
                    self._conn.execute(
                        f"UPDATE episodes SET session_id = ? "
                        f"WHERE session_id IS NOT NULL "
                        f"AND CAST(session_id AS INTEGER) > ? "
                        f"AND CAST(session_id AS INTEGER) <= ? "
                        f"AND id NOT IN {snap_in}",
                        (str(last_wrap["id"] + 1), prev_id, last_wrap["id"], *snap_params),
                    )
                if episode_ids is None:
                    # Direct wrap_completed call (episode_ids=None).
                    self._conn.execute(
                        "UPDATE episodes SET session_id = ? WHERE session_id IS NULL",
                        (session_id,),
                    )
                elif episode_ids:
                    # Frozen snapshot path, bound through key_list too.
                    snap_in, snap_params = key_list(self._conn, episode_ids)
                    self._conn.execute(
                        f"UPDATE episodes SET session_id = ? "
                        f"WHERE session_id IS NULL AND id IN {snap_in}",
                        (session_id, *snap_params),
                    )
                # If episode_ids is an empty list, skip the NULL stamp (the
                # carry-over above has already moved the closing session's
                # episodes on). An empty snapshot means "this wrap compressed nothing" —
                # the prepare_wrap empty path already calls wrap_cancelled
                # instead of wrap_completed, so the only way to reach here
                # with an empty list is a library user deliberately
                # recording a no-op wrap. Stamp nothing rather than
                # accidentally closing all NULL episodes.

            # Clear the wrap-in-progress metadata keys (the three legacy
            # keys + the frozen wrap_section_schema) in the same SQL
            # transaction as the wraps INSERT + episodes UPDATE so a
            # mid-clear crash cannot leave partial state (e.g. wraps row
            # committed but wrap_started_at still set, which would look
            # like a stuck wrap on the next session's prepare_wrap call).
            # Using bare ``execute`` instead of ``_set_metadata`` so the
            # writes share the single ``commit()`` below.
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_started_at", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_token", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_episode_ids", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_gated_session", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_derive_roots", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_bound_token", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_today", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_max_chars", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_lease", ""),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_prepare_id", ""),
            )
            # Clear the 3.x frozen wrap schema key in the same transaction as
            # the other wrap-in-progress clears.
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("wrap_section_schema", ""),
            )
            # 10.5c.5: defer the commit when we're inside a ``_batch()``
            # context — the outer two-phase-commit pipeline wraps the
            # whole sequence (meta tmp write + wrap_completed)
            # in a single SQLite transaction so a mid-pipeline crash
            # cannot leave the wraps table ahead of the episodes.session_id
            # UPDATE or the metadata-key clears.
            if not self._defer_commit:
                self._conn.commit()

        audit_payload: dict[str, Any] = {
            "episodes_compressed": episodes_compressed,
            "continuity_chars": continuity_chars,
        }
        # Chain-of-custody link: the token ties this completion
        # event to the earlier wrap_started audit event that carried
        # the same token + the full wrap_episode_ids. An auditor
        # reconstructing a specific wrap walks wrap_started →
        # (optional wrap_cancelled) → wrap_completed events by
        # matching ``wrap_token``. The token is passed in by the
        # caller rather than re-read from metadata to avoid a
        # within-method read-before-clear sequence.
        if wrap_token:
            audit_payload["wrap_token"] = wrap_token
        # Route through the batch-aware audit helper so the event is
        # queued (and flushed only after the outer commit succeeds)
        # when we're inside ``_batch()``, and fired immediately
        # otherwise.
        # ⛔ POST-COMMIT, AND THE HIGHEST-COST SITE OF THE SET. Measured
        # 2026-09-04: a sink failure raised a raw OSError with the wraps row
        # WRITTEN and wrap_started_at CLEARED — the wrap fully succeeded and the
        # agent was told it failed. A caller that then retries the wrap, or
        # cancels it, is acting on a store that already completed.
        self._audit_log_after_commit(
            "wrap_completed",
            audit_payload,
            method="wrap_completed",
            committed="the wrap",
        )

        # Auto-prune old episodes if retention_days is configured.
        # Skip inside a batch — auto-prune is a separate DML burst
        # with its own commit semantics that don't belong inside the
        # wrap two-phase commit. The pipeline caller can invoke prune
        # after the batch exits if desired.
        pruned = 0
        if self._retention_days is not None and not self._defer_commit:
            # ⛔ The wrap above has committed, so a prune failure must not make
            # the caller believe it failed (the same guard as the post-commit
            # prune in ``continuity.validated_save_continuity``, which says why
            # the message does not claim nothing was pruned; Diogenes
            # 2026-09-16). Delivery is guarded too: under an error
            # warnings-filter the warn itself raises, and so can ``str(exc)``.
            try:
                pruned = self.prune()
            except Exception as exc:
                detail = type(exc).__name__
                try:
                    detail = f"{detail}: {exc}"
                except Exception:
                    pass
                message = (
                    f"Auto-prune failed after the wrap committed; the wrap "
                    f"is recorded, pruned_count is reported as 0 and may "
                    f"undercount ({detail}). Retention runs again on the next "
                    f"prune."
                )
                self._record_prune_failure(f"wrap_completed: {detail}")
                try:
                    warnings.warn(message, UserWarning, stacklevel=2)
                except Exception:
                    try:
                        _LOG.warning("%s", message)
                    except Exception:
                        pass

        return WrapResult(
            saved=True,
            chars=continuity_chars,
            section_sizes={},
            episodes_compressed=episodes_compressed,
            pruned_count=pruned,
            wrap_id=wrap_row_id,
        )

    def revert_wrap(
        self,
        wrap_id: int,
        *,
        reason: str,
        actor: str = "",
        lease_token: str | None = None,
        allow_missing: bool = False,
    ) -> WrapRevertReceipt:
        """Undo the newest completed wrap, so the next ``prepare_wrap`` offers
        its episodes again.

        Built for a rollback of an unattended consolidation. Episodes a wrap
        consumed are stamped at or below its id and the open window is "stamped
        above the newest wrap", so removing the newest ``wraps`` row reopens them
        with no restamp. Nothing is silently deleted: the removed row is archived
        in ``wrap_reverts`` and a ``wrap_reverted`` audit event is written (hash
        chained, with ``reason`` and ``actor``). ``wraps.id`` is AUTOINCREMENT, so
        the reverted id is never given to a later wrap.

        One transaction (``BEGIN IMMEDIATE``) undoes:

        - the ``wraps`` row;
        - a save-idempotency record whose stored result names the wrap;
        - the identity: a new ``identity_versions`` row (source ``raw_save``)
          carries the text and meta of the version before the wrap's, and the files
          are projected from it after the commit. The wrap's own version row stays
          (the chain is append-only). A store without that table has no identity
          to restore here; its caller restores the text.

        NOT undone, on purpose: the episodes' own rows, and any table a 3.x wrap
        wrote beside its row (they are no longer written).

        Args:
            wrap_id: The wrap to revert; must be the newest.
            reason: Why, recorded in the archive row and the audit event.
            actor: Who, recorded likewise.
            lease_token: The consolidation lease's token, when a lease is live
                (same rule as :meth:`wrap_cancelled`).
            allow_missing: Revert although some of the episodes the wrap
                compressed no longer exist (``episodes_gone`` otherwise).

        Returns:
            A :class:`WrapRevertReceipt`. Reverting a wrap that is already
            reverted returns the earlier revert's receipt with
            ``already_reverted=True`` and changes nothing.

        Raises:
            WrapRevertRefused: the wrap is not newest, unknown, a wrap is open,
                or the identity cannot be restored safely (see its ``code``);
                nothing is changed.
            LeaseFencedError: a live lease and a missing or wrong ``lease_token``.
            StoreError: inside a batch or an open transaction.
            ValueError: bad arguments.
        """
        if isinstance(wrap_id, bool) or not isinstance(wrap_id, int) or wrap_id < 1:
            raise ValueError("revert_wrap: wrap_id must be a positive int")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("revert_wrap: reason must be a non-empty str")
        if not isinstance(actor, str):
            raise ValueError("revert_wrap: actor must be a str")
        if not isinstance(allow_missing, bool):
            raise ValueError("revert_wrap: allow_missing must be a bool")
        if lease_token is not None and (not isinstance(lease_token, str) or not lease_token):
            raise ValueError("revert_wrap: lease_token must be a non-empty str")
        if not self._closed and self._conn.in_transaction:
            raise StoreError(
                "revert_wrap cannot run inside a batch or an open transaction",
                operation="revert_wrap", path=str(self.path))
        with self._db_boundary("revert_wrap"):
            seen = self._already_reverted_receipt(wrap_id)
        if seen is not None:
            if self._identity_table_present():
                # a retry after a projection that failed is the repair
                self._project_after_commit("the wrap revert")
            return seen
        project = False
        boxed = False
        payload: dict[str, Any] = {}
        with self._db_boundary("revert_wrap"):
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                prior = self._conn.execute(
                    "SELECT id FROM wrap_reverts WHERE wrap_id = ?", (wrap_id,)).fetchone()
                if prior is not None:
                    # Another revert committed after the unlocked check above: the
                    # same answer, and the same repair of its projection.
                    seen = self._already_reverted_receipt(wrap_id)
                    self._conn.rollback()
                    if seen is None:  # the row read a moment ago under the same lock
                        raise StoreError(
                            "revert_wrap: the revert record vanished under the write lock",
                            operation="revert_wrap", path=str(self.path))
                    if self._identity_table_present():
                        self._project_after_commit("the wrap revert")
                    return seen
                row = self._conn.execute(
                    "SELECT * FROM wraps WHERE id = ?", (wrap_id,)).fetchone()
                if row is None:
                    raise WrapRevertRefused(
                        "unknown_wrap", f"there is no wrap {wrap_id}", wrap_id=wrap_id)
                newest = self._last_wrap_id()
                if wrap_id != newest:
                    raise WrapRevertRefused(
                        "not_latest",
                        f"wrap {wrap_id} is not the newest wrap ({newest}); later wraps "
                        "compressed on top of its episodes", wrap_id=wrap_id)
                if any(self._get_metadata(k) for k in (
                        "wrap_started_at", "wrap_token", "wrap_episode_ids")):
                    raise WrapRevertRefused(
                        "wrap_open", "a wrap is in progress; cancel it first", wrap_id=wrap_id)

                restored_version: int | None = None
                restored_hash: str | None = None
                restored_text: str | None = None
                if self._identity_table_present():
                    own = self._conn.execute(
                        "SELECT version, text, content_hash FROM identity_versions "
                        "WHERE wrap_id = ? AND source = 'wrap' ORDER BY version DESC LIMIT 1",
                        (wrap_id,)).fetchone()
                    if own is None:
                        raise WrapRevertRefused(
                            "no_identity_version",
                            "this store holds no identity version for the wrap; reverting "
                            "it would leave its text in the identity", wrap_id=wrap_id)
                    latest = self._latest_identity()
                    # The wrap's own version, or the row a revert of the wrap after
                    # this one appended (recorded in wrap_reverts) when it carries
                    # the wrap's exact text. A later save_meta with the same text is
                    # neither, so it refuses.
                    restored_by_revert = latest is not None and self._conn.execute(
                        "SELECT 1 FROM wrap_reverts WHERE identity_version_restored = ?",
                        (latest["version"],)).fetchone() is not None
                    if latest is None or (int(latest["version"]) != int(own["version"])
                                          and not (restored_by_revert
                                                   and latest["content_hash"] == own["content_hash"])):
                        raise WrapRevertRefused(
                            "identity_moved",
                            "the identity changed after the wrap (a later version "
                            "exists); restoring the prior text would discard it",
                            wrap_id=wrap_id)
                    before = self._conn.execute(
                        "SELECT text, meta_json FROM identity_versions "
                        "WHERE version < ? ORDER BY version DESC LIMIT 1",
                        (own["version"],)).fetchone()
                    if before is None:
                        raise WrapRevertRefused(
                            "no_prior_identity",
                            "the wrap's identity version is the store's first; there "
                            "is no earlier text to restore", wrap_id=wrap_id)
                    restored_text = str(before["text"])
                    restored_version = self._insert_identity_version(
                        restored_text, meta_json=before["meta_json"],
                        source="raw_save", lease_token=lease_token)
                    restored_hash = hashlib.sha256(
                        restored_text.encode("utf-8")).hexdigest()
                    project = True
                if restored_version is None:
                    self._lease_gate("revert_wrap", lease_token, None)

                window_before = self._count_episodes_since_wrap()
                undone: dict[str, int] = {}
                undone["idempotency_keys"] = self._revert_wrap_idempotency(wrap_id)
                self._conn.execute("DELETE FROM wraps WHERE id = ?", (wrap_id,))
                window_after = self._count_episodes_since_wrap()
                reoffered = max(0, window_after - window_before)
                compressed = row["episodes_compressed"] or 0
                if reoffered < compressed and not allow_missing:
                    raise WrapRevertRefused(
                        "episodes_gone",
                        f"the wrap compressed {compressed} episodes and only {reoffered} "
                        "still exist (pruned or deleted since); reverting would discard "
                        "the only summary of the rest", wrap_id=wrap_id)
                last_after = self._last_wrap_id()
                now = _now_utc()
                inserted = self._conn.execute(
                    "INSERT INTO wrap_reverts (wrap_id, reverted_at, reason, actor, "
                    "wrap_row_json, episodes_reoffered, identity_version_restored, "
                    "restored_content_hash, undone_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wrap_id, now, reason, actor,
                     json.dumps({k: row[k] for k in row.keys()}, sort_keys=True),
                     reoffered, restored_version, restored_hash,
                     json.dumps(undone, sort_keys=True)))
                if inserted.lastrowid is None:
                    raise StoreError("revert_wrap: the archive row has no id",
                                     operation="revert_wrap", path=str(self.path))
                revert_id = int(inserted.lastrowid)
                payload = {
                    "wrap_id": wrap_id, "revert_id": revert_id, "reason": reason,
                    "actor": actor, "episodes_reoffered": reoffered,
                    "identity_version_restored": restored_version,
                    "restored_content_hash": restored_hash, "undone": undone,
                }
                if self._audit is not None:
                    boxed = self._box_audit_event(
                        "wrap_reverted", payload, {}, method="revert_wrap",
                        committed="the revert")
                self._conn.commit()
            except BaseException:
                self._rollback_quietly()
                raise
        if project:
            self._project_after_commit("the wrap revert")
        if boxed:
            self._flush_audit_outbox()
        elif self._audit is not None:
            self._audit_log_after_commit(
                "wrap_reverted", payload, method="revert_wrap",
                committed="the revert", batch_aware=False)
        return WrapRevertReceipt(
            wrap_id=wrap_id, revert_id=revert_id, episodes_reoffered=reoffered,
            window_after=window_after, last_wrap_id_after=last_after,
            already_reverted=False, identity_version=restored_version)

    def _already_reverted_receipt(self, wrap_id: int) -> WrapRevertReceipt | None:
        """The receipt for a wrap a revert already undid, or ``None``; read-only."""
        row = self._conn.execute(
            "SELECT id, identity_version_restored, undone_json FROM wrap_reverts "
            "WHERE wrap_id = ?", (wrap_id,)).fetchone()
        if row is None:
            return None
        return WrapRevertReceipt(
            wrap_id=wrap_id, revert_id=int(row["id"]), episodes_reoffered=0,
            window_after=self._count_episodes_since_wrap(),
            last_wrap_id_after=self._last_wrap_id(), already_reverted=True,
            identity_version=row["identity_version_restored"])

    def _revert_wrap_idempotency(self, wrap_id: int) -> int:
        """Delete the save-idempotency records whose stored result names
        ``wrap_id``: a retry under the same key would otherwise be told the reverted
        wrap succeeded. Returns how many."""
        gone = 0
        if json_each_available(self._conn):
            found = self._conn.execute(
                "SELECT principal_scope, key, result_json FROM idempotency_keys "
                "WHERE result_json LIKE ? AND CASE WHEN json_valid(result_json) "
                "THEN json_extract(result_json, '$.wrap_id') END = ?",
                ('%"wrap_id"%', wrap_id)).fetchall()
        else:
            found = self._conn.execute(
                "SELECT principal_scope, key, result_json FROM idempotency_keys "
                "WHERE result_json LIKE ?", ('%"wrap_id"%',)).fetchall()
        for row in found:
            try:
                result = json.loads(row["result_json"])
            except (TypeError, ValueError):
                continue
            if isinstance(result, dict) and result.get("wrap_id") == wrap_id:
                gone += self._conn.execute(
                    "DELETE FROM idempotency_keys WHERE principal_scope = ? AND key = ?",
                    (row["principal_scope"], row["key"])).rowcount
        return gone

    def wrap_identity_texts(self, wrap_ids: Iterable[int]) -> dict[int, str]:
        """``{wrap id: the continuity text that wrap saved}`` for each listed wrap
        that has an ``identity_versions`` row (``source = 'wrap'``; the latest when
        a wrap has more than one). A wrap without a row (a legacy wrap, or a store
        with no identity table) is absent. Read-only; what ``diff`` prints for a wrap
        (against :meth:`wrap_identity_before_texts`)."""
        ids = sorted({int(i) for i in wrap_ids})
        out: dict[int, str] = {}
        with self._db_boundary("wrap_identity_texts"), self._read_snapshot():
            if not ids or not self._identity_table_present():
                return out
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" * len(chunk))
                for row in self._conn.execute(
                    f"SELECT wrap_id, text FROM identity_versions "
                    f"WHERE source = 'wrap' AND wrap_id IN ({marks}) "
                    f"ORDER BY version ASC", chunk,
                ):
                    out[int(row["wrap_id"])] = str(row["text"])
        return out

    def wrap_identity_before_texts(self, wrap_ids: Iterable[int]) -> dict[int, str]:
        """``{wrap id: the continuity text in force just before that wrap saved}``: the
        identity version immediately BEFORE the wrap's own, whatever wrote it (an earlier
        wrap, a seed from a 3.x file, a hand edit). ``""`` when the wrap's version is the
        store's first. A wrap without an ``identity_versions`` row is absent. Read-only;
        what ``diff`` compares a wrap's text to."""
        ids = sorted({int(i) for i in wrap_ids})
        out: dict[int, str] = {}
        with self._db_boundary("wrap_identity_before_texts"), self._read_snapshot():
            if not ids or not self._identity_table_present():
                return out
            for wrap_id in ids:
                own = self._conn.execute(
                    "SELECT MIN(version) AS v FROM identity_versions "
                    "WHERE source = 'wrap' AND wrap_id = ?", (wrap_id,),
                ).fetchone()
                if own is None or own["v"] is None:
                    continue
                prior = self._conn.execute(
                    "SELECT text FROM identity_versions WHERE version < ? "
                    "ORDER BY version DESC LIMIT 1", (own["v"],),
                ).fetchone()
                out[wrap_id] = "" if prior is None else str(prior["text"])
        return out

    def get_wrap_history(self) -> list[WrapRecord]:
        """Return the full wrap history in chronological order.

        Public read API for the wraps table. Replaces ad-hoc ``_conn``
        access in CLI monitoring subcommands (``history``, ``diff``,
        ``stats``, ``export``).

        Returns an empty list only when the wraps table does not exist
        yet (unmigrated legacy DB). Any other database failure (locked
        database, corruption, connection gone) propagates as
        :class:`StoreDatabaseError` via the ``get_wrap_history``
        :meth:`_db_boundary` so callers can surface the real failure
        through the unified hierarchy instead of silently reporting
        "no wraps" during an outage.

        Returns:
            List of WrapRecord, oldest first.

        Raises:
            StoreDatabaseError: On any database failure other than a
                missing ``wraps`` table. The underlying
                ``sqlite3.Error`` is attached as ``__cause__``.
        """
        with self._db_boundary("get_wrap_history"):
            try:
                rows = self._conn.execute(
                    """SELECT id, wrapped_at, episodes_compressed, continuity_chars,
                              graduations_validated, graduations_demoted,
                              citation_reuse_max, patterns_extracted,
                              associations_formed, associations_strengthened,
                              associations_decayed
                       FROM wraps ORDER BY id ASC"""
                ).fetchall()
            except sqlite3.OperationalError as exc:
                # 10.5c.6 L1 H1: tightened from a loose "no such table"
                # match to the exact "no such table: wraps" message. The
                # looser match would silently return [] for ANY missing
                # table (e.g. a corrupted DB missing ``episodes`` but
                # intact ``wraps``) — dangerous silent-error-swallowing
                # sitting inside a method whose job is reporting wrap
                # history. Only the specifically-documented "wraps
                # table missing on a legacy unmigrated DB" case should
                # swallow; everything else (database locked, corruption,
                # disk full, wrong table missing) propagates to the
                # enclosing _db_boundary and surfaces as
                # StoreDatabaseError.
                if "no such table: wraps" in str(exc).lower():
                    return []
                raise

        # Coerce nullable columns (episodes_compressed, continuity_chars)
        # and legacy-default columns to 0 at construction, so the
        # WrapRecord dataclass can expose non-None int fields and callers
        # don't need to sprinkle `or 0` guards at every consumption site.
        return [
            WrapRecord(
                id=row["id"],
                wrapped_at=row["wrapped_at"],
                episodes_compressed=row["episodes_compressed"] or 0,
                continuity_chars=row["continuity_chars"] or 0,
                graduations_validated=row["graduations_validated"] or 0,
                graduations_demoted=row["graduations_demoted"] or 0,
                citation_reuse_max=row["citation_reuse_max"] or 0,
                patterns_extracted=row["patterns_extracted"] or 0,
                associations_formed=row["associations_formed"] or 0,
                associations_strengthened=row["associations_strengthened"] or 0,
                associations_decayed=row["associations_decayed"] or 0,
            )
            for row in rows
        ]

    # -- Pruning --

    def _mark_aged_out(self, episode_ids: list[str]) -> None:
        """Before a prune deletes these episodes, mark every ``episode_derived`` row
        that cited one as a source with its effective trust now, where not marked
        already. Aging out is not a retraction, so it must not read as the
        ``external`` the delete trigger would otherwise write (CAP-08 D3 R3,
        complement r4 MED 1). Runs inside the prune's transaction, before the
        deletes."""
        if not episode_ids:
            return
        eff = self.effective_trust_map(episode_ids)
        if self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'episode_derived'").fetchone() is None:
            return
        self._conn.executemany(
            "UPDATE episode_derived SET gone_trust = ? "
            "WHERE source_id = ? AND gone_trust IS NULL",
            [(eff.get(i, DEFAULT_TRUST), i) for i in episode_ids],
        )

    def _count_prunable(self, older_than_days: int) -> int:
        """How many episodes ``prune(older_than_days)`` would remove right now.

        The same cutoff and the same WHERE clause as :meth:`prune` (team
        episodes an active snapshot key enforces are kept), read only; backs
        ``prune --dry-run``.
        """
        days = check_retention_days(older_than_days, "older_than_days")
        cutoff = retention_cutoff(days, "older_than_days")
        with self._db_boundary("prune"):
            row = self._conn.execute(
                f"SELECT COUNT(*) FROM episodes WHERE {_PRUNABLE_WHERE}", (cutoff,)
            ).fetchone()
        return int(row[0])

    def _prunes_episodes(self) -> bool:
        """Whether this store is configured to prune, or has ever pruned."""
        if self._retention_days is not None:
            return True
        with self._db_boundary("load_wrap_snapshot"):
            return self._conn.execute(
                "SELECT 1 FROM metadata WHERE key = 'has_pruned'").fetchone() is not None

    def prune(self, older_than_days: int | None = None) -> int:
        """Prune old episodes, optionally creating tombstones.

        Args:
            older_than_days: Override retention_days for this call.
                            Uses instance retention_days if None.

        Returns:
            Number of episodes pruned.

        Warns:
            UserWarning: if the audit event could not be written. The
                operation still SUCCEEDED — the audit trail is missing
                this event. Also counted on ``status().audit_write_failures``
                and logged; see :meth:`_audit_log_after_commit`.
        """
        days = older_than_days if older_than_days is not None else self._retention_days
        if days is None:
            return 0
        label = "older_than_days" if older_than_days is not None else "retention_days"
        days = check_retention_days(days, label)
        cutoff = retention_cutoff(days, label)
        # Only a prune at least as aggressive as the configured retention can
        # say retention has caught up; a wider override leaves 7..N-day-old
        # episodes in place.
        covers_retention = (
            older_than_days is None
            or (self._retention_days is not None and days <= self._retention_days)
        )

        with self._db_boundary("prune"):
            # The write lock before the candidate read: a team import between them
            # could make a candidate enforced (codex L3 r1).
            began = not self._conn.in_transaction
            if began:
                self._conn.execute("BEGIN IMMEDIATE")
            # A team episode an active snapshot key enforces: retention keeps it,
            # linker or target, owned or not (an
            # explicit delete stays the operator's act).
            rows = self._conn.execute(
                f"SELECT * FROM episodes WHERE {_PRUNABLE_WHERE}", (cutoff,)
            ).fetchall()

            if not rows:
                if began:
                    self._conn.commit()
                if covers_retention:
                    self._prune_behind = False
                return 0

            links_removed = self._detach_supersessions([row["id"] for row in rows])
            self._remember_team_rows(rows)
            pruned = 0
            self._mark_aged_out([row["id"] for row in rows])
            for row in rows:
                if self._keep_tombstones:
                    self._conn.execute(
                        """INSERT OR IGNORE INTO tombstones
                           (id, timestamp, type, content_hash)
                           VALUES (?, ?, ?, ?)""",
                        (
                            row["id"],
                            row["timestamp"],
                            row["type"],
                            self._content_hash(row["content"]),
                        ),
                    )
                self._conn.execute("DELETE FROM episodes WHERE id = ?", (row["id"],))
                pruned += 1

            # The wrap prompt stops promising recall of every decision on a store
            # that has pruned, whichever process runs the wrap.
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES ('has_pruned', '1')")
            self._conn.commit()

        if covers_retention:
            self._prune_behind = False
        if pruned > 0:
            # ⛔ POST-COMMIT: the episodes are already DELETED. A bare emit here
            # raised a raw OSError with the rows gone (measured 2026-09-04),
            # telling the caller prune failed after it had destroyed data — and
            # ``validated_save_continuity`` calls prune AFTER the wrap commit,
            # so it reached the canonical pipeline.
            self._clear_wal_after_erasure()  # before the audit emit (L3 r1 codex)
            self._audit_log_after_commit("prune", {
                "count": pruned,
                "older_than_days": days,
                **({"supersession_links_removed": links_removed} if links_removed else {}),
            }, method="prune", committed="the prune", batch_aware=False)

        return pruned

    # -- Continuity file I/O --

    @property
    def continuity_path(self) -> Path:
        """Path to the continuity sidecar file.

        Pattern: ./memory.db -> ./memory.continuity.md. An in-memory store's is in
        its private directory, which is removed when the store closes.
        """
        return self._sidecar_base.parent / f"{self._sidecar_base.stem}.continuity.md"

    @property
    def meta_path(self) -> Path:
        """Path to the continuity metadata sidecar.

        Pattern: ./memory.db -> ./memory.continuity.meta.json
        """
        return self._sidecar_base.parent / f"{self._sidecar_base.stem}.continuity.meta.json"

    def continuity_lock(self, *, require: bool = False) -> AbstractContextManager[bool]:
        """:func:`continuity_lock` keyed on this store's :attr:`continuity_path`.
        :meth:`save_continuity` and :meth:`save_meta` take it themselves: never
        call them inside this, which raises :class:`StoreError` (the lock is not
        reentrant). Change the identity through them, not by writing the file:
        a direct edit is set aside as a ``.diverged`` copy on the next open or
        save (before the database holds a first version, the file is adopted).
        Hold it only to read the file and its sidecar as one pair.
        ``require=True`` fails closed (raises :class:`ContinuityLockUnavailable`)
        when the lock can't be acquired; the default degrades to a no-op and the
        manager yields ``False``. See the free function for the rest.

        (Resolves the module-level :func:`continuity_lock` — NOT this method —
        since a bare name in a method body binds to the module global, not the
        class attribute; no self-recursion.)
        """
        return continuity_lock(self.continuity_path, require=require)

    # -- Generation 3: the identity in the database --
    #
    # ``identity_versions`` is the identity; the continuity file and its meta
    # sidecar are projections of its latest row. Every writer adds a row in its
    # own transaction and projects after the commit, so a crash between the two
    # leaves the DB and the next open (or load) re-projects. With no row (a
    # store opened read-only before its migration, or a store whose file has
    # not been adopted yet) the file is still read, as generation 2 did.

    def _identity_table_present(self) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'identity_versions'"
        ).fetchone() is not None

    def _latest_identity(self) -> sqlite3.Row | None:
        """The latest ``identity_versions`` row, or None when there is none or
        the table is absent."""
        if not self._identity_table_present():
            return None
        return self._conn.execute(
            "SELECT version, text, content_hash, meta_json, wrap_id FROM "
            "identity_versions ORDER BY version DESC LIMIT 1"
        ).fetchone()

    def _insert_identity_version(
        self, text: str, *, meta_json: str | None, source: str,
        wrap_id: int | None = None, lease_token: str | None = None,
        lease_prepared: dict[str, Any] | None = None, fenced: bool = True,
    ) -> int:
        """Append a version row in the caller's transaction (never commits).
        ``content_hash`` is the sha256 of ``text``'s UTF-8 bytes, which are the
        projected file's bytes.

        Every identity commit funnels through here, so the lease gate is here
        (:meth:`_lease_gate`, inside the caller's write transaction): on a store
        with an unexpired lease the writer must present its token, a wrap
        prepared under a lease (``lease_prepared``) must present the token it
        was prepared under, and a wrap's save is refused when the latest version is
        not the one it was prepared on. ``fenced=False`` only for the generation
        2 to 3 migration seed, which no writer makes (adoption is gated, and
        defers under a live lease)."""
        if fenced:
            self._lease_gate(f"identity commit ({source})", lease_token, lease_prepared)
        version = self._conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM identity_versions"
        ).fetchone()[0]
        self._conn.execute(
            "INSERT INTO identity_versions (version, text, content_hash, meta_json, "
            "wrap_id, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (version, text, hashlib.sha256(text.encode("utf-8")).hexdigest(),
             meta_json, wrap_id, source, _now_utc()),
        )
        return int(version)

    def _remember_wrap_inputs(self, version: int, digest: str, *, agent_only: bool) -> None:
        """Only this exact unmarked head may skip the unknown-source notice.
        Written in the same batch as its identity version. No sidecar changes."""
        self._conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            ("wrap_agent_only_head", f"{version}:{digest}" if agent_only else ""),
        )

    def _agent_only_head(self, memory: str) -> bool:
        digest = hashlib.sha256(memory.encode("utf-8")).hexdigest()
        with self._db_boundary("load_continuity"), self._read_snapshot():
            version = self._latest_identity_version()
            return self._get_metadata("wrap_agent_only_head") == f"{version}:{digest}"

    def _commit_identity_version(
        self, text: str | None, *, meta_json: str | None, source: str,
        operation: StoreOperation,
        audit_event: tuple[str, dict[str, Any], str, str] | None = None,
        lease_token: str | None = None,
    ) -> bool:
        """One version row in its own write transaction (the raw writers).
        ``meta_json=None`` carries the latest version's meta forward (the meta
        sidecar's when there is no row yet); ``text=None`` carries the latest
        version's text forward. Both are read inside the transaction, so a
        version another writer committed in between is not reverted.
        ``audit_event`` (event, payload, method, committed) becomes an
        ``audit_outbox`` row in the same transaction; returns whether it was
        boxed (the caller flushes after its projection). Refused inside a batch
        or an open transaction, where its commit would end the caller's."""
        if not self._closed and self._conn.in_transaction:
            raise StoreError(
                f"{operation} cannot run inside a batch or an open transaction",
                operation=operation, path=str(self.continuity_path))
        boxed = False
        with self._db_boundary(operation):
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if meta_json is None or text is None:
                    latest = self._latest_identity()
                    if meta_json is None:
                        meta_json = (latest["meta_json"] if latest is not None
                                     else self._read_meta_file_json(self.meta_path))
                    if text is None:
                        if latest is None:
                            raise StoreError(
                                f"{operation}: no identity version to carry forward",
                                operation=operation, path=str(self.continuity_path))
                        text = str(latest["text"])
                self._insert_identity_version(
                    text, meta_json=meta_json, source=source, lease_token=lease_token)
                if audit_event is not None and self._audit is not None:
                    event, payload, method, committed = audit_event
                    boxed = self._box_audit_event(
                        event, payload, {}, method=method, committed=committed)
                self._conn.commit()
            except BaseException:
                self._rollback_quietly()
                raise
        return boxed

    def _project_after_commit(self, committed: str, *, locked: bool = False) -> None:
        """:meth:`_project_identity` after a committed write: a failure warns
        rather than raising, because the write has landed."""
        try:
            self._project_identity(locked=locked)
        except Exception as exc:  # post-commit: nothing may turn a landed write into a failure
            _warn_after_commit(
                f"anneal-memory: {committed} committed to the database but its files "
                f"were not written ({exc}); they are re-projected at the next open "
                "or load_continuity.",
                stacklevel=3,
            )

    @staticmethod
    def _meta_json(meta: dict) -> str:
        return json.dumps(meta, sort_keys=True)

    @staticmethod
    def _read_meta_file_json(path: Path) -> str | None:
        """A meta sidecar's content as ``_meta_json`` text, or None when it is
        absent or not a JSON object."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return json.dumps(data, sort_keys=True) if isinstance(data, dict) else None
        except (OSError, ValueError, RecursionError):
            # ValueError covers a bad decode, bad JSON and the int digit limit;
            # RecursionError is JSON nested past the recursion limit (dumps
            # recurses too, so it sits inside the try)
            return None

    @staticmethod
    def _projectable_meta(latest: sqlite3.Row) -> str | None:
        """A version row's ``meta_json`` as ``_meta_json`` text, or None when
        it is absent or not a JSON object: an unprojectable meta is not
        projected, so the sidecar is left alone and ``load_meta`` reads the
        defaults (L3 r2 S2)."""
        if latest["meta_json"] is None:
            return None
        try:
            data = json.loads(latest["meta_json"])
            return json.dumps(data, sort_keys=True) if isinstance(data, dict) else None
        except (TypeError, ValueError, RecursionError):
            return None

    def _seed_identity_from_files(self) -> None:
        """Generation 2 -> 3: version 1 from the continuity file and its meta
        sidecar, in the migration's transaction; no row when there is no file.
        A crash after a generation-2 save's commit left that save's text in an
        orphan tmp named by the wraps row's ``pair_id``: when its bytes match
        that row's ``content_hash`` it is the committed identity: the stale
        file becomes version 1 and the tmp's text version 2.

        Serialised: this runs under ``_init_schema``'s write lock, where
        ``had_identity_table`` is read, so two processes migrating one store
        seed once."""
        wrap = self._conn.execute(
            "SELECT id, content_hash, pair_id FROM wraps ORDER BY id DESC LIMIT 1"
        ).fetchone()
        wrap_id = wrap["id"] if wrap is not None else None
        try:
            raw: bytes | None = self.continuity_path.read_bytes()
        except FileNotFoundError:
            raw = None
        meta_source = self.meta_path
        committed = wrap["content_hash"] if wrap is not None else None
        stale: bytes | None = None
        if committed and wrap["pair_id"] and (
                raw is None or hashlib.sha256(raw).hexdigest() != committed):
            tmp = self._continuity_tmp_path(wrap["pair_id"])
            try:
                tmp_raw = tmp.read_bytes()
            except OSError:
                tmp_raw = None
            if tmp_raw is not None and hashlib.sha256(tmp_raw).hexdigest() == committed:
                stale, raw = raw, tmp_raw
        if (committed and wrap["pair_id"] and raw is not None
                and hashlib.sha256(raw).hexdigest() == committed
                and self._meta_tmp_path(wrap["pair_id"]).exists()):
            meta_source = self._meta_tmp_path(wrap["pair_id"])
        if raw is None:
            return
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            _warn_after_commit(
                f"anneal-memory: {self.continuity_path} is not UTF-8, so the "
                "generation 3 migration seeded no identity version from it. Fix "
                "or remove the file; the store reads it until a version exists.",
                stacklevel=4,
            )
            return
        if stale is not None:
            # The stale file the tmp replaces is recorded first, as version 1,
            # so the first projection knows it and replaces it without a
            # divergence alarm (L3 r1). Its meta is the sidecar's.
            try:
                self._insert_identity_version(
                    stale.decode("utf-8"),
                    meta_json=self._read_meta_file_json(self.meta_path),
                    source="migration", fenced=False)
            except UnicodeDecodeError:
                pass  # not text: the projection keeps it aside as foreign
        self._insert_identity_version(
            text, meta_json=self._read_meta_file_json(meta_source),
            source="migration", wrap_id=wrap_id, fenced=False,
        )

    def _project_identity(self, *, locked: bool = False) -> None:
        """Write the continuity file and meta sidecar from the latest version
        row, each by tmp + fsync + rename, skipping a file already equal to it.
        Reads the row under the continuity lock (``locked=True``: the caller
        holds it), so two writers projecting after their commits both write the
        newest row. Raises ``StoreError`` on a file-I/O failure; the DB is
        unaffected and the next open or load re-projects.

        The ONE place that decides the fate of a file on disk, for the write
        paths and for the open/load reconcile alike (design B1 rule 5): absent
        or equal to an ``identity_versions`` row (a stale projection) is
        replaced; anything else, undecodable bytes included, is a foreign edit
        and is kept as ``<name>.diverged-<UTC stamp>`` (a hard link or copy, so
        the name is never absent) before the name is atomically replaced, with
        a warning naming the copy. A wraps row's hash is NOT known: a text the
        identity table cannot reproduce is foreign.

        Known edge: the decision and the replace are atomic only against
        writers that take the continuity lock (every anneal writer does). A
        write that ignores it, such as an editor saving between the read and
        the replace, can be lost; an advisory lock cannot fence it."""
        if self._no_side_dir:
            return  # its files would be below os.devnull: the database is the only copy
        if not locked:
            with continuity_lock(self.continuity_path):
                self._project_identity(locked=True)
            return
        latest = self._latest_identity()
        if latest is None:
            return
        kept: list[Path] = []
        try:
            self._project_identity_files(latest, kept)
        finally:
            self._warn_diverged(kept)

    def _project_identity_files(self, latest: sqlite3.Row, kept: list[Path]) -> None:
        try:
            on_disk: bytes | None = self.continuity_path.read_bytes()
        except FileNotFoundError:
            on_disk = None
        renamed = False
        digest = hashlib.sha256(on_disk).hexdigest() if on_disk is not None else None
        if digest != latest["content_hash"]:
            tmp = self._prepare_continuity_write(latest["text"])
            try:
                if on_disk is not None:  # keep the file's mode (a 0600 file stays 0600)
                    os.chmod(tmp, os.stat(self.continuity_path).st_mode & 0o7777)
                    if self._conn.execute(
                            "SELECT 1 FROM identity_versions WHERE content_hash = ? "
                            "LIMIT 1", (digest,)).fetchone() is None:
                        kept.append(self._keep_diverged(self.continuity_path))
                # Known edge: a lock-ignoring write landing since the read is lost.
                tmp.replace(self.continuity_path)
            except OSError as exc:
                _safe_unlink(tmp)
                raise StoreError(
                    f"Failed to project continuity to {self.continuity_path}: {exc}",
                    operation="save_continuity", path=str(self.continuity_path),
                ) from exc
            renamed = True
        found = self._read_meta_file_json(self.meta_path)
        meta_json = self._projectable_meta(latest)
        if meta_json is not None and found != meta_json:
            tmp = self._prepare_meta_write(json.loads(meta_json))
            try:
                if self.meta_path.exists() and (found is None or self._conn.execute(
                        "SELECT 1 FROM identity_versions WHERE meta_json = ? LIMIT 1",
                        (found,)).fetchone() is None):
                    kept.append(self._keep_diverged(self.meta_path))
                tmp.replace(self.meta_path)
            except OSError as exc:
                _safe_unlink(tmp)
                raise StoreError(
                    f"Failed to project meta to {self.meta_path}: {exc}",
                    operation="save_meta", path=str(self.meta_path),
                ) from exc
            renamed = True
        if renamed:
            _fsync_dir(self.continuity_path.parent)

    def _warn_diverged(self, kept: list[Path]) -> None:
        """Never raises: it runs in a ``finally`` after a commit or at open."""
        for copy in kept:
            _warn_after_commit(
                f"anneal-memory: {copy.name.split('.diverged-')[0]} differed from the "
                f"store's identity (an edit outside anneal, or an older anneal); it was "
                f"kept as {copy} and the file is projected from the database. Write "
                "to the identity through save_continuity (a wrap "
                "through validated_save_continuity); the file is a projection.",
                stacklevel=4,
            )

    def _reconcile_identity_files(self) -> None:
        """Make the files agree with the DB (design B1 rule 5). Write-capable
        handles only, outside any transaction, and only when the continuity
        lock is free (a busy lock means a writer is projecting).

        With no version row, an existing continuity file is adopted as version
        1 (``source='adopted_file'``). Otherwise the files are re-projected by
        :meth:`_project_identity`, which decides a stale projection from a
        foreign edit (kept as ``<name>.diverged-<UTC stamp>``). Then orphan
        tmps whose content is a version (projection debris) are removed; the
        generation-2 orphan scan reports the rest."""
        if (self._read_only or self._defer_commit or self._conn.in_transaction
                or self._no_side_dir or not self._identity_table_present()):
            return
        if self._latest_identity() is None and not self.continuity_path.exists():
            return  # nothing to adopt or project; take no lock (no lock file either)
        with _continuity_lock_nowait(self.continuity_path) as proceed:
            if not proceed:
                return
            if self._latest_identity() is None:
                self._adopt_continuity_file()
                return
            self._project_identity(locked=True)
            known = {row[0] for row in self._conn.execute(
                "SELECT content_hash FROM identity_versions")}
            known_meta = {row[0] for row in self._conn.execute(
                "SELECT meta_json FROM identity_versions WHERE meta_json IS NOT NULL")}
            for tmp in self._find_orphan_tmp_files():
                if tmp.name.endswith(".md.tmp"):
                    try:
                        is_version = hashlib.sha256(tmp.read_bytes()).hexdigest() in known
                    except OSError:
                        continue
                else:
                    is_version = self._read_meta_file_json(tmp) in known_meta
                if is_version:
                    _safe_unlink(tmp)

    def _keep_diverged(self, path: Path) -> Path:
        """A second name for ``path``'s current content (a hard link, or a
        copy where links are refused); the caller then replaces ``path``, so
        the original name is never absent."""
        while True:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            copy = path.with_name(f"{path.name}.diverged-{stamp}")
            try:
                os.link(path, copy)
                return copy
            except FileExistsError:
                continue  # a stamp collision: never overwrite an earlier copy
            except OSError:
                pass
            # Links refused: an exclusive-create copy, so an earlier copy of
            # the same stamp is never overwritten either.
            try:
                fd = os.open(copy, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                continue
            try:
                with os.fdopen(fd, "wb") as out, open(path, "rb") as src:
                    shutil.copyfileobj(src, out)
                    out.flush()
                    os.fsync(out.fileno())
                shutil.copystat(path, copy)
            except BaseException:
                _safe_unlink(copy)
                raise
            return copy

    def _adopt_continuity_file(self) -> None:
        """No version row yet: a continuity file beside the store becomes
        version 1 (with its meta sidecar), under the write lock with the
        emptiness re-checked, and deferred (no version, a warning) while an
        unexpired lease exists. Called by :meth:`_reconcile_identity_files`."""
        try:
            raw = self.continuity_path.read_bytes()
        except FileNotFoundError:
            return
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return
        self._conn.execute("BEGIN IMMEDIATE")
        deferred = False
        try:
            if self._latest_identity() is None and self._lease_live():
                # B3 L3 r1 U2: no commit without the lease's token; the file stays
                # and the next open or reconcile with no live lease adopts it.
                deferred = True
            elif self._latest_identity() is None:
                wrap = self._conn.execute("SELECT MAX(id) FROM wraps").fetchone()[0]
                self._insert_identity_version(
                    text, meta_json=self._read_meta_file_json(self.meta_path),
                    source="adopted_file", wrap_id=wrap,
                )
            self._conn.commit()
        except BaseException:
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass
            raise
        if deferred:
            _warn_after_commit(
                f"anneal-memory: {self.continuity_path} was not adopted as the "
                "identity: an unexpired consolidation lease exists, and adoption "
                "commits no version under it. The file is left as it is; the next "
                "open or reconcile with no live lease adopts it.",
                stacklevel=4,
            )

    def _identity_text(self) -> str | None:
        """The raw identity text (not canonicalised): the latest version, after
        a reconcile on a write-capable handle; the file when there is no row."""
        latest = self._latest_identity()
        if latest is not None:
            if self._identity_files_stale(latest):
                self._reconcile_quietly()
                latest = self._latest_identity()
            if latest is not None:
                return str(latest["text"])
        self._reconcile_quietly()  # adopts a file when no row exists
        latest = self._latest_identity()
        if latest is not None:
            return str(latest["text"])
        try:
            with open(self.continuity_path, encoding="utf-8", newline="") as f:
                return f.read()
        except FileNotFoundError:
            return None
        except OSError:
            if self._no_side_dir:  # no private directory: no continuity file can exist
                return None
            raise

    def _reconcile_quietly(self) -> None:
        """:meth:`_reconcile_identity_files` for a read path: a failure (a full
        disk, a lock-busy DB) warns and leaves the DB's answer standing."""
        try:
            self._reconcile_identity_files()
        except (OSError, StoreError, sqlite3.Error) as exc:
            _warn_after_commit(
                f"anneal-memory: the continuity files could not be brought in line "
                f"with the store ({type(exc).__name__}: {exc}); the identity read "
                "from the database is unaffected, and the next open retries.",
                stacklevel=4,
            )

    def _identity_files_stale(self, latest: sqlite3.Row) -> bool:
        """Whether either projection (the continuity file or the meta sidecar)
        differs from ``latest``, so a failed meta projection is retried even
        when the continuity file is current."""
        meta_json = self._projectable_meta(latest)
        if (meta_json is not None
                and self._read_meta_file_json(self.meta_path) != meta_json):
            return True
        try:
            raw = self.continuity_path.read_bytes()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return hashlib.sha256(raw).hexdigest() != latest["content_hash"]

    def load_continuity(self) -> str | None:
        """Load the current continuity file.

        Returns:
            The continuity text, or None if no continuity file exists.

        The text is returned verbatim as stored (4.0: no canonicalisation).

        Generation 3: the text is the latest ``identity_versions`` row's. On a
        write-capable handle a continuity file that differs from it is
        reconciled first (:meth:`_reconcile_identity_files`), so the file is
        re-projected; with no row the file is read (and adopted when this
        handle can write).
        """
        with self._db_boundary("load_continuity"):
            text = self._identity_text()
        if text is None:
            return None
        return text

    def save_continuity(self, text: str, *, lease_token: str | None = None) -> str:
        """Low-level continuity file write. **Bypasses the save checks** (a wrap's
        size limit among them).

        This method records the continuity text as a ``raw_save`` identity
        version (generation 3), projects the sidecar file from it with an
        atomic fsync-and-rename and logs a ``continuity_saved`` audit
        event. It does **not** check the text, does **not** update wrap
        metadata, and does **not** record a wrap in the wraps table.

        For agent-driven session wraps — the normal case — call
        :func:`anneal_memory.validated_save_continuity(store, text)`
        instead. That runs the wrap's pipeline (the gate, the save, the
        metadata, the wrap row). Using this raw method for session wraps
        silently degrades the memory system to a flat file write.

        Legitimate uses of this method:

        - Internal orchestration by ``validated_save_continuity``
          (that is the one place it is safe to call directly — the
          surrounding pipeline has already validated and will
          continue after this write).
        - Test fixtures that seed a continuity file in a known state
          without exercising the pipeline.
        - Advanced library users explicitly managing their own
          wrap lifecycle and replicating the full pipeline by hand.

        If you are not one of those three cases, you want
        :func:`validated_save_continuity`.

        Args:
            text: The continuity text.
            lease_token: The consolidation lease's fencing token (generation
                3, :meth:`lease_acquire`). Required while an unexpired lease
                exists; ``None`` on a store with no live lease, as before.

        Returns:
            The path where the file was saved.

        Raises:
            LeaseFencedError: an unexpired lease exists and ``lease_token`` is
                not its token (``reason="lease_held"`` when none was given), or
                a token was given and no live lease is its. Nothing is saved.
            StoreError: ``.operation == "save_continuity"`` when called
                inside a batch or an open transaction, or while this thread
                holds :meth:`continuity_lock`, or when the database write fails
                (``StoreDatabaseError``). Nothing is saved.
            Exception: Non-database failures before the write (e.g. an
                exotic ``UnicodeEncodeError`` from malformed agent text)
                propagate bare; nothing is saved.

        Warns:
            UserWarning: if the file could not be projected after the
                version committed (disk full, permission denied). The save
                SUCCEEDED; the next open or ``load_continuity`` re-projects.
            UserWarning: if the audit event could not be written. The
                operation still SUCCEEDED — the audit trail is missing
                this event. Also counted on ``status().audit_write_failures``
                and logged; see :meth:`_audit_log_after_commit`.
        """
        path = self.continuity_path
        if _continuity_lock_held(path):
            # Its projection takes the lock after the commit, where a failure only
            # warns: refused before anything is written instead.
            raise StoreError(
                "save_continuity cannot run while this thread holds the continuity "
                "lock (it takes the lock itself); call it outside "
                "`with store.continuity_lock():`. Nothing was saved.",
                operation="save_continuity", path=str(path))
        # Generation 3: the text is a ``raw_save`` version row (carrying the
        # latest meta forward), committed in its own transaction; the file is
        # then projected from it. A projection failure warns instead of
        # raising: the save has committed, and the next open re-projects.
        # The ``continuity_saved`` event is an ``audit_outbox`` row in the
        # version's transaction, so a kill after the commit cannot lose the
        # record of a committed identity version; it is flushed after the
        # projection.
        payload = {
            "chars": len(text),
            "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        boxed = self._commit_identity_version(
            text, meta_json=None, source="raw_save", operation="save_continuity",
            audit_event=("continuity_saved", payload, "save_continuity",
                         "the continuity file"), lease_token=lease_token)
        self._project_after_commit("the continuity save")
        if boxed:
            self._flush_audit_outbox()
        else:
            # ⛔ POST-COMMIT: the version row has ALREADY committed. A bare emit
            # raised a raw OSError with the continuity on disk (measured
            # 2026-09-04) — a caller whose error path retries or falls back
            # then writes over correct state.
            self._audit_log_after_commit(
                "continuity_saved", payload, method="save_continuity",
                committed="the continuity file", batch_aware=False)

        return str(path)

    def load_meta(self) -> dict:
        """Load continuity metadata from the JSON sidecar.

        A missing sidecar, or one whose content is not a JSON object (invalid
        JSON, valid JSON of another type, bytes that are not UTF-8), reads as the
        defaults. A sidecar that exists but cannot be read is not absent.

        Raises:
            StoreError: ``.operation == "load_meta"`` when the sidecar exists but
                cannot be read (``OSError`` other than not-found), so a write path
                never proceeds over a file it could not see. Only while the store
                has no identity version: from the first one the meta is read from
                the database and the sidecar is a projection.
            StoreError: ``.operation == "load_meta"`` when the sidecar's
                ``format_version`` is an integer greater than
                ``_META_FORMAT_VERSION``: it was written by a newer
                anneal-memory. Never defaulted and never rewritten; the wrap
                that would have saved it back is refused with nothing written
                (gen 2 sidecar rule, 1014+17 S2 RUN: this release's wrap read a
                ``format_version`` 99 sidecar as its own and wrote it back).
        """
        defaults = {"sessions_produced": 0, "citations_seen": False,
                    "format_version": _META_FORMAT_VERSION}
        # Generation 3: the latest version row's ``meta_json`` is the meta; the
        # sidecar is its projection and is read only when no row exists.
        with self._db_boundary("load_meta"):
            latest = self._latest_identity()
            # A write-capable handle outside a transaction (a batch holds one
            # from its start) repairs a stale projection, as load_continuity does.
            if (latest is not None and not self._read_only
                    and not self._conn.in_transaction
                    and self._identity_files_stale(latest)):
                self._reconcile_quietly()
                latest = self._latest_identity()
        if latest is not None:
            try:
                data = json.loads(latest["meta_json"]) if latest["meta_json"] else None
            except (ValueError, RecursionError):
                data = None
            if not isinstance(data, dict):
                return defaults
            self._refuse_newer_meta(data)
            return {**defaults, **data}
        try:
            raw = self.meta_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return defaults
        except UnicodeDecodeError:
            return defaults
        except OSError as exc:
            if self._no_side_dir:
                # No private directory: no meta file can exist, newer or not.
                return defaults
            # Present but unreadable (permissions, I/O error): not "absent". Reading
            # it as the defaults would let the wrap's save rename over a file this
            # process could not see (counters reset; a newer meta's fields lost).
            raise StoreError(
                f"Cannot read {self.meta_path}: {exc}; refusing to treat an "
                "unreadable meta as empty, so the next wrap does not overwrite it.",
                operation="load_meta",
                path=str(self.meta_path),
            ) from exc
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):  # bad JSON, the int digit limit, deep nesting
            return defaults
        if not isinstance(data, dict):
            return defaults
        self._refuse_newer_meta(data)
        return {**defaults, **data}

    def _refuse_newer_meta(self, data: dict) -> None:
        found = data.get("format_version")
        if (isinstance(found, int) and not isinstance(found, bool)
                and found > _META_FORMAT_VERSION):
            raise _NewerSidecarError(
                f"{self.meta_path} was written by a newer anneal-memory "
                f"(continuity meta format_version {found} > {_META_FORMAT_VERSION}); "
                "refusing to read it so fields this version does not understand "
                "are not misread or dropped on the next wrap. Upgrade anneal-memory.",
                operation="load_meta",
                path=str(self.meta_path),
            )

    def save_meta(self, meta: dict, *, lease_token: str | None = None) -> str:
        """Save continuity metadata. Atomic write.

        Generation 3: once the store has an identity version, the meta is a
        new ``raw_save`` version row carrying the latest text, and the sidecar
        is projected from it (a projection failure warns; the save has
        committed). With no version yet the sidecar is written directly, under
        the same locks, so a first identity commit racing it carries it.

        ``lease_token``: the consolidation lease's fencing token, required on a
        generation-3 store while an unexpired lease exists (as
        :meth:`save_continuity`).

        Raises:
            LeaseFencedError: as :meth:`save_continuity`. Nothing is saved.
            StoreError: On file-I/O failure of the atomic write.
                Stale temp file is cleaned up before raising.
                ``.operation == "save_meta"``, ``.path == str(meta_path)``.
            StoreError: ``.operation == "save_meta"`` when called inside a
                batch or an open transaction on a generation-3 store.
            Exception: Non-``OSError`` failures (``TypeError`` from a
                non-JSON-serializable ``meta`` value, etc.) propagate
                bare. Stale temp file is still cleaned up via the
                finally block — the atomic-write invariant holds
                regardless of exception class.
        """
        path = self.meta_path
        meta_json = self._meta_json(meta)
        with self._db_boundary("save_meta"):
            gen3 = self._identity_table_present()
        if not gen3:
            # No identity table: a generation-2 store this handle cannot
            # migrate (read-only), whose sidecar is still the meta.
            self._write_meta_sidecar(meta)
            return str(path)
        self._commit_meta(meta, meta_json, lease_token)
        return str(path)

    def _commit_meta(self, meta: dict, meta_json: str, lease_token: str | None) -> None:
        """:meth:`save_meta` on a generation-3 store. The row check and the
        write are one critical section (L3 r1 codex HIGH), under the
        continuity lock and then the write lock (the order the identity writers
        take them), so a first identity commit from another writer cannot
        land between them and leave this meta in a sidecar the DB overrides.
        With a row it adds a version carrying the latest text; with none it
        writes the sidecar inside the transaction.

        Known edges: the continuity lock is held while ``BEGIN IMMEDIATE``
        waits its busy timeout (the lock order every user takes; no
        deadlock). A read-only handle on a store with the identity table and
        no row fails at ``BEGIN IMMEDIATE`` (it used to write the sidecar).
        A sidecar written with no row is not a version, so the first wrap
        keeps it as a meta ``.diverged`` copy and warns: noise, no loss."""
        path = self.meta_path
        if not self._closed and self._conn.in_transaction:
            raise StoreError(
                "save_meta cannot run inside a batch or an open transaction",
                operation="save_meta", path=str(path))
        with continuity_lock(self.continuity_path):
            with self._db_boundary("save_meta"):
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    latest = self._latest_identity()
                    if latest is not None:
                        text = str(latest["text"])
                        # The same text under a new version number: what the
                        # last wrap knew about it still holds.
                        head = f"{self._latest_identity_version()}:" + hashlib.sha256(
                            text.encode("utf-8")).hexdigest()
                        agent_only = self._get_metadata("wrap_agent_only_head") == head
                        version = self._insert_identity_version(
                            text, meta_json=meta_json, source="raw_save",
                            lease_token=lease_token)
                        if agent_only:
                            self._remember_wrap_inputs(
                                version, head.partition(":")[2], agent_only=True)
                    else:
                        # The sidecar becomes the first version's meta: gated too.
                        self._lease_gate("save_meta", lease_token, None)
                        # No row yet: the sidecar is the meta. Written while
                        # this transaction holds the write lock, so the first
                        # identity commit reads it.
                        self._write_meta_sidecar(meta)
                    self._conn.commit()
                except BaseException:
                    self._rollback_quietly()
                    raise
            if latest is not None:
                self._project_after_commit("the meta save", locked=True)

    def _write_meta_sidecar(self, meta: dict) -> None:
        """The meta sidecar by tmp + rename (``save_meta`` with no identity
        row). Raises ``StoreError`` (``operation="save_meta"``) on a file-I/O
        failure, the tmp removed."""
        path = self.meta_path
        # 10.5c.5: delegate the tmp-write to the shared primitive.
        # Re-wrap primitive StoreErrors with the public-API operation
        # name so the pre-10.5c.5 contract holds.
        try:
            tmp_path = self._prepare_meta_write(meta)
        except StoreError as exc:
            raise StoreError(
                str(exc).replace("tmp sidecar", "sidecar"),
                operation="save_meta",
                path=str(path),
            ) from exc.__cause__
        succeeded = False
        try:
            tmp_path.replace(path)
            succeeded = True
        except OSError as exc:
            raise StoreError(
                f"Failed to rename meta tmp to {path}: {exc}",
                operation="save_meta",
                path=str(path),
            ) from exc
        finally:
            if not succeeded:
                _safe_unlink(tmp_path)

    # -- Properties --

    @property
    def path(self) -> Path:
        """Path to the SQLite database, as it was given."""
        return self._given_path

    @property
    def project_name(self) -> str:
        """Project name for continuity file headers."""
        return self._project_name

    @property
    def store_id(self) -> str | None:
        """This store's identity (``uuid4().hex``), or ``None`` when it has none
        yet: it is minted on a write-capable open, so a store only ever opened
        read-only since the upgrade has none. Raises :class:`StoreDatabaseError`
        when the metadata cannot be read (for example a database that is not an
        anneal store)."""
        with self._db_boundary("store_id"):
            row = self._conn.execute(
                "SELECT value FROM metadata WHERE key = 'store_id'"
            ).fetchone()
        value = row["value"] if row else None
        return value if isinstance(value, str) and value else None

    # -- Idempotency keys and the consolidation lease (generation 3, design B3) --

    def _idempotency_lookup(
        self, key: str, request_hash: str,
    ) -> tuple[Literal["absent", "match", "conflict"], str | None]:
        """THE idempotency decision: is ``key`` committed, and for this request?

        ``("absent", None)``, ``("match", result_json)`` when the stored hash is
        ``request_hash``, else ``("conflict", None)``. Never raises a refusal, so
        it can run inside a batch whose refusals must come after the block.
        A row is never updated in its hash nor deleted, so a ``match`` or
        ``conflict`` read outside a transaction is final; only ``absent`` must be
        re-read inside the effect's write transaction, which every caller does."""
        row = self._conn.execute(
            "SELECT request_hash, result_json FROM idempotency_keys "
            "WHERE principal_scope = ? AND key = ?",
            (_IDEMPOTENCY_SCOPE, key),
        ).fetchone()
        if row is None:
            return "absent", None
        if row["request_hash"] == request_hash:
            return "match", row["result_json"]
        return "conflict", None

    def _idempotency_replay(
        self, key: str, request_hash: str, operation: StoreOperation,
    ) -> tuple[bool, str | None]:
        """The early check an entry point runs before doing any work:
        ``(True, result_json)`` for a committed same request, ``(False, None)``
        when the key is unused, :class:`IdempotencyConflictError` for a
        different request. Final in both positive answers (see
        :meth:`_idempotency_lookup`); an unused key is re-checked inside the
        effect's transaction."""
        with self._db_boundary(operation):
            status, result_json = self._idempotency_lookup(key, request_hash)
        if status == "conflict":
            self._idempotency_conflict(key, operation)
        return status == "match", result_json

    def _wrap_started_idempotency(self, idempotency: tuple[str, str, str]) -> None:
        """:meth:`wrap_started`'s key decision: ``_IdempotentReplay`` for a
        committed same request, :class:`IdempotencyConflictError` for another,
        else return (the key is unused)."""
        status, stored = self._idempotency_lookup(idempotency[0], idempotency[1])
        if status == "match":
            raise _IdempotentReplay(stored)
        if status == "conflict":
            self._idempotency_conflict(idempotency[0], "wrap_started")

    def _idempotency_conflict(self, key: str, operation: StoreOperation) -> NoReturn:
        raise IdempotencyConflictError(
            f"idempotency_key {key!r} was already used for a different request "
            "(another operation, store or argument). Nothing was written; the "
            "first request's effect stands. Use a new key for a new request.",
            operation=operation, path=str(self._path),
        )

    def _idempotency_insert(
        self, key: str, operation: StoreOperation, request_hash: str,
        result_json: str | None,
    ) -> None:
        """Insert the key row. Caller-owned transaction: the effect's own, so the
        key commits or rolls back with it. Known edge: a key is bound only by a
        successful effect; a refused request stores no row (unlike Stripe, which
        stores the 4xx), so a refused key can be retried with another request."""
        self._conn.execute(
            "INSERT INTO idempotency_keys "
            "(principal_scope, key, operation, request_hash, result_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (_IDEMPOTENCY_SCOPE, key, operation, request_hash, result_json, _now_utc()),
        )

    @staticmethod
    def _row_fingerprint(row: sqlite3.Row) -> str:
        """sha256 over an episode row's identity fields (id, timestamp, type,
        source, content hash). A hash, never content, so a record key row
        holding it keeps erasure. Trust is left out: ``set_trust`` changes it
        after a record legitimately, and the request hash already binds the
        trust the request asked for (B3 L3 r2 V2)."""
        return hashlib.sha256(json.dumps([
            row["id"], row["timestamp"], row["type"], row["source"],
            hashlib.sha256(row["content"].encode("utf-8")).hexdigest(),
        ]).encode("utf-8")).hexdigest()

    def _record_key_result(self, episode_id: str) -> str:
        """A record key row's result: the episode id and its fingerprint, read
        in the caller's transaction (B3 L3 r1 U3)."""
        row = self._conn.execute(
            "SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
        return json.dumps({"episode_id": episode_id,
                           "fingerprint": None if row is None else self._row_fingerprint(row)})

    def _record_replay(self, key: str, result_json: str | None) -> Episode:
        """The episode a committed keyed ``record`` made, returned only while the
        row under its id is that same episode (its fingerprint matches). Ids
        derive from content and timestamp, so a deleted episode recreated with
        another type or source reuses the id; that, or a deletion, raises
        :class:`IdempotencyConflictError` (``effect_erased``). One read gives
        both the fingerprint and the returned episode, so a delete and
        recreate between two reads cannot replay the replacement (B3 L3 r2 V1)."""
        stored = json.loads(result_json or "{}")
        episode_id = stored.get("episode_id") if isinstance(stored, dict) else None
        episode: Episode | None = None
        if isinstance(episode_id, str):
            with self._db_boundary("record"):
                row = self._conn.execute(
                    "SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
            if row is not None and self._row_fingerprint(row) == stored.get("fingerprint"):
                episode = self._row_to_episode(row)
        if episode is None:
            raise IdempotencyConflictError(
                f"idempotency_key {key!r} recorded episode {episode_id!r}, which has "
                "since been deleted or replaced by another episode under the same id. "
                "Nothing was recorded.",
                operation="record", path=str(self._path), reason="effect_erased")
        return episode

    @staticmethod
    def _lease_args(token: object, ttl_seconds: object | None, *, name: str) -> None:
        if not isinstance(token, str) or not token:
            raise ValueError(f"{name} must be a non-empty str")
        if ttl_seconds is not None and (
            isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float))
            or not (0 < ttl_seconds < 10**9)
        ):
            raise ValueError("ttl_seconds must be a positive number of seconds")

    def _lease_refuse_in_transaction(self, operation: StoreOperation) -> None:
        if not self._closed and self._conn.in_transaction:
            raise StoreError(
                f"{operation} cannot run inside a batch or an open transaction",
                operation=operation, path=str(self._path))

    @staticmethod
    def _lease_token_hash(token: str) -> str:
        return _lease_token_digest(token)

    def _lease_row(self) -> dict[str, Any] | None:
        return _conn_lease_row(self._conn)

    @staticmethod
    def _lease_fenced(row: Any, reason: LeaseFenceReason, what: str) -> LeaseFencedError:
        return _lease_fenced_error(row, reason, what)

    def lease_acquire(self, holder: str, ttl_seconds: float) -> LeaseGrant:
        """Take the consolidation lease for ``ttl_seconds``; returns its
        :class:`LeaseGrant`, whose ``token`` the holder presents on every write.

        Succeeds only when no unexpired lease exists; the same holder name
        re-acquiring inside its TTL is refused like any other (a live lease is
        extended with :meth:`lease_renew` and its token). Every acquire mints a
        fresh token and moves the epoch, so a wrap prepared under an earlier
        tenure is fenced at its save. ``holder`` is a human-readable name, never
        checked. Raises :class:`LeaseFencedError` (``held_by_other``) while a
        lease is unexpired. The service lease sits beside the baton and changes
        nothing about it; a store that never acquires one behaves as before.

        Known edges: expiry is this writer's wall clock at commit, compared as
        fixed-width UTC strings, so a multi-host service must judge expiry by the
        DB host's clock. A holder that re-acquires after its own lease expired
        fences its own open wrap: it cancels and re-prepares."""
        self._lease_args(holder, ttl_seconds, name="lease holder")
        self._lease_refuse_in_transaction("lease_acquire")
        blocked: LeaseFencedError | None = None
        grant: LeaseGrant | None = None
        with self._db_boundary("lease_acquire"):
            self._conn.execute("BEGIN IMMEDIATE")
            now = datetime.now(timezone.utc)
            now_s = now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            expires = (now + timedelta(seconds=ttl_seconds)).strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ")
            row = self._lease_row()
            if row is not None and row["expires_at"] > now_s:
                blocked = self._lease_fenced(
                    row, "held_by_other", f"lease_acquire({holder!r})")
            else:
                token = secrets.token_hex(16)
                epoch = (0 if row is None else int(row["epoch"])) + 1
                self._conn.execute(
                    "INSERT OR REPLACE INTO consolidation_lease "
                    "(id, holder, epoch, token_hash, expires_at) VALUES (1, ?, ?, ?, ?)",
                    (holder, epoch, self._lease_token_hash(token), expires))
                grant = LeaseGrant(holder=holder, epoch=epoch, token=token,
                                   expires_at=expires)
            self._conn.commit()
        if blocked is not None:
            raise blocked
        assert grant is not None
        return grant

    def lease_renew(self, lease_token: str, ttl_seconds: float) -> LeaseGrant:
        """Extend the unexpired lease ``lease_token`` names to ``ttl_seconds`` from
        now; returns its grant (same token, same epoch). Raises
        :class:`LeaseFencedError` when the token is not the live lease's: an
        expired lease is taken again with :meth:`lease_acquire` (a new token, a
        new epoch)."""
        self._lease_args(lease_token, ttl_seconds, name="lease_token")
        self._lease_refuse_in_transaction("lease_renew")
        refused: LeaseFencedError | None = None
        grant: LeaseGrant | None = None
        with self._db_boundary("lease_renew"):
            self._conn.execute("BEGIN IMMEDIATE")
            now = datetime.now(timezone.utc)
            expires = (now + timedelta(seconds=ttl_seconds)).strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ")
            try:
                self._lease_gate("lease_renew", lease_token, None)
            except LeaseFencedError as exc:
                refused = exc
            else:
                self._conn.execute(
                    "UPDATE consolidation_lease SET expires_at = ? WHERE id = 1",
                    (expires,))
                row = self._lease_row()
                assert row is not None  # the gate passed: the live lease is this token's
                grant = LeaseGrant(holder=row["holder"], epoch=int(row["epoch"]),
                                   token=lease_token, expires_at=expires)
            self._conn.commit()
        if refused is not None:
            raise refused
        assert grant is not None
        return grant

    def lease_release(self, lease_token: str) -> bool:
        """End the lease ``lease_token`` names, now. Returns ``False`` (writing
        nothing) when the token is not the live lease's. A release moves the
        epoch and leaves the lease never-unexpired (``expires_at`` empty), so
        epochs never repeat and a released token never passes again, whatever
        the clock does (a backward step included)."""
        self._lease_args(lease_token, None, name="lease_token")
        self._lease_refuse_in_transaction("lease_release")
        with self._db_boundary("lease_release"):
            self._conn.execute("BEGIN IMMEDIATE")
            released = self._conn.execute(
                "UPDATE consolidation_lease SET expires_at = '', epoch = epoch + 1 "
                "WHERE id = 1 AND token_hash = ? AND expires_at > ?",
                (self._lease_token_hash(lease_token), _now_utc()),
            ).rowcount == 1
            self._conn.commit()
        return released

    def _lease_gate(
        self, what: str, lease_token: str | None, prepared: dict[str, Any] | None,
    ) -> None:
        """The module-level :func:`_lease_gate` on this handle's connection:
        the one predicate every identity commit shares (integration L3 I1)."""
        _lease_gate(self._conn, what, lease_token, prepared)

    def _latest_identity_version(self) -> int | None:
        """The latest ``identity_versions`` version, or ``None`` when there is
        none or the table is absent (a generation-2 handle)."""
        return _conn_latest_identity_version(self._conn)

    def _lease_live(self) -> bool:
        """Whether an unexpired consolidation lease exists (``False`` on a
        generation-2 handle, which has no lease table)."""
        return _conn_lease_live(self._conn)

    def _lease_prepare(self, lease_token: str) -> dict[str, Any]:
        """What a wrap prepared under ``lease_token`` records (read by
        :meth:`wrap_started` inside its write transaction): the token's hash,
        the live lease's epoch and the latest identity version. Raises
        :class:`LeaseFencedError` when the token is not the live lease's."""
        self._lease_gate("prepare_wrap", lease_token, None)
        row = self._lease_row()
        assert row is not None  # the gate passed: the live lease is this token's
        return {"token_hash": row["token_hash"], "epoch": int(row["epoch"]),
                "holder": row["holder"], "identity_version": row["latest_version"]}

    def _wrap_lease_prepared(self) -> dict[str, Any] | None:
        """The record the wrap in progress was prepared under (its identity
        version, and the lease's token hash, epoch and holder when it was
        prepared under one), or ``None`` when no wrap is in progress or the
        value is empty (a generation-2 handle's wrap, or one a binary before
        this record opened). Any other
        value that is not a record bound to the current wrap token raises
        :class:`LeaseFencedError` (``token_mismatch``): an unreadable fence fails
        closed, never as "unleased" (B3 L3 r1 U8)."""
        raw = self._get_metadata("wrap_lease")
        token = self._get_metadata("wrap_token")
        if not raw or not token:
            return None
        try:
            fence = json.loads(raw)
        except ValueError:
            fence = None
        if not isinstance(fence, dict) or fence.get("token") != token:
            raise self._lease_fenced(
                self._lease_row(), "token_mismatch", "the wrap's lease record")
        return fence

    def wrap_lease_fence(self) -> dict[str, Any] | None:
        """The lease fence the wrap in progress was prepared under
        (``{"holder", "epoch", "identity_version"}``), or ``None`` when no wrap
        is in progress or it was prepared without ``lease_token``."""
        with self._db_boundary("load_wrap_snapshot"):
            fence = self._wrap_lease_prepared()
        if fence is None or fence.get("token_hash") is None:
            return None
        return {k: fence.get(k) for k in ("holder", "epoch", "identity_version")}

    # -- Internal helpers --

    def _count_episodes_since_wrap(self) -> int:
        """Count episodes since last wrap without loading them into memory."""
        last_wrap = self._conn.execute(
            "SELECT id FROM wraps ORDER BY id DESC LIMIT 1"
        ).fetchone()

        if last_wrap:
            row = self._conn.execute(
                """SELECT COUNT(*) FROM episodes
                   WHERE CAST(session_id AS INTEGER) > ? OR session_id IS NULL""",
                (last_wrap["id"],),
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()

        return row[0]

    def _last_wrap_id(self) -> int:
        """The newest wraps row id, 0 before the first wrap."""
        row = self._conn.execute("SELECT MAX(id) AS id FROM wraps").fetchone()
        return int(row["id"]) if row["id"] is not None else 0

    def count_episodes_since_wrap(self) -> int:
        """How many episodes are in the open compression window."""
        with self._db_boundary("count_episodes_since_wrap"), self._read_snapshot():
            return self._count_episodes_since_wrap()

    def last_wrap_id(self) -> int:
        """Public read of :meth:`_last_wrap_id`, for ``wrap_started``'s
        ``expect_last_wrap_id`` (read it BEFORE the window)."""
        with self._db_boundary("last_wrap_id"):
            return self._last_wrap_id()

    def _current_session_id(self) -> str | None:
        """Get current session ID (last wrap ID + 1, or None if no wraps).

        SESSION ID LIFECYCLE (cross-reference — these 4 methods form a state machine):
        1. _current_session_id(): Returns str(last_wrap_id + 1) or None before first wrap.
           Called during record() to assign session_id at episode creation time.
        2. wrap_completed(): UPDATEs episodes with session_id IS NULL to str(wrap_id)
           (pre-first-wrap episodes have NULL). With a frozen snapshot it also moves
           every episode stamped with the closing session but absent from the
           snapshot to the next session (spore-1233), so none is left behind.
        3. episodes_since_wrap(): Uses CAST(session_id AS INTEGER) > last_wrap_id.
           Finds episodes belonging to the current (unwrapped) session.
        4. _count_episodes_since_wrap(): Same query as #3 but SELECT COUNT(*).
           Must stay in sync with #3.
        5. revert_wrap(): deletes the newest wraps row, so #1 falls back to the
           row before it plus 1 and every episode stamped above that row's id is
           in the window again; no episode is restamped. The deleted id is never
           reissued (AUTOINCREMENT), so a later wrap's id can be more than
           last + 1.
        """
        last_wrap = self._conn.execute(
            "SELECT id FROM wraps ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if last_wrap:
            return str(last_wrap["id"] + 1)
        return None

    def _get_metadata(self, key: str) -> str:
        """Get a metadata value."""
        row = self._conn.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else ""

    # NOTE: ``_set_metadata`` was removed in 10.5c.4. The rationale
    # and forward-looking rule live in the Store class docstring
    # ("Wrap-lifecycle invariants"). Do not reintroduce a single-key
    # helper inside wrap_started/wrap_cancelled/wrap_completed.

    def _enable_wal_with_retry(self) -> None:
        """``PRAGMA journal_mode=WAL``, retried while a peer holds the file.

        SQLite returns BUSY on the journal-mode switch WITHOUT calling the
        busy handler, so ``busy_timeout`` never applies to it: with four
        processes opening a brand-new store at once, one failed
        ``schema_init`` "database is locked" at t=0.00s in roughly 1 run in
        10 (measured 2026-10-08: 3/20, 2/30, 6/40). Retry only that
        statement, with short growing sleeps, for up to the connection's own
        ``busy_timeout`` (read, never hard-coded), with one last attempt at
        the deadline, then re-raise. The budget is for THIS statement; the
        schema init after it has its own ``busy_timeout``.

        A switch that succeeds but reports a mode other than ``wal`` (SQLite
        returns the old mode when WAL cannot be enabled, e.g. a VFS without
        shared memory) is refused: the store's concurrency assumes WAL
        (L3 r1, codex MED; it was accepted silently before). A database with
        no file (in-memory or temp) is accepted in whatever mode it reports.
        """
        budget = self._conn.execute("PRAGMA busy_timeout").fetchone()[0] / 1000.0
        deadline = time.monotonic() + budget
        delay = 0.005
        while True:
            try:
                rows = self._conn.execute("PRAGMA journal_mode=WAL").fetchall()
                break
            except sqlite3.OperationalError as exc:
                contended = _sqlite_error_is_contention(exc)
                remaining = deadline - time.monotonic()
                if not contended or remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.1)
        mode = str(rows[0][0]).lower() if rows else ""
        # A database with NO file (``:memory:``, a shared-cache memory URI, the
        # private temp db of ``""``) has no peer to be concurrent with and can
        # never be WAL (L3 r2: ``Store(":memory:")`` broke). Measured 1008+11:
        # all three list main's filename as ``""``. Decided by the FILE, never by
        # the mode word: a disk database already in MEMORY journal mode also
        # reports ``memory`` when WAL is refused (L3 r3, codex MED).
        main_file = next(
            (r[2] for r in self._conn.execute("PRAGMA database_list").fetchall()
             if r[1] == "main"), None)  # no main row: unknown, so refused (r4 LOW)
        if mode != "wal" and main_file != "":
            raise sqlite3.OperationalError(
                f"journal_mode=WAL was not enabled (SQLite reports {mode!r}); "
                "anneal-memory needs WAL, which this filesystem or VFS refused"
            )

    def _refuse_a_newer_schema(self) -> None:
        """Refuse a store written by a NEWER anneal, the way the sidecars do.

        ⛔ THE ASYMMETRY THIS CLOSES (spore-747). The sidecar stores
        (``spores.py`` among them) hard-refuse a newer ``schema_version`` — verbatim,
        *"refusing to read it so fields this version doesn't understand aren't
        silently dropped"*. The SQLite store wrote ``format_version`` into
        metadata and **never read it back**, so the two halves of one store
        failed in OPPOSITE directions under version skew: the sidecars failed
        CLOSED and loud, the SQLite half degraded SILENTLY. That asymmetry is
        what made two processes on different anneal versions a correctness hazard rather than a
        reporting gap.

        ⚠ RUNS BEFORE ``_init_schema`` ON PURPOSE. Schema init applies
        migrations and ``INSERT OR IGNORE``s defaults; doing that to a store
        we are about to declare unreadable would mutate the very database
        whose format we do not understand.

        Deliberately narrow — it refuses ONLY on a value that parses as an
        integer and is strictly greater:
        · key ABSENT → a pre-versioning store, or a fresh database. Not an
          error; ``_init_schema`` will stamp the current version.
        · value UNPARSEABLE → left alone. The sidecars refuse here, but a
          sidecar is a cache and this is the user's memory; locking someone
          out of every episode they own over a garbled metadata string is a
          worse outcome than proceeding, and the audit trail is a separate
          integrity surface.
        · value GREATER → refuse.
        """
        try:
            row = self._conn.execute(
                "SELECT value FROM metadata WHERE key = 'format_version'"
            ).fetchone()
        except sqlite3.Error as exc:
            # ⛔ ONLY A GENUINELY ABSENT TABLE MEANS "BRAND-NEW DATABASE".
            # This used to swallow every sqlite error as "no metadata table
            # yet", which is the reassuring reading of an ambiguous signal: a
            # NEWER schema that keeps ``metadata`` but renames its ``value``
            # column raises here too, and we would then have run old DDL
            # against it (codex L3, 2026-09-04). Anything other than a missing
            # table fails CLOSED — the whole point of this guard is that we do
            # not understand the database, and an unreadable version is a
            # stronger reason to stop than a high one.
            if "no such table" in str(exc).lower():
                return
            raise StoreError(
                f"{self._path}: cannot read format_version to check schema "
                f"compatibility ({exc!r}); refusing to open rather than run "
                f"this version's migrations against a database whose layout "
                f"is unknown.",
                operation="schema_init",
                path=str(self._path),
            ) from exc
        if row is None:
            return
        found = _parse_format_version(row["value"])
        if found is None:
            return
        if found > _SCHEMA_VERSION:
            raise StoreError(
                f"{self._path} was written by a newer anneal-memory schema "
                f"(format_version {found} > {_SCHEMA_VERSION}); refusing to open "
                f"it so fields this version does not understand aren't silently "
                f"dropped on the next write. Upgrade anneal-memory, or point "
                f"this process at a store written by a matching version. "
                f"(If one install wires two different anneal versions at one "
                f"store, that is the actual defect — check which interpreter "
                f"each entry point resolves.)",
                operation="schema_init",
                path=str(self._path),
            )

    def _read_content_salt(self) -> bytes:
        """The store's content-hash salt, as the HMAC key. Called after
        ``_init_schema`` committed, which minted it if absent. The stored text is
        used as the key as it stands (64 hex characters as written), so a value
        edited by hand still keys a hash rather than failing every write."""
        row = self._conn.execute(
            "SELECT value FROM metadata WHERE key = ?", (_CONTENT_SALT_KEY,)
        ).fetchone()
        if row is None or not row["value"]:
            raise StoreError(
                "the store has no content-hash salt after schema init",
                operation="schema_init", path=str(self._path),
            )
        return str(row["value"]).encode("utf-8")

    def _content_hash(self, content: str) -> str:
        """``_content_hash`` keyed by this store's salt (W3 erasure)."""
        if self._content_salt is None:
            # Only a read-only handle has no salt, and every caller is a write
            # (a tombstone, or an audit event after one): the same refusal its
            # write would get, raised inside the caller's ``_db_boundary``.
            raise sqlite3.OperationalError("attempt to write a readonly database")
        return _content_hash(content, self._content_salt)

    def _minted_episode_id(self, content: str, timestamp: str, nonce: int) -> str:
        """The id :meth:`record` gives a new episode: ``_episode_id`` keyed by this
        store's salt, so it is stable within the store and not a guessable
        verifier of the content once the episode is deleted. Under
        :meth:`_import_record` it is the imported id instead, tried once: a
        taken id falls through to a minted one."""
        if self._import_id is not None and nonce == 0:
            # Used once, then gone: a retry mints as usual (its insert raises the
            # real constraint if that is what failed), and a record() nested in
            # an audit callback never reuses it (L3 r1 codex, complement).
            carried, self._import_id = self._import_id, None
            return carried
        if self._content_salt is None:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        return _episode_id(content, timestamp, nonce, self._content_salt)

    def _import_record(
        self, episode_id: Any, *, operator_claim: bool = False, **record_kwargs: Any,
    ) -> Episode:
        """:meth:`record`, keeping the id an export file carries when it has the
        shape of one. An episode id is keyed by its store's salt (W3), so a
        second store cannot re-derive it; the CLI import skips an episode whose
        id already exists, and without the carried id a re-import duplicates
        every episode (L1 1014+22, run). A missing or malformed id is minted
        as :meth:`record` would."""
        self._importing = True
        self._import_operator_claim = operator_claim
        try:
            if not (isinstance(episode_id, str) and _EPISODE_ID_SHAPE.fullmatch(episode_id)):
                return self.record(**record_kwargs)
            stone = self._conn.execute(
                "SELECT timestamp, type, content_hash FROM tombstones WHERE id = ?",
                (episode_id,)).fetchone()
            if stone is not None and not self._tombstone_is_of(stone, record_kwargs):
                # A tombstone of other content holds the id: reusing it would make
                # the tombstone the existence proof of a different episode (L3 r1
                # codex, run). Same episode (a re-import after a delete): kept.
                return self.record(**record_kwargs)
            self._import_id = episode_id
            return self.record(**record_kwargs)
        finally:
            self._import_id = None
            self._importing = False
            self._import_operator_claim = False

    def _tombstone_is_of(self, stone: sqlite3.Row, rec: dict[str, Any]) -> bool:
        """Whether a tombstone records the episode ``rec`` describes: same
        timestamp and type, and a content hash that is this store's keyed one or
        the unsalted sha256 written before the store had a salt."""
        etype = rec.get("episode_type")
        etype = etype.value if isinstance(etype, EpisodeType) else etype
        content = rec.get("content", "")
        # By instant: record stores a file's offset timestamp in UTC, so the
        # tombstone of an imported episode holds a form the file does not.
        when = rec.get("timestamp")
        same_time = stone["timestamp"] == when or (
            _parsed_utc(when) is not None and _parsed_utc(stone["timestamp"]) == _parsed_utc(when))
        return (same_time and stone["type"] == etype
                and stone["content_hash"] in (
                    self._content_hash(content),
                    hashlib.sha256(content.encode("utf-8")).hexdigest()))

    def _run_pending_erasure_vacuum(self) -> None:
        """Run the one-time VACUUM a pre-existing store is owed (see
        ``_ERASURE_VACUUM_KEY``), drop the marker, then clear the WAL.

        ``secure_delete`` overwrites content freed from now on; space freed
        before it was on keeps its bytes until the pages are rebuilt, which is
        what VACUUM does (measured: a deleted value still in the file after a
        secure_delete reopen, gone after VACUUM plus a TRUNCATE checkpoint).
        VACUUM cannot run inside a transaction, so it runs here, after
        ``_init_schema`` committed. A failure (a peer writer past the busy
        timeout, too little disk: VACUUM needs up to twice the store's size free)
        warns and leaves the marker for the next write-capable open; the store
        is fully usable either way."""
        row = self._conn.execute(
            "SELECT value FROM metadata WHERE key = ?", (_ERASURE_VACUUM_KEY,)
        ).fetchone()
        if row is None:
            return
        try:
            self._conn.execute("VACUUM")
            self._conn.execute(
                "DELETE FROM metadata WHERE key = ?", (_ERASURE_VACUUM_KEY,))
            self._conn.commit()
        except sqlite3.Error as exc:
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass
            _warn_after_commit(
                f"anneal-memory: the one-time VACUUM that clears content deleted "
                f"before this release could not run ({exc}); the store works, and "
                f"the next write-capable open retries it.",
                stacklevel=4,
            )
            return
        # The rebuilt pages are in the WAL; any checkpoint writes them over the
        # old bytes, so a clear a reader blocks here is only late, not lost, and
        # the marker can go with the VACUUM (L3 r1 complement: holding it re-ran
        # a full VACUUM at every open while a reader was live).
        self._clear_wal_after_erasure()

    def _clear_wal_after_erasure(self) -> None:
        """Best effort, never raises, never waits: a TRUNCATE checkpoint so the
        WAL frames that still hold erased content are written back (and zeroed
        there by ``secure_delete``) and the WAL file is emptied.

        Measured 10-14: after a delete under ``secure_delete`` the database file
        was clean once checkpointed, but the WAL kept the frames written while
        the content was live for as long as the store stayed open. A reader
        holding a snapshot in another connection blocks a TRUNCATE checkpoint;
        under the store's busy timeout that cost the delete 5.2 s and still
        failed, so the timeout is 0 for this call. When it cannot complete the
        store owes it (``_wal_clear_owed``) and retries at its next erasing
        write and at ``close()``. Inside a ``_batch`` (nothing is committed
        yet) it is owed, and the batch's exit pays it after the commit, before
        replaying the deferred audit events."""
        try:
            if self._defer_commit or self._conn.in_transaction:
                self._wal_clear_owed = True
                return
            budget = self._conn.execute("PRAGMA busy_timeout").fetchone()[0]
            self._conn.execute("PRAGMA busy_timeout=0")
            try:
                busy = self._conn.execute(
                    "PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
            finally:
                try:
                    self._conn.execute(f"PRAGMA busy_timeout={int(budget)}")
                except sqlite3.Error as exc:
                    _LOG.warning("anneal-memory: restoring busy_timeout failed: %s", exc)
        except sqlite3.Error as exc:
            _LOG.info("anneal-memory: WAL clear after erasure failed: %s", exc)
            self._wal_clear_owed = True
            return
        self._wal_clear_owed = bool(busy)

    def _pre_migration_copy_label(self) -> str | None:
        """``"gen<N>"`` (or ``"genunknown"``) when this open must copy the
        store before migrating it, else None. Called under ``_init_schema``'s
        lock, before any DDL.

        ⛔ DECIDED BY STRUCTURE, NOT BY THE MARKER (L3 r1 10-14, complement +
        codex): an existing store whose marker is missing or garbled reads like
        a brand-new database by its marker, and migrated with no copy. A store
        exists when it has an ``episodes`` table; it needs a copy until it
        carries THIS generation's guards, which this transaction installs. So a
        store with a garbled marker (which the stamp never rewrites) is copied
        once, not on every open."""
        if _SCHEMA_VERSION < _FIRST_GUARDED_GENERATION:
            return None
        tables = {
            row[0].lower() for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if "episodes" not in tables:
            return None
        want, have, newer = _generation_guard_state(self._conn, _SCHEMA_VERSION)
        if newer is not None:
            # a newer generation's store: the open refuses; copying it on every
            # refused attempt would only pile up backups (L3 r2 10-14, complement)
            return None
        if all(have.get(name) == sql for name, sql in want.items()):
            return None
        marker: int | None = None
        if "metadata" in tables:
            row = self._conn.execute(
                "SELECT value FROM metadata WHERE key = 'format_version'"
            ).fetchone()
            marker = None if row is None else _parse_format_version(row["value"])
        return f"gen{marker}" if marker is not None else "genunknown"

    def _copy_before_migration(self, label: str) -> None:
        """Back the whole database up beside itself as
        ``<name>.<label>-<UTC time>.bak`` before it migrates. Called under
        ``_init_schema``'s ``BEGIN IMMEDIATE`` before this transaction has
        changed anything, so the copy is the committed store as it stood.
        Built in a private temp file and published under its final name only
        when complete, never over an existing file (L3 r1 10-14, codex: a crash
        mid-copy left a partial file under the name of a finished one). Never
        deleted by anneal. A copy that cannot be made aborts the migration (the
        store stays as it was) and the open raises."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        target = self._path.with_name(f"{self._path.name}.{label}-{stamp}.bak")
        # ⛔ A SECOND CONNECTION READS THE COPY; ``self._conn.backup`` HANGS.
        # MEASURED 2026-10-14: a backup whose source is the connection holding
        # this BEGIN IMMEDIATE never completes (Python retries the locked
        # source forever). A separate reader is not blocked by our RESERVED
        # lock, sees exactly the committed store (this transaction has written
        # nothing yet), and no third writer can commit meanwhile; the copy was
        # whole in both WAL and rollback-journal mode, against a store a real
        # 0.9.43 wrote.
        src: sqlite3.Connection | None = None
        dst: sqlite3.Connection | None = None
        tmp: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                dir=str(self._path.parent), prefix=f".{self._path.name}.copy-",
                suffix=".tmp",
            )
            os.close(fd)
            tmp = Path(tmp_name)
            src = connect(self._path, must_exist=True, timeout=30.0)
            src.execute("PRAGMA query_only=ON")
            dst = connect(tmp)
            src.backup(dst)
            dst.close()
            dst = None
            src.close()
            src = None
            # read-write: Windows fsync of a read-only descriptor is EBADF
            # (CI run 38581159160, the Windows job, 10-14)
            fd = os.open(tmp, os.O_RDWR)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            # No-clobber publish: link() fails if the name exists. A filesystem
            # without hard links falls back to a checked rename.
            try:
                os.link(tmp, target)
            except FileExistsError:
                raise
            except OSError:
                if os.path.lexists(target):
                    raise FileExistsError(errno.EEXIST, "exists", str(target)) from None
                os.rename(tmp, target)
            _fsync_dir(target.parent)
        except (OSError, sqlite3.Error) as exc:
            for c in (dst, src):
                if c is not None:
                    try:
                        c.close()
                    except sqlite3.Error:
                        pass
            raise StoreError(
                f"{self._path}: could not copy the store before migrating it to "
                f"schema generation {_SCHEMA_VERSION} ({exc}); nothing was "
                "migrated. Free space or fix permissions beside the database "
                "and open it again.",
                operation="schema_init", path=str(self._path),
            ) from exc
        finally:
            if tmp is not None:
                # the temp name and any journal SQLite left beside it (after a
                # link, the copy lives on under ``target``)
                for leftover in (tmp, *(Path(f"{tmp}{s}") for s in ("-journal", "-wal", "-shm"))):
                    try:
                        os.unlink(leftover)
                    except OSError:
                        pass

    def _record_prune_failure(self, detail: str) -> None:
        """Count a post-commit auto-prune failure so ``status()`` can see it.

        Called from every catch site that swallows a ``prune()`` exception
        after a wrap has already committed (``wrap_completed`` here and
        ``validated_save_continuity``'s Phase 5 in ``continuity.py``) — both
        paths call ``self.prune()`` / ``store.prune()`` themselves rather than
        through a shared wrapper, so the increment happens at the catch, not
        inside ``prune()``. This exists because the only other channel,
        ``warnings.warn``, is deduplicated per (message, category, lineno) by
        Python's default filter, so repeated failures at the same call site
        stop being delivered after the first. THIS INSTANCE local, unlike
        ``_audit_write_failures`` — no metadata-table flush point, so this
        does not survive a restart or converge across two Store instances
        open on the same database.
        """
        try:
            self._prune_failures += 1
            self._prune_behind = True
            self._prune_last_failure = (
                f"{detail} at "
                f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')}"
            )
        except Exception:
            pass

    def _seed_audit_health(self) -> None:
        """Load the durable degraded-audit counters from ``metadata``.

        This is what makes ``status().audit_write_failures`` mean anything on
        a one-shot process. Best-effort by construction: a store whose health
        row is missing, unreadable or malformed reports zero rather than
        failing to open — refusing to construct a Store because its HEALTH
        record is unreadable would be the tail wagging the dog.
        """
        try:
            raw = self._get_metadata(_AUDIT_FAILURES_KEY)
            self._audit_write_failures = int(raw) if raw else 0
        except Exception:
            self._audit_write_failures = 0
        try:
            self._audit_last_failure = (
                self._get_metadata(_AUDIT_LAST_FAILURE_KEY) or None
            )
        except Exception:
            self._audit_last_failure = None

    def _current_audit_failures(self) -> int:
        """The lifetime count as of NOW, not as of this Store's construction.

        ⛔ ``status()`` used to return the constructor-seeded field, which made
        a LONG-LIVED handle permanently stale: an MCP server or a read-only
        reader opened while the count was zero kept reporting zero however many
        writes another process lost afterwards (codex L3, 2026-09-04). The
        durable value only helped one-shot processes, which is half the point.

        Reads the metadata row fresh and adds this process's unflushed delta,
        so the number is right whether the loss happened here or elsewhere and
        whether or not it has been committed yet. Falls back to the in-memory
        total if the read fails — a health report must not raise.
        """
        pending = self._audit_failures_unpersisted
        try:
            raw = self._get_metadata(_AUDIT_FAILURES_KEY)
            return (int(raw) if raw else 0) + pending
        except Exception:
            return self._audit_write_failures

    def _current_audit_last_failure(self) -> str | None:
        """The last failure as of NOW — see :meth:`_current_audit_failures`.

        ⛔ THE PENDING VALUE DOES NOT AUTOMATICALLY WIN (codex L3 MED,
        2026-09-06). This used to return this process's own unflushed failure
        whenever it had one, on the stated reasoning that it "is strictly newer
        than anything already committed". That premise is false the moment a
        second writer exists: A's flush fails and stays pending, B then
        persists a LATER failure, and A's ``status()`` kept reporting its own
        older string without ever reading the row. The forensic pointer named
        the wrong final loss — the same class the stale-writer guard was
        written for, on the read side instead of the write side.

        Both candidates are now ordered with :meth:`_stored_failure_is_newer`,
        so this shares one comparison with the write path — including its
        mixed-precision rule — rather than growing a second opinion about
        which of two stamps is later.
        """
        pending = (
            self._audit_last_failure if self._audit_failures_unpersisted else None
        )
        try:
            stored = self._get_metadata(_AUDIT_LAST_FAILURE_KEY) or None
        except Exception:
            # Unreadable row: the in-memory value is all there is.
            return self._audit_last_failure
        if pending is None:
            return stored
        if stored is None:
            return pending
        return stored if self._stored_failure_is_newer(pending) else pending

    @staticmethod
    def _failure_stamp(value: str | None) -> tuple[datetime, bool] | None:
        """The trailing ``at <ISO-Z>`` stamp ``_audit_log_after_commit`` writes.

        Returns ``None`` for anything that does not carry one, which every
        caller reads as "not comparable" rather than as "older".

        ⛔ PARSED, NOT SHAPE-CHECKED, AND COMPARED AS A ``datetime`` (codex L3,
        2026-09-06). This used to accept any 20-character string ending in
        ``Z`` with a ``-`` in position 4 and return it for a STRING compare.
        Two defects, both measured:

        · ``9999-99-99T99:99:99Z`` passed the shape check and string-compares
          GREATER than every real timestamp, so one corrupt stored value
          pinned ``audit_last_failure`` permanently — the exact opposite of
          this function's documented "fails toward REPLACING an unreadable
          stored value".
        · a string compare cannot mix precisions. Second-resolution stamps
          made the stale-writer guard a coin flip inside any one second: A
          fails at ``.100``, B persists at ``.900``, A flushes later, both
          stamps read ``10:00:00Z``, ``theirs > mine`` is False and A
          overwrote B's NEWER failure.

        ⚠ BOTH FORMATS ARE ACCEPTED ON READ, DELIBERATELY. Stores written
        before today hold the 20-character form and must keep comparing
        correctly against the sub-second form written now. This is also why
        the comparison is on parsed datetimes rather than text: ``Z`` sorts
        AFTER ``.`` so ``...:00Z`` string-compares GREATER than
        ``...:00.500000Z``, which would make the old value win inside the
        second it was supposed to lose.
        """
        if not value:
            return None
        marker = " at "
        idx = value.rfind(marker)
        if idx == -1:
            return None
        stamp = value[idx + len(marker):].strip()
        for fmt, subsecond in (
            ("%Y-%m-%dT%H:%M:%S.%fZ", True),
            ("%Y-%m-%dT%H:%M:%SZ", False),
        ):
            try:
                parsed = datetime.strptime(stamp, fmt)
            except ValueError:
                continue
            return parsed.replace(tzinfo=timezone.utc), subsecond
        return None

    def _stored_failure_is_newer(self, candidate: str) -> bool:
        """Whether the persisted ``audit_last_failure`` post-dates ``candidate``.

        Read inside the caller's ``BEGIN IMMEDIATE`` so the compare and the
        write are atomic against another writer. Fails toward REPLACING: an
        absent, unstamped or unreadable stored value returns False.
        """
        parsed_mine = self._failure_stamp(candidate)
        if parsed_mine is None:
            return False
        mine, mine_precise = parsed_mine
        try:
            row = self._conn.execute(
                "SELECT value FROM metadata WHERE key = ?",
                (_AUDIT_LAST_FAILURE_KEY,),
            ).fetchone()
        except Exception:
            return False
        parsed_theirs = self._failure_stamp(row[0] if row else None)
        if parsed_theirs is None:
            return False
        theirs, theirs_precise = parsed_theirs
        # ⛔ MIXED PRECISION INSIDE ONE SECOND IS UNORDERED, AND THE TIE GOES
        # TO THE STORED VALUE (codex L3 MED, 2026-09-06). Parsing a legacy
        # second-resolution stamp as ``.000000`` does not make it OLDER — it
        # makes it UNKNOWN within its second. Without this clause a writer at
        # the new precision overwrote a genuinely NEWER failure persisted by an
        # older one: A fails at ``10:00:00.100000`` and stays pending, B fails
        # LATER and persists ``10:00:00Z``, A flushes, reads B as ``.000000``
        # and clobbers it. That is the stale-writer race this method exists to
        # prevent, reopened by the precision fix meant to close it, for exactly
        # as long as a fleet runs mixed versions.
        # ⚠ THIS IS THE ONE CASE THAT DOES NOT FAIL TOWARD REPLACING, and the
        # distinction is deliberate: the general direction exists so an
        # UNREADABLE stored value cannot pin the field forever. A READABLE
        # value of coarser precision is a different thing — it cannot be shown
        # to be older, so it is not overwritten.
        if mine_precise != theirs_precise and mine.replace(
            microsecond=0
        ) == theirs.replace(microsecond=0):
            return True
        # Compared as datetimes, NOT as text: ``Z`` sorts after ``.``, so a
        # lexical compare puts a legacy ``…:00Z`` AFTER a newer
        # ``…:00.5Z`` from the same second.
        return theirs > mine

    def _persist_audit_health(self) -> None:
        """Flush the pending degraded-audit delta to ``metadata``, atomically.

        ⛔ THREE CALL SITES, AND THE COUNT IS LOAD-BEARING — the pending-delta
        branch below promises exactly these and had only the first until
        2026-09-05, which silently un-durabled the batched path:
        1. the post-commit audit-failure handler (another failure);
        2. ``_batch()`` exit, after the deferred-audit replay;
        3. ``close()``, immediately before the connection goes away.
        Every one of them is a place where no caller owns a transaction. It
        swallows its own failure at all three — the handler's contract is that
        nothing it does propagates to the caller, and a flush must never turn
        a clean batch exit or close into a raising one.
        ⛔ WITH EXACTLY ONE EXCEPTION, AND THE SENTENCE ABOVE IS OLDER THAN IT:
        ``SystemExit`` IS re-raised (see the handler at the bottom of this
        method). Where it lands differs PER SITE, so do not read "swallows at
        all three" as covering it. MEASURED 2026-09-06, both paths driven:
        · site 2 is reached through ``_replay_deferred_audits``, which
          ``_batch()`` calls under its own post-commit ``except
          BaseException``. Contained there — the batch exits normally.
        · site 1's two enclosing handlers are BOTH ``except Exception``, which
          does not catch it. Inside a batch it still ends up in ``_batch()``'s
          catch above; on an UNBATCHED path it propagates out of
          ``_audit_log_after_commit`` and out of the store method the caller
          invoked (measured: it escaped ``record()``). Doubly narrow — the
          audit sink must ALREADY have failed — and deliberately left alone,
          because an explicit termination request escaping is the intended
          direction. It is named here so the next reader does not have to
          re-derive it, and does not "fix" it by widening those handlers to
          ``BaseException``: that would re-swallow the exit.
        · site 3, ``close()``, is the one the re-raise's own rationale names.
          It wraps this call so the connection is still closed and
          ``self._closed`` still set before the exit propagates.

        ⛔⛔ THREE CODEX L3 HIGHs LIVE IN THIS METHOD'S HISTORY; READ BEFORE
        SIMPLIFYING IT (2026-09-04).

        1. IT MUST NOT COMMIT INSIDE SOMEONE ELSE'S TRANSACTION. The first
           version committed unconditionally, on the argument that this handler
           only ever runs post-commit. FALSE: ``record()`` inside a ``_batch()``
           DEFERS its audit write, but ``save_continuity()`` is not batch-aware
           and logs immediately — so its audit failure committed the batch's
           uncommitted DML. MEASURED: two episodes persisted through a batch
           that then rolled back. Hence the ``in_transaction`` check; when a
           caller owns the transaction the delta simply waits.

        2. IT MUST ADD, NOT OVERWRITE. The first version wrote the whole
           in-memory total, seeded at open. Two writers both seeded at 5, one
           persisted 6 then 7, the other persisted its stale 6 — a counter
           documented as MONOTONIC going backwards. An UPSERT that adds the
           delta cannot lose an update.

        3. AND IT MUST ROLL BACK. A failure between the two statements left
           ``in_transaction`` true, holding SQLite's writer lock against every
           other process until close, at which point the "durable" count was
           rolled back anyway.

        ⚡ The delta is cleared ONLY after a successful commit, which is what
        makes this self-healing as well as atomic — the property the earlier
        whole-value write was chosen for. My argument that whole-value beat
        atomic here was simply wrong: this shape has both.
        """
        if self._read_only or self._closed or self._conn is None:
            return
        if not self._audit_failures_unpersisted:
            return
        if self._conn.in_transaction:
            # A caller owns an open transaction — committing here would
            # publish their uncommitted DML. Leave the delta pending; the next
            # flush (another failure, batch exit, or close) writes it.
            # ⚠ ALL THREE OF THOSE EXIST — see this method's docstring for the
            # sites. Until 2026-09-05 only the first did, so a delta deferred
            # inside a batch whose sink then healed was never written and the
            # lifetime count silently reset to 0 on reopen. If you remove one,
            # this sentence becomes a lie and the field stops being durable.
            return
        delta = self._audit_failures_unpersisted
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET "
                "value = CAST(COALESCE(metadata.value, '0') AS INTEGER) + ?",
                (_AUDIT_FAILURES_KEY, str(delta), delta),
            )
            # ⛔ CONDITIONAL, NOT ``INSERT OR REPLACE`` (codex L3 MED,
            # 2026-09-05) — AND THIS DEFECT WAS OPENED BY THE FIX SHIPPED
            # EARLIER THE SAME DAY. Before the ``_batch()``-exit and ``close()``
            # flush points existed, the only flush ran inside the failure
            # handler, microseconds after ``_audit_last_failure`` was assigned,
            # so the value written was always this process's newest. A
            # ``close()`` flush can now write a delta that has been pending for
            # the whole session: writer A defers at T1, writer B persists at T2,
            # A closes at T5 and its unconditional REPLACE overwrites B's newer
            # record with A's older one. The COUNT is unaffected — that is an
            # additive UPSERT and cannot lose an update — but the forensic
            # pointer would name the wrong final loss.
            # The comparison uses the timestamp this method itself embeds in
            # the string, read inside the same ``BEGIN IMMEDIATE``, so it is
            # atomic against the other writer.
            # ⚠ RESIDUE, STATED: the stamp is second-resolution, so two losses
            # inside one second tie and the tie replaces — no worse than the
            # unconditional write it replaces. An unparseable or absent stored
            # value also replaces, which keeps a corrupt row from pinning the
            # field forever.
            if self._audit_last_failure and not self._stored_failure_is_newer(
                self._audit_last_failure
            ):
                self._conn.execute(
                    "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                    (_AUDIT_LAST_FAILURE_KEY, self._audit_last_failure),
                )
            self._conn.commit()
            # ⚖ A COMMIT/ACK RACE LIVES IN THIS GAP AND IS DELIBERATELY NOT
            # CLOSED — REFUSED WITH REASONS 2026-09-06, do not re-file it.
            # codex L3 MED, REPRODUCED before being refused: if ``commit()``
            # lands durably and a terminal exception arrives before the
            # decrement below, the handler rolls back a now-empty transaction
            # and leaves the delta pending, so the next flush ADDS IT AGAIN.
            # Measured: one failure persisted as a count of 2.
            # Three reasons it stays:
            # 1. THE DIRECTION IS THE SAFE ONE. This counter answers "is the
            #    audit sink degraded?" — an over-count still answers it
            #    correctly (non-zero means degraded and the operator looks).
            #    An under-count is silence, which is the failure this whole
            #    four-channel apparatus exists to prevent.
            # 2. EVERY CHEAPER ORDERING IS WORSE. Decrementing BEFORE the
            #    commit, or in a ``finally``, drops the delta when the commit
            #    actually fails — trading a rare over-count for a rare
            #    under-count, i.e. for the failure mode in (1).
            # 3. THE REAL FIX IS NOT CHEAP, and the thing that makes it
            #    expensive is a property with a test on it. The persisted
            #    write is ADDITIVE on purpose: a whole-value write loses
            #    updates between two writers, which is pinned by
            #    ``test_two_writers_cannot_make_the_lifetime_count_decrease``.
            #    Additive is what makes a retry double-count, so the only
            #    correct fix is the per-attempt token codex named — a new
            #    durable field plus a lookup on every ambiguous flush, in the
            #    method that already carries three codex HIGHs.
            # ⚠ The window is between a durable commit and the next bytecode,
            # and it needs a signal to land exactly there. If this is ever
            # revisited, it is the TOKEN or nothing; do not "fix" it by moving
            # the decrement.
            self._audit_failures_unpersisted -= delta
        except BaseException as exc:
            # ⛔ ``BaseException``, NOT ``Exception`` (codex L3 HIGH,
            # 2026-09-05). A ``KeyboardInterrupt`` landing between
            # ``BEGIN IMMEDIATE`` and ``commit()`` walked straight past an
            # ``except Exception`` and left the transaction OPEN — holding
            # SQLite's writer lock against every other process for the life of
            # the handle, which is the precise failure the rollback below was
            # written to prevent. A Ctrl+C during a CLI wrap reaches this
            # window. Swallowing is this method's documented contract at all
            # three of its call sites, and it is the safe direction here: the
            # alternative is an interrupt escaping ``close()`` or a post-commit
            # ``_batch()`` exit, where the caller reads any raise as "the
            # commit failed" and deletes committed state.
            # ⚠ ROLL BACK, THEN SWALLOW. Without the rollback a half-written
            # health transaction keeps the writer lock and blocks every other
            # process. The delta is deliberately NOT cleared, so the count
            # survives to the next flush inside this process.
            try:
                self._conn.rollback()
            except Exception:
                pass
            _LOG.debug(
                "could not persist degraded-audit counters to metadata; the "
                "count is still correct for this process but will not survive "
                "it unless a later flush lands", exc_info=True,
            )
            # ⛔ SystemExit IS RE-RAISED; KeyboardInterrupt IS NOT (complement
            # L3 MED, 2026-09-05). Conflating the two was the actual mistake in
            # the morning's widening. Swallowing Ctrl-C for a few statements to
            # protect a committed wrap is defensible; swallowing an EXPLICIT
            # process-termination request is a different fail-open with no
            # equivalent justification — a long-lived MCP server whose SIGTERM
            # handler calls ``sys.exit(0)`` would run on past the point
            # something told it to stop, and an orchestrator waiting out a
            # grace period would SIGKILL it instead.
            # ⚠ THE WRAP IS STILL PROTECTED, and that is why this is safe HERE
            # and not in ``_batch()``: on the batched path this re-raise is
            # caught by ``_batch()``'s own post-commit ``except BaseException``,
            # so a committed wrap's staged sidecars are never unlinked. What
            # changes is the ``close()`` path, where nothing is staged and the
            # caller genuinely is trying to exit.
            # ⛔ Do NOT "simplify" this to re-raise every BaseException — that
            # is gpt-oss's suggested fix and it REINTRODUCES the data-loss HIGH
            # this handler exists to close.
            if isinstance(exc, SystemExit):
                raise

    def _row_to_episode(self, row: sqlite3.Row) -> Episode:
        """Convert a database row to an Episode.

        Runs OUTSIDE the SQL ``_db_boundary`` (it materializes already-fetched
        rows), so a corrupt/legacy/badly-imported row whose ``type`` isn't a valid
        EpisodeType would otherwise let a raw ``ValueError`` escape the store's
        documented error contract. Normalized to :class:`StoreError` here so every
        reader (``recall`` / ``get`` / ``episodes_since_wrap`` and their downstream
        consumers, e.g. a per-turn recall hook) is covered by its existing
        ``except StoreError`` — a data-integrity failure surfaces as the store's
        own error type, not a bare ``ValueError`` that escapes the boundary uncaught.
        Unreadable ``metadata`` is tolerated below with a warning, whatever
        ``json.loads`` raises on it."""
        meta = None
        if row["metadata"]:
            try:
                meta = json.loads(row["metadata"])
            except (ValueError, RecursionError):  # undecodable bytes and an over-long integer too
                import sys
                print(
                    f"[anneal-memory] WARNING: corrupt metadata JSON for episode {row['id']}",
                    file=sys.stderr,
                )
        try:
            episode_type = EpisodeType(row["type"])
        except ValueError as e:
            raise StoreError(
                f"corrupt episode row {row['id']!r}: {row['type']!r} is not a valid "
                f"EpisodeType: {e}",
                operation="row_to_episode",
                path=str(self._path),
            ) from e
        return Episode(
            id=row["id"],
            timestamp=row["timestamp"],
            type=episode_type,
            content=row["content"],
            source=row["source"],
            session_id=row["session_id"],
            metadata=meta,
            origin_key=row["origin_key"] if "origin_key" in row.keys() else None,
        )

    # -- Two-phase commit / batched write mode (10.5c.5) --

    def _audit_log(
        self,
        event: str,
        payload: dict[str, Any] | None,
        **kwargs: Any,
    ) -> None:
        """Audit log with batch-aware deferral.

        Fires the audit event immediately when the store is in normal
        mode. During a :meth:`_batch` context, queues the event into
        ``_deferred_audits`` so it can be flushed only AFTER the outer
        DB commit succeeds — preserving the "audit after externalize"
        invariant even across batched multi-step writes.

        Additional keyword arguments (e.g. ``actor="source"`` for
        ``record()`` events) are passed through to ``AuditTrail.log``
        when firing and stored alongside the queued tuple when
        deferring. The tuple shape is
        ``(event, payload, kwargs)`` — stable internal contract
        since 10.5c.5 L3 Fix #17.

        No-op if audit is disabled (``self._audit is None``).
        """
        if self._audit is None:
            return
        if self._defer_commit:
            # Origin slots: this helper's callers are pre-commit by contract,
            # so a flush-time failure names the batch rather than a site whose
            # work landed.
            self._deferred_audits.append(
                (event, payload, _reject_reserved_audit_kwargs(kwargs),
                 "_batch", "the batched write")
            )
            self._box_deferred_audit()
        else:
            self._audit.log(event, payload, **kwargs)

    def _audit_log_after_commit(
        self,
        event: str,
        payload: dict[str, Any] | None,
        *,
        method: str,
        committed: str,
        batch_aware: bool = True,
        stacklevel: int = 3,
        **kwargs: Any,
    ) -> None:
        """Audit log for work that is ALREADY committed or externalized.

        ⛔ THE ONE HOME FOR THE POST-COMMIT AUDIT POLICY. Use this — never
        a bare ``self._audit.log(...)`` — at any emit site that runs AFTER
        a ``commit()``, an ``os.replace()``, or a successful ``_batch``
        exit. A test asserts mechanically that no such bare call survives
        (``TestNoBareAuditEmitSites``; the behavioural twin is
        ``TestAuditAfterCommitPolicy``), because the policy previously
        lived as a comment at ONE call site and reached exactly that one.

        Why the exception is swallowed. Once the mutation has landed there
        is exactly one correct outcome for the caller — success — so
        nothing after it may propagate. Letting an audit I/O failure (disk
        full, permissions, a failed rotation) escape raises out of the
        method with the work ALREADY done: MCP reports ``isError``, the CLI
        shows a traceback, and the operator is told the operation failed
        when it succeeded. Measured 2026-09-04 at three sites: an
        ``OSError(ENOSPC)`` from the sink left ``wrap_started`` with a LIVE
        committed wrap the caller held no token for (the next
        ``prepare_wrap`` then raises :class:`WrapInProgressError` — the
        stuck-wrap lockout 0.9.8/0.9.9 exist to end), left ``prune`` with
        the episodes deleted, and left ``save_continuity`` with the file on
        disk. Each also escaped as a bare ``OSError`` rather than a
        :class:`StoreError`, breaching the caller-consistency primitive
        :meth:`_db_boundary` exists for.

        ⭐ THE POLICY WAS ALREADY IN THIS FILE: :meth:`_batch` swallows
        audit-flush exceptions after a successful commit, because
        propagating one "would trick the caller's outer except clause into
        cleaning up tmp files that represent committed state — a data-loss
        path." Same reasoning, same answer, now in one place.

        The failure is surfaced as a ``UserWarning`` rather than dropped
        silently: a missing entry is a real gap in a tamper-evident record.

        Args:
            event: Audit event name.
            payload: Audit payload dict.
            method: Method name, for the warning text. NOT named
                ``operation``: ``test_store_operation_literal_has_no_drift``
                greps this file for that keyword followed by a string and
                requires every such value to be a :data:`StoreOperation`.
                These are method names, not store operations, so they must
                not enter that namespace. ⚠ That scan reads the raw source,
                DOCSTRINGS INCLUDED — its assertion subject is every such
                literal in the file, which is wider than its claim's subject
                (``_db_boundary`` and ``StoreError`` raise sites). Naming
                this parameter ``operation`` failed it, and so did merely
                MENTIONING the pattern in this sentence. Left as prose on
                purpose: the scan is a gauge that works, and a mis-scoped
                guard gets fixed or tolerated, never given a neighbour.
            committed: Noun phrase naming what already landed
                (e.g. ``"the cancellation"``), for the warning text.
            **kwargs: Passed through to :meth:`AuditTrail.log`.
        """
        if self._audit is None:
            return
        # ⚠ ``batch_aware=False`` for a site that commits or externalizes
        # UNCONDITIONALLY (prune, save_continuity — both
        # documented as not batch-safe). Queueing their events inverts audit
        # ordering against durability: MEASURED 2026-09-04, a save_continuity
        # inside a batch whose body then raised externalized the file and lost
        # its audit event with ZERO warnings, because the queue is discarded
        # when the batch does not commit. The old bare emit wrote it. Audit
        # ordering must match durability ordering SITE BY SITE, not by a
        # blanket default.
        if batch_aware and self._defer_commit:
            # Inside a ``_batch`` the "commit" this site sits after has not
            # happened yet — the outer pipeline owns it. Queue exactly as
            # :meth:`_audit_log` does; the flush at the end of ``_batch`` comes
            # back through this method with ``_defer_commit`` already reset to
            # False, so the swallow policy still applies there and this branch
            # cannot re-queue forever.
            self._deferred_audits.append(
                (event, payload, _reject_reserved_audit_kwargs(kwargs), method, committed)
            )
            self._box_deferred_audit()
            return
        try:
            self._audit.log(event, payload, **kwargs)
        except BaseException as exc:
            # ⛔ ``BaseException``, NOT ``Exception`` (codex L3 HIGH,
            # 2026-09-06) — AND THE WIDENING IS ABOUT RECORDING, NOT ABOUT
            # PROPAGATION. A ``KeyboardInterrupt`` from the sink walked past
            # ``except Exception`` and out of the deferred replay, so
            # ``_batch()``'s post-commit handler caught it, warned once, and
            # ABANDONED THE REST OF THE QUEUE. MEASURED 2026-09-06 with a
            # four-episode batch: four episodes committed, ONE audit emit
            # attempted, ``audit_write_failures`` 0, nothing pending, and no
            # audit file at all — every one of the four channels below stayed
            # silent because none of them ran. The trail lost the window and
            # ``verify()`` would have walked it clean.
            # ⚠ AND THE TAIL NOW CONTINUES, which is the half that matters in
            # practice: a real Ctrl-C is delivered ONCE, so containing it per
            # event costs the one interrupted emit and writes the rest,
            # instead of dropping every event after it.
            # ⚠ THE COST, STATED, because it is the same trade ``_batch()``
            # already made one level up: a ``SystemExit`` raised by the SINK
            # is now recorded and swallowed here rather than escaping. This
            # method runs POST-COMMIT and its whole contract is that nothing
            # it does propagates — a raise makes the caller read a successful
            # commit as a failure and unlink committed sidecars, which is the
            # data-loss defect this handler exists to close. Do NOT "simplify"
            # this back to ``Exception``, and do NOT add a re-raise: that is
            # the prescription refused on 2026-09-05, mutation-tested, and it
            # reintroduces the original bug.
            # ⚠ UNCHANGED BY THIS: ``_persist_audit_health``'s own
            # ``SystemExit`` re-raise, at the flush inside this handler below.
            # A raise from THERE is inside the handler already and still
            # propagates — ``except Exception`` around it does not catch it.
            # That is deliberate and documented on that method.
            # ⛔ THE SWALLOW MUST NOT BECOME SILENCE, and the warning alone
            # cannot carry that load. FOUR channels, most-suppressible LAST,
            # so no filter configuration can blank all of them:
            #   1. the trail's own pending-drop count, riding into the next
            #      entry that lands as ``dropped_before`` — hash-chained, and
            #      the only channel that outlives the process. Without it
            #      ``verify()`` walks a clean chain over the hole and reports
            #      valid=True (measured 2026-09-04: 8 mutations, 7 drops, ONE
            #      entry, ``valid=True``). ⚠ It becomes durable only once a
            #      LATER write lands: a crash before that still loses the
            #      count. Both L3 seats flagged it independently; see
            #      ``AuditTrail.__init__``. Closes swallow-only, not
            #      swallow-then-crash;
            #   2. a counter + last-failure string on this Store, surfaced by
            #      ``status()`` so a long-running agent can POLL for degraded
            #      audit health instead of having to have caught a warning;
            #   3. the module logger, matching how ``audit.py`` already
            #      reports the analogous ``on_event`` failure;
            #   4. the UserWarning — deduplicated per location by Python's
            #      default filter (measured: five consecutive failures → ONE
            #      warning) and silenced entirely under ``-W error``
            #      (measured: zero signal), which is why it is not alone.
            # Each step is itself wrapped: this runs inside a handler whose
            # contract is that nothing after a commit propagates.
            missing_seq: int | None = None
            try:
                missing_seq = self._audit.note_write_failure()
            except Exception:
                pass
            try:
                self._audit_write_failures += 1
                self._audit_failures_unpersisted += 1
                # ⛔ RECORD WHERE, NOT JUST WHAT. The hash-chained
                # ``dropped_before`` marker pins the gap's position in the
                # chain, but it only becomes durable once a LATER write lands
                # in this same process — a close or crash before that loses it
                # and verify() walks cleanly over the hole. This string is
                # persisted to the metadata table immediately, so the position
                # survives even when the marker does not.
                # ⚠ NOT A SUBSTITUTE FOR THE MARKER: this is not hash-chained
                # and proves nothing against an attacker who can edit the
                # store. It is the difference between an operator knowing
                # "2 writes were lost" and "the gaps are at seq 3 and seq 7".
                # ⚠ "dropped BEFORE seq N", not "missing seq N" — ``_seq``
                # only advances on a SUCCESSFUL append, so the next entry that
                # lands reuses the number the dropped one was assigned.
                # "missing seq 2" would point at an entry that exists.
                # This wording matches the chained ``dropped_before`` marker's
                # own semantics exactly, and the two now agree by construction.
                where = (
                    f" [dropped before audit seq {missing_seq}]"
                    if missing_seq is not None else ""
                )
                # ⚠ SUB-SECOND, and the precision is load-bearing rather than
                # cosmetic: this stamp is the ordering key the stale-writer
                # guard compares. At second resolution two writers failing in
                # the same second tie, and the OLDER one wins by falling
                # through to the replace branch (codex L3 MED, 2026-09-06).
                # ``_failure_stamp`` still reads the old 20-character form.
                when = datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S.%fZ"
                )
                self._audit_last_failure = f"{method}: {exc!r}{where} at {when}"
                # Write through to the metadata table so the count OUTLIVES
                # this process. Without this the channel is real only for a
                # long-lived MCP server and structurally dead on the CLI,
                # which is the surface the README points operators at.
                self._persist_audit_health()
            except Exception:
                pass
            try:
                _LOG.warning(
                    "audit write failed after %s committed (%s) — the store "
                    "state is correct, the audit trail is missing this event",
                    committed,
                    method,
                    exc_info=True,
                )
            except Exception:
                pass
            try:
                warnings.warn(
                    f"{method}: {committed} COMMITTED, but its audit event "
                    f"could not be written ({exc!r}). The store state is "
                    "correct; the audit trail is missing this event. "
                    "Investigate the audit sink before relying on the trail "
                    "for this window.",
                    UserWarning,
                    stacklevel=stacklevel,
                )
            except Exception:
                # ⛔ THE NOTIFICATION ITSELF CAN RAISE, AND THAT WOULD UNDO
                # THE WHOLE POINT. Under ``python -W error``,
                # PYTHONWARNINGS=error, or an embedding application's filter,
                # warnings.warn RAISES — recreating verbatim the "mutation
                # committed, then reported as a failure" path this catch
                # exists to eliminate. codex reproduced it at L3 on 2026-09-03
                # and the regression test MASKED it, because pytest.warns
                # installs a capturing filter: the guard's own test made the
                # guard look sound. The audit gap is real and unreportable in
                # that configuration; reporting it by raising would tell the
                # operator the operation FAILED when it succeeded, which is
                # strictly worse.
                pass
            # ⛔ SystemExit PROPAGATES, AFTER THE FOUR CHANNELS HAVE RECORDED
            # (codex L3 MED, 2026-09-06). Widening the catch above to
            # ``BaseException`` was right for RECORDING and wrong for POLICY:
            # it also swallowed an explicit termination request on every
            # ordinary post-commit call, so an unbatched ``record()`` whose
            # sink raised ``SystemExit`` committed, recorded, and RETURNED — a
            # SIGTERM handler written as ``sys.exit()`` eaten, and the server
            # running on until something killed it. That is the precise
            # fail-open ``_persist_audit_health`` refuses one level down, and
            # this method had quietly acquired it in the same edit that fixed
            # the replay tail.
            # ⚠ THE SPLIT MIRRORS THAT METHOD: RECORD everything, then let the
            # terminal request through. Suppression belongs at the ONE call
            # site that needs it — the batched replay, where a raise makes the
            # caller read a committed wrap as failed and unlink its staged
            # sidecars. ``_replay_deferred_audits`` owns that policy per event
            # and states it, so it is visible rather than inherited by every
            # caller.
            # ⚠ ``KeyboardInterrupt`` is deliberately NOT re-raised: swallowing
            # Ctrl-C for the width of a recorded audit drop is the trade this
            # handler has made since 2026-09-05, and reversing it reintroduces
            # the data-loss defect that was mutation-tested and refused.
            if isinstance(exc, SystemExit):
                raise

    @contextmanager
    def _db_boundary(self, operation: StoreOperation) -> Iterator[None]:
        """Wrap a SQLite-touching block so callers get ``StoreDatabaseError``.

        The 10.5c.6 caller-consistency primitive. Transports and user
        code that catch :class:`StoreError` expect EVERY store failure
        to surface through that hierarchy. Before 10.5c.6, file-write
        paths raised :class:`StoreError` but SQLite paths leaked bare
        ``sqlite3.OperationalError`` / ``IntegrityError`` / etc. —
        partial consistency that confused transport handlers.

        This context manager catches any ``sqlite3.DatabaseError``
        subclass raised inside the block and re-raises it as
        :class:`StoreDatabaseError` with operation context, preserving
        the original via ``__cause__``. Callers that care about the
        original sqlite3 subclass can still ``raise ... from`` chain
        back via ``err.__cause__``.

        **Scope.** The block should contain ONLY the SQLite work, not
        unrelated I/O or audit writes. Audit-log failures are not
        database errors and must not be mis-wrapped; keep them outside.
        Hashing, object construction, and pure-Python logic can sit
        inside without harm — the context manager only triggers on
        ``sqlite3.DatabaseError``.

        **One boundary per public method, not one per SQL statement.**
        The ``operation`` field names the caller-facing unit of work
        (what the caller would retry), not the individual SQL
        statement that failed. Keep exactly one ``_db_boundary`` per
        public method even when the block is long — the underlying
        ``sqlite3.DatabaseError`` is attached as ``__cause__`` for
        operators needing finer attribution. Splitting one method
        into multiple sub-boundaries fragments the caller-facing
        abstraction and is explicitly NOT the pattern.

        ⚠ A VALIDATION REFUSAL is raised AFTER the block, never inside it:
        the boundary rolls back on any exception, and inside a caller's
        ``_batch()`` that discards the batch's earlier writes (measured while
        building supersession). :meth:`record` and :meth:`supersede` compute
        the refusal inside, skip the write, and raise once the block exits.

        **Catch scope: ``sqlite3.DatabaseError``, not ``sqlite3.Error``.**
        ``sqlite3.InterfaceError`` (API misuse — wrong arg count, bad
        bindings, closed connection reuse) propagates bare because
        it's a programming bug, not a runtime failure. Wrapping it
        would mislead callers into retrying a deterministic bug.
        ``DatabaseError`` covers ``OperationalError``,
        ``IntegrityError``, ``DataError``, ``NotSupportedError``,
        and ``ProgrammingError`` — the full set of runtime DB
        failures a well-formed call can produce.

        **Commits are part of the boundary.** ``conn.commit()`` can
        raise ``sqlite3.OperationalError`` ("unable to commit") so it
        must sit inside the boundary, not after.

        **Nesting.** A boundary entered inside another one (a public method
        calling another) raises under the OUTERMOST operation, the method the
        caller called, with the name of the boundary nested directly inside it
        in the message (one level: a deeper name is not kept) and the same
        SQLite ``__cause__``. The phase names in :data:`_PHASE_OPERATIONS` are
        the exception: they keep their own name at any depth. A non-database
        :class:`StoreError` keeps the name it was raised with.

        **Identifier naming.** Most operation values match the public
        method name verbatim (``record``, ``recall``, ``wrap_completed``,
        etc.) so grep lands on the raise site and the caller-facing
        handler simultaneously. Two intentional exceptions surface
        internal sub-phases whose failures a caller can meaningfully
        see: ``"schema_init"`` for constructor failures (no public
        method named schema_init, but ``Store(path)`` is the call
        that raises it) and ``"batch_commit"`` for the outer commit
        of ``_batch()`` contexts (surfaces to callers through
        ``validated_save_continuity`` / ``wrap_completed``, not
        through any method named batch_commit). Two more name a phase
        of those same calls: ``"batch_begin"`` (the write lock taken at
        ``_batch()`` entry, e.g. BUSY under a peer writer) and
        ``"supersession_repair"`` (the link repair a read-write
        ``Store(path)`` runs; a non-contention failure there raises out
        of the constructor under this name, nested inside schema_init).
        Soften the "verbatim" claim in caller docs if any identifier
        changes.

        New raise sites MUST add their ``operation`` identifier to the
        :data:`StoreOperation` Literal before calling this. Without
        mypy in CI (see 10.5d+), this is a soft contract — reviewers
        must reject diffs that pass a string not in the alias.

        Args:
            operation: The :data:`StoreOperation` identifier for the
                containing public method. Used verbatim as the
                ``operation`` field on the raised error.
        """
        # 10.5c.6 L3 codex H1: pre-check closed state so post-close
        # method calls surface as StoreError (with the caller's
        # operation name) instead of bare AttributeError from
        # ``self._conn.execute(...)``. The check fires BEFORE the
        # yield so every wrapped method gets the guard for free.
        # ``close()`` itself has an early-return guard at its own
        # entry, so it never reaches this check with _closed=True.
        if self._closed:
            raise StoreError(
                f"Cannot {operation} on a closed store",
                operation=operation,
                path=str(self._path),
            )
        try:
            yield
        except StoreDatabaseError as exc:
            # A boundary nested inside this one already wrapped the error under its
            # own name. The caller called THIS method, so the error carries this
            # operation, with the same SQLite cause (1010+14, run: a team import's
            # failure inside the trust lookup read ``operation="trust_map"``). The
            # phase names the docstring lists stay as raised: they name a part of
            # this call that a caller can act on.
            self._rollback_quietly()
            cause = exc.__cause__
            if (exc.operation == operation or exc.operation in _PHASE_OPERATIONS
                    or not isinstance(cause, sqlite3.DatabaseError)):
                raise
            raise StoreDatabaseError(
                f"SQLite {operation} failed on {exc.path or self._path} "
                f"(in {exc.operation}): {cause}",
                operation=operation,
                path=exc.path or str(self._path),
                cause_type_name=exc.cause_type_name,
            ) from cause
        except sqlite3.DatabaseError as exc:
            # 10.5c.6 L2 #2: catch ``sqlite3.DatabaseError`` (the
            # runtime-failure root) rather than ``sqlite3.Error`` (the
            # whole tree). This excludes ``sqlite3.InterfaceError``
            # (API misuse — a programming bug inside anneal-memory's
            # own code, or a caller that passed bad types) which must
            # propagate bare so the stack trace points at the real
            # bug, not at a wrapped "retryable DB error" the user
            # might retry in a loop. ``DatabaseError`` covers
            # ``OperationalError``, ``IntegrityError``, ``DataError``,
            # ``NotSupportedError``, and ``ProgrammingError`` — the
            # full set of runtime DB failures a well-formed call can
            # produce. Note that ``ProgrammingError`` is intentionally
            # wrapped here because it includes real runtime conditions
            # like "Cannot operate on a closed database" that callers
            # legitimately hit in long-running processes; it only
            # surfaces from API misuse in a narrow set of test
            # patterns, and the retry-guidance disclaimer in
            # ``docs/library-quickstart.md`` tells users not to retry
            # the non-transient class.
            #
            # 10.5c.6 L3 codex F5 follow-up: capture the cause class
            # name as a plain string so cross-process consumers can
            # still make retry decisions after ``__cause__`` drops in
            # pickle. ``type(exc).__name__`` is stable for the
            # stdlib sqlite3 subclasses and gives the retry helper a
            # pickle-safe dispatch key.
            #
            # 0.4.2 L3 codex HIGH: roll back the partial transaction
            # before surfacing. A DML that fails partway through a
            # multi-write method (e.g. wrap_started's three metadata
            # INSERTs) otherwise leaves uncommitted DML on this connection
            # that a LATER unrelated commit would flush — re-introducing
            # exactly the partial wrap-in-progress state (wrap_started_at
            # set, token/snapshot missing) this release exists to prevent.
            # Inside a _batch() the outer __exit__ also rolls back; the
            # second rollback is a documented harmless no-op.
            self._rollback_quietly()
            raise StoreDatabaseError(
                f"SQLite {operation} failed on {self._path}: {exc}",
                operation=operation,
                path=str(self._path),
                cause_type_name=type(exc).__name__,
            ) from exc
        except BaseException:
            # Same partial-write protection for a NON-sqlite failure raised
            # after DML inside the block — roll back any open transaction,
            # then propagate unchanged (we do NOT wrap non-DB errors). A
            # refusal raised BEFORE any DML (WrapInProgressError, the
            # input-validation ValueError/TypeError guards) or a failed
            # read USED to find no open transaction, making this a no-op for
            # them. That is no longer true where the block opens with
            # BEGIN IMMEDIATE (wrap_started, wrap_cancelled): those refusals
            # DO hold the write lock, and this rollback is what releases it.
            # Do not "optimize" it away on the old reasoning.
            # On SUCCESS this clause never runs, so a deferred-commit
            # _batch() method (which intentionally leaves its DML open for
            # the outer commit) is unaffected.
            self._rollback_quietly()
            raise

    def _rollback_quietly(self) -> None:
        """Roll back any open transaction, swallowing rollback failures.

        Used only on :meth:`_db_boundary`'s error paths so a partially
        applied multi-write method does not leave uncommitted DML dangling
        on the connection (which a later ``commit()`` would silently
        flush). Rollback failures are swallowed so the PRIMARY exception
        that triggered the rollback is what the caller sees — the store is
        in an unknown state either way and the caller must reconstruct it.
        ⚠ NO LONGER A NO-OP ON EVERY PATH, AND THIS DOCSTRING SAID IT WAS.
        It used to read "a no-op when no transaction is open (a failed read, or
        a refusal raised before any DML), so it is safe on every error path."
        Since :meth:`wrap_started` and :meth:`wrap_cancelled` open their blocks
        with ``BEGIN IMMEDIATE``, a refusal raised before any DML — a
        :class:`WrapInProgressError`, say — DOES hold the write lock, and this
        call is what releases it. Load-bearing there, not defensive.
        ⭐ Caught by the L2 seat 2026-09-03: the fix landed on the CALLER's
        comment in ``_db_boundary`` and not on this, the callee's own docstring
        — the same land-somewhere-not-everywhere shape the rest of this change
        set exists to close. It is still a genuine no-op where nothing is open.
        """
        if self._conn is not None and self._conn.in_transaction:
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass

    @contextmanager
    def _batch(self, *, after_commit: Callable[[], None] | None = None) -> Iterator[None]:
        """Suspend auto-commit + audit-firing for a multi-step pipeline.

        ``after_commit`` runs once, straight after a successful commit and before the
        deferred audit callbacks are replayed. A caller that holds a lock across the
        batch releases it there, so a callback the replay runs never waits on it. It
        cannot raise out of the batch: a failure is logged.

        The 10.5c.5 two-phase commit primitive. Write-path methods
        check ``self._defer_commit`` and skip their own ``commit()``
        calls while the flag is True; audit events route through
        :meth:`_audit_log_after_commit`, which queues them into
        ``_deferred_audits``. On successful ``__exit__`` this context
        manager does the single outer commit and then replays the
        queued audit events, preserving the "audit only fires for
        committed DML" invariant. On any exception it rolls back the
        accumulated DML and discards the queued audits.

        The caller is responsible for ordering file-side externalizations
        (atomic renames of ``continuity.md.tmp`` and ``meta.json.tmp``)
        AFTER the ``with`` block exits. The batch context only covers
        the SQLite side; file atomicity is managed by
        :meth:`_prepare_continuity_write` + :meth:`_prepare_meta_write`
        at the caller level.

        Nested use is not supported — nesting ``_batch()`` calls raises
        ``RuntimeError``. Two-phase commit has exactly one outer
        transaction by design.

        **Audit-flush exceptions are swallowed after successful commit.**
        Once the outer commit has returned, any exception from
        replaying ``_deferred_audits`` is trapped inside ``__exit__``
        and not re-raised. This preserves the load-bearing invariant
        that a successful ``_batch()`` exit means "DB committed +
        safe for the caller to proceed with file externalization."
        Propagating an audit-flush failure would trick the caller's
        outer ``except`` clause into cleaning up tmp files that
        represent committed state — a data-loss path. L2 review M2.

        **The batch opens with ``BEGIN IMMEDIATE``.** The store uses the
        default ``isolation_level=""`` (legacy transaction control), where
        the implicit ``BEGIN`` fires before DML only, so until 0.9.23 a read
        inside a batch before its first DML ran unlocked. The explicit
        ``BEGIN IMMEDIATE`` at entry makes the whole batch one write
        transaction from its first statement, reads included. The cost: a
        peer writer waits for the whole batch, not only from its first DML.
        ``test_a_batch_holds_the_write_lock_from_its_first_statement``
        (tests/test_rolling_wrap.py) fails if the lock moves back to the first DML. Entering with a transaction already open
        raises ``RuntimeError`` and leaves it untouched. ⚠ Because the batch's
        transaction is open from the first statement, a boundary-wrapped method
        that raises INSIDE its block rolls the whole batch back; a caller that
        catches that and continues writes into a fresh, unlocked transaction.
        Refusals must be raised after the block (as ``record`` and
        ``supersede`` do), never caught and continued past inside a batch.

        **Not reentrant. Not thread-safe. Not task-safe.** The
        ``_defer_commit`` + ``_deferred_audits`` state lives on
        ``self``. Do not share a Store instance across threads or
        asyncio tasks while a batch is in flight.

        **Batch-aware methods** (check ``_defer_commit`` and route
        audit events through :meth:`_audit_log_after_commit`):

        - :meth:`record` (episode writes)
        - :meth:`supersede` / :meth:`unsupersede` (supersession links)
        - :meth:`set_trust` (CAP-08 trust class)
        - :meth:`import_team_entries` (``dry_run`` is refused inside a batch)
        - :meth:`import_team_snapshot` (``dry_run`` is refused inside a batch)
        - :meth:`team_forget_key`
        - :meth:`set_state_key` / :meth:`clear_state_key` (CAP-04 state slots)
        - :meth:`delete` / :meth:`delete_by_origin_key` (episode deletions)
        - :meth:`wrap_completed`

        ⚠ Several of these were MISSING from this list until 2026-09-05 (L3
        complement) while being batch-aware in fact — each passes
        ``commit=not self._defer_commit`` and emits through
        ``_audit_log_after_commit`` with the default ``batch_aware=True``. The
        list is read as a safety contract, so an omission here reads as "not
        safe inside a batch" for a method that is, which is the more dangerous
        direction for a list like this to be wrong in.
        ⛔ AND THAT FIX LEFT IT INCOMPLETE IN BOTH DIRECTIONS (Diogenes MED,
        2026-09-06). Two more were still missing — both guard with
        ``if not self._defer_commit`` and both were RUN-VERIFIED invisible to a
        second connection until the batch commits. Twice wrong in two days.
        ⚖ SO THE LISTS ARE NO LONGER HAND-MAINTAINED ON TRUST. A roster of
        method names living beside the code it describes is the same shape as
        the name allowlist ``_is_write_lock_contention`` was rewritten to
        abandon, and the same shape ``_RESERVED_AUDIT_KWARGS`` already
        replaced with a derivation. ``test_the_batch_contract_matches_the_code``
        walks ``Store`` with ``ast`` and asserts BOTH lists below partition the
        methods that actually read ``_defer_commit``, so an omission fails a
        test rather than waiting to be noticed by a reviewer. Add a method
        here and the test tells you; do not add one without it.

        All other write methods commit immediately and are NOT safe to call
        inside a batch. Two groups, unsafe for DIFFERENT reasons — the split
        matters because only the first is mechanically derivable:
        - DB-COMMITTING (``prune``, ``wrap_started``, ``wrap_cancelled``,
          ``revert_wrap``, ``lease_acquire``,
          ``lease_renew``, ``lease_release``) — these call ``commit()`` unconditionally
          and would break the single-transaction invariant (the three lease
          methods refuse inside a batch or an open transaction).
        - FILE-EXTERNALIZING (``save_continuity``, ``save_meta``) — these
          commit an identity version in their own transaction and then
          project a sidecar (generation 3). Inside a batch they refuse with
          :class:`StoreError` before writing; in generation 2 they renamed a
          sidecar into place before the DB committed, the audit-ordering
          inversion measured 2026-09-04 (the file landed and its audit event
          was discarded with the uncommitted batch).
        ⚠ ``wrap_started`` and ``wrap_cancelled`` now FAIL LOUD there rather
        than corrupting quietly: they open with ``BEGIN IMMEDIATE``, so inside
        a batch they raise :class:`StoreDatabaseError` (``cannot start a
        transaction within a transaction``) and the batch rolls back.
        Previously they silently committed the outer batch mid-flight, and
        with no prior DML ``wrap_cancelled()`` succeeded and committed; the
        ``BEGIN IMMEDIATE`` at batch entry closed that sub-case
        (``test_wrap_cancelled_inside_a_batch_fails_loud``).
        Extend this list by adding the batch-aware guard to any new
        write method that becomes part of a batched pipeline. L3
        contrarian F1 flagged this as a forward-looking hazard;
        check this list whenever adding a new write path.

        **macOS durability caveat:** ``os.fsync`` on macOS (APFS)
        flushes to the drive cache but NOT to the physical medium.
        True durability requires ``fcntl(F_FULLFSYNC)``. The
        SQLite commit gets it from ``PRAGMA fullfsync`` (set at open on
        macOS); the sidecar file writes and renames use plain
        ``os.fsync``. The two-phase commit
        ordering (DB commit → file rename) still holds under normal
        crashes, but a power loss in the wrong microsecond can lose
        the most recent committed wrap on macOS. L2 H1.
        """
        if self._defer_commit:
            raise RuntimeError(
                "Store._batch() does not support nesting. Two-phase "
                "commit has exactly one outer transaction; nested "
                "batches would break the commit-once invariant."
            )
        # A closed store falls through to batch_begin's _db_boundary, which
        # raises StoreError (codex L3: in_transaction on a closed connection
        # raised a bare ProgrammingError).
        if not self._closed and self._conn is not None and self._conn.in_transaction:
            # A caller left a transaction open. Refuse BEFORE anything changes:
            # BEGIN IMMEDIATE would fail and its rollback would discard the
            # caller's pending DML under a misleading batch error (L2).
            raise RuntimeError(
                "Store._batch() needs no transaction open on the connection; "
                "commit or roll back the pending one first."
            )
        self._defer_commit = True
        self._deferred_audits = []
        self._deferred_unboxed = []
        commit_succeeded = False
        try:
            try:
                # The write lock is taken HERE, before anything in the batch
                # reads, so every read inside the batch sees the state it then
                # writes against. Without it the lock arrived with the first
                # DML, and a read before that (the save's superseded-set
                # recheck) was an unlocked read that only happened to be locked
                # because an earlier write took it (complement L3, reproduced
                # 1002+20 with a no-op write). Inside this try, so a
                # BUSY here still resets ``_defer_commit`` in the finally.
                with self._db_boundary("batch_begin"):
                    self._conn.execute("BEGIN IMMEDIATE")
                yield
            except BaseException:
                # Rollback the accumulated DML. SQLite's rollback is
                # safe to call even if an earlier method already
                # rolled back (legacy ``wrap_completed`` CAS path
                # outside a batch does this) — the second rollback
                # is a harmless no-op. The queued audit events are
                # discarded so no phantom audit entries are written
                # for DML that never committed.
                #
                # 10.5c.6: a rollback that itself raises sqlite3.Error
                # would mask the primary exception that triggered it.
                # Swallow rollback failures here — the primary error is
                # what the caller needs to see. The store is about to
                # be in an unknown state either way; the caller should
                # reconstruct it.
                #
                # v0.3.0 (Diogenes May 1): guard ``self._conn is not
                # None`` before the rollback. Private-API invariant
                # says ``_batch()`` is unreachable when ``_conn`` is
                # None (construction failure surfaces inside the
                # constructor's ``_db_boundary("schema_init")`` block,
                # before any caller can hold a Store reference). The
                # guard is defensive against future refactors that
                # might widen the reachable state — without it, a
                # construction-failure path that ever does land here
                # would raise ``AttributeError`` (not ``sqlite3.Error``)
                # and bypass the swallowing, masking the primary error.
                if self._conn is not None:
                    try:
                        self._conn.rollback()
                    except sqlite3.Error:
                        pass
                raise
            # Single outer commit. If this raises (disk full, locked
            # DB, etc.) rollback and re-raise — the exception
            # propagates to the pipeline caller which has NOT yet
            # externalized files, so the outer ``except`` cleans up
            # tmp files correctly. The explicit rollback before
            # re-raise closes a gap L3 complement F2 flagged: a
            # failed commit leaves Python's sqlite3 wrapper in an
            # ambiguous transaction state, and subsequent store use
            # could see partial DML from the failed batch. Rolling
            # back explicitly restores clean state.
            #
            # 10.5c.6: the commit is wrapped in a _db_boundary with
            # op="batch_commit" so a commit failure surfaces as
            # StoreDatabaseError like every other SQLite failure. The
            # underlying sqlite3 error is still attached via __cause__
            # for callers that need the original errno.
            try:
                with self._db_boundary("batch_commit"):
                    self._conn.commit()
            except BaseException:
                # 10.5c.6 L3 complement F2: note on the dual-rollback
                # propagation path. A commit failure inside the
                # _db_boundary raises StoreDatabaseError. This outer
                # except catches it (StoreDatabaseError is an
                # Exception) and issues rollback #1. Re-raise then
                # propagates the StoreDatabaseError out of the inner
                # try block, which does NOT exit through the outer
                # try's ``except BaseException: yield-wrapper path``
                # above (that path is yielded-block-only). Single
                # rollback attempt on commit failure, not two. Any
                # future refactor that moves this commit block under
                # the yield-wrapper's except must check that rollback
                # doesn't run twice against an already-rolled-back
                # connection. SQLite's rollback on an already-empty
                # transaction is a no-op, but the contract matters.
                #
                # v0.3.0 (Diogenes May 1): same ``_conn is not None``
                # guard as the yield-wrapper rollback above. See the
                # rationale comment there.
                if self._conn is not None:
                    try:
                        self._conn.rollback()
                    except sqlite3.Error:
                        pass
                raise
            commit_succeeded = True
        finally:
            # Unconditional flag reset — even if SIGINT fires between
            # the commit and the audit flush, the store does NOT
            # stay poisoned in ``_defer_commit=True``. L2 review H2.
            # After a commit the boxed events are logged from ``audit_outbox``
            # by the replay, so only the unboxed ones are handed over from
            # memory; after a rollback the outbox rows rolled back too, and the
            # replay is handed every discarded event.
            deferred = ([self._deferred_audits[i] for i in self._deferred_unboxed]
                        if commit_succeeded else list(self._deferred_audits))
            self._deferred_audits = []
            self._deferred_unboxed = []
            self._defer_commit = False

        if commit_succeeded and after_commit is not None:
            # BaseException on purpose, as for the audit replay below: nothing after the
            # commit may propagate, and a Ctrl+C here is not delivered.
            try:
                after_commit()
            except BaseException:
                try:
                    _LOG.warning(
                        "the batch's after_commit hook failed after a successful commit; "
                        "the DB is committed and the caller may proceed",
                        exc_info=True,
                    )
                except Exception:
                    pass

        # Commit succeeded. Flush deferred audits with exception
        # swallowing — the DB is already committed and the load-
        # bearing invariant is "successful batch exit ⇒ caller can
        # externalize files." An audit-flush exception here must not
        # propagate; it would trick the caller's ``except`` into
        # unlinking tmp files that represent committed state (L2 M2
        # / L1 audit-flush-destroys-committed-state path). Audit is
        # best-effort at this point; we trade a missing audit event
        # for durability of the actual wrap data.
        # ⛔ NOTHING BELOW THIS LINE MAY PROPAGATE (codex L3 HIGH, 2026-09-05).
        # The load-bearing invariant is "a successful ``_batch()`` exit means
        # the DB is committed and the caller may externalize files". The
        # per-event swallow inside ``_audit_log_after_commit`` is ``except
        # Exception``, so a ``KeyboardInterrupt`` or ``SystemExit`` raised
        # while replaying a deferred audit escaped the ``with`` block AFTER the
        # commit had landed. In ``validated_save_continuity`` that means
        # ``db_committed = True`` is never reached, and its ``except
        # BaseException`` then unlinks BOTH staged sidecars — destroying the
        # new continuity text while the wrap row and the episodes' wrap
        # assignments are durable. That handler's own comment says cleaning up
        # there "would destroy committed state permanently"; it was built for
        # ``Exception`` and this walks around it.
        # ⚠ THE COST, STATED: a Ctrl+C during this replay is not delivered.
        # The region is a few audit appends wide, and the trade is a deferred
        # interrupt against a permanently lost wrap. Deliberate.
        # A delete inside the batch owed its WAL clear (W3); pay it before the
        # replayed audit callbacks can see the frames (L3 r2 codex). Never raises.
        if commit_succeeded and self._wal_clear_owed:
            try:
                self._clear_wal_after_erasure()
            except BaseException:
                pass
        try:
            self._replay_deferred_audits(deferred, commit_succeeded)
        except BaseException:
            try:
                _LOG.warning(
                    "post-commit audit work failed after a successful batch "
                    "commit; the DB is committed and the caller may proceed",
                    exc_info=True,
                )
            except Exception:
                pass

    def _box_deferred_audit(self) -> None:
        """Generation 3: write the event just appended to ``_deferred_audits``
        as an ``audit_outbox`` row in the batch's transaction, so it commits
        with the batch's writes and a crash after the commit leaves it for the
        next flush instead of losing it. A payload JSON cannot hold stays in
        memory only (``_deferred_unboxed``), as before."""
        event, payload, kwargs, method, committed = self._deferred_audits[-1]
        if not self._box_audit_event(event, payload, kwargs, method=method,
                                     committed=committed):
            self._deferred_unboxed.append(len(self._deferred_audits) - 1)

    def _box_audit_event(
        self, event: str, payload: dict[str, Any] | None, kwargs: dict[str, Any],
        *, method: str, committed: str,
    ) -> bool:
        """One ``audit_outbox`` row in the caller's open transaction; False
        (nothing written) when the event is not JSON. The boxed sites are the
        batched pipeline, the identity writers (``save_continuity``),
        ``revert_wrap``, and a keyed ``record`` and
        ``wrap_started`` (integration L3 I3). Every other event fired outside a batch keeps the
        best-effort post-commit path: a loss there is counted, not prevented
        (spore-774: NOT EVERY LOSS IS RECORDED)."""
        try:
            event_json = json.dumps(
                {"event": event, "payload": payload, "kwargs": kwargs,
                 "method": method, "committed": committed},
                sort_keys=True,
            )
        except (TypeError, ValueError):
            return False
        self._conn.execute(
            "INSERT INTO audit_outbox (event_json, created_at) VALUES (?, ?)",
            (event_json, _now_utc()),
        )
        return True

    def outbox_requeue(self, row_id: int) -> Literal["delivered", "pending", "claimed", "dead"]:
        """Return one ``dead`` audit-outbox row to the queue, then flush.

        A row the flusher could not deliver within its attempts is retained as
        ``dead`` and its gap marker is in the audit chain; this is the only way
        back (outbox_claim_ack_design_1028.md, D5). The row goes ``pending``
        with a fresh attempt budget and is appended by the flush this call ends
        with, or by the next one. Its entry lands in the chain AFTER the rows
        that were delivered past it; it carries the ref its gap marker named, so
        a reader matches the two. If it dies again it is retained again: the
        failed attempts warn as any failed append does, but the final death
        raises nothing when its marker is already in the chain (a row that died
        with its marker still owed gets that marker on its second death), so
        the return value is how the caller learns it.

        Known edges. The flush that ends this call is the ordinary one: it
        delivers every deliverable row, not only this one. After a weekly
        rotation a second marker with the same ref can be appended on a second
        death (the duplicate scan reads the active file only). The duplicate
        scan starts at the row's first claim, kept on purpose so an entry an
        earlier attempt appended is still found. A flusher that outlived its
        lease while holding this row's marker (there is no heartbeat) can still
        append a marker for a row this call has since delivered. If the store
        fails or is closed during the flush (an ``on_audit_event`` callback
        closing it), the call raises AFTER the requeue committed: a retry then
        reports the row as not dead.

        Returns the row's state after the flush: ``"delivered"`` (the row is
        gone, its entry is in the chain), ``"pending"`` (not delivered yet, a
        later flush retries it; also the result when the audit sink is off),
        ``"claimed"`` (another flusher holds it now) or ``"dead"`` (it failed
        again, for good).

        Refused with :class:`StoreError` when the row does not exist, is not
        ``dead``, or is held by a flusher whose lease has not expired (retry
        after the lease), and inside ``_batch()``. Nothing is changed on a
        refusal. Not audited as its own event: the chain already shows the gap
        marker and, once delivered, the entry under the same ref.
        """
        if isinstance(row_id, bool) or not isinstance(row_id, int):
            raise TypeError(
                f"outbox_requeue: row_id must be an int, got {type(row_id).__name__}"
            )
        if self._defer_commit:
            raise StoreError(
                "Cannot outbox_requeue() while inside _batch() context",
                operation="outbox_requeue",
            )
        if not 0 < row_id < 1 << 63:  # SQLite's INTEGER range; nothing past it exists
            raise StoreError(f"no audit_outbox row {row_id}", operation="outbox_requeue")
        refusal: str | None = None
        with self._db_boundary("outbox_requeue"):
            # BEGIN IMMEDIATE before the read: a flusher claiming the row and this
            # call must not both act on the state they read.
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT state, claim_expires_at FROM audit_outbox WHERE id = ?",
                (row_id,),
            ).fetchone()
            if row is None:
                refusal = f"no audit_outbox row {row_id}"
            elif row[0] != "dead":
                refusal = f"audit_outbox row {row_id} is {row[0]}, not dead"
            elif row[1] is not None and row[1] > _now_utc():
                refusal = (
                    f"audit_outbox row {row_id} is held by a flusher until {row[1]}; "
                    "retry after the lease"
                )
            else:
                # claim_tail_seq and gap_logged stay: the first claim's tail still
                # bounds the duplicate scan, and the marker in the chain is a fact.
                self._conn.execute(
                    "UPDATE audit_outbox SET state = 'pending', attempts = 0, "
                    "claim_token = NULL, claim_expires_at = NULL, not_before = NULL, "
                    "dead_at = NULL WHERE id = ?",
                    (row_id,),
                )
            self._conn.commit()
        # A validation refusal is raised after the boundary (see _db_boundary).
        if refusal is not None:
            raise StoreError(refusal, operation="outbox_requeue")
        self._flush_audit_outbox()
        with self._db_boundary("outbox_requeue"):
            state = self._conn.execute(
                "SELECT state FROM audit_outbox WHERE id = ?", (row_id,)
            ).fetchone()
        return "delivered" if state is None else state[0]

    def _outbox_claim(
        self, *, tail_seq: int | None = None, limit: int = _OUTBOX_CLAIM_BATCH,
        max_id: int | None = None,
    ) -> list[_OutboxClaim]:
        """Claim up to ``limit`` ``audit_outbox`` rows for one flusher, oldest
        first, in ONE short ``BEGIN IMMEDIATE`` transaction; the caller does its
        file I/O after this returns, outside any transaction.

        Strict order, the head blocks: the claim walks ids upward and stops at
        the first row it cannot take (a ``claimed`` row whose lease has not
        expired, a ``pending`` row inside its backoff), so a later row is never
        handed out ahead of an unfinished earlier one. A ``dead`` row whose gap
        marker is not logged yet is returned as ``kind="gap"`` and counts as the
        head too; a dead row already marked is skipped. the batch's first claim has ``attempts`` bumped
        AT the claim, so a flusher that crashes on it still counts. A row whose
        ``attempts`` has already reached :data:`_OUTBOX_MAX_ATTEMPTS` becomes
        ``dead`` here (retained, never retried) and comes back as a gap row.
        ``tail_seq`` (the audit tail seq the caller read) is stored only on a
        row's first claim and kept across reclaims; ``max_id`` leaves rows
        queued after the caller began for its next flush. Returns ``[]`` when nothing
        is claimable, in a transaction the caller owns, or on a busy store
        (the rows stay for the next flush)."""
        if self._read_only or self._closed:
            return []
        try:
            if self._conn.in_transaction:
                return []
            self._conn.execute("BEGIN IMMEDIATE")
        except sqlite3.Error:
            return []
        token = uuid.uuid4().hex
        claims: list[_OutboxClaim] = []
        try:
            now = _now_utc()
            expires = _utc_after(_OUTBOX_CLAIM_TTL_SECONDS)
            rows = self._conn.execute(
                "SELECT id, event_json, state, attempts, claim_expires_at, "
                "not_before, claim_tail_seq, last_error, gap_logged, created_at "
                "FROM audit_outbox WHERE (state != 'dead' OR gap_logged = 0) "
                "AND id <= ? ORDER BY id LIMIT ?",
                (max_id if max_id is not None else 1 << 62, limit)).fetchall()
            for (row_id, event_json, state, attempts, claim_expires,
                 not_before, row_tail, last_error, _gap, created) in rows:
                if state in ("claimed", "dead") and claim_expires is not None \
                        and claim_expires > now:
                    break
                if state == "pending" and not_before is not None \
                        and not_before > now:
                    break
                if state == "dead":
                    # Its marker is owed; hold it so a second flusher does not
                    # race the same marker (the append is idempotent anyway).
                    self._conn.execute(
                        "UPDATE audit_outbox SET claim_token = ?, "
                        "claim_expires_at = ? WHERE id = ?",
                        (token, expires, row_id))
                    claims.append(_OutboxClaim(
                        row_id, token, event_json, attempts, row_tail,
                        "gap", last_error, False, created))
                    continue
                if attempts >= _OUTBOX_MAX_ATTEMPTS:
                    reason = (f"{_OUTBOX_EXHAUSTED} ({attempts})"
                              + (f": {last_error}" if last_error else ""))
                    self._conn.execute(
                        "UPDATE audit_outbox SET state = 'dead', dead_at = ?, "
                        "claim_token = ?, claim_expires_at = ?, last_error = ? "
                        "WHERE id = ?", (now, token, expires, reason, row_id))
                    claims.append(_OutboxClaim(
                        row_id, token, event_json, attempts, row_tail,
                        "gap", reason, False, created))
                    continue
                # Only the batch's head is charged an attempt (a gap row ahead
                # of it makes it a follower too): the rows behind it have not
                # been tried, and a flusher that dies on the head
                # must not age them toward dead. A row behind it that then
                # fails is charged by its nack.
                bump = 0 if claims else 1
                self._conn.execute(
                    "UPDATE audit_outbox SET state = 'claimed', "
                    "attempts = attempts + ?, claim_token = ?, "
                    "claim_expires_at = ?, not_before = NULL, "
                    "claim_tail_seq = COALESCE(claim_tail_seq, ?) WHERE id = ?",
                    (bump, token, expires, tail_seq, row_id))
                claims.append(_OutboxClaim(
                    row_id, token, event_json, attempts + bump,
                    row_tail if row_tail is not None else tail_seq,
                    "event", None, bool(bump), created))
            self._conn.commit()
        except Exception:
            self._rollback_quietly()
            try:
                _LOG.warning("audit outbox claim failed; its rows stay for the "
                             "next flush", exc_info=True)
            except Exception:
                pass
            return []
        except BaseException:
            self._rollback_quietly()
            raise
        return claims

    def _outbox_ack(self, claim: _OutboxClaim, *, delivered: bool = False) -> bool:
        """Acknowledge a claimed row once its event is in the audit log: a
        token-checked delete (a gap row is marked ``gap_logged`` and kept,
        unless ``delivered``: its event was found in the log after all).
        ``True`` when this claim still held the row; ``False`` means the claim
        was lost (it expired and another flusher took or finished the row), a
        no-op the caller reports and does not repeat. Commits its own short
        transaction. A busy or failing store counts as a lost claim: the event
        is in the log, and the reclaim finds it by its ref."""
        try:
            if self._conn.in_transaction:
                return False
            if claim.kind == "gap" and delivered:
                # An exhausted row whose entry turned out to be in the log: it
                # was delivered, so there is no gap to keep.
                cur = self._conn.execute(
                    "DELETE FROM audit_outbox "
                    "WHERE id = ? AND claim_token = ? AND state = 'dead'",
                    (claim.id, claim.token))
            elif claim.kind == "gap":
                cur = self._conn.execute(
                    "UPDATE audit_outbox SET gap_logged = 1, "
                    "claim_token = NULL, claim_expires_at = NULL "
                    "WHERE id = ? AND claim_token = ? AND state = 'dead'",
                    (claim.id, claim.token))
            else:
                cur = self._conn.execute(
                    "DELETE FROM audit_outbox "
                    "WHERE id = ? AND claim_token = ? AND state = 'claimed'",
                    (claim.id, claim.token))
            self._conn.commit()
            return cur.rowcount == 1
        except sqlite3.Error:
            self._rollback_quietly()
            return False

    def _outbox_nack(
        self, claim: _OutboxClaim, error: BaseException | str, *, counted: bool = True,
    ) -> bool:
        """Release a claimed row back to ``pending`` after a failed append,
        with the error kept and a retry backoff of ``2**attempts`` seconds
        (capped at :data:`_OUTBOX_BACKOFF_CAP_SECONDS`). ``attempts`` was
        counted at the claim when the row headed its batch, else here;
        ``counted=False`` takes any claim-time attempt back (the failure was
        the sink's or an interrupt, not the row's), and the backoff then stays
        at its first step. Token-checked like
        :meth:`_outbox_ack`; ``False`` when the claim was lost."""
        try:
            if self._conn.in_transaction:
                return False
            net = (1 if counted else 0) - (1 if claim.bumped else 0)
            step = max(claim.attempts + net, 1) if counted else 1
            delay = min(_OUTBOX_BACKOFF_CAP_SECONDS, 2 ** step)
            cur = self._conn.execute(
                "UPDATE audit_outbox SET state = 'pending', claim_token = NULL, "
                "claim_expires_at = NULL, not_before = ?, last_error = ?, "
                "attempts = MAX(attempts + ?, 0) "
                "WHERE id = ? AND claim_token = ? AND state = 'claimed'",
                (_utc_after(delay), repr(error)[:500], net, claim.id, claim.token))
            self._conn.commit()
            return cur.rowcount == 1
        except sqlite3.Error:
            self._rollback_quietly()
            return False

    def _outbox_release(self, claim: _OutboxClaim) -> bool:
        """Give back a claimed row the flusher never attempted (it stopped at an
        earlier row that failed): ``pending`` again with the claim's attempt
        UNcounted, so a row behind a poison head is not aged toward ``dead`` by
        claims that never tried it. Token-checked; ``False`` when the claim was
        lost. A ``gap`` claim is released by letting its lease expire."""
        try:
            if self._conn.in_transaction or claim.kind != "event":
                return False
            cur = self._conn.execute(
                "UPDATE audit_outbox SET state = 'pending', "
                "attempts = MAX(attempts - ?, 0), claim_token = NULL, "
                "claim_expires_at = NULL WHERE id = ? AND claim_token = ? "
                "AND state = 'claimed'",
                (1 if claim.bumped else 0, claim.id, claim.token))
            self._conn.commit()
            return cur.rowcount == 1
        except sqlite3.Error:
            self._rollback_quietly()
            return False

    def _outbox_mark_dead(self, claim: _OutboxClaim, reason: str) -> _OutboxClaim | None:
        """Retire a claimed row that can never be delivered (its ``event_json``
        does not parse): ``dead``, retained, never retried. Returns the claim as
        a ``kind="gap"`` row for the caller to log the gap marker with, or
        ``None`` when the claim was lost."""
        try:
            if self._conn.in_transaction:
                return None
            cur = self._conn.execute(
                "UPDATE audit_outbox SET state = 'dead', dead_at = ?, "
                "last_error = ? WHERE id = ? AND claim_token = ? "
                "AND state = 'claimed'",
                (_now_utc(), reason[:500], claim.id, claim.token))
            self._conn.commit()
            if cur.rowcount != 1:
                return None
        except sqlite3.Error:
            self._rollback_quietly()
            return None
        return claim._replace(kind="gap", reason=reason)

    def _flush_audit_outbox(self, *, contain_terminal: bool = False) -> None:
        """Append every deliverable ``audit_outbox`` event to the audit log in
        id order: CLAIM a batch in one short transaction, append each event
        with :meth:`AuditTrail._append_once` outside any transaction, ACK it by a
        token-checked delete, and only then hand a newly appended entry to the
        ``on_audit_event`` callback. Nothing here holds the store's write lock
        across file I/O or a callback, so a callback may write the store.

        Order among QUEUED events is the emit order: the first failed row ends
        the flush (the rows behind it are released uncounted), and a later row
        is never claimed past an earlier unfinished one. Events that never enter
        the outbox (``_box_audit_event`` lists the boxed sites) are appended
        directly, so they can land ahead of rows still queued. A boxed write a
        callback makes while this flush still holds the batch's later claims is
        turned back by them and delivered by this flush: it re-reads the
        table's end before it returns. A failed append is a counted failure and the
        row goes back to ``pending`` with a backoff. A sink failure (``OSError``)
        or an interrupt is retried without counting toward dead; a row the
        append itself refuses is ``dead`` after ``_OUTBOX_MAX_ATTEMPTS`` claims:
        retained, never retried, with an ``outbox_gap`` entry in the chain
        naming its ref. A row that does not parse goes straight to dead the
        same way. A flusher that
        dies between an append and its ack leaves the row claimed; the reclaim
        finds the entry by its ``outbox_ref`` and acks without appending again.

        Never raises an ``Exception``: it runs after a commit and at open. A
        ``SystemExit`` or ``KeyboardInterrupt`` from an append or the callback
        propagates once the claim's rows are settled, as on every unbatched
        post-commit path; ``contain_terminal=True`` is the batched replay's mode,
        which stops there without raising and owns the suppression
        (``_replay_deferred_audits``).

        A callback that writes a boxed event for every entry it receives
        re-enters this flush for each one and does not end; it must write
        conditionally.

        Known edges: no heartbeat (a holder that outlives its lease,
        ``_OUTBOX_CLAIM_TTL_SECONDS``, is handled by the ref check at append and the token check at ack); the
        callback is at-most-once per newly appended entry; payloads round-trip
        JSON (tuples become lists); a duplicate across a weekly audit-file
        rotation keeps its ref (:meth:`AuditTrail._append_once`)."""
        if self._audit is None or self._read_only or self._closed:
            return
        if self._outbox_flush_depth:
            # Nested in a callback's write: the outer flush may hold the claims
            # this one was just turned back by, and it snapshotted its last id
            # before this row existed. Ask it to look at the table's end again.
            self._outbox_reflush = True
        try:
            if self._conn.in_transaction:
                return
            # The head decides: a claim never passes an unfinished earlier row,
            # so when the oldest unfinished row is in backoff or under a live
            # lease no claim can succeed and none takes the write lock.
            head = self._conn.execute(
                "SELECT state, not_before, claim_expires_at FROM audit_outbox "
                "WHERE state != 'dead' OR gap_logged = 0 ORDER BY id LIMIT 1"
            ).fetchone()
            if head is None:
                return
            now = _now_utc()
            state, not_before, lease = head
            if state == "pending":
                if not_before is not None and not_before > now:
                    return
            elif lease is not None and lease > now:
                return
            last_id = self._conn.execute(
                "SELECT MAX(id) FROM audit_outbox").fetchone()[0]
            if last_id is None:
                return  # another flusher emptied the table since the head read
        except sqlite3.Error as exc:
            # Busy or absent: the rows stay for the next batch or open; a
            # long-lived process that never batches again delays them. A table
            # of an earlier shape (a groundwork dev copy) never flushes, so that
            # one is counted and warned, not left looking healthy.
            if ("no such column" in str(exc)
                    and str(self._sidecar_base) not in _OUTBOX_SHAPE_REPORTED):
                _OUTBOX_SHAPE_REPORTED.add(str(self._sidecar_base))
                self._note_outbox_row_failure(
                    0, exc, kept=True, method="audit outbox",
                    committed="a queued audit event")
            return
        terminal: BaseException | None = None
        try:
            self._outbox_flush_depth += 1
            progressed = True
            while terminal is None:
                if not progressed:
                    # Nothing left under the snapshot. A nested flush that was
                    # turned back by this one's claims asked for another look at
                    # the table's end (a boxed write from a callback).
                    if not self._outbox_reflush:
                        break
                    self._outbox_reflush = False
                    newest = self._conn.execute(
                        "SELECT MAX(id) FROM audit_outbox").fetchone()[0]
                    if newest is None:
                        break
                    last_id = newest
                progressed = False
                try:
                    tail: int | None = self._audit._tail_seq()
                except Exception:
                    tail = None  # the append refuses and counts it; the claim waits
                claims = self._outbox_claim(tail_seq=tail, max_id=last_id)
                for position, claim in enumerate(claims):
                    try:
                        delivered = self._deliver_outbox_claim(claim)
                    except Exception:
                        # Not a sink failure (those are settled inside): a bug.
                        # Log it, give the rest back, end the flush; the row's
                        # lease lapses and its attempt is already counted.
                        try:
                            _LOG.warning("audit outbox row %s: delivery failed",
                                         claim.id, exc_info=True)
                        except Exception:
                            pass
                        self._release_outbox_claims(claims[position + 1:])
                        break
                    except BaseException as exc:
                        # An interrupt or exit: settle the rest, then re-raise
                        # (or stop quietly in the batched replay).
                        self._release_outbox_claims(claims[position + 1:])
                        terminal = exc
                        break
                    if not delivered:
                        self._release_outbox_claims(claims[position + 1:])
                        break
                    progressed = True
                else:
                    continue  # the whole batch delivered: claim the next one
                break
        except Exception:
            try:
                _LOG.warning("audit outbox flush failed; its rows stay for the "
                             "next flush", exc_info=True)
            except Exception:
                pass
        finally:
            self._outbox_flush_depth = max(self._outbox_flush_depth - 1, 0)
            if not self._outbox_flush_depth:
                self._outbox_reflush = False
            try:
                # An interrupt between a statement and its commit leaves a
                # transaction open; nothing here may hold one past the flush.
                if self._conn.in_transaction:
                    self._rollback_quietly()
            except Exception:
                pass
            try:
                self._persist_audit_health()
            except Exception:
                pass
        if terminal is not None and not contain_terminal:
            raise terminal

    def _release_outbox_claims(self, claims: list[_OutboxClaim]) -> None:
        """Give back claimed rows this flush never reached, attempts uncounted."""
        for claim in claims:
            try:
                self._outbox_release(claim)
            except Exception:
                pass

    @staticmethod
    def _outbox_ref(row_id: int, event_json: str) -> str:
        """The stable name an audit entry carries for its outbox row: the id and
        the first 16 hex of the event's sha256, so a restored database that
        re-emits a low id with a different event does not match (design D4)."""
        return f"{row_id}:{hashlib.sha256(event_json.encode('utf-8')).hexdigest()[:16]}"

    def _deliver_outbox_claim(self, claim: _OutboxClaim) -> bool:
        """Append one claimed row (or its gap marker), ack it, then run the
        callback for a newly appended entry. ``True`` when the flush may go on
        to the next row, ``False`` when this row failed and ends it. A terminal
        exception propagates to :meth:`_flush_audit_outbox` after the row is
        released."""
        assert self._audit is not None
        if claim.kind == "event":
            try:
                entry = json.loads(claim.event_json)
                event, payload = entry["event"], entry["payload"]
                method, committed = entry["method"], entry["committed"]
                kwargs = dict(entry["kwargs"])
                actor = kwargs.pop("actor", "agent")
                if kwargs or not isinstance(event, str):
                    raise ValueError(f"unexpected audit fields {sorted(kwargs)}")
                if payload is not None and not isinstance(payload, dict):
                    raise TypeError("payload is not an object")
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                gap = self._outbox_mark_dead(claim, f"unreadable event: {exc!r}")
                if gap is None:
                    return True  # the claim was lost; the holder settles the row
                return self._deliver_outbox_claim(gap)
            ref = self._outbox_ref(claim.id, claim.event_json)
            try:
                logged, appended = self._audit._append_once(
                    event, payload if payload is not None else {}, actor,
                    ref=ref, since_seq=claim.tail_seq, since_ts=claim.created_at)
            except BaseException as exc:
                # A sink failure (disk full, a lock timeout, a quarantined
                # manifest are all OSError) or an interrupt is not this row's
                # fault: the retry is not counted toward dead, so an outage
                # cannot kill the queue. A row the append refuses itself
                # (a payload it will not take) is counted.
                self._outbox_nack(
                    claim, exc,
                    counted=isinstance(exc, Exception) and not isinstance(exc, OSError))
                self._note_outbox_row_failure(
                    claim.id, exc, kept=True, method=method, committed=committed)
                if not isinstance(exc, Exception):
                    raise
                return False
        else:
            dead_ref = self._outbox_ref(claim.id, claim.event_json)
            reason = claim.reason or "undeliverable"
            if reason.startswith(_OUTBOX_EXHAUSTED):
                # Its last attempt may have appended and then lost its ack: look
                # for the entry before calling the event undelivered.
                try:
                    name = json.loads(claim.event_json)["event"]
                    found = self._audit._contains_ref(
                        name, dead_ref, claim.tail_seq, claim.created_at)
                except Exception as exc:
                    # Cannot tell whether it landed: the row stays dead and
                    # owed, its lease lapses, and a later flush looks again.
                    self._note_outbox_row_failure(
                        claim.id, exc, kept=True, method="outbox_gap",
                        committed="a dead outbox row")
                    return False
                if found is not None:
                    self._outbox_ack(claim, delivered=True)
                    return True
            try:
                logged, appended = self._audit._append_once(
                    "outbox_gap",
                    {"dead_ref": dead_ref, "attempts": claim.attempts,
                     "reason": reason[:500]},
                    "agent", ref=f"gap:{dead_ref}", since_seq=claim.tail_seq,
                    since_ts=claim.created_at)
            except BaseException as exc:
                # The row stays dead with its marker owed: its lease lapses
                # and a later flush writes the marker before any row behind it.
                self._note_outbox_row_failure(
                    claim.id, exc, kept=True, method="outbox_gap",
                    committed="a dead outbox row")
                if not isinstance(exc, Exception):
                    raise
                return False
            if appended:
                self._note_outbox_row_failure(
                    claim.id, RuntimeError(reason), kept=False,
                    method="outbox_gap", committed="a dead outbox row")
        if not self._outbox_ack(claim):
            try:
                _LOG.warning("audit outbox row %s: the claim was lost before its "
                             "acknowledge (another flusher took it); entry %s",
                             claim.id, "kept" if not appended else "appended")
            except Exception:
                pass
        if appended:
            self._audit._notify(logged)
        return True

    def _note_outbox_row_failure(
        self, row_id: int, exc: BaseException, *, kept: bool,
        method: str = "audit outbox", committed: str = "an audit event",
    ) -> None:
        """Report an ``audit_outbox`` row that did not reach the chain: counted
        in ``audit_write_failures``, kept in ``last failure``, logged and
        warned, the same four channels as every post-commit append failure.
        ``kept=True`` is a failed attempt (the row is retried, nothing is lost
        yet); ``kept=False`` is a row that went dead, whose loss the chain
        records as an ``outbox_gap`` entry, so no ``dropped_before`` count is
        added for either."""
        what = "failed to append" if kept else "is dead and was not delivered"
        fate = "retried after a backoff" if kept else "retained as dead, gap logged"
        when = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        self._audit_write_failures += 1
        self._audit_failures_unpersisted += 1
        self._audit_last_failure = (
            f"audit_outbox row {row_id}: {what} ({exc!r}) at {when}")
        try:
            _LOG.warning("audit outbox row %s: %s (%r); %s", row_id, what, exc, fate)
        except Exception:
            pass
        try:
            if kept:
                # The wording every failed post-commit append has used (the
                # tests and operators match on COMMITTED), plus the retry.
                text = (
                    f"{method}: {committed} COMMITTED, but its audit event "
                    f"could not be written ({exc!r}). The store state is "
                    "correct; the audit trail is missing this event until a "
                    f"flush appends it (audit_outbox row {row_id}, {fate}). "
                    "Investigate the audit sink before relying on the trail "
                    "for this window."
                )
            else:
                text = (
                    f"anneal-memory: audit_outbox row {row_id}: {what} "
                    f"({exc!r}); {fate}. The audit trail is missing that "
                    "event (an outbox_gap entry marks where)."
                )
            warnings.warn(text, UserWarning, stacklevel=4)
        except Exception:
            pass

    def _replay_deferred_audits(
        self, deferred: list[Any], commit_succeeded: bool
    ) -> None:
        """Post-commit audit replay + the health flush. See ``_batch()``.

        Split out so the whole post-commit region sits under ONE
        ``except BaseException`` at its single call site, rather than relying
        on every statement inside it to be individually non-raising.
        """
        # ⛔ PER EVENT, AND THE LOOP CONTINUES (codex L3 MED, 2026-09-06).
        # A terminal exception escaping ONE event used to abandon every event
        # after it: measured with four committed deferred events, an interrupt
        # on the first left events two through four never attempted and never
        # counted, while the batch reported success. Two routes reach it — the
        # sink raising, and ``_persist_audit_health`` re-raising ``SystemExit``
        # from inside the recording handler.
        # ⚠ THIS SITE OWNS THE SUPPRESSION POLICY, deliberately.
        # ``_audit_log_after_commit`` propagates ``SystemExit`` so an ordinary
        # post-commit call cannot eat a termination request; the batched path
        # is the ONE place where a raise makes the caller read a committed wrap
        # as failed and unlink its staged sidecars. So it is suppressed HERE,
        # visibly, rather than by the shared handler on everyone's behalf.
        try:
            if commit_succeeded and self._audit is not None:
                # Generation 3: the batch's boxed events (and any a crash left)
                # come out of ``audit_outbox`` first, in id order.
                self._flush_audit_outbox(contain_terminal=True)
                for event, payload, kwargs, origin_method, origin_committed in deferred:
                    # The "future pass" this loop's comment promised: routed
                    # through the shared after-commit helper, so a failed flush
                    # now warns instead of vanishing, and continues flushing the
                    # rest exactly as before.
                    try:
                        self._audit_log_after_commit(
                            event,
                            payload,
                            method=origin_method,
                            committed=origin_committed,
                            # ⚠ NOT the default 3. ``_batch`` is a @contextmanager, so
                            # at flush time frame 3 is ``contextlib.__exit__`` — every
                            # batch-flush warning was attributed to
                            # ``contextlib.py:148`` (measured 2026-09-04), pointing the
                            # operator at stdlib AND keying Python's per-location dedup
                            # registry there, collapsing every such failure
                            # process-wide into one warning at a bogus location. There
                            # is no meaningful user frame for a deferred replay, so
                            # attribute it here.
                            stacklevel=1,
                            # Already past the commit and past the _defer_commit reset;
                            # re-queueing would be a loop.
                            batch_aware=False,
                            **kwargs,
                        )
                    except BaseException:
                        # Already recorded by the four channels
                        # inside that method. Continue, so one bad
                        # event does not cost the rest of the queue.
                        continue
        finally:
            # ``finally`` so the health flush still lands if the loop exits
            # abnormally — it is the only thing that makes the recorded count
            # outlive this process.

            # ⛔ FLUSH POINT 2 OF 3. Nothing above this line is guaranteed to
            # persist a degraded-audit delta that was deferred INSIDE the batch.
            # ``_persist_audit_health`` refuses to commit while a caller owns the
            # transaction, so an audit failure on a non-batch-aware path (
            # ``save_continuity`` is the live one) leaves its delta pending; the
            # only other flush is the failure handler itself, which needs a LATER
            # failure that happens to land outside a transaction. A sink that
            # heals before the batch exits produces neither, and the count dies
            # with the process while README/types.py/CHANGELOG all promise it is
            # durable. MEASURED 2026-09-05: after-reopen 0 without this line, 1
            # with it. The batch's transaction is closed by the time this runs —
            # ``_batch()`` does its outer commit and resets ``_defer_commit`` in a
            # ``finally`` BEFORE calling this method — so this is a legal place to
            # own one. (Said of ``_batch()``, not of the lines above: this moved
            # out of ``_batch()`` on 2026-09-05 when the whole post-commit region
            # was put under one ``except BaseException`` there.)
            self._persist_audit_health()

    # -- 10.5c.5 L3 fix: unique tmp sidecar filename pattern.
    #
    # Two concurrent ``validated_save_continuity`` calls would race on
    # a fixed ``*.md.tmp`` / ``*.json.tmp`` path — Process B's write
    # could overwrite Process A's content before Process A renames,
    # silently externalizing the wrong continuity text. The CAS token
    # closes the DB race but happens AFTER Phase 1 tmp writes; the
    # filesystem race is a distinct failure mode all three L3
    # reviewers flagged independently (complement F1, gemini, contrarian F2).
    #
    # Fix (reconciled, AM-CONTLOCK L3 codex HIGH): the canonical pipeline
    # passes a ``<token12>-<uuid8>`` PAIR ID as the suffix. The ``<uuid8>``
    # restores per-attempt uniqueness (so two concurrent saves never share a
    # tmp path — each renames its own); the ``<token12>`` prefix preserves
    # Fix #19's recovery pairing (continuity + meta of one save share the
    # full pair id) and the Fix #21 active-wrap filter (which matches on the
    # token prefix). An earlier revision used a fresh full uuid (unique but
    # unpaired); Fix #19 then made it the bare token (paired but NOT unique,
    # re-opening this race) — the pair id is both. The suffix pattern stays
    # globbable for startup orphan detection and operator recovery.
    _TMP_CONTINUITY_GLOB = "*.md.tmp"
    _TMP_META_GLOB = "*.json.tmp"

    def _continuity_tmp_path(self, token_hex: str | None = None) -> Path:
        """Return a tmp sidecar path for continuity writes.

        Pattern: ``<continuity_stem>.<suffix>.md.tmp`` (sits beside the real
        continuity file). The suffix is either a provided value (the canonical
        pipeline passes a ``<token12>-<uuid8>`` pair id — see below) or a fresh
        ``uuid.uuid4()`` hex slice for the legacy standalone caller path.

        **Pairing + uniqueness (10.5c.5 L3 Fix #19 + AM-CONTLOCK L3, codex
        HIGH).** When called from the canonical pipeline, both
        ``_prepare_continuity_write`` and ``_prepare_meta_write`` pass the SAME
        ``<token12>-<uuid8>`` pair id, so the two tmp files share an identifying
        suffix (``mystore.continuity.<pair>.md.tmp`` +
        ``mystore.meta.<pair>.json.tmp``) AND the per-attempt ``<uuid8>`` makes a
        same-path collision between two concurrent saves negligibly unlikely
        (probabilistic, not impossible — see ``validated_save_continuity``'s
        note). Operators pair files by the full suffix; the orphan-detector
        matches an in-flight wrap by the ``<token12>`` prefix (the part before
        ``-``).
        """
        suffix = token_hex or uuid.uuid4().hex[:12]
        final = self.continuity_path
        return final.with_name(f"{final.stem}.{suffix}.md.tmp")

    def _meta_tmp_path(self, token_hex: str | None = None) -> Path:
        """Return a tmp sidecar path for meta writes.

        Same pairing+uniqueness semantics as
        :meth:`_continuity_tmp_path`; callers in the canonical pipeline pass the
        SAME ``<token12>-<uuid8>`` pair id so continuity and meta tmp files
        share an identifying suffix while staying unique per save attempt.
        10.5c.5 L3 Fix #19 + AM-CONTLOCK L3.
        """
        suffix = token_hex or uuid.uuid4().hex[:12]
        final = self.meta_path
        return final.with_name(f"{final.stem}.{suffix}.json.tmp")

    def _find_orphan_tmp_files(self) -> list[Path]:
        """Return list of orphan tmp sidecars from prior crashed pipelines.

        A crashed ``validated_save_continuity`` between DB commit and
        file rename leaves tmp sidecars on disk that MAY hold committed
        content (a crash-before-rename orphan) OR may be a concurrent
        save's uncommitted debris (the per-attempt ``<token12>-<uuid8>``
        pair-id suffix keeps the two distinguishable + non-racy). This
        helper globs the continuity / meta sidecar directories for any
        matching tmp files and returns them sorted; classifying + recovering
        them is a MANUAL provenance judgment (see :meth:`_warn_orphan_tmp_files`
        for the content_hash check and the do-not-blind-delete guidance).

        **Active-wrap filtering (10.5c.5 L3 Fix #21, codex MEDIUM):**
        tmp files whose embedded token matches the currently-active
        ``wrap_token`` metadata are NOT treated as orphans — they
        belong to an in-flight pipeline that hasn't reached Phase 3
        renames yet. Filtering these out avoids a false-positive
        warning when a second Store instance opens the same DB
        during another writer's batch window. The post-commit
        pre-rename window (microseconds) still produces false
        positives because ``wrap_completed`` cleared the metadata
        token before the rename happened — that narrow case is
        accepted as documented residual risk.

        Returns:
            List of orphan tmp sidecar Paths, continuity-first then
            meta, sorted within each class for deterministic output.
            Empty list when the store is clean or when all detected
            tmp files belong to an active wrap.
        """
        # Read current active wrap token (if any) so we can filter
        # out in-flight tmps. 12-char prefix because that's what the
        # tmp filenames embed.
        active_token = self._get_metadata("wrap_token") or ""
        active_prefix = active_token[:12] if active_token else ""

        candidates: list[Path] = []
        cont_parent = self.continuity_path.parent
        cont_stem = self.continuity_path.stem  # e.g. "mystore.continuity"
        if cont_parent.exists():
            candidates.extend(
                sorted(
                    cont_parent.glob(f"{glob.escape(cont_stem)}.*.md.tmp")
                )
            )
        meta_parent = self.meta_path.parent
        meta_stem = self.meta_path.stem  # e.g. "mystore.meta"
        if meta_parent.exists():
            candidates.extend(
                sorted(
                    meta_parent.glob(f"{glob.escape(meta_stem)}.*.json.tmp")
                )
            )

        # Filter out tmp files whose embedded token matches the
        # currently-active wrap — those belong to an in-flight
        # pipeline, not a crashed one. The embedded suffix is a
        # ``<token12>-<uuid8>`` pair id (AM-CONTLOCK L3); the active wrap is
        # known only by its token PREFIX, so match on the prefix component.
        # Legacy token-only tmps (no ``-``) compare whole, unchanged.
        if not active_prefix:
            return candidates
        return [
            c for c in candidates
            if self._token_from_orphan(c).split("-", 1)[0] != active_prefix
        ]

    def _orphan_recovery_verdict(
        self, pair_id: str, cont_orphan: Path | None
    ) -> tuple[RecoveryVerdict, int | None]:
        """Classify an orphan tmp group against the durable recovery oracle.

        AM-SNAPSHOT ①. Each wrap records its continuity ``content_hash`` and the
        ``<token12>-<uuid8>`` ``pair_id`` of its tmp sidecars in the wraps row,
        atomically with the wrap's Phase-2 commit — durable the instant the wrap
        commits, BEFORE the Phase-3 rename and BEFORE Phase 4's
        ``continuity_saved`` audit event. So even a crash-before-rename (no audit
        event) leaves an exact oracle. Returns ``(verdict, wrap_id)``:

        * ``"committed_verified"`` — a committed wrap recorded this pair id AND
          the continuity tmp's sha256 matches that wrap's recorded
          ``content_hash``. Positive proof the tmp holds committed content;
          finishing the rename is safe.
        * ``"committed_unverifiable"`` — a committed wrap recorded this pair id
          but there is no readable continuity tmp to hash (a meta-only group, an
          unreadable tmp, or a pre-① committed wrap with a NULL ``content_hash``
          that happens to share the id). The continuity was likely already
          renamed; recovery is the meta sidecar.
        * ``"committed_hash_mismatch"`` — a committed wrap recorded this pair id,
          but the continuity tmp's hash does NOT match its recorded hash — a torn
          write (crash mid-write before the fsync) or a modified tmp. Do NOT
          finish blindly; preserve and inspect.
        * ``"debris"`` — NO committed wrap recorded this exact pair id, and the
          suffix is the NEW ``<token12>-<uuid8>`` format (so ①-era code would
          have recorded it on commit). The save did not commit (a concurrent CAS
          loser, or a crash before the DB commit). Safe to discard.
        * ``"inconclusive"`` — the oracle cannot speak: a legacy-format suffix
          (``<12hex>``, no ``-``) predating the oracle, an ``"unknown"`` suffix,
          or a query error on a store predating the recovery columns. Falls back
          to the conservative manual-provenance path.

        Read-only; never mutates the store. Cheap — runs once per orphan group at
        store open, only when orphans exist (rare).
        """
        try:
            # pair_id is the lookup key. ORDER BY id DESC LIMIT 1 is a defensive
            # newest-wins tie-break: pair_id has no UNIQUE constraint, but a
            # collision needs two saves sharing the same <token12>-<uuid8> (~2^-32
            # birthday odds, an openly-accepted residual — see
            # validated_save_continuity). A NULL pair_id (legacy / direct
            # wrap_completed rows) can never match a concrete ``?`` under SQL NULL
            # semantics — load-bearing: those rows can't be falsely matched.
            row = self._conn.execute(
                "SELECT id, content_hash FROM wraps WHERE pair_id = ? "
                "ORDER BY id DESC LIMIT 1",
                (pair_id,),
            ).fetchone()
        except sqlite3.Error:
            # Legacy store opened without the recovery columns (e.g. a raw DB
            # constructed outside the canonical __init__ migration). Degrade to
            # the manual path rather than faulting the orphan warning.
            return ("inconclusive", None)

        if row is None:
            # No committed wrap claimed this exact pair id. Classify as debris
            # ONLY when the suffix is the exact ①-era <token12>-<uuid8> form —
            # ①-era code writes that pair_id on EVERY commit, so its absence from
            # wraps is authoritative (the save did not commit). Any other shape
            # (a legacy <12hex> suffix, "unknown", a malformed/future form)
            # predates or sits outside the oracle and routes to inconclusive — a
            # structural match that fails CLOSED on the dangerous direction (never
            # a false "safe to rm"). structural_invariants_beat_discipline.
            if _NEW_FORMAT_PAIR_ID_RE.fullmatch(pair_id):
                return ("debris", None)
            return ("inconclusive", None)

        wrap_id = int(row["id"])
        recorded_hash = row["content_hash"]
        if recorded_hash is None or cont_orphan is None:
            return ("committed_unverifiable", wrap_id)
        try:
            actual_hash = hashlib.sha256(cont_orphan.read_bytes()).hexdigest()
        except OSError:
            return ("committed_unverifiable", wrap_id)
        if actual_hash == recorded_hash:
            return ("committed_verified", wrap_id)
        return ("committed_hash_mismatch", wrap_id)

    def _warn_orphan_tmp_files(self) -> None:
        """Emit a ``warnings.warn`` for each orphan tmp sidecar found.

        Called from :meth:`__init__` before any pipeline activity
        runs. The warning text lays out a MANUAL provenance check (the
        content_hash match that proves committed content vs. a concurrent
        loser's debris) rather than a blind ``mv`` — see the emitted text.
        Programmatic callers that filter warnings are unaffected; the
        detection is best-effort and non-breaking.

        AM-SNAPSHOT ①: the per-wrap content-hash + pair-id recovery oracle (the
        ``wraps.content_hash`` / ``wraps.pair_id`` columns, written atomically
        with the wrap in Phase 2) makes the warning SELF-CLASSIFYING — each
        orphan group is labelled committed-and-verified / committed-but-
        unverifiable / hash-mismatch / uncommitted-debris / inconclusive (legacy
        store), with the exact recovery or removal command. Still does NOT delete
        OR restore the files — the verdict is confident, but acting on it stays
        the operator's explicit decision (never auto-rename, never auto-unlink).
        """
        orphans = self._find_orphan_tmp_files()
        if not orphans:
            return

        # Group orphans by their embedded PAIR ID so paired continuity + meta
        # tmp files surface as a single warning. The pipeline writes both tmp
        # files with the SAME ``<token12>-<uuid8>`` pair id (10.5c.5 L3 Fix #19
        # + AM-CONTLOCK L3), so operators recovering multiple crashed wraps can
        # match them exactly: the `.md.tmp` with pair P pairs with the
        # `.json.tmp` with pair P — and two distinct crashed saves that happened
        # to share a wrap-token prefix stay SEPARATE groups (different uuid),
        # not wrongly merged. Without this grouping, N crashed wraps would emit
        # 2N unrelated warnings with no pairing information. 10.5c.5 L3 Fix #20.
        groups: dict[str, dict[str, Path]] = {}
        for orphan in orphans:
            pair_id = self._token_from_orphan(orphan)
            bucket = groups.setdefault(pair_id, {})
            if orphan.name.endswith(".md.tmp"):
                bucket["cont"] = orphan
            elif orphan.name.endswith(".json.tmp"):
                bucket["meta"] = orphan

        for pair_id, files in groups.items():
            token = pair_id.split("-", 1)[0]  # the wrap-token prefix (for the audit hint)
            cont_orphan = files.get("cont")
            meta_orphan = files.get("meta")
            pair_desc_parts = []
            recovery_parts = []
            if cont_orphan is not None:
                cont_final = self._final_path_for_orphan(cont_orphan)
                pair_desc_parts.append(f"continuity: {cont_orphan}")
                recovery_parts.append(f"mv '{cont_orphan}' '{cont_final}'")
            if meta_orphan is not None:
                meta_final = self._final_path_for_orphan(meta_orphan)
                pair_desc_parts.append(f"meta: {meta_orphan}")
                recovery_parts.append(f"mv '{meta_orphan}' '{meta_final}'")
            pair_desc = " + ".join(pair_desc_parts)
            recovery_cmd = " && ".join(recovery_parts)
            remove_cmd = " && ".join(
                f"rm '{p}'" for p in (cont_orphan, meta_orphan) if p is not None
            )
            missing = ""
            if cont_orphan is None:
                missing = (
                    " (NOTE: no paired continuity tmp found — "
                    "only the meta sidecar is present; recovery "
                    "may be incomplete.)"
                )
            elif meta_orphan is None:
                missing = (
                    " (NOTE: no paired meta tmp found — only the "
                    "continuity file is present; recovery may be "
                    "incomplete — the meta sidecar will stay "
                    "stale after recovery.)"
                )
            # AM-SNAPSHOT ①: the durable per-commit content-hash + pair-id oracle
            # (recorded in the wraps row inside Phase 2 — before the rename,
            # before the Phase-4 audit) makes this SELF-CLASSIFYING. The warning
            # now states a CONFIDENT provenance verdict instead of the old "audit
            # data alone can't decide, judge by hand." The ACTION still stays the
            # operator's: this code never auto-renames or auto-unlinks. A verdict
            # acted on blindly is the over-correction the manual path guarded
            # against (a_fix_can_overcorrect_into_a_worse_failure_mode) — so even
            # "debris" only ever yields a SUGGESTED ``rm``, never an unlink here.
            verdict, wrap_id = self._orphan_recovery_verdict(pair_id, cont_orphan)
            if verdict == "committed_verified":
                msg = (
                    f"anneal-memory: orphan tmp sidecar(s) for wrap token prefix "
                    f"'{token}' hold COMMITTED CONTENT awaiting externalization — "
                    f"a wrap (wraps.id={wrap_id}) committed its DB state then "
                    f"crashed before the file rename, and the continuity tmp's "
                    f"sha256 MATCHES the hash that wrap durably recorded. Finish "
                    f"the wrap: {recovery_cmd}. Files: {pair_desc}.{missing}"
                )
            elif verdict == "committed_unverifiable":
                msg = (
                    f"anneal-memory: orphan tmp sidecar(s) for wrap token prefix "
                    f"'{token}' belong to a COMMITTED wrap (wraps.id={wrap_id}) "
                    f"but could NOT be integrity-checked — either (benign) no "
                    f"readable continuity tmp is present (the continuity file was "
                    f"likely already renamed and only the meta sidecar remains), "
                    f"OR (anomalous) the committed wrap recorded no content hash, "
                    f"which should not happen for an ①-era wrap and warrants a "
                    f"closer look. INSPECT before moving anything: reconcile "
                    f"{pair_desc} against the live continuity file, and only then "
                    f"finish externalization with {recovery_cmd}.{missing}"
                )
            elif verdict == "committed_hash_mismatch":
                msg = (
                    f"anneal-memory: orphan tmp sidecar(s) for wrap token prefix "
                    f"'{token}' carry a pair id recorded by a COMMITTED wrap "
                    f"(wraps.id={wrap_id}), but the continuity tmp's sha256 does "
                    f"NOT match that wrap's recorded content hash — likely a torn "
                    f"write (crash mid-write before fsync) or a modified tmp. Do "
                    f"NOT finish the rename blindly; PRESERVE and inspect by hand. "
                    f"Files: {pair_desc}.{missing}"
                )
            elif verdict == "debris":
                msg = (
                    f"anneal-memory: orphan tmp sidecar(s) for wrap token prefix "
                    f"'{token}' are UNCOMMITTED DEBRIS — no committed wrap recorded "
                    f"this exact pair id, so this save did not commit (a concurrent "
                    f"CAS loser, or a crash before the DB commit). No committed "
                    f"content is at risk; safe to remove: {remove_cmd}. Files: "
                    f"{pair_desc}.{missing}"
                )
            else:  # "inconclusive" — a legacy store/suffix predating the oracle
                msg = (
                    f"anneal-memory: orphan tmp sidecar(s) detected for wrap token "
                    f"prefix '{token}' — either a wrap that committed then crashed "
                    f"before the file rename (committed content awaiting recovery), "
                    f"OR a concurrent save that lost the commit race (uncommitted "
                    f"debris). This suffix predates the durable recovery oracle (a "
                    f"legacy <12hex> tmp, or a store without the per-wrap "
                    f"content-hash/pair-id columns), so RECOVER BY HAND — do not "
                    f"blindly restore or delete: compute the continuity tmp's "
                    f"sha256 and match it against a ``continuity_saved`` audit "
                    f"event's ``content_hash`` (match ⇒ committed, finish with "
                    f"{recovery_cmd}); if no event matches, the result is "
                    f"inconclusive (a crash-before-rename orphan has no such event "
                    f"yet) — PRESERVE and inspect rather than delete. Files: "
                    f"{pair_desc}.{missing}"
                )
            _warn_after_commit(msg, stacklevel=3)

    def _token_from_orphan(self, orphan: Path) -> str:
        """Extract the pair id from an orphan tmp filename, STEM-ANCHORED.

        Matches EXACTLY ``<stem>.<suffix>.md.tmp`` / ``<stem>.<suffix>.json.tmp``
        where ``<stem>`` is THIS store's continuity / meta stem and ``<suffix>``
        is a SINGLE dot-free segment (the ``<token12>-<uuid8>`` pair id, or a
        legacy ``<12hex>``). Returns that suffix, else ``"unknown"``.

        The full pair id is the GROUPING key (continuity + meta of one save share
        it); the wrap-token PREFIX is its first ``-``-component (the active-wrap
        filter matches on that).

        codex L3 MEDIUM: the prior positional ``parts[-3]`` parse extracted a
        valid-looking pair id out of an EXTRA-dotted name (e.g.
        ``<stem>.future.<pair>.md.tmp`` → ``<pair>``), which then passed the
        ``_NEW_FORMAT_PAIR_ID_RE`` debris guard and could emit a false "safe to
        rm" for a file that is NOT the exact ① filename shape. Anchoring the PARSE
        to the stem + a single dot-free suffix (not just validating the extracted
        value) makes the fail-closed promise actually hold: an extra-dotted /
        wrong-stem / malformed name does not match → ``"unknown"`` → inconclusive.
        """
        name = orphan.name
        if name.endswith(".md.tmp"):
            stem, ext = self.continuity_path.stem, "md"
        elif name.endswith(".json.tmp"):
            stem, ext = self.meta_path.stem, "json"
        else:
            return "unknown"
        m = re.fullmatch(rf"{re.escape(stem)}\.([^.]+)\.{ext}\.tmp", name)
        return m.group(1) if m else "unknown"

    @staticmethod
    def _final_path_for_orphan(orphan: Path) -> Path:
        """Derive the final destination path from an orphan tmp path.
        Format-agnostic: drops the suffix slot regardless of its content
        (works for the ``<token12>-<uuid8>`` pair id and the legacy ``<12hex>``).

        Pattern: ``<stem>.<suffix>.md.tmp`` → ``<stem>.md``.
        Pattern: ``<stem>.<suffix>.json.tmp`` → ``<stem>.json``.
        """
        # Example: mystore.continuity.abcd12345678-0a1b2c3d.md.tmp
        # name parts split on '.': [mystore, continuity, abcd12345678-0a1b2c3d, md, tmp]
        # (the pair id's '-' is not a '.', so it stays a single part)
        parts = orphan.name.split(".")
        if len(parts) >= 3 and parts[-1] == "tmp":
            # Drop the uuid (second-to-last-before-extension) and "tmp".
            # Real extension is parts[-2] (md or json).
            ext = parts[-2]
            stem_parts = parts[:-3]  # drop uuid, ext, tmp
            return orphan.with_name(".".join(stem_parts) + "." + ext)
        # Defensive fallback: strip only the ``.tmp`` suffix.
        return orphan.with_suffix("")

    def _prepare_continuity_write(
        self, text: str, token_hex: str | None = None
    ) -> Path:
        """Write continuity text to a tmp sidecar; do not rename.

        Primitive used by the 10.5c.5 two-phase commit pipeline. Writes
        a suffixed tmp sidecar (the canonical pipeline passes a
        ``<token12>-<uuid8>`` pair-id suffix, e.g.
        ``mystore.continuity.ab12cd34ef56-0a1b2c3d.md.tmp``; a standalone
        caller gets a fresh uuid) with ``fsync`` so the content is durable on
        disk, but leaves the final ``continuity.md`` untouched. The caller is
        responsible for:

        1. Calling :meth:`_commit` (directly or via :meth:`_batch`) on
           any DB DML that should be atomic with this write.
        2. After the DB commit succeeds, renaming the returned tmp
           path to :attr:`continuity_path` (atomic on POSIX and
           Windows).
        3. On failure anywhere in the pipeline, cleaning up the tmp
           file via :func:`_safe_unlink`.

        Internal use only — outside the library pipeline, call
        :meth:`save_continuity` for the full write+rename+audit
        sequence.

        **Pairing + concurrent-writer safety (10.5c.5 L3 Fix #12/#19 +
        AM-CONTLOCK L3, codex HIGH):** the canonical pipeline passes a
        ``<token12>-<uuid8>`` PAIR ID as ``token_hex`` — the ``<token12>``
        prefix pairs this tmp with the meta tmp written for the same wrap
        (operators recover by the shared pair id; the active-wrap orphan
        filter matches the prefix), and the per-attempt ``<uuid8>`` makes a
        same-path collision between two concurrent ``validated_save_continuity``
        invocations negligibly unlikely (probabilistic, not impossible — see
        ``validated_save_continuity``'s note). When ``token_hex`` is None
        (legacy ``save_continuity`` standalone path), a fresh random uuid is
        used — standalone writes rename immediately and never leave orphans, so
        pairing is unnecessary. Orphan tmp files from crashed pipelines are
        discoverable via :meth:`_find_orphan_tmp_files` at store open.

        Args:
            text: Continuity markdown content.
            token_hex: Optional suffix; the canonical pipeline passes a
                ``<token12>-<uuid8>`` pair id (paired + unique per attempt).

        Returns:
            Path to the tmp sidecar that was written.

        Raises:
            StoreError: On file-I/O failure. The tmp file is cleaned
                up before raising. ``.operation ==
                "prepare_continuity_write"``, ``.path`` points at the
                final continuity destination (not the tmp sidecar).
        """
        path = self.continuity_path
        tmp_path = self._continuity_tmp_path(token_hex)
        succeeded = False
        try:
            # newline="" disables newline translation so the on-disk bytes are
            # EXACTLY ``text.encode("utf-8")`` on every platform. AM-SNAPSHOT ①'s
            # recovery oracle hashes this file (via read_bytes) and compares to a
            # hash computed on the LF text; default text-mode write translates
            # \n→os.linesep, which on Windows (\r\n) would make a genuinely-
            # committed orphan misread as committed_hash_mismatch (L2 M1). No-op
            # on POSIX; also makes the externalized continuity.md byte-stable.
            with open(tmp_path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            # Sync the parent directory so the tmp file's directory
            # entry is durable before the caller proceeds to the DB
            # commit. Without this, a crash between file fsync and
            # the later rename can leave the tmp file non-existent
            # on recovery even though the data was durable. 10.5c.5
            # L2 H1. Best-effort; POSIX only.
            _fsync_dir(path.parent)
            succeeded = True
        except OSError as exc:
            raise StoreError(
                f"Failed to write continuity tmp sidecar to {tmp_path}: {exc}",
                operation="prepare_continuity_write",
                path=str(path),
            ) from exc
        finally:
            if not succeeded:
                _safe_unlink(tmp_path)
        return tmp_path

    def _prepare_meta_write(
        self, meta: dict, token_hex: str | None = None
    ) -> Path:
        """Write meta sidecar to a tmp file; do not rename.

        Primitive used by the 10.5c.5 two-phase commit pipeline. Same
        semantics as :meth:`_prepare_continuity_write` — passes
        ``token_hex`` through to :meth:`_meta_tmp_path`. The canonical pipeline
        passes the SAME ``<token12>-<uuid8>`` pair id as the continuity tmp, so
        the two pair (shared suffix) while staying unique per attempt. Internal
        use only.

        Args:
            meta: Meta sidecar JSON-serializable dict.
            token_hex: Optional suffix; the canonical pipeline passes the SAME
                ``<token12>-<uuid8>`` pair id as the paired continuity tmp.

        Returns:
            Path to the tmp sidecar that was written.

        Raises:
            StoreError: On file-I/O failure. The tmp file is cleaned
                up before raising. ``.operation ==
                "prepare_meta_write"``, ``.path`` points at the final
                meta destination.
        """
        path = self.meta_path
        tmp_path = self._meta_tmp_path(token_hex)
        succeeded = False
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, sort_keys=True)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            # Parent dir fsync — see _prepare_continuity_write for
            # rationale. 10.5c.5 L2 H1.
            _fsync_dir(path.parent)
            succeeded = True
        except OSError as exc:
            raise StoreError(
                f"Failed to write meta tmp sidecar to {tmp_path}: {exc}",
                operation="prepare_meta_write",
                path=str(path),
            ) from exc
        finally:
            if not succeeded:
                _safe_unlink(tmp_path)
        return tmp_path

    def close(self) -> None:
        """Close the database connection.

        Idempotent — subsequent calls are no-ops after the first
        successful close. 10.5c.6 L3 codex H1: closed state is
        tracked via ``self._closed`` (set AFTER the underlying
        sqlite3 close succeeds), not by nulling ``self._conn``. The
        flag-based approach lets ``_db_boundary`` detect post-close
        usage and surface a clean ``StoreError`` with the caller's
        operation name, rather than a bare ``AttributeError`` from
        ``self._conn.execute(...)`` that bypasses the whole
        hierarchy.

        Raises:
            StoreError: If called inside an active :meth:`_batch`
                context. Closing the connection mid-batch would silently
                lose the deferred writes the batch is holding; the
                explicit guard surfaces this as an ``operation="close"``
                error rather than letting the caller corrupt their own
                wrap. Resolve by letting ``_batch()`` exit normally
                (which commits its deferred work) before calling
                ``close()``. Callers who write
                ``except StoreDatabaseError:`` around ``close()`` will
                miss this path; widen to ``except StoreError:`` if the
                guard surface matters to your error handling.
            StoreDatabaseError: If the underlying sqlite3 close fails
                (rare — typically "unable to close due to unfinalized
                statements"). The underlying ``sqlite3.DatabaseError``
                is attached as ``__cause__``. On failure,
                ``self._closed`` stays ``False`` — the connection is
                in an indeterminate state the caller can inspect or
                retry closing.
            SystemExit: If one is raised while the pre-close audit-health
                flush runs — ``_persist_audit_health`` re-raises that one
                ``BaseException`` and swallows the rest. The connection is
                still closed and ``self._closed`` still set before it
                propagates; see the comment at the call site for why this
                path deviates from the ``StoreDatabaseError`` contract
                above.
        """
        if self._closed:
            return
        if self._defer_commit:
            raise StoreError(
                "Cannot close() while inside _batch() context",
                operation="close",
            )
        if self._conn is None:
            # Construction failed before connect ever ran.
            self._mark_closed()
            return
        if self._wal_clear_owed:
            # An erasing write whose WAL clear could not complete (W3); best
            # effort, never raises.
            self._clear_wal_after_erasure()
        # ⛔ FLUSH POINT 3 OF 3 — THE LAST ONE THIS PROCESS WILL EVER GET.
        # A delta still pending here is one no failure handler and no batch
        # exit reached, and the connection is about to go away. Deliberately
        # BEFORE the boundary block: a flush after ``self._conn.close()``
        # would have no connection to write through.
        #
        # ⛔ AND IT CAN RAISE — THIS IS THE ONE CALL SITE WHERE THAT SHOWS
        # (Diogenes MED, 2026-09-06). This comment previously said the flush
        # "cannot turn a clean close into a raising one". That was true when
        # written and was falsified twelve commits later in the same window by
        # ``_persist_audit_health``'s ``SystemExit`` re-raise — whose own
        # rationale names ``close()`` as the ONE path it changes. Without the
        # ``try`` below, an explicit ``sys.exit()`` landing in that window
        # skipped ``self._conn.close()`` and left ``self._closed`` False:
        # MEASURED 2026-09-06 — the sqlite handle stayed usable and the store
        # reported itself open, so a caller that catches the exit (a CLI
        # wrapper, a test, an embedding app) inherits a leaked connection
        # holding its locks.
        # ⚠ THE PRECEDENCE IS DELIBERATE: on this path a close failure is
        # swallowed and ``_closed`` is set anyway, which is the opposite of
        # the ``Raises:`` contract above. That contract exists so a caller can
        # inspect or retry an indeterminate connection. There is no retry
        # here — something asked the process to terminate, and letting a
        # ``StoreDatabaseError`` replace that request is the fail-open the
        # re-raise was added to prevent (a SIGTERM handler's ``sys.exit(0)``
        # would be eaten and a long-lived server would keep running).
        try:
            self._persist_audit_health()
        except SystemExit:
            try:
                self._conn.close()
            except Exception:
                pass
            self._mark_closed()
            raise
        with self._db_boundary("close"):
            self._conn.close()
        self._mark_closed()

    def _mark_closed(self) -> None:
        self._closed = True
        if self._remove_sidecars is not None:
            self._remove_sidecars()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ⛔ ASSIGNED HERE, NOT AT THE TOP, BECAUSE IT READS ``Store``'s SIGNATURE.
# Every parameter except ``self`` and the ``**kwargs`` catch-all is
# collision-capable at the ``_batch`` flush splat: the positional ones
# (``event``, ``payload``) because the splat supplies them positionally, the
# keyword ones because the splat supplies them by name. Selected by KIND
# rather than by a second hand-written name list, so renaming a parameter
# cannot desynchronise the guard from the thing it guards.
_RESERVED_AUDIT_KWARGS = frozenset(
    name
    for name, _param in inspect.signature(
        Store._audit_log_after_commit
    ).parameters.items()
    if name != "self" and _param.kind is not inspect.Parameter.VAR_KEYWORD
)
