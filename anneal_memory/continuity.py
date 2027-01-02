"""The two calls of a wrap: ``prepare_wrap`` and ``validated_save_continuity``.

A wrap is a rolling rewrite (see :mod:`anneal_memory.rolling`). ``prepare_wrap`` opens
one step: it freezes one day's episodes, mints a token, and returns the prompt to run
(the updater prompt, filled with the current memory file and that day's log).
``validated_save_continuity`` takes the model's whole reply and keeps it, together with
every earlier version. A catch-up of several days is several steps, one after the other,
each on the file the step before it saved.

Around those two calls sits the store's wrap lifecycle, unchanged: one wrap open at a
time, a token that must come back, the consolidate baton (``session_id``), the
consolidation lease, idempotency keys, and the append-only version history.

Zero dependencies beyond the Python standard library.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import uuid
import warnings
from contextlib import ExitStack
from dataclasses import replace
from datetime import tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from . import rolling, sessions
from .store import (
    IdempotencyConflictError,
    LeaseFencedError,
    _IDEMPOTENCY_SCOPE,
    _IdempotentReplay,
    _idempotency_request_hash,
    _validate_idempotency_key,
    _WRAP_TOKEN_RE,
    _WrapEpisodesMovedError,
    _continuity_lock_held,
    SaveAuthorityError,
    StoreDatabaseError,
    StoreError,
    WrapContinuityMovedError,
    WrapInProgressError,
    WrapOwnershipError,
    WrapWindowMovedError,
)
from .types import (
    Episode,
    FeltCurrency,
    PrepareWrapResult,
    SaveContinuityReplayResult,
    SaveContinuityResult,
    WrapStepDict,
)

if TYPE_CHECKING:
    from .store import Store

_log = logging.getLogger(__name__)

# prepare_wrap's caller-supplied wrap_token: the shape uuid.uuid4().hex mints, so
# a caller token is indistinguishable from a minted one wherever tokens are used.
_CALLER_TOKEN_RE = re.compile(r"[0-9a-f]{32}")

# The save key row's fields a replay returns: an allowlist, so a field the row ever
# gains never reaches the caller unnamed here.
_SAVE_REPLAY_FIELDS = ("wrap_id", "chars", "path", "content_hash", "episodes_compressed")


def _pending_count(store: Store) -> int:
    """The episodes waiting since the last wrap. On a failed read the value is 1, a floor
    and not a count: a caller treats a non-zero count as "prepare again", which answers
    "empty" when nothing is left, while 0 would hide a day that is still owed. A save
    that committed must still return its result, so the read never raises here."""
    try:
        return store.count_episodes_since_wrap()
    except StoreError:
        return 1


def _no_step(status: str, message: str, pending: int) -> PrepareWrapResult:
    """A result that opens no step (the store untouched, or an idle one)."""
    return PrepareWrapResult(
        status=cast(Any, status),
        message=message,
        episode_count=0,
        pending_count=pending,
        wrap_token=None,
        step=None,
        prepare_id=None,
    )


def _claim_recipe(store: Store, session_id: str | None, episode_count: int) -> str:
    """The cadence line a downgrade carries: how much is waiting, and the one command
    that lets a named session consolidate. Consolidation is the operator's act, so the
    command is addressed to the operator: an agent shows it, never runs it. The baton
    is read here so the command carries ``--take`` exactly when a plain claim would be
    refused (held by another session, or unreadable)."""
    nowhere = _no_baton_place(store, session_id)
    if episode_count == 0:
        return ("Nothing is waiting to be consolidated yet"
                + ("." if nowhere is None else f", and {nowhere}."))
    if nowhere is not None:
        return (f"{episode_count} episode(s) since the last wrap are waiting to be "
                f"consolidated, but {nowhere}.")
    try:
        holder = sessions.baton_holder(store.continuity_path)
        take = " --take" if holder is not None and holder != session_id else ""
    except (OSError, json.JSONDecodeError):
        take = " --take"
    waiting = (
        f"{episode_count} episode(s) since the last wrap are waiting to be consolidated. "
        "Show your human this; do not run it yourself: "
    )
    if store._in_memory:
        return waiting + (
            "to let a session consolidate, the operator calls "
            + _baton_claim_how(store, "NAME" if session_id is None else session_id, take)
            + (" and gives the wrap that session id" if session_id is None else "")
        )
    if session_id is None:
        return waiting + (
            "to consolidate, the operator gives the wrap a session id (CLI: --session-id "
            "NAME; MCP: start the server with --session-id NAME) and claims the baton for "
            f"it once: {_baton_claim_how(store, 'NAME', take)}"
        )
    return waiting + (
        "to let this session consolidate, the operator runs: "
        + _baton_claim_how(store, _shell_arg(session_id), take)
    )


def _consolidate_gate(
    store: Store,
    session_id: str | None,
    allow_sole_live: bool,
    episode_count: int,
) -> PrepareWrapResult | None:
    """The consolidate gate as ONE decision, run at every point ``prepare_wrap`` is about
    to touch the wrap lifecycle (the empty-window cancel, and again just before
    ``wrap_started``). Returns the ``"downgraded"`` result when the caller is not
    authorized (the store untouched), else ``None``.

    Opt-in: a caller that passes no ``session_id`` on a store without the require-baton
    policy is never gated. On a policy store every caller is, and ``allow_sole_live`` is
    ignored."""
    requires_baton = store.consolidate_requires_baton()
    if session_id is None and requires_baton:
        return _no_step(
            "downgraded",
            "Consolidate downgraded to capture-only (downgraded-baton-required): this "
            "store is baton-protected (Store.consolidate_requires_baton), so only the "
            "session the operator has given the consolidate baton can consolidate it, "
            "identifying itself with session_id. This call passed none. Capture "
            "(afferent) is unaffected. " + _claim_recipe(store, None, episode_count),
            episode_count,
        )
    if session_id is None:
        return None
    if not session_id:
        raise ValueError(
            "prepare_wrap: session_id must be non-empty when provided "
            "(pass session_id=None to disable the consolidate gate)."
        )
    auth = sessions.consolidate_authorized(
        store.continuity_path,
        session_id,
        # pass it through as given: consolidate_authorized refuses a non-bool
        allow_sole_live=False if requires_baton else allow_sole_live,
    )
    if auth["authorized"]:
        return None
    return _no_step(
        "downgraded",
        f"Consolidate downgraded to capture-only ({auth['reason']}): "
        f"{len(auth['live_session_ids'])} live session(s), baton holder = "
        f"{auth['baton_holder'] or 'none'}. Capture (afferent) is unaffected. "
        f"A consolidate needs the baton, which the operator assigns to one "
        f"session; a session does not claim it on its own initiative. "
        + _claim_recipe(store, session_id, episode_count),
        episode_count,
    )


def _window(store: Store) -> tuple[list[Episode], dict[str, tuple[str, ...]]]:
    """Read content, origin and effective trust in ONE snapshot, even for
    ids that are freed and reused. An upgrade in trust cannot erase origin;
    a downgrade or a low-rated derivation counts independently too."""
    with store._db_boundary("episodes_since_wrap"), store._read_snapshot():
        episodes = store.episodes_since_wrap()
        labels = _labels_locked(store, [ep.id for ep in episodes])
    return episodes, labels


def _labels_locked(store: Store, ids: list[str]) -> dict[str, tuple[str, ...]]:
    """The prompt's mark for each of ``ids`` that gets one (origin, operator claim,
    low effective trust), read inside the caller's snapshot."""
    origins = store.origin_map(ids)
    claims = store._operator_claims_locked(ids)
    trust = store.effective_trust_map(ids)
    labels = {}
    for eid in ids:
        names = {origins.get(eid, "unknown")} - {"agent"}
        if eid in claims:
            names.add("operator-claim")
        if trust.get(eid) in ("external", "tool"):
            names.add(trust[eid])
        if names:
            labels[eid] = tuple(sorted(names))
    return labels


def _inherit(store: Store, step: rolling.Step, memory: str | None) -> rolling.Step:
    """A known notice can only add classes. An older unmarked file has
    unknown lineage unless it matches this store's last agent-only wrap."""
    if not memory or not memory.strip():
        return step
    prior = rolling._notice_sources(memory.partition("\n")[0].rstrip())
    if not prior:
        if store._agent_only_head(memory):
            return step
        prior = ("unknown",)
    return replace(step, sources=tuple(sorted(set(step.sources).union(prior))))


def _rows(episodes: list[Episode]) -> list[tuple[str, str, str, str]]:
    # The prompt's log line reads ``(observation)``. ``str()`` of the enum member is
    # ``EpisodeType.OBSERVATION`` on current Pythons, so the string value is taken.
    return [
        (ep.id, ep.timestamp, getattr(ep.type, "value", str(ep.type)), ep.content)
        for ep in episodes
    ]


# The version of the key row's fingerprint. A row without it (4.0.6 and earlier, and
# 4.0.7.dev0 before it) hashed only the ids, the memory file and the limit, so the
# prompt it returned cannot be re-established and its retry refuses (sources_moved).
_FINGERPRINT_VERSION = 2


def _fingerprint(step: rolling.Step, memory: str | None, max_chars: int, prunes: bool) -> str:
    """sha256 of what a keyed prepare's prompt is built FROM, never the prompt itself
    (the row keeps digests only, no episode text): the frozen episode ids, the memory
    file's hash, the size limit, whether the store prunes (it picks the prompt's
    sentence about recall), the day the step is filed under (it depends on the zone,
    and ``tz=None`` is the machine's zone at the call), and the hash of the step's
    rendered log (an episode whose stored text changed, a team import's stale mark
    for one, renders differently)."""
    sources: dict[str, Any] = {
        "version": _FINGERPRINT_VERSION,
        "episode_ids": sorted(step.episode_ids),
        "memory_sha256": hashlib.sha256((memory or "").encode("utf-8")).hexdigest(),
        "max_chars": max_chars,
        "prunes": prunes,
        "day": step.day,
        "log_sha256": hashlib.sha256(step.log.encode("utf-8")).hexdigest(),
    }
    # Keep the original fingerprint for the unchanged all-agent prompt.
    if step.sources:
        sources["marked_v1"] = step.sources
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode("utf-8")).hexdigest()


def _ready(
    step: rolling.Step,
    steps_after: int,
    pending: int,
    memory: str | None,
    max_chars: int,
    wrap_token: str,
    *,
    episode_sources: tuple[str, ...],
    save_sources: tuple[str, ...],
    prunes: bool = False,
    prepare_id: str | None = None,
) -> PrepareWrapResult:
    system, user = rolling.build_prompt(memory, step, max_chars=max_chars)
    if prunes:
        system = system.replace(rolling.RECALL_PROMISE, rolling.PRUNING_PROMISE)
    view = WrapStepDict(
        day=step.day,
        chunk=step.chunk,
        chunks=step.chunks,
        episodes=len(step.episode_ids),
        steps_remaining=steps_after,
        max_chars=max_chars,
        prose_max_chars=rolling._prose_max_chars(max_chars, rolling._notice(save_sources)),
        sources=list(save_sources),
        episode_sources=list(episode_sources),
        memory_chars=len(memory) if memory else 0,
        system=system,
        user=user,
        prompt=rolling.render_prompt_text(system, user),
    )
    more = f" {steps_after} more step(s) follow." if steps_after else ""
    odd = (
        f" {step.unreadable} episode(s) have a timestamp that could not be read; "
        f"they are filed by its date prefix, else under {rolling.UNREADABLE_DAY}."
        if step.unreadable else ""
    )
    return PrepareWrapResult(
        status="ready",
        message=f"Ready: {len(step.episode_ids)} episode(s) of {step.day}.{more}{odd}",
        episode_count=len(step.episode_ids),
        pending_count=pending,
        wrap_token=wrap_token,
        step=view,
        prepare_id=prepare_id,
    )


def _replay_prepare(
    store: Store, result_json: str | None, *, max_chars: int, tz: tzinfo | None,
) -> PrepareWrapResult:
    """A keyed ``prepare_wrap`` retry: its key row holds the wrap token and the sha256
    of what the prompt was built from. While that wrap is the open one, the prompt is
    rebuilt from its frozen snapshot and returned only when its fingerprint is the
    stored one; otherwise ``IdempotencyConflictError`` with ``reason="sources_moved"``,
    as for a row written before 4.0.7 (no fingerprint version: what its prompt was
    built from was not all recorded). Once the wrap is saved or cancelled,
    ``reason="wrap_closed"``."""
    stored = json.loads(result_json or "{}")
    wrap_token = stored.get("wrap_token") if isinstance(stored, dict) else None
    # The key's prepare id too, when its row holds one (since 4.2.0): a wrap prepared
    # again under the same token by an older process is not the one this key opened. A
    # row from before keeps the refusals below, and its replay carries no prepare id.
    prepare_id = stored.get("prepare_id") if isinstance(stored, dict) else None
    with store._db_boundary("load_wrap_snapshot"), store._read_snapshot():
        snapshot = store.load_wrap_snapshot()
        prepare_record = store._wrap_prepare_record()
        open_prepare_id = prepare_record.get("id")
        # Read with the token: a wrap cancelled and prepared again later in this
        # retry must not answer for this one.
        prepared = store._wrap_lease_prepared()
    closed = IdempotencyConflictError(
        f"prepare_wrap: this idempotency key opened wrap {wrap_token!r}, which "
        "is no longer open (saved or cancelled), so there is no prompt to "
        "return. Nothing was written. Prepare again with a new key.",
        operation="wrap_started", path=str(store.path), reason="wrap_closed")
    if (snapshot is None or wrap_token is None or snapshot["token"] != wrap_token
            or (prepare_id is not None and open_prepare_id != prepare_id)):
        raise closed
    if stored.get("fingerprint") != _FINGERPRINT_VERSION:
        raise IdempotencyConflictError(
            "prepare_wrap: this idempotency key was written by an anneal-memory before "
            "4.0.7, whose fingerprint did not record everything the prompt is built from "
            "(whether the store prunes, the day in the zone, the episodes' text), so the "
            f"prompt it returned for wrap {wrap_token!r} cannot be re-established and "
            "none is returned. Nor can it show that the wrap open under that token is "
            "the one this key prepared: a process before 4.0.7 records no token, so it "
            "can prepare again under the same one, and a reply to the first prompt "
            "saved against that wrap would mark episodes it never saw as handled. Do "
            "not save from the first prompt. Nothing was written; the wrap stays open. "
            "Once it has ended, prepare again with a new key. " + _open_wrap_advice(store),
            operation="wrap_started", path=str(store.path), reason="sources_moved")
    frozen = set(snapshot["episode_ids"])

    def rows_gone() -> IdempotencyConflictError:
        return IdempotencyConflictError(
            "prepare_wrap: this idempotency key's step can no longer be rebuilt: "
            f"wrap {wrap_token!r}'s episodes changed or may have changed. An episode "
            "deleted or pruned after prepare cannot be replaced even by one with the same id. "
            "No prompt is returned. Nothing was written; the wrap "
            "stays open. Once it has ended, prepare again with a new key. "
            + _open_wrap_advice(store),
            operation="wrap_started", path=str(store.path), reason="sources_moved")

    with store._db_boundary("episodes_since_wrap"), store._read_snapshot():
        window, labels = _window(store)
        same_rows = store._wrap_episodes_match_locked(frozen, prepare_record)
    step_eps = [ep for ep in window if ep.id in frozen]
    if not same_rows or len(step_eps) != len(frozen):
        # A save since the token was read takes its episodes out of the window.
        with store._db_boundary("load_wrap_snapshot"), store._read_snapshot():
            now = store.load_wrap_snapshot()
        if now is None or now["token"] != wrap_token:
            raise closed
        raise rows_gone()
    memory = store.load_continuity()
    prunes = store._prunes_episodes()
    # The whole answer is built before the last look at the store, so a save,
    # cancel, save_meta or delete made while it was being built counts. One made
    # after that look is left to the save, which refuses the reply.
    steps = rolling.plan_steps(_rows(step_eps), tz=tz, labels=labels)
    step = _inherit(store, steps[0], memory) if len(steps) == 1 else None
    if step is not None and _fingerprint(
            step, memory, max_chars, prunes) != stored.get("package_sha256"):
        step = None
    result: PrepareWrapResult | None = None
    if step is not None:
        rest = rolling.plan_steps(
            _rows([ep for ep in window if ep.id not in frozen]), tz=tz, labels=labels)
        # The slice numbers are those the first call returned, kept in the key row:
        # planned from the frozen episodes alone, a slice of a long day would read as a
        # whole day. A row from before they were kept holds neither, and keeps the
        # re-planned numbers.
        chunk, chunks = step.chunk, step.chunks
        if "chunk" in stored or "chunks" in stored:
            chunk, chunks = stored.get("chunk"), stored.get("chunks")
        if (
            isinstance(chunk, int) and isinstance(chunks, int)
            and not isinstance(chunk, bool) and not isinstance(chunks, bool)
            and 0 <= chunk < chunks
        ):
            # Preserve the replayed prompt. A pre-notice open wrap can reproduce its
            # agent-only prompt yet lack a source record: save reserves for unknown.
            result = _ready(
                replace(step, chunk=chunk, chunks=chunks), len(rest), len(window), memory,
                max_chars, wrap_token, episode_sources=steps[0].sources,
                save_sources=rolling._frozen_sources(prepare_record.get("sources")),
                prunes=prunes, prepare_id=prepare_id)
    with store._db_boundary("load_wrap_snapshot"), store._read_snapshot():
        now = store.load_wrap_snapshot()
        now_prepare_id = store._wrap_prepare_record().get("id")
        head_version = store._latest_identity_version()
        same_rows = store._wrap_episodes_match_locked(frozen, prepare_record)
        # The marks too (anneal-memory#89): a trust lowered, or an origin or
        # claim changed, while the answer was built leaves the same rows
        # under a prompt that no longer marks them as it must.
        step_ids = sorted(frozen)
        same_rows = same_rows and _labels_locked(store, step_ids) == {
            eid: labels[eid] for eid in step_ids if eid in labels}
        # And whether the store prunes (review of #89): an older, wrapped
        # episode pruned by another connection meanwhile leaves the answer
        # promising that recall still finds everything.
        same_rows = same_rows and store._prunes_episodes() == prunes
    if (now is None or now["token"] != wrap_token
            or (prepare_id is not None and now_prepare_id != prepare_id)):
        raise closed
    if not same_rows:
        raise rows_gone()
    if prepared is not None and prepared.get("identity_version") != head_version:
        raise IdempotencyConflictError(
            "prepare_wrap: this idempotency key's step can no longer be saved: the "
            f"memory's version changed since wrap {wrap_token!r} was opened, so no "
            "prompt is returned. Nothing was written; the wrap stays open. Cancel it "
            "and prepare again with a new key. " + _open_wrap_advice(store),
            operation="wrap_started", path=str(store.path), reason="sources_moved")
    if step is None:
        raise IdempotencyConflictError(
            "prepare_wrap: this idempotency key's prompt can no longer be rebuilt "
            f"as it was returned (its sources moved since wrap {wrap_token!r} was "
            "opened), so no prompt is returned. Nothing was written; the wrap stays "
            "open. " + (
                "Save the reply to the first prompt with its own token and prepare id, or "
                "cancel the wrap and prepare again with a new key. "
                if prepare_id is not None else
                # A key of 4.0.7 to 4.1.0: a process before 4.0.7 may have prepared the open
                # wrap again under its token, on episodes the first prompt did not show.
                "This key was written by a version before 4.2 and holds no prepare id, so it "
                "cannot show that the open wrap is the one it prepared: a reply to the first "
                "prompt saved against another would mark episodes it never saw as handled. "
                "Do not save from the first prompt. Once the open wrap has ended, prepare "
                "again with a new key. ") + _open_wrap_advice(store),
            operation="wrap_started", path=str(store.path), reason="sources_moved")
    if result is None:
        raise IdempotencyConflictError(
            "prepare_wrap: this idempotency key's stored step is malformed, so the "
            "first call's step cannot be returned. Nothing was written.",
            operation="wrap_started", path=str(store.path), reason="malformed_row")
    return result


def prepare_wrap(
    store: Store,
    *,
    max_chars: int | None = None,
    tz: str | tzinfo | None = None,
    session_id: str | None = None,
    allow_sole_live: bool = False,
    wrap_token: str | None = None,
    idempotency_key: str | None = None,
    lease_token: str | None = None,
) -> PrepareWrapResult:
    """Open one step of the rolling wrap and return the prompt to run.

    **This is the canonical prepare entry point.** The MCP server and the CLI call this
    function; they only parse their transport's input and print the result.

    The step is the oldest day of episodes since the last wrap (a day is a calendar day
    in ``tz``, the machine's own zone by default; a day whose log passes
    :data:`anneal_memory.rolling.CHUNK_MAX` characters is cut into slices). The result's
    ``step`` holds ``system`` and ``user``, the two messages of the updater
    prompt filled with the current memory file and that day's log, and ``prompt``, the
    two as one text. **Run them in a fresh context, with nothing else,** and pass the
    model's whole reply to :func:`validated_save_continuity`. anneal calls no model.

    ``step["steps_remaining"]`` is how many steps follow this one. A catch-up of N days
    is N prepares and N saves in order, never one merged log.

    Non-agent origins and low effective trust are marked. These and unknown prior
    memory reserve room for a notice inside the file limit. Its scope is the
    entire file, not individual claims. ``step["prose_max_chars"]`` is the limit on
    prose after reserving that space inside ``step["max_chars"]``. ``step["sources"]``
    lists the notice classes, including inherited ones. ``step["episode_sources"]``
    lists just this slice's classes. Both are sorted and unique, or empty lists.
    A replay of a pre-notice prompt keeps its wording; use the step fields for
    the current save's limit and notice.

    The step freezes its source classes, episode ids and a token. Episodes recorded after
    this call belong to a later step. One wrap is open at a time: a second prepare while
    one is open raises :class:`WrapInProgressError`, and the open one is finished by
    saving it or abandoned with ``Store.wrap_cancelled``.

    Args:
        max_chars: The hard limit on the memory file the prompt states and ``save``
            enforces. ``None`` is :data:`anneal_memory.rolling.DEFAULT_MAX_CHARS`.
        tz: The zone days are cut in: an IANA name or a ``tzinfo``; ``None`` is the
            machine's own.
        session_id: Opt in to the consolidate baton gate. When passed, the step opens
            only if this session holds the baton (:func:`anneal_memory.sessions.claim_baton`);
            otherwise the result is ``"downgraded"`` (capture-only) and the store is
            untouched. ``None`` disables the gate, except on a store with the
            require-baton policy, where a call with no ``session_id`` downgrades. A
            gated caller must also round-trip ``wrap_token`` to the save.
        allow_sole_live: Only with ``session_id``; ignored on a require-baton store.
            ``True`` also authorizes a session when no other registered session is live.
        wrap_token: A caller-supplied token for the wrap (32 lowercase hex characters, the
            form ``uuid.uuid4().hex`` makes), or ``None`` to have one minted. A wrap opened
            this way is token-bound: a cancel that names no token needs ``force=True``.
            A token names one wrap: one that already started a wrap on this store (saved,
            cancelled or open; recorded since 4.0.7) raises ``ValueError``, so a reply
            written for that wrap can never be saved against a later one.
        idempotency_key: A request key. A retry with the same key and request returns the
            same token and rebuilds the same prompt without opening another wrap; the same
            key with another request raises :class:`IdempotencyConflictError`.
        lease_token: Prepare under the consolidation lease this fencing token names
            (``Store.lease_acquire(...).token``); the save must present it too.

    Returns:
        A :class:`PrepareWrapResult`. ``status`` is ``"ready"`` (step open, ``step`` set),
        ``"empty"`` (no episodes since the last wrap) or ``"downgraded"`` (the baton gate
        declined, or a race made this call back off: ``message`` says which; retry).

    Raises:
        WrapInProgressError: A wrap is already open and there are episodes to wrap.
        ValueError: ``wrap_token`` is malformed or already started a wrap on this store.
    """
    if not isinstance(allow_sole_live, bool):  # "false" is truthy: never infer consent
        raise TypeError(
            f"prepare_wrap: allow_sole_live must be a bool, got {type(allow_sole_live).__name__}"
        )
    if wrap_token is not None:
        if not isinstance(wrap_token, str):
            raise TypeError(
                f"prepare_wrap: wrap_token must be a str, got {type(wrap_token).__name__}"
            )
        if not _CALLER_TOKEN_RE.fullmatch(wrap_token):
            raise ValueError(
                "prepare_wrap: wrap_token must be 32 lowercase hex characters, the "
                "form uuid.uuid4().hex produces."
            )
    if lease_token is not None and (not isinstance(lease_token, str) or not lease_token):
        raise ValueError("prepare_wrap: lease_token must be a non-empty str")
    limit = rolling.validate_max_chars(max_chars)
    zone = rolling.resolve_tz(tz)
    idem_hash = ""
    if idempotency_key is not None:
        _validate_idempotency_key(idempotency_key)
        idem_hash = _idempotency_request_hash("wrap_started", _IDEMPOTENCY_SCOPE, store.store_id, {
            # the RESOLVED zone, so "utc" and "UTC" are one request
            "max_chars": limit,
            "tz": None if zone is None else (getattr(zone, "key", None) or str(zone)),
            "session_id": session_id, "allow_sole_live": allow_sole_live,
            "wrap_token": wrap_token, "lease_token": lease_token,
            "project_name": store.project_name,
        })
        replayed, stored = store._idempotency_replay(idempotency_key, idem_hash, "wrap_started")
        if replayed:
            # A replay is subject to the refusals the first call was: a newer meta, and
            # the baton as it is now.
            store.load_meta()
            downgraded = _consolidate_gate(
                store, session_id, allow_sole_live, _pending_count(store))
            if downgraded is not None:
                return downgraded
            return _replay_prepare(store, stored, max_chars=limit, tz=zone)
    # A meta written by a newer anneal-memory refuses HERE, before any wrap is opened.
    store.load_meta()
    # Observe the wrap in progress (if any) BEFORE reading the episode window, in one
    # read. The empty-window path below cancels only the wrap observed here, by
    # compare-and-swap on its token and prepare id, so it leaves alone a wrap another
    # session starts after this point, one prepared again under the same token included.
    # (A wrap with no prepare id is compared by its token alone.)
    #
    # A StoreDatabaseError (a locked DB, disk I/O on the SELECT) is a TRANSIENT failure,
    # not the partial lifecycle state ``partial_error`` reports, and it propagates:
    # treating it as corruption would let a sessionless caller cancel ANOTHER session's
    # healthy gated wrap.
    window_last_wrap_id = store.last_wrap_id()
    open_wrap = store.wrap_status_snapshot()
    observed = open_wrap.snapshot
    observed_partial = open_wrap.partial_error is not None
    observed_gated_by = open_wrap.gated_session
    observed_bound = open_wrap.bound_token
    episodes, labels = _window(store)

    # The gate runs FIRST, before the empty-window path, because that path's wrap_cancelled()
    # clears the in-flight wrap of whoever holds the baton: an unauthorized caller must be
    # downgraded before it can cancel anything. A downgrade leaves the store untouched.
    downgraded = _consolidate_gate(store, session_id, allow_sole_live, len(episodes))
    if downgraded is not None:
        return downgraded

    if not episodes:
        if (
            observed is not None
            and observed_bound == observed["token"]
            and wrap_token != observed["token"]
        ):
            # A wrap opened with a caller-supplied token ends only by that token
            # (or the operator's force); this call does not hold it.
            return _no_step(
                "downgraded",
                "Consolidate downgraded to capture-only (downgraded-bound-wrap-open): "
                "a wrap opened with a token its preparer holds is in progress, and "
                "this call does not hold that token, so it cannot cancel it. "
                "Abandoning it discards that caller's compression and is the "
                "operator's decision. Capture (afferent) is unaffected.",
                0,
            )
        gated_by = observed_gated_by if session_id is None and not observed_partial else None
        if gated_by is not None:
            # An ungated caller is authorized by omission, but a wrap prepared under the
            # gate is not its to cancel: the save side refuses a session-less commit of it
            # for the same reason.
            return _no_step(
                "downgraded",
                f"Consolidate downgraded to capture-only (downgraded-gated-wrap-open): "
                f"a wrap prepared under the consolidate gate by session {gated_by!r} is "
                f"in progress, and a call that names no session_id cannot cancel it. "
                f"Finish it from that session. Abandoning it discards that session's "
                f"compression and is the operator's decision (wrap-cancel refuses it "
                f"without proof of the wrap). Capture (afferent) is unaffected.",
                0,
            )
        try:
            if observed is not None:
                store.wrap_cancelled(expect_token=observed["token"], lease_token=lease_token,
                                     prepare_id=open_wrap.prepare_id)
            elif observed_partial:
                # Clear only the partial state observed above.
                store.wrap_cancelled(expect_partial=True, lease_token=lease_token)
        except WrapOwnershipError as exc:
            if exc.actual is not None or exc.partial_state:
                return _no_step(
                    "downgraded",
                    "Consolidate downgraded to capture-only (downgraded-wrap-replaced): "
                    "the wrap this call observed was replaced or changed while it was deciding, "
                    "so it left it alone. Retry. Capture (afferent) is unaffected.",
                    0,
                )
            # The observed wrap finished or was cancelled meanwhile: idle, nothing to clear.
        return _no_step("empty", "No episodes since last wrap. Nothing to compress.", 0)

    # Real episodes to compress AND a wrap already in progress = a clobber. The consolidate
    # is single-writer by design; refuse structurally so every adapter inherits it.
    # One read snapshot, so the refusal's kind is that of the wrap whose start it names.
    refusal = store._open_wrap_refusal(session_id)
    if refusal is not None:
        if idempotency_key is not None:
            # A keyed retry whose first call opened the wrap after the early check
            # above is a replay, not a refusal.
            replayed, stored = store._idempotency_replay(idempotency_key, idem_hash, "wrap_started")
            if replayed:
                return _replay_prepare(store, stored, max_chars=limit, tz=zone)
        raise refusal

    # All reads and the prompt build happen BEFORE wrap_started(): if any of them raises,
    # the store is left with no stale wrap-in-progress flag.
    memory = store.load_continuity()
    steps = rolling.plan_steps(_rows(episodes), tz=zone, labels=labels)
    step = _inherit(store, steps[0], memory)
    # Re-run the gate now that the reads are done: a baton taken during them must not
    # still start a wrap.
    downgraded = _consolidate_gate(store, session_id, allow_sole_live, len(episodes))
    if downgraded is not None:
        return downgraded
    token_bound = wrap_token is not None
    if wrap_token is None:
        wrap_token = uuid.uuid4().hex
    # New for every wrap, whatever the token: the save given it refuses a reply to any
    # other wrap, one prepared again under this same token included.
    prepare_id = uuid.uuid4().hex
    prunes = store._prunes_episodes()
    result = _ready(step, len(steps) - 1, len(episodes), memory, limit, wrap_token,
                    episode_sources=steps[0].sources, save_sources=step.sources,
                    prunes=prunes, prepare_id=prepare_id)
    extras: dict[str, Any] = {"prepare_id": prepare_id}
    if token_bound:
        extras["token_bound"] = True
    if lease_token is not None:
        extras["lease_token"] = lease_token
    if idempotency_key is not None:
        extras["idempotency"] = (
            idempotency_key, idem_hash, json.dumps({
                "wrap_token": wrap_token,
                "prepare_id": prepare_id,
                "fingerprint": _FINGERPRINT_VERSION,
                "package_sha256": _fingerprint(step, memory, limit, prunes),
                "chunk": step.chunk, "chunks": step.chunks}))
    # Freeze only this slice, from the SAME read as its prompt. By the
    # time _wrap_started takes the lock, an id could already be reused.
    frozen = set(step.episode_ids)
    try:
        store._wrap_started(
            sources=step.sources,
            origin_keys={ep.id: ep.origin_key for ep in episodes if ep.id in frozen},
            token=wrap_token,
            episode_ids=list(step.episode_ids),
            gated_session_id=session_id,
            expect_last_wrap_id=window_last_wrap_id,
            max_chars=limit,
            expect_continuity_sha256=hashlib.sha256((memory or "").encode("utf-8")).hexdigest(),
            **extras,
        )
    except _IdempotentReplay as replay:
        # A concurrent call with the same key and request opened the wrap first.
        return _replay_prepare(store, replay.result_json, max_chars=limit, tz=zone)
    except WrapWindowMovedError:
        return _no_step(
            "downgraded",
            "Consolidate downgraded to capture-only (downgraded-wrap-replaced): "
            "another wrap completed while this call was preparing, so its "
            "episodes and memory file are out of date and no wrap was opened. "
            "Retry. Capture (afferent) is unaffected.",
            _pending_count(store),
        )
    except _WrapEpisodesMovedError:
        return _no_step(
            "downgraded",
            "Consolidate downgraded to capture-only (downgraded-episodes-changed): "
            "an episode in the prompt was deleted or replaced while this call was "
            "preparing, so no wrap was opened. Retry. Capture (afferent) is unaffected.",
            _pending_count(store),
        )
    except WrapContinuityMovedError:
        return _no_step(
            "downgraded",
            "Consolidate downgraded to capture-only (downgraded-continuity-changed): "
            "the memory file was edited while this call was preparing, so its prompt "
            "was built from the old text and no wrap was opened. "
            "Retry. Capture (afferent) is unaffected.",
            _pending_count(store),
        )
    return result


def felt_currency(store: Store) -> FeltCurrency:
    """Report whether the memory file is current with the captured episodes.

    The wrap lifecycle seals each consolidate: ``status().last_wrap_at`` records when.
    This surfaces that seal as a currency check, how many episodes were captured since
    the last wrap, without diffing anything by hand. Pure read; mutates nothing.
    """
    st = store.status()
    since = st.episodes_since_wrap
    return FeltCurrency(
        sealed_at=st.last_wrap_at,
        episodes_since_seal=since,
        is_current=(since == 0),
        wrap_in_progress=st.wrap_in_progress,
    )


def format_wrap_package_text(result: PrepareWrapResult) -> str:
    """The prepare result as one text for a transport with a single output slot: the step's
    facts, the token to bring back, then the prompt to run in a fresh context."""
    step = result["step"]
    if result["status"] != "ready" or step is None:
        return result["message"]
    prepare_id = result.get("prepare_id")
    lines = [result["message"], f"Wrap token: {result['wrap_token']}"]
    if prepare_id:
        lines.append(f"Prepare id: {prepare_id}")
        save_with = (
            "the token and the prepare id above (MCP: save_continuity with wrap_token and "
            "prepare_id; CLI: save-continuity --wrap-token <token> --prepare-id <id>). The "
            "prepare id names this wrap alone, so a save by this version or later refuses this "
            "reply for any other wrap, one prepared again under the same token included")
    else:  # a keyed retry of a wrap opened before 4.2.0, which recorded none
        save_with = "the token above (MCP: save_continuity; CLI: save-continuity)"
    limit = f"Memory limit: {step['max_chars']:,} characters."
    if step["prose_max_chars"] != step["max_chars"]:
        limit += (f" Your reply may take {step['prose_max_chars']:,} of them; "
                  "the source notice takes the rest.")
    lines += [
        f"Step: {step['day']} ({step['episodes']} episode(s)); "
        f"{step['steps_remaining']} more step(s) after this one.",
        limit,
        "",
        "The prompt is everything from the SYSTEM banner below to the end: run only that, "
        "in a FRESH context (a subagent, a new session, or a model call you make), with "
        "nothing else, then save the model's whole reply (the complete memory file) with "
        f"{save_with}. A refused save writes nothing: follow what the refusal says. Every "
        "earlier version of the file is kept. When steps remain, prepare the next one "
        "after each save (prepare_wrap / prepare-wrap).",
        "",
        step["prompt"],
    ]
    return "\n".join(lines)


def lease_refusal_text(
    exc: LeaseFencedError, *, saving: bool, wrap_token: str | None = None, mcp: bool = False,
    store: Store | None = None, partial: bool = False, prepare_id: str | None = None,
) -> str:
    """One line for a transport that caught a :class:`LeaseFencedError` at a save or a
    cancel: what happened, that nothing was written, and the next step. Shared by the
    CLI and the MCP handlers so they say the same thing. Given ``store``, the CLI cancel
    names it (``--db``, absolute): a bare one acts on the default store. A refused cancel's
    library call keeps the condition the cancel named (``partial``, or ``wrap_token``
    with its ``prepare_id``): the lease holder may replace the wrap first, and the lease
    token alone ends any wrap of that lease. A refused save's cancel keeps the
    ``prepare_id`` too."""
    if saving:
        if exc.reason == "version_moved":
            what = ("another identity version was written since this step was prepared "
                    "(a save of the memory file, or of its metadata alone with the text "
                    "unchanged), so the version this step answers is no longer the "
                    "current one")
        else:
            what = ("a consolidation lease (a 3.x feature) holds this step and no matching "
                    f"lease token was given (reason={exc.reason})")
        tok = wrap_token or "<token>"
        in_memory = store is not None and store._in_memory
        db = f"--db {_db_arg(store)} " if store is not None and not in_memory else ""
        redo = (
            f"call wrap_cancel with wrap_token {tok}"
            f"{f' and prepare_id {prepare_id}' if prepare_id else ''}, then prepare_wrap again" if mcp
            else f"call `store.wrap_cancelled(expect_token={tok!r}"
                 f"{f', prepare_id={prepare_id!r}' if prepare_id else ''})`, then prepare_wrap again"
            if in_memory
            else f"run `anneal-memory {db}wrap-cancel --wrap-token {tok}"
                 f"{f' --prepare-id {prepare_id}' if prepare_id else ''}`, then prepare-wrap again"
        )
        return (f"Error: this reply was not saved: {what}. Nothing was written. "
                f"Cancel the step and prepare it again: {redo}.")
    named = "expect_partial=True, " if partial else (
        f"expect_token={wrap_token!r}, " if wrap_token else "") + (
        f"prepare_id={prepare_id!r}, " if prepare_id else "")
    return (
        "Error: the wrap was not cancelled: a consolidation lease (a 3.x feature) holds it "
        f"and a cancel must present the lease token (reason={exc.reason}). Nothing was "
        f"changed. Present it with the library call Store.wrap_cancelled({named}lease_token=...), "
        "or wait for the lease to expire and cancel again."
    )


def _warn_after_commit(message: str) -> None:
    """Deliver a save warning that is emitted after the save has committed.

    Once the batch has committed and the wrap token is cleared, nothing may make the
    caller believe the save failed. Under an error warnings-filter ``warnings.warn``
    RAISES, and that raise would report failure over a committed save, so a retry got
    "No wrap in progress". The warning is still emitted under every other filter; only
    when delivery raises is it logged instead, and a logging handler that raises is
    swallowed too. A ``BaseException`` that is not an ``Exception`` still propagates.
    """
    try:
        warnings.warn(message, UserWarning, stacklevel=3)
    except Exception:
        try:
            _log.warning("%s", message)
        except Exception:
            pass


def _db_arg(store: Store) -> str:
    """The store's path for a printed ``--db``: the path the store anchored when it
    opened (absolute, its parent directory resolved), so a command run from another
    directory, after the caller changed directory, or after a directory link moved,
    still names this store. The file's own name is kept, a symlinked file included:
    the command opens the store by the name its sidecars (the baton among them) are
    found by."""
    return _shell_arg(str(store._path))


def _wrap_status_how(store: Store) -> str:
    """How to read the wrap open on this store: the command line, or for an in-memory
    store the library call."""
    if store._in_memory:
        return "the library's `store.wrap_status_snapshot()`"
    return f"`anneal-memory --db {_db_arg(store)} wrap-status`"


def _no_baton_place(store: Store, session_id: str | None) -> str | None:
    """For an in-memory store that opened with no temporary directory for its side files,
    why no session can consolidate it, and what to do instead; ``None`` for any other
    store. Its baton would be a file below ``os.devnull``, which no claim can make, so no
    claim is printed. Without the require-baton policy a wrap that names no session is
    not gated, so there only a wrap that names one is refused, and the text says so;
    with it, only a new store can be consolidated."""
    if not store._no_side_dir:
        return None
    why = ("can consolidate this in-memory store: it opened with no temporary directory "
           "for its side files, so it has no baton to claim")
    if not store.consolidate_requires_baton():
        return (f"no wrap that names a session {why}. A wrap that names none needs no "
                "baton here: call prepare_wrap without a session_id. Its memory is kept in "
                "this store's database, and ends when the store closes")
    needs = "a temporary directory it can write (see TMPDIR)"
    if not session_id:
        needs += (" and a session id for the wrap (MCP: start the server with "
                  "--session-id NAME)")
    return (f"no session {why}. What it holds ends with it; a new store begins empty, "
            f"and needs {needs}")


def _baton_claim_how(store: Store, name: str, take: str) -> str:
    """The operator's claim of the baton for ``name``: the command line, or for an
    in-memory store, which no command can open, the library call. That one gives the
    path itself, so the operator of a running server can make it from another process."""
    if store._in_memory:
        return (f"the library's `sessions.claim_baton({str(store.continuity_path)!r}, {name!r}"
                f"{', take=True' if take else ''})` while this store is open")
    # Run by uvx, this process lives in an environment in uv's cache (.../archive-v0/<hash>),
    # so `anneal-memory` is not on the operator's PATH; `uvx`, which started it, is.
    cmd = "uvx anneal-memory" if Path(sys.prefix).parent.name.startswith("archive-v") else "anneal-memory"
    if name.lstrip("'\"").startswith("-"):
        return f"{cmd} --db {_db_arg(store)} baton claim{take} -- {name}"
    return f"{cmd} --db {_db_arg(store)} baton claim {name}{take}"


def _session_id_flag(session_id: str) -> str:
    """`` --session-id ID`` as a command line takes it: joined by ``=`` when the id
    starts with a dash, which the parser would otherwise read as an option."""
    joint = "=" if session_id.startswith("-") else " "
    return f" --session-id{joint}{_shell_arg(session_id)}"


def _wrap_cancel_command(store: Store, token: str, prepare_id: str) -> str:
    """The cancel of exactly the wrap with this token and prepare id, as each transport
    takes it. The command line and MCP take only 32-hex ids, so a wrap whose ids were
    minted otherwise through the library gets no form they refuse; nor does an in-memory
    store get a command line, which would open another one."""
    library = f"`store.wrap_cancelled(expect_token={token!r}, prepare_id={prepare_id!r})`"
    if not (_WRAP_TOKEN_RE.fullmatch(token) and _WRAP_TOKEN_RE.fullmatch(prepare_id)):
        return f"the library's {library}"
    mcp = f"MCP: wrap_cancel with wrap_token {token} and prepare_id {prepare_id}"
    if store._in_memory:
        return f"the library's {library} ({mcp})"
    return (f"`anneal-memory --db {_db_arg(store)} wrap-cancel --wrap-token {token} "
            f"--prepare-id {prepare_id}` ({mcp}; library: {library})")


def _shell_arg(text: str) -> str:
    """``text`` quoted for the shell of the platform it prints on: POSIX quoting
    (``shlex.quote``) elsewhere; on Windows, double quotes, and only when the text needs
    them: cmd.exe does not treat single quotes as quoting, and double quotes work in both
    cmd.exe and PowerShell. ``list2cmdline`` quotes for spaces only, so a text holding a
    character either shell acts on (``C:\\R&D\\m.db``) is quoted here; ``%`` and ``$``
    still expand inside double quotes."""
    if os.name == "nt":
        arg = subprocess.list2cmdline([text])
        return f'"{arg}"' if arg == text and re.search(r"[&|<>^(){};,`'@]", text) else arg
    return shlex.quote(text)


def _open_wrap_advice(store: Store) -> str:
    """How the wrap open now ends, for a save refused because its token no longer names
    it. The cancel is the one that names the store and that wrap's token and prepare
    id: a bare wrap-cancel ends the wrap open when it runs (one opened with a caller's
    token, or under the gate, refuses it), which may have replaced the one checked."""
    cancel = (
        "the library's `store.wrap_cancelled(expect_token=<that wrap's token>, "
        "prepare_id=<its prepare id>)`"
        if store._in_memory else
        f"`anneal-memory --db {_db_arg(store)} wrap-cancel --wrap-token <that wrap's token> "
        "--prepare-id <its prepare id>`"
    )
    return (
        "prepare_wrap refuses while the open wrap stands: it ends when its own reply is "
        "saved with its own token, or when it is cancelled by its token. Abandoning it "
        "discards its compression and is the operator's decision: check it first with "
        f"{_wrap_status_how(store)} (a wrap that began moments ago is probably "
        f"a live session; it {'gives' if store._in_memory else 'prints'} the wrap's token "
        "and prepare id), and cancel it only by "
        "naming the store, that wrap's token and its prepare id "
        f"({cancel}; MCP: wrap_cancel with that wrap_token and "
        "prepare_id), which refuses if yet another wrap has replaced it. A wrap that shows "
        "no prepare id is cancelled by its token alone, which refuses only a wrap with "
        "another token. A cancel without a token can end another wrap than the one "
        "checked."
    )


def _check_save_authority(
    store: Store,
    session_id: str | None,
    wrap_token: str | None,
    allow_sole_live: bool = False,
) -> None:
    """Refuse a save the consolidate gate does not authorize. On a baton-protected store
    the caller must name itself and pass the prepare token; any caller that names itself
    must still be authorized. By default that means holding the baton;
    ``allow_sole_live=True`` (ignored on a baton-protected store, as ``prepare_wrap``
    ignores it) re-runs the same decision ``prepare_wrap`` made. Raises; writes nothing."""
    if not isinstance(allow_sole_live, bool):  # "false" is truthy: never infer consent
        raise TypeError(
            f"allow_sole_live must be a bool, got {type(allow_sole_live).__name__}"
        )
    requires_baton = store.consolidate_requires_baton()
    if requires_baton and (session_id is None or wrap_token is None):
        raise SaveAuthorityError(
            "This store is baton-protected (Store.consolidate_requires_baton): a save must "
            "name the baton holder's session id (CLI: --session-id; MCP: the server's "
            "--session-id; library: session_id=) and carry the token its prepare returned "
            "(the 'Wrap token:' line; CLI: --wrap-token; MCP and library: wrap_token). "
            "Nothing was written."
        )
    if session_id is None:
        return
    if allow_sole_live and not requires_baton:
        auth = sessions.consolidate_authorized(
            store.continuity_path, session_id, allow_sole_live=True
        )
        if not auth["authorized"]:
            raise SaveAuthorityError(
                f"Session {session_id!r} is no longer authorized to commit this wrap "
                f"({auth['reason']}; baton holder = {auth['baton_holder'] or 'none'}, "
                f"{len(auth['live_session_ids'])} live session(s)). Nothing was written."
            )
        return
    try:
        holder = sessions.baton_holder(store.continuity_path)
    except (OSError, json.JSONDecodeError):
        raise SaveAuthorityError(
            f"Session {session_id!r} cannot be confirmed as the consolidate baton holder "
            f"(the baton file is unreadable), so it may not commit this wrap. Nothing was "
            f"written."
        ) from None
    if holder == session_id:
        return
    if holder is None and requires_baton:
        cause = "this store is baton-protected, which ignores allow_sole_live, and no baton is claimed"
    elif holder is None:
        cause = (
            "no baton is claimed (it was never claimed, or was released); a session that "
            "prepared as the sole live session must pass allow_sole_live=True here too"
        )
    else:
        cause = f"the baton is held by {holder!r}"
    raise SaveAuthorityError(
        f"Session {session_id!r} does not hold the consolidate baton: {cause}, so it may not "
        f"commit this wrap. Nothing was written."
    )


def _save_replay(store: Store, result_json: str | None) -> SaveContinuityReplayResult:
    """A keyed save's replay: the key row's non-content subset, projected by
    ``_SAVE_REPLAY_FIELDS`` and marked ``replayed``, never the full result. A row that
    does not parse or lacks a field raises ``IdempotencyConflictError``
    (``reason="malformed_row"``), never a ``None`` standing in for a value. The one
    field not from the row is ``pending_count``: the window's size NOW (never the
    first call's, and never an unknown value read as 0), so a caller that lost the
    first response still learns whether later days are owed."""
    try:
        stored = json.loads(result_json or "")
    except ValueError:
        stored = None
    if not isinstance(stored, dict) or any(name not in stored for name in _SAVE_REPLAY_FIELDS):
        raise IdempotencyConflictError(
            "validated_save_continuity: this idempotency key's stored result is "
            "malformed, so the first call's result cannot be returned. Nothing "
            "was written.", operation="save_continuity", path=str(store.path),
            reason="malformed_row")
    # The save committed on the first call: a failed read here must not turn its replay
    # into an error (see _pending_count: on a failed read the value is the floor 1).
    return cast(SaveContinuityReplayResult, {
        **{name: stored.get(name) for name in _SAVE_REPLAY_FIELDS},
        "pending_count": _pending_count(store), "replayed": True})


def validated_save_continuity(
    store: Store,
    text: str,
    *,
    wrap_token: str | None = None,
    max_chars: int | None = None,
    session_id: str | None = None,
    allow_sole_live: bool = False,
    idempotency_key: str | None = None,
    lease_token: str | None = None,
    unattended: bool = False,
    model: str | None = None,
    prepare_id: str | None = None,
) -> SaveContinuityResult | SaveContinuityReplayResult:
    """Keep the model's reply to the step :func:`prepare_wrap` opened.

    ``text`` is the model's whole memory file. The checks are these and no others: a wrap
    is open and is the one ``wrap_token`` (and ``prepare_id``, when given) names, the
    caller may commit it, and the text is
    a string with nonempty prose once surrounding whitespace is gone. For relayed
    or unknown inputs the library supplies a whole-file notice, replacing any
    echoed leading notices. The resulting file must fit the step's ``max_chars``.
    A refused save writes nothing: follow what the refusal says. An empty or
    over-limit text changes nothing: the step stays open to run again unless a cancel closed it
    meanwhile (check ``wrap_status``). ``Store.wrap_cancelled`` abandons one.

    On success the text is the store's current memory file, the step's episodes are
    marked wrapped, and the text is appended to the version history, which keeps every
    earlier file: ``Store.get_wrap_history`` lists the wraps, the ``history`` command
    lists them with their sizes, and ``diff`` prints the text each wrap changed. If the result's ``pending_count`` is not
    zero, the next day's step is owed: prepare again.

    Args:
        wrap_token: The token ``prepare_wrap`` returned. Required: without it a save cannot
            tell which step the reply answers, so a stale reply could be kept for a later
            step. The keyword default is ``None`` only so the refusal can say this.
        max_chars: Leave it ``None``: the save uses the limit the step was prepared with
            (kept with the wrap). A value is accepted only when it equals that limit.
        session_id, allow_sole_live: The baton gate, as in ``prepare_wrap``; the baton is
            re-checked at the save, and a wrap prepared under it is saved only by it.
        idempotency_key: A retry of a committed save with the same key and text gets its
            first result back, marked ``replayed``, and writes nothing.
        lease_token: The consolidation lease's fencing token, when the wrap was prepared
            under one.
        unattended, model: Recorded on the wraps row: a wrap no operator watched, and the
            model that wrote the file.
        prepare_id: The ``prepare_id`` the same ``prepare_wrap`` returned (new for every
            wrap, since 4.2.0). Given, the save refuses with nothing written unless it is
            the open wrap's, checked again under the write lock: a reply written for a wrap
            that was cancelled and prepared again under the same token (a process before
            4.0.7, which records no token, can do that) is refused. Omitted, the save
            checks the token alone, as before 4.2.0, and cannot tell those two wraps apart.
            A wrap opened before 4.2.0, or by a process before it, has no prepare id: a
            save that names one is refused for it.

    Raises:
        ValueError: The wrap changed since the save read it, or a frozen episode was
            deleted or pruned after prepare_wrap (nothing is written either way); no wrap
            open, no token or one that is not the open wrap's, a ``prepare_id`` that is not
            the open wrap's, a ``max_chars`` that is not
            the step's, or a text that is empty or over the limit.
        SaveAuthorityError: The caller may not commit this wrap.
        LeaseFencedError: The lease fence refused the save; ``reason="version_moved"``
            when another identity version was written since the step was prepared
            (before this save or during it): a save of the memory file, or a
            ``save_meta`` that keeps its text. Cancel the wrap by its token and prepare
            again.
    """
    if lease_token is not None and (not isinstance(lease_token, str) or not lease_token):
        raise ValueError("validated_save_continuity: lease_token must be a non-empty str")
    if prepare_id is not None and (not isinstance(prepare_id, str) or not prepare_id):
        raise ValueError("validated_save_continuity: prepare_id must be a non-empty str")
    if _continuity_lock_held(store.continuity_path):
        # Its file is projected under that lock after the commit, where a failure
        # only warns: refused before anything is written, as save_continuity is.
        raise StoreError(
            "validated_save_continuity cannot run while this thread holds the "
            "continuity lock (it takes the lock itself); call it outside "
            "`with store.continuity_lock():`. Nothing was saved.",
            operation="save_continuity", path=str(store.continuity_path))
    explicit_limit = None if max_chars is None else rolling.validate_max_chars(max_chars)
    idem_hash = ""
    if idempotency_key is not None:
        _validate_idempotency_key(idempotency_key)
        idem_hash = _idempotency_request_hash("save_continuity", _IDEMPOTENCY_SCOPE, store.store_id, {
            "text": text, "wrap_token": wrap_token, "max_chars": explicit_limit,
            "session_id": session_id, "allow_sole_live": allow_sole_live,
            "unattended": unattended, "model": model, "lease_token": lease_token,
            # Only when given, so a key written before 4.2.0 hashes as it did.
            **({"prepare_id": prepare_id} if prepare_id is not None else {}),
        })
        replayed, stored = store._idempotency_replay(idempotency_key, idem_hash, "save_continuity")
        if replayed:
            return _save_replay(store, stored)
    # State (precondition) before payload: a save with no wrap to commit to is doomed
    # whatever the text says, and the agent should hear that first. These reads are
    # unlocked and only fail the save early: the batch below reads the wrap again under
    # the write lock. The prepare time, the newest memory-file version and the wrap are
    # read in one read transaction, so they are one committed state: a cancel and a
    # prepare again, or a save over the memory file, lands wholly before the baseline or
    # wholly after it, and a landing after it is what the batch's re-read compares. (4.0.1
    # read the first two one after the other, and one landing between them became the
    # baseline.)
    with store._db_boundary("load_wrap_snapshot"), store._read_snapshot():
        started_at = store.get_wrap_started_at()
        head_version = store._latest_identity_version()
        snapshot = store.load_wrap_snapshot()
        # The record of what the wrap was prepared on (its token and identity version):
        # a wrap prepared again on a later identity version differs here.
        prepared_on = store._get_metadata("wrap_lease")
        prepare_record = store._wrap_prepare_record()
        open_prepare_id = prepare_record.get("id")
        sources = rolling._frozen_sources(prepare_record.get("sources"))
        # A wrap prepared under the gate names the session that prepared it. Read with
        # the prepare id, so a refusal below names one wrap's session and id, not the
        # id of the wrap read here and the session of one that replaced it since.
        gated_by = store.wrap_gated_session()
        # The limit is the step's: the one its prompt stated, kept with the wrap.
        step_limit = store.wrap_max_chars() or rolling.DEFAULT_MAX_CHARS
    if idempotency_key is not None and (snapshot is None or snapshot["token"] != wrap_token):
        # The first call under this key may have committed since the key was read above:
        # its key row and the wrap's end are one commit, so the row is there now.
        replayed, stored = store._idempotency_replay(idempotency_key, idem_hash, "save_continuity")
        if replayed:
            return _save_replay(store, stored)
    if snapshot is None:
        raise ValueError(
            "No wrap in progress, nothing to save. If you already saved this step, you are "
            "done with it: a second save_continuity with no new prepare_wrap is refused by "
            "design. If you have not prepared yet, call prepare_wrap first (and if it "
            "reports no episodes, there is nothing to compress: skip the save)."
        )
    if session_id is not None and not session_id:
        raise ValueError(
            "validated_save_continuity: session_id must be non-empty when provided."
        )
    # An early pass, so a refused save fails before any work. It is repeated
    # authoritatively inside the batch, after wrap_completed.
    try:
        _check_save_authority(store, session_id, wrap_token, allow_sole_live)
    except SaveAuthorityError:
        # The first call under this key may have committed after the wrap was read above,
        # and the baton passed on since: the save is kept, so "nothing was written" is false.
        if idempotency_key is not None:
            replayed, stored = store._idempotency_replay(
                idempotency_key, idem_hash, "save_continuity")
            if replayed:
                return _save_replay(store, stored)
        raise
    # Both stale cases come before the gate's refusals, which offer a cancel of the open
    # wrap: this caller's own wrap is gone, and that one is another's.
    if wrap_token is not None and wrap_token != snapshot["token"]:
        raise ValueError(
            f"wrap_token mismatch: caller passed '{wrap_token[:8]}…' but the in-progress wrap "
            f"has token '{snapshot['token'][:8]}…'. The token is stale (the wrap was already "
            f"completed or cancelled), from a different prepare_wrap call, from a "
            f"concurrent process, or not the one this reply's prompt came with. Nothing was "
            f"saved. If this reply answers the open wrap's prompt, save it again with the "
            f"token packaged with that prompt (its 'Wrap token:' line); otherwise discard "
            f"it, since it answers a step that is not the open one. " + _open_wrap_advice(store)
        )
    if wrap_token is not None and prepare_id is not None and prepare_id != open_prepare_id:
        # The token matched, so this is the stale reply the token cannot catch: its wrap
        # was cancelled and another prepared under the same token (a process before 4.0.7
        # records no token it used), or the id is not this wrap's.
        raise ValueError(
            f"validated_save_continuity: prepare_id '{prepare_id[:8]}…' is not the open "
            f"wrap's, though wrap_token '{wrap_token[:8]}…' is: the wrap this reply was "
            f"written for was cancelled or saved, and the open one was prepared again under "
            f"the same token, or the id is not the one packaged with this reply's prompt. "
            f"Nothing was saved. If this reply answers the open wrap's prompt, save it "
            f"again with the prepare id packaged with that prompt (its 'Prepare id:' line); "
            f"otherwise discard it, since it answers a step that is not the open one. "
            + _open_wrap_advice(store)
        )
    # Only the session that prepared a gated wrap may commit it. A save that omits
    # session_id would skip every baton check (a token identifies the wrap, not the
    # actor).
    if gated_by is not None and wrap_token is None:
        raise SaveAuthorityError(
            f"This wrap was prepared under the consolidate gate by session {gated_by!r}, so "
            f"its save must pass the wrap_token that prepare_wrap returned (and that session_id). "
            f"Nothing was written."
        )
    if gated_by is not None and session_id != gated_by:
        # The cancel names this wrap's prepare id (read with the snapshot), so it refuses
        # a wrap that has replaced the one described here. The command line and MCP take
        # only a 32-hex prepare id (cli.py's wrap-status makes the same check), so one
        # minted through the library gets the library's cancel, never a command without it.
        # So does an in-memory store, which no command line can open.
        if store._in_memory:
            by_hand = "the library's `store.wrap_cancelled(expect_token=<this wrap's token>" + (
                f", prepare_id={open_prepare_id!r})`" if open_prepare_id is not None else ")`")
        else:
            by_hand = (f"`anneal-memory --db {_db_arg(store)} wrap-cancel --wrap-token "
                       "<this wrap's token>" + (
                           f" --prepare-id {open_prepare_id}`" if open_prepare_id is not None
                           else "`"))
        cancel = (
            f"the library's `store.wrap_cancelled(expect_token=<this wrap's token>, "
            f"prepare_id={open_prepare_id!r})` (the command line and MCP take only a 32-hex "
            f"prepare id; the token is the one session {gated_by!r}'s prepare_wrap returned),"
            if open_prepare_id is not None and not _WRAP_TOKEN_RE.fullmatch(open_prepare_id)
            else
            f"{by_hand} (MCP: wrap_cancel with that wrap_token and "
            f"prepare_id {open_prepare_id}; the token is the one session {gated_by!r}'s "
            "prepare_wrap returned, and the prepare id is this wrap's),"
            if open_prepare_id is not None else
            f"{by_hand} (MCP: "
            f"wrap_cancel with that wrap_token; the token is the one session {gated_by!r}'s "
            "prepare_wrap returned; this wrap has "
            "no prepare id, so it is cancelled by its token alone),"
        )
        if session_id is None:
            raise SaveAuthorityError(
                f"This wrap was prepared under the consolidate gate by session {gated_by!r}, "
                f"so the save must come from that session, naming its session_id: without one the "
                f"baton is never re-checked. Finish it under that session id (CLI: "
                f"save-continuity --session-id; MCP: the server started with that --session-id; "
                f"library: session_id=), or abandon it with {cancel} which discards the "
                f"compression. Nothing was written."
            )
        raise SaveAuthorityError(
            f"This wrap was prepared by session {gated_by!r}, and only that session may "
            f"commit it; {session_id!r} cannot, even as the current baton holder. Abandon it "
            f"with {cancel} which discards the compression, and prepare_wrap again from "
            f"{session_id!r}. Nothing was written."
        )
    if wrap_token is None:
        raise ValueError(
            "validated_save_continuity: pass the wrap_token that prepare_wrap returned: "
            "without it a save cannot tell which step the reply answers; nothing was saved."
        )
    if explicit_limit is not None and explicit_limit != step_limit:
        raise ValueError(
            f"validated_save_continuity: max_chars is {explicit_limit:,} but this step was "
            f"prepared with {step_limit:,}. Pass the same value, or none to use the step's. "
            f"Nothing was saved."
        )
    # The whole payload check.
    try:
        saved_text = rolling._marked_reply(text, step_limit, sources)
    except ValueError as exc:
        raise ValueError(f"validated_save_continuity: {exc}") from None

    frozen_ids = list(snapshot["episode_ids"])
    path = str(store.continuity_path)
    content_hash = hashlib.sha256(saved_text.encode("utf-8")).hexdigest()
    # The wraps row's pair_id (``<token12>-<uuid8>``) is recorded per attempt.
    pair_id = f"{snapshot['token'][:12]}-{uuid.uuid4().hex[:8]}"

    with ExitStack() as locks:
        if session_id is not None:
            # The baton is a file beside the memory file, and a claim or release takes
            # this lock (pinned by test_a_baton_take_waits_for_a_save_in_its_commit_window).
            # Held from before the write lock to the commit (the batch's after_commit
            # releases it before any audit callback runs), so a take waits for the commit
            # and the check below is true when the batch commits. Where the platform or the
            # filesystem has no flock the lock is a no-op, and the sole-live path reads the
            # session registry, which a registering session does not lock. The order is
            # this lock, then SQLite's.
            try:
                locks.enter_context(sessions._baton_lock(store.continuity_path))
            except OSError as exc:
                # A store that requires the baton fails closed; any other save goes on
                # unlocked, as it does where the platform has no flock.
                if store.consolidate_requires_baton():
                    if idempotency_key is not None:
                        replayed, stored = store._idempotency_replay(
                            idempotency_key, idem_hash, "save_continuity")
                        if replayed:
                            return _save_replay(store, stored)
                    raise SaveAuthorityError(
                        f"Session {session_id!r} cannot be confirmed as the consolidate baton "
                        f"holder (the baton lock could not be taken: {exc}), so it may not "
                        f"commit this wrap. Nothing was written."
                    ) from None
        with store._batch(after_commit=locks.close):
            # First under the batch's write lock: a concurrent save with the same
            # idempotency key (its result is returned; nothing is written yet), then
            # the wrap this save validated against, then the lease fence.
            if idempotency_key is not None:
                idem_status, idem_stored = store._idempotency_lookup(idempotency_key, idem_hash)
                if idem_status == "match":
                    return _save_replay(store, idem_stored)
                if idem_status == "conflict":
                    store._idempotency_conflict(idempotency_key, "save_continuity")
            # The wrap's identity is its token, when it was prepared, the episodes it
            # froze and the memory file it was prepared on. A process older than 4.0.7
            # can prepare again under a token already used (4.0.7 refuses that), so the
            # token alone does not say this is the wrap the reply was checked against.
            # The prepare id is compared here too: two wraps prepared within one tick of
            # a coarse clock share a start time.
            if (
                store.get_wrap_started_at() != started_at
                or store._wrap_prepare_record() != prepare_record
                or store.load_wrap_snapshot() != snapshot
                or (store.wrap_max_chars() or rolling.DEFAULT_MAX_CHARS) != step_limit
                or store.wrap_gated_session() != gated_by
                or store._get_metadata("wrap_lease") != prepared_on
            ):
                raise ValueError(
                    f"validated_save_continuity: the wrap token '{wrap_token[:8]}…' now names "
                    f"a different wrap than the one this save checked its reply against (the "
                    f"wrap was cancelled, completed or prepared again). Nothing was "
                    f"saved; discard this reply. If a wrap is open now, "
                    + _open_wrap_advice(store)
                )
            if store._latest_identity_version() != head_version:
                # The same wrap is open, but another identity version was written since
                # this save read it (a save of the memory file, or a save_meta that keeps
                # its text): the reply answers the old version. It is the refusal a save
                # started after that write gets from the lease gate below (version_moved),
                # whose advice is to cancel this wrap by its token and prepare again.
                raise store._lease_fenced(
                    store._lease_row(), "version_moved", "validated_save_continuity")
            # The reply was written from the frozen episodes. The id list matching says
            # nothing about the rows: one erased or pruned after prepare may still sit in
            # the reply, so every frozen row must still be the same row.
            with store._db_boundary("wrap_completed"):
                same_rows = store._wrap_episodes_match_locked(frozen_ids, prepare_record)
            if not same_rows:
                unprintable = not _WRAP_TOKEN_RE.fullmatch(wrap_token) or (
                    open_prepare_id is not None
                    and not _WRAP_TOKEN_RE.fullmatch(open_prepare_id))
                if unprintable or store._in_memory:
                    # Ids the command line and MCP refuse (cli.py's wrap-status check), or
                    # a store no command line can open.
                    raise ValueError(
                        "validated_save_continuity: an episode frozen into this wrap may have "
                        "been deleted or pruned after prepare_wrap, and the reply may carry its "
                        "content. Nothing was saved. Cancel the wrap through the library "
                        f"(`store.wrap_cancelled(expect_token={wrap_token!r}"
                        + (f", prepare_id={open_prepare_id!r}" if open_prepare_id is not None
                           else "")
                        + (f", session_id={gated_by!r}" if gated_by is not None else "")
                        + ")`" + ("; the command line and MCP take only 32-hex ids"
                                  if unprintable else "") + ") and prepare_wrap again."
                    )
                raise ValueError(
                    "validated_save_continuity: an episode frozen into this wrap may have "
                    "been deleted or pruned after prepare_wrap, and the reply may carry its content. "
                    "Nothing was saved. Cancel the wrap (`anneal-memory --db "
                    f"{_db_arg(store)} wrap-cancel --wrap-token {_shell_arg(wrap_token)}" + (
                        f" --prepare-id {open_prepare_id}" if open_prepare_id is not None else ""
                    ) + (
                        _session_id_flag(gated_by) if gated_by is not None else ""
                    ) + "`; MCP: wrap_cancel with that wrap_token" + (
                        f" and prepare_id {open_prepare_id}" if open_prepare_id is not None
                        else "; this wrap has no "
                        "prepare id, so it is cancelled by its token alone"
                    ) + ") and prepare_wrap again."
                )
            lease_prepared = store._wrap_lease_prepared()
            store._lease_gate("validated_save_continuity", lease_token, lease_prepared)

            meta = store.load_meta()
            meta["sessions_produced"] = meta.get("sessions_produced", 0) + 1
            wrap_result = store.wrap_completed(
                episodes_compressed=len(frozen_ids),
                continuity_chars=len(saved_text),
                episode_ids=frozen_ids,
                wrap_token=snapshot["token"],
                unattended=unattended,
                model=model,
                content_hash=content_hash,
                pair_id=pair_id,
            )
            # The memory file itself, in this transaction with the wraps row above.
            version = store._insert_identity_version(
                saved_text, meta_json=store._meta_json(meta),
                source="wrap", wrap_id=wrap_result.wrap_id,
                lease_token=lease_token, lease_prepared=lease_prepared,
            )
            store._remember_wrap_inputs(version, content_hash, agent_only=not sources)
            if idempotency_key is not None:
                # The key row's result, in this transaction: the non-content subset only,
                # which a replay returns marked ``replayed``.
                store._idempotency_insert(
                    idempotency_key, "save_continuity", idem_hash, json.dumps({
                        "wrap_id": wrap_result.wrap_id, "chars": len(saved_text),
                        "path": path, "content_hash": content_hash,
                        "episodes_compressed": wrap_result.episodes_compressed,
                    }))
            # The authoritative baton check, deliberately the LAST statement before the commit:
            # the batch holds SQLite's write lock from its first statement, so a policy change
            # from any other connection has either committed already (and this re-read sees it)
            # or waits for this transaction to end; the baton is held by the lock taken
            # above. Raising rolls the whole batch back.
            _check_save_authority(store, session_id, wrap_token, allow_sole_live)
            # The continuity_saved event is queued inside the batch, so it is an
            # ``audit_outbox`` row in this transaction: a kill after the commit cannot lose the
            # record of the committed memory file.
            if store._audit is not None:
                store._audit_log_after_commit(
                    "continuity_saved",
                    {"chars": len(saved_text), "content_hash": content_hash},
                    method="validated_save_continuity",
                    committed="the wrap",
                )
            # The batch context manager commits here on a successful exit.

    # The batch committed; project the memory file and its meta sidecar from the committed
    # row. A failure warns and the save still succeeds: the DB holds the file and the next
    # open or load_continuity re-projects.
    store._project_after_commit("the wrap")

    # Auto-prune when retention is configured. The batched save suppresses prune inside
    # the batch, so it runs here, after the commit. The wrap has committed, so a prune
    # failure must not make the caller believe the save failed.
    if store._retention_days is not None:
        try:
            pruned = store.prune()
        except Exception as exc:
            detail = type(exc).__name__
            try:
                detail = f"{detail}: {exc}"
            except Exception:
                pass
            store._record_prune_failure(f"validated_save_continuity: {detail}")
            _warn_after_commit(
                f"Auto-prune failed after the wrap committed; the save succeeded, "
                f"pruned_count is reported as 0 and may undercount ({detail}). "
                f"Retention runs again on the next prune."
            )
        else:
            wrap_result.pruned_count = pruned

    return SaveContinuityResult(
        path=path,
        chars=len(saved_text),
        episodes_compressed=wrap_result.episodes_compressed,
        pending_count=_pending_count(store),
        content_hash=content_hash,
        wrap_result=_wrap_result_dict(wrap_result),
    )


def _wrap_result_dict(wrap_result: Any) -> dict[str, Any]:
    from dataclasses import asdict
    return asdict(wrap_result)
