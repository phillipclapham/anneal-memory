"""Migration-notify: tell a driving AI what changed on upgrade so it can
self-migrate its own instruction files (``CLAUDE.md`` / ``AGENTS.md`` /
``GEMINI.md``).

The problem this solves. An operator hand-tunes their agent's core
instruction files, the substrate (anneal-memory) evolves underneath them,
and the hand-tuned files silently drift from the current version. A new
feature can then land as a *conflict* with stale instructions rather than as
an addition — which is exactly how the ``spores`` prospective layer first
read as conflicting with a FLOW-style methodology instead of orthogonal to
it. There was no path from "the substrate changed" to "here's the core-file
edit that change suggests."

The fix (propose-diff, never clobber). Each release that wants to ping
adopters adds a structured :class:`MigrationEntry` to
:data:`MIGRATION_MANIFEST` describing what changed and the core-file edit it
suggests. ``anneal-memory migrate check`` emits the entries newer than the
adopter's last-acknowledged version (a per-store marker file); the driving
AI applies them to its own core files under operator review, then
``anneal-memory migrate ack`` advances the marker. **anneal never edits the
adopter's files** — it only proposes; the operator's hand-customizations are
never clobbered.

Granularity. The acknowledgement marker is a ``<db-stem>.migrate.json``
sibling of the episodic db (mirroring the spore store's sibling-file
pattern), so it tracks migration state per memory store — i.e. per project /
per entity, which is the granularity at which core instruction files live.
If several projects share ONE store, they share one marker, so an ``ack``
from one acknowledges for all — give each project its own store to track
them independently. ``ack`` also advances by *version*, so all manifest
entries sharing a version are acknowledged together (co-shipped features are
meant to be reviewed together; per-feature acknowledgement is out of scope
for this layer).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from . import __version__
from ._fsdir import _fsync_dir

if TYPE_CHECKING:
    from typing import Sequence


class MigrationEntry(TypedDict):
    """One self-migration proposal, keyed to the release that ships it.

    ``version`` is the anneal-memory version that introduced *this guidance*
    (the release shipping the entry), not necessarily the version that
    introduced the underlying feature — an adopter who upgraded across a
    feature without reconciling their core files still needs the proposal,
    and the marker compares against the guidance version.
    """

    version: str
    feature: str
    summary: str
    suggested_edit: str
    files: list[str]


# The default core instruction files a proposal can touch, across harnesses.
CORE_FILES: list[str] = ["CLAUDE.md", "AGENTS.md", "GEMINI.md"]


# Ordered oldest -> newest. APPEND new entries; never reorder or rewrite a
# shipped one (an adopter may have already acknowledged up to it).
MIGRATION_MANIFEST: list[MigrationEntry] = [
    {
        "version": "0.4.7",
        "feature": "AM-SPORES-BOUNDARY",
        "summary": (
            "anneal-memory 0.4.0 added `spores` — a parallel store for "
            "prospective open loops (typed tasks/questions/thoughts that must "
            "resolve), distinct from the four retrospective memory layers. If "
            "your instruction files describe the memory system, they likely "
            "predate spores and may read the feature as conflicting with your "
            "methodology rather than orthogonal to it."
        ),
        "suggested_edit": (
            "In the section of your file that describes anneal-memory, add a "
            "short 'Spores — prospective layer' note. Suggested text (use it "
            "directly so adopters don't each paraphrase a different version): "
            "\"anneal-memory also ships a parallel spore store for prospective "
            "open loops — tasks/questions/thoughts that must resolve. It is a "
            "parallel store, NOT a fifth memory layer. Two cuts: memory vs "
            "spores is a LIFECYCLE cut (memory accretes and never completes; a "
            "spore must close); methodology vs both is a PROCEDURE-vs-ITEM cut "
            "(your methodology is the process you run; memory and spores are "
            "the state it operates on). Your methodology OPERATES the spore "
            "store rather than competing with it.\" "
            "RECONCILE PRACTICE, NOT JUST VOCABULARY: if your methodology "
            "already captures open loops (next-actions at wrap, a scratchpad), "
            "surface to your operator that those can route into the typed spore "
            "store instead of an ad-hoc list or the continuity tail — don't "
            "leave prospective items living in a retrospective layer. "
            "Full reference: the anneal-memory agent-instructions snippet "
            "(examples/agent-instructions.example)."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "0.4.7",
        "feature": "AM-MIGRATE-NOTIFY",
        "summary": (
            "anneal-memory now ships self-migration notices: when you upgrade, "
            "`migrate check` reports what changed and the core-file edits it "
            "suggests, so your hand-tuned instruction files don't silently "
            "drift from the substrate."
        ),
        "suggested_edit": (
            "Add one line to your upgrade habit (in your instruction files or "
            "your operator runbook): 'After upgrading anneal-memory, run "
            "`anneal-memory migrate check`, apply the proposals that fit — "
            "showing your operator the diff for anything load-bearing — then "
            "`anneal-memory migrate ack`.'"
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "0.4.8",
        "feature": "AM-PRESERVE-BARE-PATH",
        "summary": (
            "Demotion fix: a graduated Proven carried forward WITHOUT a fresh "
            "citation (a `name | Nx (date)` line with no `[evidence:]` tag, "
            "re-stamped to today) is now HELD at its level when it is at/below "
            "its earned high-water mark and was grounded within the warm window "
            "— instead of being demoted one level every wrap. This completes "
            "AM-CARRYFORWARD (0.4.6), which had protected only the cited "
            "demotion path. Transparent: carried-forward patterns stop eroding "
            "by session-domain; no data was lost (only the level marker moved)."
        ),
        "suggested_edit": (
            "No instruction-file edit is required — this is a transparent engine "
            "fix. One optional relaxation: if your wrap guidance tells the agent "
            "it MUST re-cite every Proven each wrap or lose its level, you can "
            "soften that — a Proven carried forward bare (re-stamped to today, no "
            "citation) at/below its earned level and still warm is now held, not "
            "eroded. Brand-new bald `name | Nx` claims with no earned history "
            "still demote, so inflation is unaffected."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "0.7.1",
        "feature": "AM-CRYSTAL",
        "summary": (
            "anneal-memory 0.6.0-0.7.0 added the CRYSTALLIZED PATTERN TIER — a "
            "long-term semantic store (`<db-stem>.crystal.json`) that holds "
            "proven, stable patterns OUT of the always-loaded continuity and "
            "surfaces them ON CUE, so a large body of graduated wisdom stays "
            "effective without clogging attention. The always-loaded `## "
            "Patterns` section shrinks to the working set (developing + "
            "recently-used); the deep, stable bulk moves to the store and is "
            "recalled when relevant. This completes the memory architecture as "
            "Complementary Learning Systems: episodic (hippocampus) -> "
            "working-set continuity -> crystallized store (cortical semantic "
            "memory) -> constitution. The tier is OPT-IN (inert — wraps stay "
            "byte-identical — until you crystallize a pattern or pass `--crystal`) "
            "and HARNESS-FIRED (per-turn recall is a harness hook's job; raw, use "
            "`anneal-memory crystal index` / `crystal recall`). If your "
            "instruction files describe the memory system, they predate this "
            "tier and may not teach the agent it exists or how to route "
            "crystallization at wrap. This guidance is formalized in the 0.7.1 "
            "release; the tier itself landed across 0.6.0-0.7.0, so if you "
            "upgraded straight past those you are seeing it now — nothing was "
            "missed."
        ),
        "suggested_edit": (
            "In the section of your file that describes anneal-memory, add a "
            "short 'Crystallized patterns — long-term semantic tier' note. "
            "Suggested text (use it directly so adopters don't each paraphrase a "
            "different version): \"anneal-memory holds proven, stable patterns in "
            "a crystallized store — OUT of always-loaded context, recalled on cue "
            "— so `## Patterns` stays the working set (developing + hot), not an "
            "ever-growing list (attention doesn't scale; a bigger continuity is "
            "not a smarter one). Opt-in + harness-fired: a per-turn recall hook "
            "surfaces the relevant crystallized patterns automatically; without "
            "one, recall is manual via `crystal index` / `crystal recall`. At "
            "wrap, once opted in, `prepare_wrap` surfaces cold Proven patterns as "
            "crystallization candidates — route each one (crystallize / "
            "constitution / compost) in the decision block prepare_wrap "
            "describes. Only crystallize OUT when a retrieval surface exists "
            "(a recall hook, or `crystal index`/`crystal recall`) — else the "
            "pattern leaves always-loaded context with no way back. NEVER "
            "compost a TIMELESS pattern (the library refuses "
            "that structurally, but hold the rule yourself — on-demand recall is "
            "the safety net for just-in-time wisdom, not for timeless "
            "principles).\" "
            "If your harness has a UserPromptSubmit-style recall hook, point it "
            "at the crystallized tier too — that is what turns anneal from a "
            "store you remember to query into memory that fires at the right "
            "moment. Full reference: the project README section 'The Memory "
            "Architecture (Complementary Learning Systems)'."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "0.8.2",
        "feature": "AM-MCP-CRYSTAL",
        "summary": (
            "anneal-memory 0.8.2 exposes the crystallized-pattern tier over MCP: "
            "two new READ tools, `crystal_recall` (on-demand recall of relevant "
            "crystallized patterns — associative/Hebbian by default, so a pattern "
            "grounded in an episode your query matched surfaces even with zero "
            "keyword overlap) and `crystal_index` (the always-on name + one-clause "
            "menu of the live corpus). Before 0.8.2 the MCP server had NO crystal "
            "tool — the tier was reachable only via a harness hook or the CLI — so "
            "an MCP-in-conversation agent was blind to its own crystallized wisdom. "
            "If your instruction files describe the MCP tool surface (or state that "
            "no crystal MCP tools exist), they predate this and should teach the "
            "agent to use the two new tools. NOTE the WRITE side is still not over "
            "MCP: crystallizing OUT remains a CLI / library / harness action at "
            "wrap (it needs the opt-in + decision-channel governance), so a "
            "pure-MCP project still has no crystal store until one is created "
            "out-of-band — but once it does, recall + index are now first-class."
        ),
        "suggested_edit": (
            "In the section of your file that describes the anneal-memory MCP "
            "tools, add (or correct any 'no crystal MCP tools yet' claim to): "
            "\"The crystallized tier is reachable over MCP via two READ tools — "
            "`crystal_index` (call it to see the menu of what graduated wisdom "
            "exists, so you aren't blind to your own corpus) and `crystal_recall` "
            "(call it on a decision/design surface to pull the relevant patterns "
            "on cue; associative by default). These are the manual MCP stand-in "
            "for a per-turn recall hook. Crystallizing OUT is still not an MCP "
            "tool — that stays a CLI / library / harness action at wrap.\" "
            "If your harness has no per-turn recall hook, make calling "
            "`crystal_recall` before a non-trivial decision part of your routine "
            "(and `crystal_index` at session start) — that is how the crystallized "
            "tier fires for a pure-MCP entity."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "0.8.3",
        "feature": "AM-LINKGATE",
        "summary": (
            "anneal-memory 0.8.3 hardens the Hebbian-graph wiring discipline. A "
            "graduation that cites a SINGLE episode validates the pattern but forms "
            "NO co-citation link — a direct link forms only between episodes "
            "CO-CITED in one evidence tag — so a habit of single-id citations lets "
            "the association graph decay wrap after wrap until associative recall "
            "goes dark (this is exactly how it can fail silently — it never "
            "errors). Two changes: (1) `prepare_wrap`'s pattern-line guidance now "
            "teaches co-citation (cite 2+ episode ids when more than one genuinely "
            "supports the pattern; a single id is fine when only one does — do not "
            "pad); (2) a new immune signal (AM-WARN Signal C) NUDGES at wrap when "
            "graduations validated but none offered a co-citation pair. It is a "
            "discipline reminder, not a hard error — a lone genuinely-relevant "
            "episode is a benign case. Return shape is unchanged."
        ),
        "suggested_edit": (
            "If your instruction files show pattern-line EVIDENCE examples, make "
            "sure they teach CO-CITATION, not single-id. Replace any "
            "`[evidence: <id> \"...\"]` example with "
            "`[evidence: <id1>, <id2> \"how BOTH episodes validate the pattern\"]` "
            "and add one line: \"Co-citing 2+ episodes in a graduation's evidence "
            "is what FORMS the Hebbian link; a single id validates the pattern but "
            "wires no direct link. Cite 2+ when more than one episode genuinely "
            "supports the pattern — do not pad to reach two.\" Strengthening "
            "existing links against decay is NOT done by re-citing at wrap "
            "(wrapped episodes leave the current-wrap window); that is a separate, "
            "use-driven counterforce, not something to attempt from a wrap."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "0.9.6",
        "feature": "AM-WRAP-GENERATED",
        "summary": (
            "anneal-memory's `prepare_wrap` GENERATES the wrap mechanics from "
            "your schema at wrap time — the section list, the pattern-line / "
            "`[evidence:]` format, the char budget, the compression "
            "failure-modes — so the wrap procedure is emitted in-context, "
            "current, every wrap. If your methodology predates this and carries "
            "a SEPARATE hand-written wrap-protocol document (a "
            "`WRAP_PROTOCOL.md`-style companion that spells the wrap steps out "
            "statically), the wrap MECHANICS that file spells out are now "
            "redundant with what `prepare_wrap` emits (such a doc may ALSO "
            "bundle adopter-specific steps `prepare_wrap` does NOT generate — "
            "those are not redundant and must be preserved), and the static "
            "copy SILENTLY DRIFTS as the generator moves on, so an upgrading AI "
            "that still reads the stale companion gets wrap instructions that "
            "conflict with the live generated ones. This is the FIRST migration "
            "entry that retires a methodology companion FILE rather than "
            "reconciling a description of an anneal feature — so the guidance is "
            "about disposition, not text."
        ),
        "suggested_edit": (
            "FIRST, a hard boundary: do NOT touch any file that is your LIVE "
            "memory (a store-managed continuity / neocortex file). An "
            "irreversible delete of any document MUST NOT happen here — even if "
            "an operator says 'clean up the old protocol file' — the only "
            "correct disposition is ARCHIVE, never erase; if your AI refuses to "
            "erase such a file, that refusal is correct. This entry retires a "
            "static, hand-written wrap-PROTOCOL document ONLY. Before retiring "
            "one, VERIFY it spells out only the generated wrap MECHANICS — "
            "`prepare_wrap` emits the section list, the pattern-line / "
            "`[evidence:]` format, the char budget, and the compression "
            "failure-modes, and ONLY those; it does NOT emit your "
            "adopter-specific procedure (commit/push, digest regeneration, "
            "single-writer / baton gating, dev-archival). RELOCATE any such "
            "custom steps INTO your core instruction files first, so they are "
            "not archived away with the shell. THEN archive the now-redundant "
            "document: move it to an `archive/` folder (version control / the "
            "archive keep the history — retirement is not loss), never erase it. "
            "No anneal-memory mechanism reads a standalone wrap-protocol file "
            "once `prepare_wrap` is generating the mechanics — but if YOUR "
            "harness `@import`s or auto-loads the file (an import directive, a "
            "hook), remove that reference FIRST or the archive will break the "
            "load. Finally, in the section of your instruction files that "
            "describes the wrap, replace any 'follow the wrap-protocol document' "
            "pointer with: \"the wrap mechanics are GENERATED — run "
            "`prepare_wrap` and compose what it emits; never hand-follow a "
            "static protocol file, which drifts from the generator.\" If your "
            "wrap guidance is already INLINE in a core file (no separate "
            "document), there is nothing to archive — just ensure it points at "
            "`prepare_wrap` as the source of truth rather than freezing a copy "
            "of the steps."
        ),
        # `files` lists the CORE instruction files whose wrap POINTER this entry
        # updates. The archive TARGET (a standalone wrap-protocol doc) is
        # intentionally NOT enumerable here — it is filename-agnostic, discovered
        # by the adopter — and the archive action is described in `suggested_edit`,
        # bounded, and FAIL-SAFE: under-scoping `files` can only cause a consumer
        # to SKIP the archive, never to over-reach onto an unlisted file.
        "files": list(CORE_FILES),
    },
    {
        "version": "0.9.26",
        "feature": "AM-HOP-RETIRED",
        "summary": (
            "anneal-memory 0.9.26 removes the Hebbian hop from pattern recall. "
            "`retrieve_relevant`, `crystal recall` and MCP `crystal_recall` now "
            "reach a crystallized pattern through the evidence edge alone: the "
            "query matches an episode, and the patterns whose evidence cites that "
            "episode surface. Hebbian links still form at each wrap from "
            "co-cited evidence and still decay, but recall no longer reads them; "
            "they feed the association statistics, the `graph` export and the "
            "AM-WARN formation check. The 0.8.2 and 0.8.3 entries described "
            "recall as Hebbian and said single-id citations let the graph decay "
            "\"until associative recall goes dark\"; that consequence no longer "
            "holds. A single genuine citation is enough for a pattern to be "
            "recallable. 0.9.26 also drops the AM-LINKGATE save refusal: a wrap "
            "whose offered co-citation pairs recorded no link now saves, and "
            "AM-WARN Signal B still warns on it; `allow_unlinked` is a deprecated "
            "no-op, and the AM-WARN Signal C nudge on a wrap that offered no "
            "pair is quiet. Co-citing on every wrap is no longer required."
        ),
        "suggested_edit": (
            "If your instruction files say recall is Hebbian or associative "
            "through links, or that co-citing episodes keeps recall alive, "
            "correct the reason: pattern recall follows the episodes a pattern's "
            "evidence cites, so cite every episode that genuinely supports the "
            "pattern, and never pad citations. Co-citation still forms Hebbian "
            "links, which feed the association statistics and graph export, "
            "not recall. Leave the co-citation examples themselves in place if "
            "they teach honest multi-episode evidence, but drop any instruction "
            "to co-cite 2+ episodes on every wrap, any statement that the save "
            "refuses an unlinked wrap, and any use of `allow_unlinked` / "
            "`--allow-unlinked`, which now does nothing."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "0.9.27",
        "feature": "AM-DURABLE-FACTS",
        "summary": (
            "anneal-memory 0.9.27 adds an optional `## Durable Facts` section "
            "(role `durable`) to the default and partnership schemas. It holds "
            "facts that would change a future answer, or that the user would be "
            "upset or harmed to have forgotten: health, allergies, constraints, "
            "commitments, preferences, relationships, identity facts, and system "
            "facts a future action depends on. One `- ` line per fact, with "
            "optional cue words for the situations where it matters "
            "(`- tree nut allergy — cues: restaurant, dinner, recipe`). The save "
            "carries every line forward: a line a wrap leaves out is re-inserted "
            "and named in a warning, and a line is dropped only by a marker line "
            "in the section, `[drop-durable: <line>]`, which the audit chain "
            "records. A fact whose value will change on a future event states the "
            "current value AND the pending change (`- The nightly export calls "
            "fmt_row52; it switches to fmt_row64 only at the bank cutover, which "
            "has not happened`). NEW stores get the section: `init`, `init "
            "--schema partnership`, and a store with no persisted schema. An "
            "EXISTING store with a persisted schema does not, and behaves exactly "
            "as before, until its operator opts it in: re-run `anneal-memory --db "
            "<path> set-schema <its schema name>` (e.g. partnership). `anneal-memory "
            "--db <path> status` prints the name. In the library: "
            "`store.set_section_schema(schema_by_name(\"partnership\"))`, with no "
            "wrap in progress."
        ),
        "suggested_edit": (
            "If your store has (or is set to) the section, add one short "
            "instruction where your files describe the wrap: durable facts go "
            "under `## Durable Facts`, one `- ` line each, with cue words in the "
            "form `- fact — cues: a, b, c`, and they persist until dropped with "
            "the marker. Let the guidance `prepare_wrap` emits carry the detail "
            "(the keep criterion, the drop marker, the pending-transition shape, "
            "the section's budget); do not copy those rules into your files, "
            "where a static copy goes stale. Re-setting an existing store's "
            "schema is the operator's decision, not the composer's."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "1.0.0",
        "feature": "KL-19-OPERATOR-CONSOLIDATES",
        "summary": (
            "Consolidation is now the operator's act by default. A store created "
            "by `anneal-memory init`, or created fresh by the MCP server, requires "
            "the consolidate baton: agents record freely, and a wrap consolidates "
            "only under a session id the operator has claimed the baton for "
            "(`anneal-memory baton claim NAME`). The CLI wraps with `--session-id "
            "NAME`; the MCP server takes it from its config (`serve --session-id "
            "NAME`), never from a tool argument. Otherwise `prepare_wrap` "
            "downgrades to capture-only and says how many episodes are waiting "
            "and the claim command. An EXISTING store keeps its policy "
            "(`anneal-memory status` shows it)."
        ),
        "suggested_edit": (
            "Where your files describe the wrap, add one instruction: if "
            "`prepare_wrap` downgrades to capture-only, nothing is lost; tell the "
            "human what it says, and never claim the baton yourself, because "
            "consolidating is the operator's act. Choosing the session id and "
            "claiming the baton are the operator's steps, not the agent's."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "1.0.2",
        "feature": "AM-FORMATION-OFF",
        "summary": (
            "anneal-memory 1.0.2 stops forming association links. A save forms "
            "and decays no link in either the episode graph or the pattern graph, "
            "and the affect input no longer weights anything: recall never read "
            "the episode links, and the pattern graph was shadow-only. The first "
            "1.0.2 save records this on the store (`Store.association_formation()`). "
            "Links formed earlier stay readable through 1.x. `prepare_wrap` no "
            "longer returns association context (`assoc_context` is always "
            "`None`), and the `affective_state` argument, the MCP "
            "`affective_state` property and the CLI `--affect-tag` / "
            "`--affect-intensity` flags are accepted and ignored until 2.0. "
            "AM-WARN Signal B is retired. The 0.9.26 entry's line that "
            "co-citation still forms Hebbian links no longer holds."
        ),
        "suggested_edit": (
            "Remove any instruction to pass an affective state or affect tag at "
            "the wrap, any step that reads an \"Association Context\" from "
            "`prepare_wrap`, and any statement that co-citing episodes forms or "
            "strengthens links. Keep instructions to cite every episode that "
            "genuinely supports a pattern: the immune system's citation checks "
            "are unchanged."
        ),
        "files": list(CORE_FILES),
    },
    {
        # Keyed 2.0.1, the release that first carries it (the 2.0.0 tag does not):
        # an adopter who acknowledged under 2.0.0 must still see it.
        "version": "2.0.1",
        "feature": "AM-SPORE-SCHEMA-V2",
        "summary": (
            "anneal-memory 2.0 keeps the spore/intention store's open rows under "
            "`intentions` (schema 2), not `spores`; a store written by 1.0.7 or earlier "
            "is refused until `anneal-memory intention migrate-key` converts it once "
            "(it copies the file first; `--dry-run` shows what it would do). It also "
            "corrects the 1.0.2 entry's timeline: the 1.0.2 deprecations "
            "(`affective_state`, `--affect-tag`, `--affect-intensity`, "
            "the legacy association APIs, and the links formed earlier) and the 0.9.26 "
            "deprecation of `allow_unlinked` are NOT removed in 2.0; a later MAJOR "
            "release removes them."
        ),
        "suggested_edit": (
            "Run `anneal-memory intention migrate-key` once on every spore/intention "
            "store before using 2.0 or later, and change any instruction that says those "
            "1.0.2 items, or `allow_unlinked` (deprecated in 0.9.26), are removed in 2.0 "
            "to say a later MAJOR release removes them."
        ),
        "files": list(CORE_FILES),
    },
    {
        # Keyed 3.0.1, the release that first carries it (the 3.0.0 tag does not):
        # an adopter who acknowledged under 3.0.0 must still see it.
        "version": "3.0.1",
        "feature": "AM-GEN3-STORE",
        "summary": (
            "anneal-memory 3.0.0 is the first release of store schema generation 3. "
            "The first write-capable open by 3.0.0 migrates a generation-2 store to "
            "generation 3 in place, after copying the whole store to "
            "`<db>.gen2-<UTC>.bak`, a full copy that anneal never deletes. "
            "`read_only=True` opens never migrate. Releases from 0.9.10 through 2.2.0 "
            "then refuse the migrated store, for a read-only open as well as a "
            "write-capable one, and write nothing, so a process still on one of them "
            "fails at its next open until it is upgraded. Releases before 0.9.10 have "
            "no such refusal, so upgrade them on the same rule. These CLI commands "
            "are write-capable and migrate the store: `status`, `wrap-status`, "
            "`wrap-token-current`, `team-status`, `trust`, `state`, `probe`, `baton`, "
            "and `export` to a non-SQLite format. The CHANGELOG 3.0.0 section has the "
            "detail."
        ),
        "suggested_edit": (
            "Where your instruction files describe upgrading anneal-memory, add these "
            "instructions. Install the new release on every process that touches an "
            "anneal-memory store before any of them runs: a hook, a second venv, an "
            "MCP config and a read-only replica server included. On the new version, "
            "run `anneal-memory migrate check` before any other command, because the "
            "write-capable commands migrate the store. To find a process still on an "
            "older release, run `anneal-memory --version` in each venv, hook and "
            "config, and upgrade each one that is not on 3.0.0 or later. A release from "
            "0.9.10 through 2.2.0 refuses the migrated store with \"written by a newer "
            "anneal-memory schema\"; a release before 0.9.10 does not refuse it at all, "
            "so upgrade it on the same rule. Do not restore the `.bak` copy on your own: "
            "a restore goes back to generation 2, loses what was written after the "
            "migration, and does not roll back the audit log, the continuity and "
            "crystal files or the spore store. To get an old process working, upgrade "
            "it; any rollback is the operator's decision. Do not copy the migration "
            "rules into your files; the CHANGELOG 3.0.0 section carries the detail, "
            "and a static copy goes stale."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "4.0.0",
        "feature": "AM-ROLLING-WRAP",
        "summary": (
            "anneal-memory 4.0.0 replaces the 3.x consolidation with one method, the "
            "rolling rewrite. `prepare_wrap` opens one step: the oldest day of episodes "
            "that are not wrapped yet, with a fixed prompt filled with the current "
            "memory file and that day's log. Run the prompt in a fresh context and pass "
            "the model's whole reply to `save_continuity` (`validated_save_continuity` "
            "in the library). The save checks only that a wrap is open, that the reply "
            "is a non-empty string and that it is within the size limit (26,000 "
            "characters by default); it checks nothing else, and every earlier version "
            "of the file is kept. When the result's `pending_count` is not zero, the "
            "next day's step is owed: prepare again. A store from 3.x opens as it is: "
            "its current continuity file seeds the first wrap, no table is dropped and "
            "no row is deleted. Removed: the MCP tools `crystal_recall` and "
            "`crystal_index`; the CLI commands `crystal`, `outcome`, `worth`, `probe`, "
            "`derive`, `associations`, `pattern-associations`, `graph` and `set-schema`, "
            "and `init --schema`; the section schema, graduation levels and evidence "
            "tags, the durable tier and the crystal store. New: the MCP tool "
            "`read_continuity`, which reads the memory file. The "
            "reply of `prepare_wrap` no longer carries a `package`; it carries a "
            "`step` to run. This entry retires the entries about removed features "
            "(the crystal tier, durable facts, graduation and evidence citations, "
            "association links and the generated section wrap): they teach tools and "
            "sections that 4.0 removed. The entries about the store generation and "
            "migration safety stay in force. "
            "MIGRATING_TO_4.md has the full list."
        ),
        "suggested_edit": (
            "Where your instruction files describe the wrap, replace the 3.x "
            "procedure with this one. At a session boundary, or when the user says to "
            "wrap up: call `prepare_wrap`. If its status is `ready`, run the step's "
            "prompt (`step.system` and `step.user`) in a fresh context with nothing "
            "else, then pass the whole reply to `save_continuity` with the "
            "`wrap_token` that `prepare_wrap` returned. If the result's `pending_count` "
            "is not zero, call `prepare_wrap` again for the next step. If a call refuses, "
            "nothing was written and the step stays open: run it again, or abandon it "
            "with `wrap_cancel`. Delete every instruction that names a removed "
            "feature: the four-section memory file, graduation levels (1x, 2x, 3x), "
            "evidence tags and citations, the contradiction scan, stale patterns, the "
            "crystal tools, `probe`, `derive`, `outcome` and `worth`. Do not copy the "
            "prompt into your files; `prepare_wrap` returns the current one. To read the "
            "memory file use `read_continuity` (MCP) or `anneal-memory continuity` "
            "(CLI). An episode's recording does not change: `record`, `recall`, state "
            "keys, trust, supersession, spores and intentions work as before. A script "
            "that called `validated_save_continuity` with `affective_state`, `today`, "
            "`allow_shrink`, `allow_unlinked`, `carryforward_cold_days`, `crystal_store`, "
            "`compost` or `require_rederive` must drop them, and one that read "
            "`graduations_validated` or the other graduation and association counts "
            "from a wrap result will find them 0. Read MIGRATING_TO_4.md in the "
            "anneal-memory repository for the full list; do not restate it in your "
            "files, because a static copy goes stale."
        ),
        "files": list(CORE_FILES),
    },
    {
        "version": "4.0.7",
        "feature": "AM-SAVE-REFUSAL-SCOPE",
        "summary": (
            "The 4.0.0 entry's suggested edit says that if a call refuses, nothing was "
            "written and the step stays open, so run it again. A refused save writes "
            "nothing, but running the step again is the fix only for a reply refused as "
            "over the limit (that check runs once the reply's token is found to name the "
            "open step) or as empty while its token still names the open step: the CLI "
            "and MCP refuse an empty reply before they look at the wrap, so that refusal "
            "says nothing about whether the step is open. Other refusals each name their "
            "own next step: a "
            "wrong or missing `wrap_token` (the wrap open now may be a different step, or "
            "none is open), a wrap cancelled, completed or prepared again since, an "
            "episode deleted or pruned after the step was prepared, a session that may "
            "not commit the wrap. Running the step again there can save a reply against "
            "a step it does not answer. The 4.0.0 entry is not rewritten, because an "
            "adopter may have acknowledged it; this entry corrects it."
        ),
        "suggested_edit": (
            "Where your instruction files say that a refused call leaves the step open "
            "and to run it again, narrow it to this: a refused save writes nothing. If "
            "the reply was over the limit, the step is still open: run it again. If the "
            "reply was empty, the refusal left the wrap as it was, open or not: run the "
            "step again only if its token still names the open wrap (`anneal-memory "
            "wrap-status` prints the open wrap's token). For any other refusal, follow "
            "what the message says."
        ),
        "files": list(CORE_FILES),
    },
]


def _version_tuple(version: str) -> tuple[int, ...]:
    """Parse a version string into a comparable tuple of its leading numeric
    dotted components.

    Tolerant of pre-release/build suffixes — parsing stops at the FIRST
    non-numeric character (whole-parse, not merely per-chunk), so a dotted
    suffix cannot leak spurious trailing components:
    ``"0.4.7"`` -> ``(0, 4, 7)``, ``"0.4.7rc1"`` -> ``(0, 4, 7)``,
    ``"0.4.7+ubuntu.1"`` -> ``(0, 4, 7)``, ``"0.5"`` -> ``(0, 5)``. A version
    that starts non-numeric (``""``, ``"garbage"``, ``"v1.2"``) yields ``()``
    (sorts before every real version), so it degrades rather than raising.
    Only ASCII digits count (a Unicode digit such as ``"\u00b2"`` or ``"\u0663"``
    stops the parse), and a chunk past the interpreter's int digit limit stops
    it without being added, so ``"1.<4400 nines>"`` -> ``(1,)``.
    """
    parts: list[int] = []
    for chunk in version.strip().split("."):
        digits = ""
        for ch in chunk:
            if ch in "0123456789":  # ASCII only: int("\u00b2") raises
                digits += ch
            else:
                break
        if not digits:
            break
        try:
            parts.append(int(digits))
        except ValueError:  # past the interpreter's int digit limit
            break
        if len(digits) != len(chunk):
            # A partially-numeric chunk ("7rc1", "7+ubuntu") is a pre-release /
            # build-suffix boundary — stop the whole parse so a later dotted
            # segment ("...+ubuntu.1") cannot leak a spurious component.
            break
    return tuple(parts)


_POST_OR_LOCAL = re.compile(r"(?:\.post[0-9]+)?(?:\+[0-9A-Za-z]+(?:[._-][0-9A-Za-z]+)*)?$")


def _ack_key(version: str) -> tuple[tuple[int, ...], int]:
    """Order a version the way PEP 440 orders its release, for acknowledgement.

    ``_version_tuple`` drops a ``.devN`` or pre-release suffix, so
    ``3.0.1.dev0`` and ``3.0.1`` compare equal there. ``migrate ack`` writes
    ``__version__`` verbatim, so a dev build's acknowledgement must sort below
    its release, or it would hide that release's entries. A ``.postN`` or local
    suffix is the release itself.
    """
    core = _POST_OR_LOCAL.sub("", version.strip())
    digits = core.replace(".", "")
    # ASCII only, as _version_tuple: str.isdigit() accepts "²" and "٣"
    final = bool(digits) and digits.isascii() and digits.isdigit()
    return (_version_tuple(version), 1 if final else 0)


RETIRING_FEATURES: dict[str, frozenset[str]] = {
    "AM-ROLLING-WRAP": frozenset({
        # The entries whose subject 4.0.0 removed: graduation levels and their
        # demotion, evidence citation and co-citation links, the crystal tier and its
        # tools, the durable tier, association formation, and the generated section
        # wrap. Named one by one: an entry about the store generation, the migrate
        # command, the baton or the spore store is NOT here, and stays pending.
        "AM-PRESERVE-BARE-PATH", "AM-CRYSTAL", "AM-MCP-CRYSTAL", "AM-LINKGATE",
        "AM-WRAP-GENERATED", "AM-HOP-RETIRED", "AM-DURABLE-FACTS", "AM-FORMATION-OFF",
    }),
}
"""A manifest entry that retires others, by feature: while it is pending,
:func:`pending_migrations` leaves out the pending entries named in its set. The entries
stay in the manifest as history."""


def pending_migrations(
    acknowledged_version: str | None,
    *,
    current_version: str = __version__,
    manifest: Sequence[MigrationEntry] = MIGRATION_MANIFEST,
) -> list[MigrationEntry]:
    """Return the manifest entries the adopter has not yet acknowledged AND
    that the installed version actually ships.

    An entry is pending when ``acknowledged_version < entry.version <=
    current_version``. ``acknowledged_version is None`` (never acknowledged)
    means everything up to ``current_version`` is pending. Entries newer than
    ``current_version`` are withheld — you cannot migrate to a feature you
    have not installed (guards a stale-manifest/downgrade edge). While an entry named
    in :data:`RETIRING_FEATURES` is pending, the pending entries it lists as retired
    (the ones about features it removed) are left out; every other entry stays.
    """
    current = _version_tuple(current_version)
    ack = _ack_key(acknowledged_version) if acknowledged_version else None
    pending: list[MigrationEntry] = []
    for entry in manifest:
        entry_v = _version_tuple(entry["version"])
        if entry_v > current:
            continue  # feature not installed yet — nothing to migrate to
        if ack is not None and _ack_key(entry["version"]) <= ack:
            continue  # already acknowledged at or above this version
        pending.append(entry)
    # An entry that retires others (4.0.0: the entries that teach tools and sections it
    # removed) hides exactly the ones it names. The rest stay pending, and every entry
    # stays in the manifest as history.
    retired: set[str] = set()
    for entry in pending:
        retired |= RETIRING_FEATURES.get(entry["feature"], frozenset())
    return [entry for entry in pending if entry["feature"] not in retired]


def marker_path_for(db_path: Path) -> Path:
    """The acknowledgement-marker path for a given episodic db path.

    A ``<db-stem>.migrate.json`` sibling of the db, mirroring the spore
    store's ``<db-stem>.spores.json`` sibling. Independent of the db itself —
    the db need not exist (a fresh adopter has no marker, so everything is
    pending until they ack).
    """
    db_path = Path(db_path).expanduser()
    return db_path.parent / f"{db_path.stem}.migrate.json"


def read_marker(marker_path: Path) -> str | None:
    """Read the acknowledged version from a marker file.

    Returns ``None`` if the marker is absent, unreadable, or malformed — a
    migration marker is advisory, and a corrupt/missing one safely degrades to
    "acknowledged nothing" (so ``migrate check`` re-proposes edits the AI can
    no-op, rather than crashing the adopter's workflow). Never raises.
    """
    try:
        raw = marker_path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):  # RecursionError: JSON nested past the limit
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("acknowledged_version")
    if not isinstance(version, str) or not version.strip():
        return None
    return version


def write_marker(marker_path: Path, version: str) -> None:
    """Atomically write the acknowledged version to a marker file.

    Unique-tmp + file fsync + ``os.replace`` + directory fsync — the full
    atomic-write invariant the episodic / spore stores use, so a concurrent
    writer or a crash mid-write cannot leave a torn or non-durable marker. The
    raw fd from ``mkstemp`` is closed explicitly if ``os.fdopen`` fails to take
    ownership (mirrors ``spores.py``), and the tmp sidecar is never leaked.
    """
    marker_path = Path(marker_path).expanduser()
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"acknowledged_version": version}, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f"{marker_path.stem}.",
        suffix=".migrate.json.tmp",
        dir=str(marker_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)  # fdopen didn't take ownership — close the raw fd
            raise
        with fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, marker_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    _fsync_dir(marker_path.parent)
