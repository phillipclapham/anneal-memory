"""MCP tool integrity verification for anneal-memory.

Generates and verifies SHA256 hashes of tool definitions to detect
description poisoning (malicious modification of tool descriptions
that change LLM behavior without changing tool functionality).

The TOOLS and RESOURCES lists are the canonical source of truth for
tool definitions. server.py imports them from here.

Zero dependencies beyond Python stdlib.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


# -- Canonical Tool Definitions --
# server.py imports these. tool-integrity.json is generated FROM these.

TOOLS: list[dict[str, Any]] = [
    {
        "name": "record",
        "description": (
            "Record a typed episode to memory. Call this when important "
            "decisions are made, patterns are noticed, tensions are identified, "
            "questions arise, or outcomes are observed. Record the reasoning, "
            "not just the fact — 'Chose X because Y' is more valuable than "
            "'using X'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "What happened, was observed, decided or questioned.",
                },
                "episode_type": {
                    "type": "string",
                    "enum": [
                        "observation",
                        "decision",
                        "tension",
                        "question",
                        "outcome",
                        "context",
                    ],
                    "description": (
                        "Episode type. observation=pattern/insight, "
                        "decision=committed choice, tension=conflict/tradeoff, "
                        "question=open question, outcome=result of action, "
                        "context=environmental/state info."
                    ),
                },
                "source": {
                    "type": "string",
                    "description": "Attribution. Default 'agent'.",
                    "default": "agent",
                },
                "trust": {
                    "type": "string",
                    "enum": ["agent", "tool", "external"],
                    "description": (
                        "agent (default) = your own observation or decision; tool = a "
                        "tool result you relay; external = a web page, document or "
                        "another party. Use tool/external whenever the content is "
                        "someone else's claim."
                    ),
                    "default": "agent",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional JSON metadata. recall filters on tags, a list of strings.",
                },
                "supersedes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ids of older episodes this one replaces; recall then hides them.",
                },
                "state_key": {
                    "type": "string",
                    "description": "A state slot, e.g. 'user.home_city'; case and spacing are ignored. A newer episode with the same key replaces this one with no word-overlap check: the shared key is your claim that the facts fill one slot.",
                },
                "derived_from": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ids of the episodes this was derived from; it counts at most as trusted as its most trusted source.",
                },
            },
            "required": ["content", "episode_type"],
        },
    },
    {
        "name": "recall",
        "description": (
            "Query episodes from memory with filters. Call this to find prior "
            "context before making decisions, to locate specific episodes for "
            "citation, or to review recent work. With a keyword, the most "
            "relevant episodes come first, matched word by word when no episode "
            "holds the whole phrase (the reply says so, and how to page); "
            "without one, the newest first."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "since": {
                    "type": "string",
                    "description": "ISO 8601: only episodes after this time.",
                },
                "until": {
                    "type": "string",
                    "description": "ISO 8601: only episodes before this time.",
                },
                "episode_type": {
                    "type": "string",
                    "enum": [
                        "observation",
                        "decision",
                        "tension",
                        "question",
                        "outcome",
                        "context",
                    ],
                    "description": "Filter by episode type.",
                },
                "source": {
                    "type": "string",
                    "description": "Filter by source.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Only episodes with every one of these tags (metadata.tags), matched whole.",
                },
                "model": {
                    "type": "string",
                    "description": "Only episodes labelled with this model, matched whole.",
                },
                "keyword": {
                    "type": "string",
                    "description": (
                        "A word or phrase. A multi-word phrase with no exact match "
                        "is matched word by word and ranked."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        "Maximum episodes; 0 returns nothing. Omitted: up to 20 ranked "
                        "by relevance (ranked word by word, the default is 10), "
                        "100 otherwise. With limit omitted, a ranked page also stops "
                        "before an episode that would take its episode text past "
                        "24,000 characters; the first always shows."
                    ),
                },
                "order": {
                    "type": "string",
                    "enum": ["relevance", "newest"],
                    "description": (
                        "relevance (default with a keyword) or newest (default "
                        "without); newest gives the latest on a subject."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "description": "Skip the first N matches.",
                    "default": 0,
                },
                "include_superseded": {
                    "type": "boolean",
                    "description": "Also return episodes a newer one replaced.",
                    "default": False,
                },
            },
        },
    },
    {
        "name": "read_continuity",
        "description": (
            "Read the memory file: the one document the wrap keeps current; "
            "episodes hold the rest until pruned. Call this at "
            "session start to load it. Returns its text, or says there is none "
            "yet (a store gets one at its first completed wrap)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "stale",
        "description": (
            "List the lines of the memory file that are past their date: a "
            "line whose latest date (a deadline, a due day, 'by Dec 10') is "
            "before today and that also looks forward (says something is due, "
            "pending, asked, unknown or still to do). A completed-act date "
            "('landed 11-25'), an as-of stamp and a past date on a line that "
            "only records history usually do not count. Read-only; the wrap does not "
            "use it, so call it to check the file between wraps. A listed line "
            "is a question (is it still true?), not a verdict: most are not stale."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "today": {
                    "type": "string",
                    "description": (
                        "The day to read the file as of, YYYY-MM-DD. Default: "
                        "today on the server machine."
                    ),
                },
            },
        },
    },
    {
        "name": "prepare_wrap",
        "description": (
            "Open one step of the rolling wrap and return the prompt to run. Call "
            "this at session boundaries, when the user says to wrap up, or when "
            "episodes have piled up. The reply says what to do with the prompt "
            "and the wrap token. Marks a wrap in progress until it is saved or "
            "cancelled."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_chars": {
                    "type": "integer",
                    "description": (
                        "Hard limit on the memory file in characters: the prompt "
                        "states it and save_continuity enforces it. Default 26000."
                    ),
                },
                "tz": {
                    "type": "string",
                    "description": (
                        "IANA time zone a day is cut in, e.g. 'America/New_York'. "
                        "Default: the server machine's own."
                    ),
                },
            },
        },
    },
    {
        "name": "save_continuity",
        "description": (
            "Save the memory file: the model's whole reply to the step "
            "prepare_wrap opened. Call this after running the prepare_wrap "
            "prompt. The text must be the complete new memory file, not a diff "
            "or a summary of changes. A refused save writes nothing; the "
            "refusal says why."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The complete new memory file.",
                },
                "wrap_token": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{32}$",
                    "minLength": 32,
                    "maxLength": 32,
                    "description": "Required: the token from the prepare_wrap reply.",
                },
                "prepare_id": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{32}$",
                    "minLength": 32,
                    "maxLength": 32,
                    "description": (
                        "The prepare id from the same prepare_wrap reply. Pass it: "
                        "the save is then refused for any other wrap."
                    ),
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Leave it out.",
                },
            },
            "required": ["text", "wrap_token"],
        },
    },
    {
        "name": "wrap_cancel",
        "description": (
            "Abandon a wrap that is in progress so a fresh prepare_wrap can run. "
            "Call this when prepare_wrap refuses with 'a wrap is already in "
            "progress' and that wrap is NOT going to be finished. Episodes are "
            "NOT deleted: the next prepare_wrap picks them all up. "
            "Check who owns the wrap before cancelling it. One server process "
            "runs per client session against a shared store, so the wrap may "
            "belong to another session that is still running and part-way "
            "through composing its compression; cancelling makes that session's "
            "save fail and throws its work away. Call `status` first — it "
            "reports when the wrap started, and one opened moments ago is "
            "probably a live peer rather than a corpse. Prefer finishing a wrap "
            "you opened yourself, and do not cancel to get past a "
            "save_continuity refusal you can fix by editing the text: save again. "
            "Pass the wrap_token and prepare_id prepare_wrap gave you if the wrap "
            "is yours; omit them to cancel whatever is current. A refusal says why."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "wrap_token": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{32}$",
                    "description": "The token prepare_wrap returned; the cancel is refused if that wrap is no longer the current one.",
                },
                "session_id": {
                    "type": "string",
                    "description": "Your session, for a wrap prepared under the consolidate gate.",
                },
                "force": {
                    "type": "boolean",
                    "description": "The operator's call: end a gated or token-bound wrap without its token when its preparer is gone. Discards its compression.",
                },
                "partial": {
                    "type": "boolean",
                    "description": "Clear corrupt (partial) wrap state only; needs no token.",
                },
                "prepare_id": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{32}$",
                    "minLength": 32,
                    "maxLength": 32,
                    "description": (
                        "The prepare id from the same prepare_wrap reply; needs "
                        "wrap_token. Pass it: the cancel is then refused for any "
                        "other wrap, one prepared again under the same token included."
                    ),
                },
            },
        },
    },
    {
        "name": "delete_episode",
        "description": (
            "Delete a single episode by ID. Use this for content that should not "
            "exist: accidentally recorded PII, sensitive data, or fundamentally "
            "wrong recordings. Do NOT use for factual corrections — record a new "
            "episode with the correction instead and let compression resolve it. "
            "The deletion is logged in the audit trail. The text is "
            "removed from the episodes table and overwritten in the database file "
            "(secure_delete); the WAL is emptied after the delete, or at the "
            "store's next delete or close if another connection is reading at that "
            "moment. By default, a tombstone is preserved as an existence proof for "
            "audit integrity: episode ID, original timestamp, episode type, and a "
            "content hash keyed by a per-store salt; a new episode's id is keyed "
            "by it too. The salt is kept in the database, never in the audit trail, "
            "so a guess at deleted content cannot be checked against the audit "
            "trail alone; whoever holds the database file can still guess short "
            "content from the tombstone. Disable tombstones at Store construction "
            "(keep_tombstones=False) if no hash should stay in the database. "
            "Episodes recorded before the store was upgraded, and team-imported "
            "episodes, carry an unsalted hash and id, which can be guessed for "
            "short content. The audit trail keeps each event's source, time and "
            "type in clear. Not reached: backups, the migration's .bak copy, other "
            "copies of the file, and text already consolidated into the memory file. "
            "The hash chain remains verifiable "
            "either way. This action is irreversible."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {
                    "type": "string",
                    "description": (
                        "The 8-character hex ID of the episode to delete. "
                        "Use recall or prepare_wrap to find episode IDs."
                    ),
                },
            },
            "required": ["episode_id"],
        },
        # Claude Code (documented v2.1.199+) shows this tool's permission prompt on
        # every call, even in bypassPermissions, and denies the call where nothing
        # can answer it (dontAsk, an unattended ``claude -p``). hash_tool covers it.
        "_meta": {"anthropic/requiresUserInteraction": True},
    },
    {
        "name": "status",
        "description": (
            "Get memory health metrics. Call this at session start to understand "
            "memory state, or when diagnosing issues, such as a wrap in progress. "
            "It is a health read, not integrity proof: `anneal-memory verify` "
            "checks the audit hash chain."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "spore_add",
        "description": (
            "Plant a spore: an open loop (task, question or thought) to carry "
            "forward and close later. `next` is a re-surface date, not a deadline."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["task", "question", "thought"],
                    "description": "task=doing, question=not-knowing, thought=idea.",
                },
                "text": {"type": "string"},
                "domain": {"type": "string"},
                "tier": {
                    "type": "string",
                    "enum": ["hot", "warm", "cold", "parked"],
                },
                "salience": {"type": "integer", "minimum": 0, "maximum": 3},
                "next": {"type": "string", "description": "YYYY-MM-DD or YYYY-MM-DDTHH:MM, server-local time."},
                "pointer": {"type": "string"},
            },
            "required": ["type", "text"],
        },
    },
    {
        "name": "spore_get",
        "description": "Fetch one spore by id, open or resolved.",
        "inputSchema": {
            "type": "object",
            "properties": {"spore_id": {"type": "string"}},
            "required": ["spore_id"],
        },
    },
    {
        "name": "spore_list",
        "description": "List open spores, ranked; filter by type, tier, germination or domain.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["task", "question", "thought"]},
                "tier": {"type": "string", "enum": ["hot", "warm", "cold", "parked"]},
                "germination": {"type": "string", "enum": ["growing", "resting", "dormant", "parked"]},
                "domain": {"type": "string"},
            },
        },
    },
    {
        "name": "spore_touch",
        "description": (
            "Mark an open spore seen today without resolving it; clears an "
            "elapsed `next`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"spore_id": {"type": "string"}},
            "required": ["spore_id"],
        },
    },
    {
        "name": "spore_update",
        "description": (
            "Change fields of an open spore; an empty string clears next, "
            "pointer or domain. add_note appends a dated note. Does not bump "
            "`seen`: use spore_touch for engagement."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spore_id": {"type": "string"},
                "tier": {"type": "string", "enum": ["hot", "warm", "cold", "parked"]},
                "next": {"type": "string"},
                "text": {"type": "string"},
                "salience": {"type": "integer", "minimum": 0, "maximum": 3},
                "domain": {"type": "string"},
                "pointer": {"type": "string"},
                "add_note": {"type": "string"},
            },
            "required": ["spore_id"],
        },
    },
    {
        "name": "spore_descend",
        "description": (
            "Close a spore without moving it into memory (done, dropped, "
            "composted, ...). `kind` must fit its type; a refusal lists them."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spore_id": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": ["done", "dropped", "composted", "answered", "mooted", "explored"],
                },
            },
            "required": ["spore_id", "kind"],
        },
    },
    {
        "name": "spore_ascend",
        "description": (
            "Close a spore upward, into memory: `ref` says what it became. "
            "`kind` must fit its type. This records the pointer only."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spore_id": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": ["project", "thread", "episode", "pattern", "essay"],
                },
                "ref": {"type": "string", "description": "A project path, episode id or pattern name."},
            },
            "required": ["spore_id", "kind", "ref"],
        },
    },
    {
        "name": "spore_surface",
        "description": (
            "Open spores ranked for a salience generator; top_of_mind=true "
            "keeps only the hot or growing ones."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "top_of_mind": {"type": "boolean"},
            },
        },
    },
    # -- the INTENTION names for the prospective layer (additive; the spore_* tools above are unchanged) --
    # Same store and same behaviour as their spore_* twins: `intention_add` mints `intention-NNN`
    # ids, and every id-taking tool reads either spelling (`spore-007` or `intention-007`).
    # `intention_close` / `intention_promote` are the names for spore_descend / spore_ascend.
    {
        "name": "intention_add",
        "description": (
            "Add an intention: an open loop (task, question or thought) to "
            "carry forward and close later. `next` is a re-surface date, not a deadline."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["task", "question", "thought"],
                    "description": "task=doing, question=not-knowing, thought=idea.",
                },
                "text": {"type": "string"},
                "domain": {"type": "string"},
                "tier": {
                    "type": "string",
                    "enum": ["hot", "warm", "cold", "parked"],
                },
                "salience": {"type": "integer", "minimum": 0, "maximum": 3},
                "next": {"type": "string", "description": "YYYY-MM-DD or YYYY-MM-DDTHH:MM, server-local time."},
                "pointer": {"type": "string"},
            },
            "required": ["type", "text"],
        },
    },
    {
        "name": "intention_get",
        "description": "Fetch one intention by id, open or resolved ('spore-007' reads too).",
        "inputSchema": {
            "type": "object",
            "properties": {"intention_id": {"type": "string"}},
            "required": ["intention_id"],
        },
    },
    {
        "name": "intention_list",
        "description": "List open intentions, ranked; filter by type, tier, germination or domain.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["task", "question", "thought"]},
                "tier": {"type": "string", "enum": ["hot", "warm", "cold", "parked"]},
                "germination": {"type": "string", "enum": ["growing", "resting", "dormant", "parked"]},
                "domain": {"type": "string"},
            },
        },
    },
    {
        "name": "intention_touch",
        "description": (
            "Mark an open intention seen today without resolving it; clears an "
            "elapsed `next`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"intention_id": {"type": "string"}},
            "required": ["intention_id"],
        },
    },
    {
        "name": "intention_update",
        "description": (
            "Change fields of an open intention; an empty string clears next, "
            "pointer or domain. add_note appends a dated note. Does not bump "
            "`seen`: use intention_touch for engagement."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "intention_id": {"type": "string"},
                "tier": {"type": "string", "enum": ["hot", "warm", "cold", "parked"]},
                "next": {"type": "string"},
                "text": {"type": "string"},
                "salience": {"type": "integer", "minimum": 0, "maximum": 3},
                "domain": {"type": "string"},
                "pointer": {"type": "string"},
                "add_note": {"type": "string"},
            },
            "required": ["intention_id"],
        },
    },
    {
        "name": "intention_close",
        "description": (
            "Close an intention without moving it into memory (done, dropped, "
            "composted, ...). `kind` must fit its type; a refusal lists them."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "intention_id": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": ["done", "dropped", "composted", "answered", "mooted", "explored"],
                },
            },
            "required": ["intention_id", "kind"],
        },
    },
    {
        "name": "intention_promote",
        "description": (
            "Close an intention upward, into memory: `ref` says what it became. "
            "`kind` must fit its type. This records the pointer only."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "intention_id": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": ["project", "thread", "episode", "pattern", "essay"],
                },
                "ref": {"type": "string", "description": "A project path, episode id or pattern name."},
            },
            "required": ["intention_id", "kind", "ref"],
        },
    },
    {
        "name": "intention_surface",
        "description": (
            "Open intentions ranked for a salience generator; top_of_mind=true "
            "keeps only the hot or growing ones."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "top_of_mind": {"type": "boolean"},
            },
        },
    },
]

RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "anneal://continuity",
        "name": "Continuity File",
        "description": (
            "The current compressed continuity file — always-loaded agent memory."
        ),
        "mimeType": "text/markdown",
    },
    {
        "uri": "anneal://integrity/manifest",
        "name": "Tool Integrity Manifest",
        "description": (
            "SHA-256 hashes of all tool definitions for client-side integrity "
            "verification. Compare these hashes against the tool definitions you "
            "received to detect transport-layer description mutation. This enables "
            "host-level verification WITHOUT trusting the server process."
        ),
        "mimeType": "application/json",
    },
]


def hash_tool(tool: dict[str, Any]) -> str:
    """Generate SHA256 hash of a tool's description + schema, plus ``_meta`` when present.

    ``_meta`` carries delete_episode's ask-the-person flag, so removing or changing
    it must fail the manifest. A tool without ``_meta`` hashes exactly as before.
    Uses canonical JSON (sorted keys, minimal whitespace) for determinism.
    """
    covered: dict[str, Any] = {"description": tool["description"], "inputSchema": tool["inputSchema"]}
    if "_meta" in tool:
        covered["_meta"] = tool["_meta"]
    canonical = json.dumps(
        covered,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def generate_integrity_file(path: str | Path) -> Path:
    """Generate tool-integrity.json with SHA256 hashes of all tool definitions.

    Args:
        path: Path to write the integrity file.

    Returns:
        The path written to.
    """
    path = Path(path)
    integrity = {
        "version": 1,
        "tools": {tool["name"]: hash_tool(tool) for tool in TOOLS},
    }
    path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def verify_integrity(path: str | Path) -> tuple[bool, list[str]]:
    """Verify tool definitions match their recorded hashes.

    Args:
        path: Path to the tool-integrity.json file.

    Returns:
        Tuple of (all_valid, list_of_issues). Empty issues list = all good.
    """
    path = Path(path)
    issues: list[str] = []

    if not path.exists():
        return False, ["Integrity file not found — run with --generate-integrity"]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    # ValueError: bad JSON, non-UTF-8 bytes, an integer past the digit limit (3.11+);
    # RecursionError: JSON nested past the recursion limit
    except (ValueError, RecursionError, OSError) as e:
        return False, [f"Failed to read integrity file: {e}"]

    if not isinstance(data, dict):
        return False, [
            "Failed to read integrity file: top level is "
            f"{type(data).__name__}, expected an object"
        ]
    stored_hashes = data.get("tools", {})
    if not isinstance(stored_hashes, dict):
        return False, [
            "Failed to read integrity file: 'tools' is "
            f"{type(stored_hashes).__name__}, expected an object"
        ]

    for tool in TOOLS:
        name = tool["name"]
        expected = stored_hashes.get(name)
        actual = hash_tool(tool)

        if expected is None:
            issues.append(f"Tool '{name}' not found in integrity file")
        elif expected != actual:
            issues.append(
                f"Tool '{name}' description hash mismatch (possible tampering)"
            )

    # Check for extra tools in integrity file not in our definitions
    tool_names = {t["name"] for t in TOOLS}
    for name in stored_hashes:
        if name not in tool_names:
            issues.append(f"Unknown tool '{name}' in integrity file")

    return len(issues) == 0, issues
