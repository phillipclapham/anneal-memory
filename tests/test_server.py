"""Tests for anneal_memory.server — MCP server tool handlers and protocol.

Tests the Server class by calling handler methods directly (not via stdio).
Transport layer tests (_read_message) use mocked stdin/stdout.
"""

from tests.prior_seed import seed_prior_levels
import io
import json
import re
import uuid
import warnings

import pytest
from pathlib import Path

from anneal_memory import __version__
from unittest.mock import patch

from anneal_memory.server import (
    Server, _tool_result, _response, _error_response,
    _read_message, _write_message, _EOF, _MAX_MESSAGE_SIZE,
)
from anneal_memory.store import Store, StoreError
from anneal_memory.integrity import TOOLS, RESOURCES


@pytest.fixture
def store(tmp_path):
    """Create a fresh Store for each test."""
    db_path = tmp_path / "test.db"
    s = Store(path=db_path, project_name="TestProject")
    yield s
    s.close()


@pytest.fixture
def server(store):
    """Create a Server backed by the test store."""
    return Server(store)


# -- Helper Assertions --


def _text_from_result(result: dict) -> str:
    """Extract text from a tool result dict."""
    return result["content"][0]["text"]


def _is_error(result: dict) -> bool:
    """Check if a tool result is an error."""
    return result.get("isError", False)


def _prepare(server) -> str:
    """Open a step through the tool and return its wrap token (a save needs it)."""
    return _text_from_result(server._tool_prepare_wrap({})).split("Wrap token: ")[1].split()[0]


# -- Protocol Handlers --


class TestInitialize:
    def test_returns_protocol_version(self, server):
        result = server._handle_initialize({})
        assert result["protocolVersion"] == "2024-11-05"

    def test_returns_capabilities(self, server):
        result = server._handle_initialize({})
        assert "tools" in result["capabilities"]
        assert "resources" in result["capabilities"]

    def test_returns_server_info(self, server):
        result = server._handle_initialize({})
        assert result["serverInfo"]["name"] == "anneal-memory"
        assert result["serverInfo"]["version"] == __version__


class TestPing:
    def test_returns_empty(self, server):
        assert server._handle_ping({}) == {}


class TestToolsList:
    def test_returns_all_tools(self, server):
        result = server._handle_tools_list({})
        assert len(result["tools"]) == len(TOOLS)


    def test_tools_match_integrity_definitions(self, server):
        result = server._handle_tools_list({})
        assert result["tools"] is TOOLS


class TestResourcesList:
    def test_returns_resources(self, server):
        result = server._handle_resources_list({})
        assert len(result["resources"]) == 2
        assert result["resources"][0]["uri"] == "anneal://continuity"
        assert result["resources"][1]["uri"] == "anneal://integrity/manifest"


class TestResourcesRead:
    def test_no_continuity_returns_placeholder(self, server):
        result = server._handle_resources_read({"uri": "anneal://continuity"})
        assert len(result["contents"]) == 1
        assert "No continuity file yet" in result["contents"][0]["text"]

    def test_existing_continuity_returned(self, server, store):
        store.save_continuity("# Test\n## State\nActive\n## Patterns\n## Decisions\n## Context\n")
        result = server._handle_resources_read({"uri": "anneal://continuity"})
        assert "# Test" in result["contents"][0]["text"]

    def test_integrity_manifest_returns_hashes(self, server):
        result = server._handle_resources_read({"uri": "anneal://integrity/manifest"})
        assert len(result["contents"]) == 1
        content = result["contents"][0]
        assert content["mimeType"] == "application/json"
        import json
        manifest = json.loads(content["text"])
        assert manifest["algorithm"] == "SHA-256"
        # A host that re-derives a hash from tools/list needs the formula: delete_episode's
        # hash includes its _meta, so a host that hashes description + inputSchema alone differs.
        assert all(word in manifest["covers"] for word in ("description", "inputSchema", "_meta"))
        # The recipe the two lines state, followed literally by a host, reproduces every hash:
        # compact separators, sorted keys, non-ASCII as lowercase \uXXXX escapes.
        assert "ensure_ascii" in manifest["canonicalization"] and "separators" in manifest["canonicalization"]
        # The escape shape the line claims, measured on CPython 3.13 on 2026-12-01: lowercase hex,
        # and a character above U+FFFF written as its UTF-16 surrogate pair. The literal below is
        # CPython's output for the sample characters, not a value the server computes.
        assert "lowercase hex digits" in manifest["canonicalization"]
        assert "surrogate pair" in manifest["canonicalization"]
        assert "U+0000 to U+001F" in manifest["canonicalization"]
        assert "forward slash is not escaped" in manifest["canonicalization"]
        assert json.dumps("é\U0001f600—", ensure_ascii=True) == '"\\u00e9\\ud83d\\ude00\\u2014"'
        # The control and short-form escapes the recipe now names, same measurement (2026-12-01).
        assert json.dumps("\"\\\n\t\r\x08\x0c\x01\x7f/", ensure_ascii=True) == r'"\"\\\n\t\r\b\f\u0001\u007f/"'
        import hashlib
        # Without a non-ASCII tool the escaping rule would go untested.
        assert any(not t["description"].isascii() for t in TOOLS)
        for tool in TOOLS:
            covered = {"description": tool["description"], "inputSchema": tool["inputSchema"]}
            if "_meta" in tool:
                covered["_meta"] = tool["_meta"]
            recipe = json.dumps(covered, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            assert recipe.isascii()
            assert hashlib.sha256(recipe.encode("utf-8")).hexdigest() == manifest["tools"][tool["name"]], tool["name"]
        assert "tools" in manifest
        assert "record" in manifest["tools"]
        assert "delete_episode" in manifest["tools"]
        assert "spore_add" in manifest["tools"]
        assert "read_continuity" in manifest["tools"]
        assert len(manifest["tools"]) == len(TOOLS)

    def test_unknown_uri_returns_empty(self, server):
        result = server._handle_resources_read({"uri": "anneal://unknown"})
        assert result["contents"] == []


class TestToolsCall:
    def test_unknown_tool_returns_error(self, server):
        result = server._handle_tools_call({"name": "nonexistent", "arguments": {}})
        assert _is_error(result)
        assert "Unknown tool" in _text_from_result(result)


# -- Tool: record --


class TestToolRecord:
    def test_record_observation(self, server):
        result = server._tool_record({
            "content": "Noticed a pattern in the data",
            "episode_type": "observation",
        })
        assert not _is_error(result)
        text = _text_from_result(result)
        assert "Recorded observation" in text
        assert "(" in text  # Contains episode ID

    def test_record_all_types(self, server):
        for t in ["observation", "decision", "tension", "question", "outcome", "context"]:
            result = server._tool_record({
                "content": f"Test {t}",
                "episode_type": t,
            })
            assert not _is_error(result)
            assert t in _text_from_result(result)

    def test_record_with_source(self, server):
        result = server._tool_record({
            "content": "External observation",
            "episode_type": "observation",
            "source": "user",
        })
        assert not _is_error(result)

    def test_record_with_metadata(self, server):
        result = server._tool_record({
            "content": "Observation with metadata",
            "episode_type": "observation",
            "metadata": {"confidence": 0.9},
        })
        assert not _is_error(result)

    def test_record_empty_content_fails(self, server):
        result = server._tool_record({
            "content": "",
            "episode_type": "observation",
        })
        assert _is_error(result)

    def test_record_missing_content_fails(self, server):
        result = server._tool_record({
            "episode_type": "observation",
        })
        assert _is_error(result)

    def test_record_missing_type_fails(self, server):
        result = server._tool_record({
            "content": "Something",
        })
        assert _is_error(result)

    def test_record_invalid_type_fails(self, server):
        result = server._tool_record({
            "content": "Something",
            "episode_type": "invalid_type",
        })
        assert _is_error(result)


# -- Tool: delete_episode --


class TestToolDeleteEpisode:
    def test_delete_existing_episode(self, server, store):
        ep = store.record("Test episode", "observation")
        result = server._tool_delete_episode({"episode_id": ep.id})
        assert not _is_error(result)
        assert ep.id in _text_from_result(result)
        assert "Deleted" in _text_from_result(result)
        # Verify actually deleted
        recalled = store.recall(keyword="Test episode")
        assert len(recalled.episodes) == 0

    def test_delete_nonexistent_episode(self, server):
        result = server._tool_delete_episode({"episode_id": "deadbeef"})
        assert _is_error(result)
        assert "not found" in _text_from_result(result)

    def test_delete_empty_id_fails(self, server):
        result = server._tool_delete_episode({"episode_id": ""})
        assert _is_error(result)
        assert "required" in _text_from_result(result)

    def test_delete_missing_id_fails(self, server):
        result = server._tool_delete_episode({})
        assert _is_error(result)
        assert "required" in _text_from_result(result)

    def test_delete_no_associations_message(self, server, store):
        ep = store.record("Solo episode", "decision")
        result = server._tool_delete_episode({"episode_id": ep.id})
        text = _text_from_result(result)
        assert "associated link" not in text
        assert "audit trail" in text

    def test_delete_whitespace_id_fails(self, server):
        result = server._tool_delete_episode({"episode_id": "   "})
        assert _is_error(result)
        assert "required" in _text_from_result(result)


# -- Tool: recall --


class TestToolRecall:
    def test_recall_empty_store(self, server):
        result = server._tool_recall({})
        text = _text_from_result(result)
        assert "No matching episodes" in text

    def test_recall_after_recording(self, server):
        server._tool_record({
            "content": "First observation",
            "episode_type": "observation",
        })
        server._tool_record({
            "content": "A decision was made",
            "episode_type": "decision",
        })
        result = server._tool_recall({})
        text = _text_from_result(result)
        assert "Found 2 episodes" in text
        assert "First observation" in text
        assert "A decision was made" in text

    def test_recall_by_type(self, server):
        server._tool_record({"content": "Obs 1", "episode_type": "observation"})
        server._tool_record({"content": "Dec 1", "episode_type": "decision"})
        result = server._tool_recall({"episode_type": "decision"})
        text = _text_from_result(result)
        assert "Found 1 episodes" in text
        assert "Dec 1" in text
        assert "Obs 1" not in text

    def test_recall_by_keyword(self, server):
        server._tool_record({"content": "SQLite is great", "episode_type": "observation"})
        server._tool_record({"content": "Redis is fast", "episode_type": "observation"})
        result = server._tool_recall({"keyword": "SQLite"})
        text = _text_from_result(result)
        assert "SQLite" in text
        assert "Redis" not in text

    def test_recall_with_limit(self, server):
        for i in range(5):
            server._tool_record({"content": f"Episode {i}", "episode_type": "observation"})
        result = server._tool_recall({"limit": 2})
        text = _text_from_result(result)
        assert "Found 5 episodes (showing 2)" in text

    def test_recall_by_source(self, server):
        server._tool_record({"content": "Agent obs", "episode_type": "observation", "source": "agent"})
        server._tool_record({"content": "User obs", "episode_type": "observation", "source": "user"})
        result = server._tool_recall({"source": "user"})
        text = _text_from_result(result)
        assert "User obs" in text
        assert "Agent obs" not in text


# -- Tool: status --


class TestToolStatus:
    def test_empty_store_status(self, server):
        result = server._tool_status({})
        text = _text_from_result(result)
        assert "Episodes: 0 total" in text
        assert "Wraps: 0 completed" in text
        assert "Last wrap: never" in text
        assert "not yet created" in text

    def test_status_after_recording(self, server):
        server._tool_record({"content": "Test", "episode_type": "observation"})
        server._tool_record({"content": "Test2", "episode_type": "decision"})
        result = server._tool_status({})
        text = _text_from_result(result)
        assert "Episodes: 2 total" in text
        assert "observation: 1" in text
        assert "decision: 1" in text

    def test_status_after_wrap(self, server, store):
        server._tool_record({"content": "Test", "episode_type": "observation"})
        # Manually complete a wrap to test status
        store.wrap_started(token=uuid.uuid4().hex, episode_ids=[])
        store.wrap_completed(episodes_compressed=1, continuity_chars=100)
        result = server._tool_status({})
        text = _text_from_result(result)
        assert "Wraps: 1 completed" in text

    # -- Audit health visibility (Diogenes ARCH finding, Apr 13 2026) --

    def test_status_surfaces_audit_enabled(self, server):
        """Default fixture enables audit — status must show it."""
        server._tool_record({"content": "Test", "episode_type": "observation"})
        result = server._tool_status({})
        text = _text_from_result(result)
        assert "Audit: enabled" in text
        assert "entries" in text
        assert ".audit.jsonl" in text
        assert "retention unlimited" in text
        assert re.search(r"anneal-memory --db .+ verify", text)

    def test_status_surfaces_audit_disabled(self, tmp_path):
        """audit=False: status must say so in one clean line."""
        db_path = str(tmp_path / "noaudit.db")
        s = Store(path=db_path, project_name="NoAudit", audit=False)
        try:
            srv = Server(s)
            result = srv._tool_status({})
            text = _text_from_result(result)
            assert "Audit: disabled" in text
            assert ".audit.jsonl" not in text
        finally:
            s.close()

    def test_status_surfaces_audit_retention_days(self, tmp_path):
        """Finite retention window surfaces in the line."""
        db_path = str(tmp_path / "retain.db")
        s = Store(
            path=db_path,
            project_name="Retain",
            audit=True,
            audit_retention_days=30,
        )
        try:
            srv = Server(s)
            srv._tool_record({"content": "Test", "episode_type": "observation"})
            result = srv._tool_status({})
            text = _text_from_result(result)
            assert "retention 30d" in text
        finally:
            s.close()

    def test_status_surfaces_prune_failures_on_the_held_store_instance(
        self, tmp_path
    ):
        """The MCP server holds ONE long-lived Store, so a prune failure
        recorded on it must reach ``_tool_status`` (Diogenes 2026-09-17, wired
        after codex L3 found the new field reached no transport)."""
        db_path = str(tmp_path / "prune_fail_mcp.db")
        s = Store(path=db_path, project_name="PruneFailMCP")
        try:
            s._record_prune_failure("wrap_completed: OperationalError: full")
            srv = Server(s)
            result = srv._tool_status({})
            text = _text_from_result(result)
            assert "1 post-commit auto-prune failure" in text
            assert "wrap_completed" in text
        finally:
            s.close()

    def test_status_prune_line_clears_after_a_later_prune_completes(
        self, tmp_path, monkeypatch
    ):
        """Diogenes 2026-09-18 LOW: the line said "may be behind" for the
        whole process life even after retention caught up. Fail, recover,
        and the line must stop claiming retention is behind."""
        import sqlite3

        db_path = str(tmp_path / "prune_recover_mcp.db")
        s = Store(path=db_path, project_name="PruneRecoverMCP", retention_days=7)
        try:
            real_prune = Store.prune

            def failing_prune(self, older_than_days=None):
                with self._db_boundary("prune"):
                    raise sqlite3.OperationalError("database or disk is full")

            monkeypatch.setattr(Store, "prune", failing_prune)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s.wrap_completed(episodes_compressed=1, continuity_chars=10)
            srv = Server(s)
            assert "retention may be behind" in _text_from_result(
                srv._tool_status({})
            )

            monkeypatch.setattr(Store, "prune", real_prune)
            s.wrap_completed(episodes_compressed=1, continuity_chars=10)
            text = _text_from_result(srv._tool_status({}))
            assert "1 post-commit auto-prune failure" in text
            assert "retention may be behind" not in text
            assert "caught up" in text
        finally:
            s.close()

    def test_wider_override_prune_does_not_clear_the_behind_flag(
        self, tmp_path
    ):
        """A prune(older_than_days=365) completing must not claim a 7-day
        retention has caught up while a 30-day-old episode is still there."""
        db_path = str(tmp_path / "prune_override.db")
        s = Store(path=db_path, project_name="PruneOverride", retention_days=7)
        try:
            s.record("old", episode_type="observation")
            s._conn.execute(
                "UPDATE episodes SET timestamp = "
                "strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-30 days')"
            )
            s._conn.commit()
            s._record_prune_failure("wrap_completed: OperationalError: full")
            assert s.prune(older_than_days=365) == 0
            assert s.status().prune_behind is True
            assert s.prune() == 1
            assert s.status().prune_behind is False
        finally:
            s.close()

    def test_override_prune_clears_flag_only_when_it_covers_retention(
        self, tmp_path
    ):
        """Boundary of covers_retention: a wider override that DOES delete a
        row leaves the flag set; an override equal to retention clears it."""
        s = Store(
            path=str(tmp_path / "prune_cover.db"),
            project_name="PruneCover",
            retention_days=7,
        )
        try:
            s.record("ancient", episode_type="observation")
            s.record("stale", episode_type="observation")
            s._conn.execute(
                "UPDATE episodes SET timestamp = "
                "strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-400 days') "
                "WHERE content = 'ancient'"
            )
            s._conn.execute(
                "UPDATE episodes SET timestamp = "
                "strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-30 days') "
                "WHERE content = 'stale'"
            )
            s._conn.commit()
            s._record_prune_failure("wrap_completed: OperationalError: full")
            assert s.prune(older_than_days=365) == 1
            assert s.status().prune_behind is True
            assert s.prune(older_than_days=7) == 1
            assert s.status().prune_behind is False
        finally:
            s.close()

    def test_status_omits_prune_failure_line_when_none_recorded(self, server):
        """No prune failure recorded — the line must not appear at all."""
        result = server._tool_status({})
        text = _text_from_result(result)
        assert "auto-prune failure" not in text


# -- Tool: prepare_wrap --


class TestToolPrepareWrap:
    def test_no_episodes_returns_message(self, server):
        result = server._tool_prepare_wrap({})
        text = _text_from_result(result)
        assert "No episodes since last wrap" in text

    def test_returns_the_step_and_the_token(self, server):
        server._tool_record({"content": "Pattern noticed", "episode_type": "observation"})
        server._tool_record({"content": "Chose SQLite", "episode_type": "decision"})
        result = server._tool_prepare_wrap({})
        text = _text_from_result(result)
        assert not _is_error(result)
        assert "Wrap token:" in text
        assert "WORK LOG FOR" in text
        assert "Pattern noticed" in text
        assert "Chose SQLite" in text
        assert "no memory file yet" in text

    def test_wrap_in_progress_returns_is_error(self, server):
        """AM-PREPARE-GUARD (0.4.2): a second prepare_wrap while a wrap is
        open surfaces as a clean is_error tool result. The library raises
        WrapInProgressError; the tools/call dispatch wrapper turns any
        exception into is_error=True, so no per-tool catch is needed."""
        server._tool_record({"content": "Pattern noticed", "episode_type": "observation"})
        server._tool_prepare_wrap({})  # marks wrap in progress
        server._tool_record({"content": "Another one", "episode_type": "observation"})
        # Route through the dispatch wrapper (the layer that catches).
        result = server._handle_tools_call(
            {"name": "prepare_wrap", "arguments": {}}
        )
        assert _is_error(result)
        assert "a wrap is already in progress" in _text_from_result(result)

    def test_includes_existing_continuity(self, server, store):
        continuity = "# TestProject — Memory\nthought: something\n"
        store.save_continuity(continuity)
        store.wrap_completed(episodes_compressed=0, continuity_chars=len(continuity))
        server._tool_record({"content": "New finding", "episode_type": "observation"})
        text = _text_from_result(server._tool_prepare_wrap({}))
        assert "CURRENT MEMORY FILE" in text
        assert "thought: something" in text

    def test_custom_max_chars(self, server):
        server._tool_record({"content": "Test", "episode_type": "observation"})
        result = server._tool_prepare_wrap({"max_chars": 5000})
        text = _text_from_result(result)
        assert "5,000" in text


# -- Tool: save_continuity --


class TestToolSaveContinuity:
    def test_save_valid_continuity(self, server):
        server._tool_record({"content": "Test obs", "episode_type": "observation"})
        text = "# TestProject — Memory\n\nActive on test.\n"
        token = _prepare(server)
        result = server._tool_save_continuity({"text": text, "wrap_token": token})
        assert not _is_error(result)
        output = _text_from_result(result)
        assert "Memory file saved" in output
        assert "Episodes compressed: 1" in output

    def test_save_empty_text_fails(self, server):
        result = server._tool_save_continuity({"text": ""})
        assert _is_error(result)

    def test_save_missing_text_fails(self, server):
        result = server._tool_save_continuity({})
        assert _is_error(result)

    def test_save_over_the_limit_fails_and_keeps_the_step_open(self, server, store):
        server._tool_record({"content": "Test obs", "episode_type": "observation"})
        token = _prepare(server)
        result = server._tool_save_continuity({"text": "x" * 30000, "wrap_token": token})
        assert _is_error(result)
        assert "over the" in _text_from_result(result)
        assert store.status().wrap_in_progress



# -- 0.9.8: MCP wrap_cancel (AM-MCP-WRAPCANCEL) --


class TestToolWrapCancel:
    """The MCP escape hatch for a stuck wrap.

    Reported by Alex De Groodt 2026-08-04: an agent that hit
    WrapInProgressError over MCP had no in-band way out — wrap_cancel
    existed only as a CLI subcommand and a Python method — so his wrap
    stayed stuck for three days with 31 episodes stranded while the
    hook kept advising him to run prepare_wrap.

    Every test here routes through ``_handle_tools_call``, not the
    private handler. Reaching the private method proves nothing about
    the finding: the defect was that the tool was not DISPATCHABLE.
    """

    def test_tool_is_dispatchable_by_name(self, server):
        """The regression proper: 'wrap_cancel' resolves to a handler.

        Before 0.9.8 this returned the 'Unknown tool' error result.
        """
        result = server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        assert not _is_error(result)
        assert "Unknown tool" not in _text_from_result(result)

    def test_advertised_in_tools_list(self, server):
        names = {t["name"] for t in server._handle_tools_list({})["tools"]}
        assert "wrap_cancel" in names

    def test_description_warns_about_a_LIVE_peer_session(self, server):
        """L3 (codex) caught this: anneal runs one server process per client
        session against a shared store, so the wrap this tool clears may belong
        to a sibling that is still compressing. The description is the ONLY
        thing the model reads before calling, so the hazard has to live there —
        a tool that presents a destructive act on another session's state as
        free will be called freely."""
        desc = next(t for t in TOOLS if t["name"] == "wrap_cancel")["description"]
        # Assert the SEMANTICS, not the register. The first version of this
        # pinned the literal string "STILL RUNNING" and broke when the caps were
        # folded into plain prose — a test that fails on a rewording which
        # preserves every fact is pinning the wrong thing.
        assert "another session that is still running" in desc.lower()
        assert "status" in desc                       # the surface to check
        assert "throws its work away" in desc         # the consequence, named
        assert "started" in desc                      # the discriminator (age)

    def test_unblocks_a_stuck_wrap_end_to_end(self, server, store):
        """Alex's exact scenario, start to finish.

        prepare_wrap -> (session dies) -> prepare_wrap refuses forever
        -> wrap_cancel -> prepare_wrap works again, and NOTHING from
        the abandoned window was lost.
        """
        server._tool_record({"content": "Episode one", "episode_type": "observation"})
        server._tool_prepare_wrap({})  # marks the wrap in progress
        server._tool_record({"content": "Episode two", "episode_type": "observation"})

        blocked = server._handle_tools_call({"name": "prepare_wrap", "arguments": {}})
        assert _is_error(blocked)
        assert "a wrap is already in progress" in _text_from_result(blocked)

        cancelled = server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        assert not _is_error(cancelled)
        assert store.load_wrap_snapshot() is None

        unblocked = server._handle_tools_call({"name": "prepare_wrap", "arguments": {}})
        assert not _is_error(unblocked)
        text = _text_from_result(unblocked)
        # Both episodes survive the cancel — the abandoned window is
        # released back, not deleted. This is the claim the tool
        # description makes to the agent, so it is the claim under test.
        assert "Episode one" in text
        assert "Episode two" in text

    def test_reports_the_cancelled_token_and_episode_count(self, server, store):
        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_record({"content": "Two", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        token = store.load_wrap_snapshot()["token"]

        text = _text_from_result(
            server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        )
        assert token in text
        assert "2 episode(s) released" in text  # exact: "2 episode" also matches "12 episode(s)"

    def test_no_wrap_in_progress_is_not_an_error(self, server):
        """Idempotent by design: cancelling when idle clears state and
        says so, rather than refusing. An agent recovering from an
        unknown state must be able to call this blind."""
        result = server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        assert not _is_error(result)
        assert "No wrap was in progress" in _text_from_result(result)

    def test_partial_state_is_still_cancellable(self, server, store):
        """The recovery scenario the tool most exists for.

        A partial wrap state (started_at set, token missing) makes
        load_wrap_snapshot raise StoreError. cli.cmd_wrap_cancel falls
        back rather than propagating, and the MCP handler must match —
        otherwise the one state you cannot recover from is the one that
        needs recovering.
        """
        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        # Corrupt into a partial state: started_at kept, token cleared.
        store._conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            ("wrap_token", ""),
        )
        store._conn.commit()
        with pytest.raises(StoreError):
            store.load_wrap_snapshot()

        result = server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        assert not _is_error(result)
        # State is genuinely clear afterwards, not merely reported clear.
        assert store.load_wrap_snapshot() is None
        assert not _is_error(
            server._handle_tools_call({"name": "prepare_wrap", "arguments": {}})
        )


class TestWrapCancelReceiptIsRaceFree:
    """L3 CONSENSUS (codex HIGH + glm MED), found after the tool shipped in
    this same release.

    The handler used to `load_wrap_snapshot()` first so it had something to
    report, then call `wrap_cancelled()`. That is a TOCTOU: `wrap_cancelled()`
    clears whatever is CURRENT, so between the read and the clear a peer can
    finish the observed wrap and start a new one — and the call then destroys
    the NEW wrap while reporting the OLD token. The operator is told they
    cleaned up a corpse when they killed a live peer.
    """

    def test_handler_does_not_pre_read_the_snapshot(self, server, store):
        """The structural assertion. A handler that reads before clearing has
        the window no matter how the report is phrased, so pin the ABSENCE of
        the second read rather than the wording it produced."""
        calls = []
        real = store.load_wrap_snapshot
        def spy():
            calls.append("load_wrap_snapshot")
            return real()

        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        # Installed AFTER prepare: prepare_wrap itself observes the snapshot (0.9.15) and
        # this test is about the wrap_cancel handler only.
        store.load_wrap_snapshot = spy  # type: ignore[method-assign]
        server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        assert calls == [], (
            "wrap_cancel read the snapshot before clearing — that is the "
            "read-then-clear race the receipt exists to remove"
        )

    def test_receipt_describes_what_was_actually_cleared(self, server, store):
        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_record({"content": "Two", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        token = store.load_wrap_snapshot()["token"]

        text = _text_from_result(
            server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        )
        assert token in text
        assert "2 episode(s) released" in text  # exact: "2 episode" also matches "12 episode(s)"

    def test_report_names_the_current_wrap_not_an_earlier_one(self, server, store):
        """SEQUENTIAL replacement — no concurrency here, deliberately.

        ⚠ RENAMED 2026-09-03. This was called
        ``test_report_cannot_name_a_wrap_it_did_not_clear`` and its docstring
        opened "The race made concrete", but the peer replacement below happens
        BEFORE ``_handle_tools_call`` is ever entered: nothing interleaves, so
        no window is exercised. The name and docstring are what a future reader
        consults to decide whether the race class is covered, and both
        certified a property this body cannot see. Diogenes 2026-09-03 MEDIUM.

        What it DOES prove is real and worth keeping: the handler reports
        CURRENT state rather than a value read earlier, which kills the
        pre-read mutant. The interleaved case is
        :meth:`test_a_peer_installed_between_read_and_clear_is_not_destroyed`.
        """
        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        stale_token = store.load_wrap_snapshot()["token"]

        # The peer finishes that wrap and immediately starts another.
        store.wrap_cancelled()
        store.wrap_started(token="b" * 32, episode_ids=["cafebabe"])

        text = _text_from_result(
            server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        )
        assert "b" * 32 in text, "did not report the wrap it actually cleared"
        assert stale_token not in text, (
            "reported a token from a wrap that had already completed — the "
            "operator would believe a corpse was cleared"
        )

    def test_a_peer_installed_between_read_and_clear_is_not_destroyed(
        self, tmp_path
    ):
        """THE ACTUAL RACE — a peer write injected BETWEEN the caller's reads
        and the caller's clear, on a SECOND CONNECTION, driven to completion.

        This is the test the class name always claimed to have. Without
        ``BEGIN IMMEDIATE`` in ``Store.wrap_cancelled`` the three metadata
        SELECTs run in autocommit (``isolation_level=""`` fires BEGIN before
        DML only), the peer's new wrap lands in the gap, and the caller's
        unconditional clear destroys it while reporting the OLD token — the
        operator is told a corpse was cleared. Measured 2026-09-03.

        MUTATION-CHECKED: delete the ``BEGIN IMMEDIATE`` statement FROM
        ``wrap_cancelled`` and this test fails; the rest of the suite stays
        green. ⚠ Scope the mutation to that one site — there are now two
        (``wrap_started`` has one as well), and stripping both fails two tests.

        ⏱ The healthy path burns the full 1.0s wait BY DESIGN: the peer is
        blocked on the write lock and must not finish. Timing margins measured
        by the L1 seat — under the mutant the peer completes in ~60 ms against
        a 1.0s window (~16x), and the block is bounded by sqlite3's 5.0s busy
        timeout against that same 1.0s (~5x). Neither is tight.
        """
        import threading

        db = tmp_path / "race.db"
        caller = Store(path=db, project_name="TestProject")
        try:
            ep = caller.record("one", "observation")
            old_token = "a" * 32
            caller.wrap_started(token=old_token, episode_ids=[ep.id])

            new_token = "b" * 32
            peer_ready = threading.Event()
            release_peer = threading.Event()
            peer_done = threading.Event()
            peer_error: list[BaseException] = []

            def peer_replaces_the_wrap():
                # The peer Store is built INSIDE the thread: sqlite3 objects
                # may only be used on the thread that created them.
                try:
                    peer = Store(path=db, project_name="TestProject")
                    try:
                        peer_ready.set()  # open and scheduled, before any lock
                        release_peer.wait(timeout=10.0)
                        # Finish the observed wrap and immediately start a new
                        # one. Under BEGIN IMMEDIATE this blocks on the write
                        # lock until the caller commits — which is the point.
                        peer.wrap_cancelled()
                        peer.wrap_started(
                            token=new_token, episode_ids=["cafebabe"]
                        )
                    finally:
                        peer.close()
                except BaseException as exc:  # pragma: no cover - diagnostic
                    peer_error.append(exc)
                finally:
                    peer_done.set()

            worker = threading.Thread(target=peer_replaces_the_wrap, daemon=True)
            real_get = caller._get_metadata
            # ⭐ THE MECHANISM, CAPTURED SO IT CAN BE ASSERTED. Recording whether
            # the peer finished DURING the caller's lock is what proves the lock
            # did the work; asserting only the surviving wrap would also pass if
            # something unrelated happened to serialize the two. L1 seat.
            peer_finished_during_lock: list[bool] = []
            held_the_lock: list[bool] = []

            def inject_after_last_read(key: str):
                value = real_get(key)
                # Keyed on the LAST key wrap_cancelled reads, not on a count.
                # `len(reads) == 3` hardcoded the number of _get_metadata calls,
                # so adding a fourth read would slide the injection into the
                # MIDDLE of the read set and quietly weaken the window while the
                # test still passed. L1 seat NOTE-2.
                if key == "wrap_episode_ids":
                    # The gap: caller has read everything, has cleared nothing.
                    # ⭐ DETERMINISTIC PROOF OF THE MECHANISM, not a timeout.
                    # peer-noncompletion-within-1s is evidence, not proof: a
                    # mutant that simply fails to schedule the peer produces the
                    # identical observation and every later assertion passes.
                    # in_transaction is True here IFF BEGIN IMMEDIATE ran, so it
                    # kills the mutant with no timing dependence at all. codex L3.
                    held_the_lock.append(caller._conn.in_transaction)
                    release_peer.set()
                    peer_finished_during_lock.append(peer_done.wait(timeout=1.0))
                return value

            # ⭐ THE BARRIER (codex L3). Asserting only "the peer did not finish
            # inside the window" cannot tell BLOCKED-ON-THE-LOCK from
            # NEVER-SCHEDULED — under the mutant a thread starved for one second
            # produces the same observation and the test passes on the live
            # defect. So the peer opens its store and signals READY *before* the
            # caller takes the lock (a Store() open would itself block on the
            # lock, so the barrier cannot sit after construction), the caller
            # proves it reached that point, and only then releases it into the
            # gap. Now "did not finish" means one thing.
            worker.start()
            assert peer_ready.wait(timeout=10.0), (
                "peer thread never opened its store — the window was never armed"
            )

            caller._get_metadata = inject_after_last_read  # type: ignore[method-assign]
            receipt = caller.wrap_cancelled()
            caller._get_metadata = real_get  # type: ignore[method-assign]

            worker.join(timeout=10.0)
            assert not worker.is_alive(), "peer thread never completed"
            assert not peer_error, f"peer thread raised: {peer_error!r}"

            # ⭐ The lock is the assertion, not a lucky outcome.
            assert held_the_lock == [True], (
                "the caller was NOT inside a transaction at the injection "
                "point — BEGIN IMMEDIATE did not run, so nothing was holding "
                "the write lock and the window is open"
            )
            assert peer_finished_during_lock == [False], (
                "the peer completed its write while the caller held the write "
                "lock — nothing serialized them, so the guarantee under test "
                "was never exercised"
            )

            # The receipt must describe the wrap the CLEAR saw.
            assert receipt.token == old_token

            # ⭐ THE ASSERTION THE OLD TEST COULD NOT MAKE: the peer's wrap
            # must still be there. If the clear ran while the peer's write was
            # already committed, this is None and a live wrap was destroyed.
            verifier = Store(path=db, project_name="TestProject")
            try:
                surviving = verifier.load_wrap_snapshot()
            finally:
                verifier.close()
            assert surviving is not None, (
                "the peer's live wrap was destroyed by a cancel that reported "
                "an older token — the read/clear window is open"
            )
            assert surviving["token"] == new_token
        finally:
            caller.close()

    def test_write_lock_contention_tells_the_agent_not_to_retry(self, tmp_path):
        """The failure mode BEGIN IMMEDIATE introduced, given a reachable action.

        Closing the read/clear race means a peer holding the write lock now
        blocks this call and then surfaces "database is locked". Shipping that
        bare would repeat 0.9.8's own defect — a recovery message naming no
        path its caller can take — on the tool an agent calls when it is
        already stuck. And the lock is SIGNAL: it proves a peer is writing, so
        the wrap is live and must NOT be cancelled.

        Real contention, not a mock: a second connection holds an actual
        BEGIN IMMEDIATE. busy_timeout is shortened so the test does not pay
        sqlite3's 5s default.
        """
        import sqlite3

        db = tmp_path / "contended.db"
        s = Store(path=db, project_name="TestProject")
        try:
            srv = Server(s)
            srv._tool_record({"content": "One", "episode_type": "observation"})
            srv._tool_prepare_wrap({})

            peer = sqlite3.connect(str(db))
            try:
                peer.execute("BEGIN IMMEDIATE")  # hold the write lock
                s._conn.execute("PRAGMA busy_timeout=100")

                result = srv._handle_tools_call(
                    {"name": "wrap_cancel", "arguments": {}}
                )
                text = _text_from_result(result)
                assert _is_error(result)
                assert "Do NOT retry" in text, text
                assert "database is locked" not in text.lower(), (
                    "leaked the raw SQLite string instead of a next action"
                )
                # ⭐ THE MESSAGE MUST NOT CLAIM THE WRAP IS LIVE, AND THIS TEST
                # IS THE COUNTEREXAMPLE. The lock above is held by a RAW
                # BEGIN IMMEDIATE on an unrelated connection — no wrap, no peer
                # session. An earlier draft asserted "live" here, i.e. this body
                # demonstrated the refutation while certifying the claim.
                # codex L3.
                assert "no ownership" in text.lower() or "does NOT tell you" in text, (
                    "message must say a lock carries no ownership: " + text
                )
                assert "is LIVE, not stranded" not in text, (
                    "claims the pending wrap is live; a write lock proves only "
                    "that SOMETHING is writing — an unrelated record, prune or "
                    "abandoned transaction holds it identically: " + text
                )
            finally:
                peer.rollback()
                peer.close()

            # And the wrap is still intact — nothing was destroyed.
            assert s.load_wrap_snapshot() is not None
        finally:
            s.close()

    def test_an_unrelated_database_error_is_not_swallowed_as_contention(
        self, server, store, monkeypatch
    ):
        """The catch must be NARROW. A guard that treats every StoreDatabaseError
        as lock contention would hide real corruption behind a soothing
        'a peer is writing' message — the same shape as reporting a corpse
        cleared. Pin that only genuine contention takes that branch."""
        from anneal_memory.store import StoreDatabaseError

        import sqlite3

        def boom(*, expect_token=None, session_id=None, force=False):
            # ⚠ The cause must be a REAL, NON-BUSY OperationalError. Raising
            # with no __cause__ at all made this vacuous: the predicate exits at
            # its first isinstance check, so a regression classifying EVERY
            # OperationalError as contention would still have passed here.
            # codex L3.
            cause = sqlite3.OperationalError("disk I/O error")
            try:
                raise cause
            except sqlite3.OperationalError as exc:
                raise StoreDatabaseError(
                    "SQLite wrap_cancelled failed on /tmp/x: disk I/O error",
                    operation="wrap_cancelled",
                    path="/tmp/x",
                    cause_type_name="OperationalError",
                ) from exc

        monkeypatch.setattr(store, "wrap_cancelled", boom)
        result = server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        text = _text_from_result(result)
        assert _is_error(result)
        assert "Do NOT retry" not in text, (
            "an unrelated database error was reported as write-lock contention"
        )
        assert "disk I/O error" in text

    def test_reports_start_time_so_a_peer_kill_is_visible(self, server, store):
        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        started = store.get_wrap_started_at()
        text = _text_from_result(
            server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        )
        assert started and started in text


class TestWrapCancelPartialStateMessage:
    """L3 codex#4 / glm LOW. On the tool's PRIMARY recovery path — a corrupt
    partial wrap state — the response said "No wrap was in progress", which is
    false and contradicts the WrapInProgressError that sent the operator here.
    Right outcome, wrong story, on the one case the tool most exists for."""

    def _corrupt(self, server, store):
        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        store._conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            ("wrap_token", ""),
        )
        store._conn.commit()

    def test_says_the_state_was_corrupt_not_absent(self, server, store):
        self._corrupt(server, store)
        text = _text_from_result(
            server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        )
        assert "CORRUPT" in text
        assert "No wrap was in progress" not in text

    def test_still_actually_clears_it(self, server, store):
        self._corrupt(server, store)
        server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        assert store.load_wrap_snapshot() is None
        assert not _is_error(
            server._handle_tools_call({"name": "prepare_wrap", "arguments": {}})
        )

    def test_unparseable_episode_ids_also_read_as_partial(self, server, store):
        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        store._conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            ("wrap_episode_ids", "{not json"),
        )
        store._conn.commit()
        text = _text_from_result(
            server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        )
        assert "CORRUPT" in text

    def test_idle_store_is_NOT_reported_as_corrupt(self, server):
        """An idle store is idle, not damaged — the partial-state message must
        not fire on a blind recovery call against a clean store."""
        text = _text_from_result(
            server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        )
        assert "No wrap was in progress" in text
        assert "CORRUPT" not in text


class TestStatusExposesWrapStartTime:
    """L3 codex#2: `wrap_cancel`'s description tells the agent to call `status`
    and not to cancel a wrap that started moments ago — while status reported
    only a boolean, so the check it named could not be performed. Advice
    pointing at a surface that cannot answer it is this release's own defect."""

    def test_status_names_when_the_wrap_started(self, server, store):
        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        started = store.get_wrap_started_at()
        text = _text_from_result(server._handle_tools_call(
            {"name": "status", "arguments": {}}))
        assert "Wrap in progress" in text
        assert started and started in text

    def test_no_wrap_line_when_idle(self, server):
        server._tool_record({"content": "One", "episode_type": "observation"})
        text = _text_from_result(server._handle_tools_call(
            {"name": "status", "arguments": {}}))
        assert "Wrap in progress" not in text


# -- 10.5c.4: MCP token round-trip --


class TestMCPWrapTokenRoundTrip:
    """The MCP tool contract for wrap_token: prepare_wrap response
    text ends with a 'Wrap token: <hex>' trailer, save_continuity
    accepts an optional wrap_token argument, and mismatch detection
    fires with is_error=True tool results."""

    def test_prepare_wrap_text_includes_token_trailer(self, server):
        server._tool_record(
            {"content": "For token trailer", "episode_type": "observation"}
        )
        result = server._tool_prepare_wrap({})
        text = _text_from_result(result)
        assert "Wrap token:" in text
        # Extract and validate shape.
        token = None
        for line in reversed(text.splitlines()):
            if line.startswith("Wrap token:"):
                token = line.split("Wrap token:", 1)[1].strip()
                break
        assert token is not None
        assert len(token) == 32
        assert all(c in "0123456789abcdef" for c in token)

    def test_save_accepts_correct_token(self, server):
        """Happy path: token from prepare_wrap round-trips through
        the save_continuity tool argument and the save completes."""
        server._tool_record(
            {"content": "Round-trip test", "episode_type": "observation"}
        )
        prep = _text_from_result(server._tool_prepare_wrap({}))
        token = None
        for line in reversed(prep.splitlines()):
            if line.startswith("Wrap token:"):
                token = line.split("Wrap token:", 1)[1].strip()
                break

        text = (
            "# TestProject — Memory (v1)\n"
            "## State\nToken round-trip validated.\n"
            "## Patterns\nthought: token works | 1x (2026-04-10)\n"
            "## Decisions\n"
            "[decided(rationale: \"test\", on: \"2026-04-10\")] ok\n"
            "## Context\nRound-tripped through MCP.\n"
        )
        result = server._tool_save_continuity(
            {"text": text, "wrap_token": token}
        )
        assert not _is_error(result)

    def test_save_rejects_wrong_token(self, server):
        """A wrong token produces an is_error=True tool result with
        a 'wrap_token mismatch' message."""
        server._tool_record(
            {"content": "Wrong token test", "episode_type": "observation"}
        )
        server._tool_prepare_wrap({})

        text = (
            "# TestProject — Memory (v1)\n"
            "## State\nWrong token.\n"
            "## Patterns\n\n"
            "## Decisions\n\n"
            "## Context\nShould fail.\n"
        )
        result = server._tool_save_continuity(
            {"text": text, "wrap_token": "0" * 32}
        )
        assert _is_error(result)
        assert "wrap_token mismatch" in _text_from_result(result)

    def test_save_rejects_non_string_token(self, server):
        """wrap_token must be a string if provided."""
        server._tool_record(
            {"content": "Type test", "episode_type": "observation"}
        )
        server._tool_prepare_wrap({})

        text = (
            "# TestProject — Memory (v1)\n"
            "## State\nType check.\n"
            "## Patterns\n\n"
            "## Decisions\n\n"
            "## Context\nShould fail on type.\n"
        )
        # Integer token — MCP clients could pass the wrong type.
        result = server._tool_save_continuity(
            {"text": text, "wrap_token": 12345}
        )
        assert _is_error(result)
        assert "wrap_token must be a string" in _text_from_result(result)

    def test_save_without_token_is_refused_and_the_snapshot_filter_holds(self, server, store):
        """A save with no wrap_token is refused (it cannot tell which step it answers)
        and leaves the step open; with the token, a TOCTOU episode recorded after
        prepare_wrap is still deferred to the next wrap."""
        # Snapshot episode.
        server._tool_record(
            {"content": "Snapshot episode", "episode_type": "observation"}
        )
        token = _prepare(server)
        # TOCTOU episode — recorded through the record tool between
        # prepare and save.
        server._tool_record(
            {
                "content": "TOCTOU episode should be deferred",
                "episode_type": "observation",
            }
        )
        text = (
            "# TestProject — Memory (v1)\n"
            "## State\nImplicit snapshot.\n"
            "## Patterns\n\n"
            "## Decisions\n\n"
            "## Context\nSnapshot only.\n"
        )
        refused = server._tool_save_continuity({"text": text})
        assert _is_error(refused) and "wrap_token" in _text_from_result(refused)
        assert store.status().wrap_in_progress
        result = server._tool_save_continuity({"text": text, "wrap_token": token})
        output = _text_from_result(result)
        assert not _is_error(result)
        # Only the snapshot episode should have been compressed.
        assert "Episodes compressed: 1" in output

        # Next prepare_wrap picks up the TOCTOU episode.
        next_prep = _text_from_result(server._tool_prepare_wrap({}))
        assert "TOCTOU episode should be deferred" in next_prep


# -- Graduation Validation Through save_continuity --


class TestGraduationValidation:
    """Test that save_continuity correctly validates graduation citations."""

    def _get_today(self):
        from datetime import date
        return date.today().isoformat()



    def test_1x_pattern_needs_no_citation(self, server):
        """1x patterns don't need citations — they're first observations."""
        server._tool_record({"content": "Something", "episode_type": "observation"})
        today = self._get_today()

        text = (
            "# TestProject — Memory (v1)\n"
            "## State\nActive\n"
            f"## Patterns\nthought: new insight | 1x ({today})\n"
            "## Decisions\n\n"
            "## Context\nTest.\n"
        )
        token = _prepare(server)
        result = server._tool_save_continuity({"text": text, "wrap_token": token})
        assert not _is_error(result)
        # No validation messages — 1x doesn't need citations
        output = _text_from_result(result)
        assert "Citations validated" not in output
        assert "demoted" not in output



# -- Stale Wrap Recovery --


class TestStaleWrapRecovery:
    def test_prepare_wrap_clears_stale_flag(self, server, store):
        """prepare_wrap with no episodes should clear stale wrap_in_progress."""
        store.wrap_started(
            token=uuid.uuid4().hex, episode_ids=[]
        )  # Simulate abandoned wrap
        assert store.status().wrap_in_progress is True
        server._tool_prepare_wrap({})  # No episodes → clears flag
        assert store.status().wrap_in_progress is False


# -- Recall Edge Cases --


class TestRecallEdgeCases:
    def test_negative_limit_clamped_to_zero(self, server):
        server._tool_record({"content": "Test", "episode_type": "observation"})
        result = server._tool_recall({"limit": -1})
        assert "No matching episodes" in _text_from_result(result)

    def test_negative_offset_clamped_to_zero(self, server):
        server._tool_record({"content": "Test", "episode_type": "observation"})
        result = server._tool_recall({"offset": -1})
        assert not _is_error(result)


# -- Full Wrap Cycle --


class TestFullWrapCycle:
    """Test the complete prepare_wrap -> save_continuity flow."""

    def test_full_cycle(self, server, store):
        # Record episodes
        server._tool_record({"content": "Discovered SQLite is zero-dep", "episode_type": "observation"})
        server._tool_record({"content": "Use SQLite for episodic store", "episode_type": "decision"})
        server._tool_record({"content": "How to handle pruning?", "episode_type": "question"})

        # Prepare wrap
        wrap_result = server._tool_prepare_wrap({})
        assert not _is_error(wrap_result)
        wrap_text = _text_from_result(wrap_result)
        assert "3" in wrap_text  # 3 episodes
        token = wrap_text.split("Wrap token: ")[1].split()[0]

        # Save continuity
        continuity = (
            "# TestProject — Memory (v1)\n"
            "## State\nBuilding episodic store with SQLite.\n"
            "## Patterns\n{architecture:\n"
            "  thought: SQLite zero-dep is key advantage | 1x (2026-03-31)\n"
            "}\n"
            "## Decisions\n"
            "[decided(rationale: \"zero-dep, indexed queries\", on: \"2026-03-31\")] SQLite for episodes\n"
            "## Context\nFirst session. Evaluated storage options, settled on SQLite.\n"
            "Open question: pruning strategy.\n"
        )
        save_result = server._tool_save_continuity({"text": continuity, "wrap_token": token})
        assert not _is_error(save_result)

        # Verify status
        status_result = server._tool_status({})
        status_text = _text_from_result(status_result)
        assert "Wraps: 1 completed" in status_text
        assert "Episodes: 3 total, 0 since last wrap" in status_text

        # Verify continuity resource
        resource = server._handle_resources_read({"uri": "anneal://continuity"})
        assert "SQLite" in resource["contents"][0]["text"]

    def test_second_wrap_cycle(self, server, store):
        """Two consecutive wrap cycles work correctly."""
        # First cycle
        server._tool_record({"content": "First session work", "episode_type": "observation"})
        continuity_v1 = (
            "# TestProject — Memory (v1)\n"
            "## State\nSession 1 complete.\n"
            "## Patterns\nthought: testing matters | 1x (2026-03-31)\n"
            "## Decisions\n\n"
            "## Context\nFirst session done.\n"
        )
        server._tool_save_continuity({"text": continuity_v1, "wrap_token": _prepare(server)})

        # Second cycle
        server._tool_record({"content": "Second session work", "episode_type": "observation"})
        continuity_v2 = (
            "# TestProject — Memory (v1)\n"
            "## State\nSession 2 complete.\n"
            "## Patterns\nthought: testing matters | 1x (2026-03-31)\n"
            "## Decisions\n\n"
            "## Context\nTwo sessions done.\n"
        )
        server._tool_save_continuity({"text": continuity_v2, "wrap_token": _prepare(server)})

        status = store.status()
        assert status.total_wraps == 2
        assert status.total_episodes == 2
        assert status.episodes_since_wrap == 0


# -- Response Helpers --


class TestResponseHelpers:
    def test_tool_result_success(self):
        result = _tool_result("Success message")
        assert result["content"][0]["type"] == "text"
        assert result["content"][0]["text"] == "Success message"
        assert result.get("isError", False) is False

    def test_tool_result_error(self):
        result = _tool_result("Error!", is_error=True)
        assert result["isError"] is True

    def test_response_format(self):
        resp = _response(42, {"tools": []})
        assert resp["jsonrpc"] == "2.0"
        assert resp["id"] == 42
        assert resp["result"] == {"tools": []}

    def test_error_response_format(self):
        resp = _error_response(42, -32601, "Method not found")
        assert resp["jsonrpc"] == "2.0"
        assert resp["id"] == 42
        assert resp["error"]["code"] == -32601
        assert resp["error"]["message"] == "Method not found"


# -- Transport Layer --


def _make_stdin(line: str) -> io.StringIO:
    """Build a mock stdin with a newline-delimited JSON line."""
    return io.StringIO(line + "\n")


class TestReadMessageBombGuard:
    """Tests for message size bomb guard."""

    def test_oversized_message_rejected(self):
        huge_line = '{"method":"x","x":"' + "a" * (_MAX_MESSAGE_SIZE + 1) + '"}'
        with patch("sys.stdin", _make_stdin(huge_line)):
            result = _read_message()
        assert isinstance(result, str)
        assert "too large" in result.lower()

    def test_exactly_max_size_accepted(self):
        """Exactly _MAX_MESSAGE_SIZE should not trigger the guard."""
        base = json.dumps({"jsonrpc": "2.0", "method": "ping"})
        padding_needed = _MAX_MESSAGE_SIZE - len(base) - 1  # -1 for closing }
        # Pad with a long string value inside valid JSON
        padded = '{"jsonrpc": "2.0", "method": "ping", "pad": "' + "a" * (padding_needed - len(', "pad": ""')) + '"}'
        assert len(padded) <= _MAX_MESSAGE_SIZE
        with patch("sys.stdin", _make_stdin(padded)):
            result = _read_message()
        assert isinstance(result, dict)
        assert result["method"] == "ping"


class _LazyLines:
    """A stdin that makes its lines as they are read: a readline without a
    limit (the whole line at once) fails the test instead of eating memory."""

    def __init__(self, *parts: tuple[bytes, int], text: bool = False):
        # each part is (bytes, repeat count), emitted in order
        self._parts = [(b, n) for b, n in parts]
        self._pending = b""
        self._text = text
        self.calls = 0

    def readline(self, limit=-1):
        assert limit is not None and limit > 0, "readline without a limit"
        self.calls += 1
        out = bytearray()
        while len(out) < limit:
            if not self._pending:
                if not self._parts:
                    break
                b, n = self._parts[0]
                self._pending = b
                self._parts[0] = (b, n - 1)
                if n - 1 == 0:
                    self._parts.pop(0)
            nl = self._pending.find(b"\n")
            take = min(limit - len(out), nl + 1 if nl >= 0 else len(self._pending))
            out += self._pending[:take]
            self._pending = self._pending[take:]
            if out.endswith(b"\n"):
                break
        return out.decode() if self._text else bytes(out)


class TestReadMessageBoundedRead:
    """An oversized line is refused without being held in memory (12-07: the
    whole line was read with readline() before the 10 MiB check, so one long
    line could take the server's memory). The next line still reads."""

    _PING = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode() + b"\n"

    @pytest.mark.parametrize("text", [False, True], ids=["byte-stdin", "text-stdin"])
    def test_huge_line_is_refused_in_bounded_memory(self, text):
        import tracemalloc
        from types import SimpleNamespace

        mib = b"a" * (1 << 20)
        lines = _LazyLines((b'{"x": "', 1), (mib, 64), (b'"}\n', 1), (self._PING, 1), text=text)
        stdin = lines if text else SimpleNamespace(buffer=lines)
        tracemalloc.start()
        try:
            with patch("sys.stdin", stdin):
                first = _read_message()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert first == f"Message too large ({64 * (1 << 20) + 9} bytes, max {_MAX_MESSAGE_SIZE})"
        # The 64 MiB line is never held: about the limit plus a chunk
        assert peak < 2 * _MAX_MESSAGE_SIZE, peak
        with patch("sys.stdin", stdin):
            second = _read_message()
        assert isinstance(second, dict) and second["id"] == 2
        with patch("sys.stdin", stdin):
            assert _read_message() is _EOF

    def test_line_without_newline_until_eof_is_refused(self):
        from types import SimpleNamespace

        lines = _LazyLines((b"[", 1), (b"1," * (1 << 19), 24))
        with patch("sys.stdin", SimpleNamespace(buffer=lines)):
            assert "too large" in _read_message()
            assert _read_message() is _EOF

    @pytest.mark.parametrize("extra,ok", [(0, True), (1, False)])
    def test_whitespace_around_the_line_does_not_count(self, extra, ok):
        """The limit is on the stripped line, as before: megabytes of padding on
        both sides of a line of exactly the limit is still read."""
        from types import SimpleNamespace

        head = b'{"jsonrpc": "2.0", "method": "ping", "pad": "'
        body = head + b"a" * (_MAX_MESSAGE_SIZE - len(head) - 2 + extra) + b'"}'
        pad = b" \t" * (1 << 20)
        lines = _LazyLines((pad, 1), (body, 1), (pad, 1), (b"\r\n", 1), (self._PING, 1))
        with patch("sys.stdin", SimpleNamespace(buffer=lines)):
            got = _read_message()
            assert isinstance(got, dict) if ok else got == (
                f"Message too large ({_MAX_MESSAGE_SIZE + 1} bytes, max {_MAX_MESSAGE_SIZE})")
            assert _read_message()["id"] == 2

    def test_whitespace_only_lines_are_skipped(self):
        from types import SimpleNamespace

        lines = _LazyLines((b" " * (1 << 20), 16), (b"\n\r\n \n", 1), (self._PING, 1))
        with patch("sys.stdin", SimpleNamespace(buffer=lines)):
            assert _read_message()["id"] == 2
            assert _read_message() is _EOF

    def test_no_read_after_eof_when_stdin_ends_on_a_blank_line(self):
        """A blank line then EOF is one EOF, not a second read after it (a TTY
        would wait for another Ctrl-D), with or without the final newline."""
        for first in (b"  \n", b"  "):
            self._eof_once(first)

    def _eof_once(self, first):
        from types import SimpleNamespace

        reads = [first, b""]

        class Once:
            def readline(self, limit=-1):
                assert reads, "read after EOF"
                return reads.pop(0)

        with patch("sys.stdin", SimpleNamespace(buffer=Once())):
            assert _read_message() is _EOF

    @pytest.mark.parametrize("unit", [" ".encode(), b"\x1c"])
    def test_oversized_non_ascii_whitespace_line_is_refused_not_skipped(self, unit):
        """str.strip drops U+00A0 and 0x1C-0x1F, bytes.strip keeps them: a line of
        only those, past the limit, is too large (it was skipped as blank)."""
        from types import SimpleNamespace

        lines = _LazyLines((unit * (_MAX_MESSAGE_SIZE // len(unit) + 1), 1), (b"\n", 1), (self._PING, 1))
        with patch("sys.stdin", SimpleNamespace(buffer=lines)):
            assert "too large" in _read_message()
            assert _read_message()["id"] == 2


class TestReadMessageShape:
    """A line that parses but is not a JSON object, or cannot be parsed deep enough, is an error reply, never a dead server."""

    @pytest.mark.parametrize("line", ["[1, 2]", "42", '"x"', "null"])
    def test_non_object_is_an_error_string(self, line):
        with patch("sys.stdin", _make_stdin(line)):
            result = _read_message()
        assert isinstance(result, str)
        assert "expected a JSON object" in result

    def test_deeply_nested_line_is_a_parse_error(self):
        with patch("sys.stdin", _make_stdin("[" * 200_000)):
            result = _read_message()
        assert isinstance(result, str)
        assert "JSON parse error" in result

    def test_run_answers_a_batch_and_keeps_serving(self, server):
        ping = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        stdin = io.StringIO("[1, 2]\n" + "[" * 200_000 + "\n" + ping + "\n")
        output = io.StringIO()
        with patch("sys.stdin", stdin), patch("sys.stdout", output):
            server.run()
        lines = [json.loads(x) for x in output.getvalue().splitlines()]
        assert [l["error"]["code"] for l in lines[:2]] == [-32600, -32700]
        assert lines[2]["id"] == 1 and "result" in lines[2]


class TestNotificationHandling:
    """Tests for MCP notification path (messages without id)."""

    def test_notification_produces_no_response(self, server, store):
        """A JSON-RPC notification (no id field) should not produce a response."""
        notification = {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }
        mock_stdin = io.StringIO(json.dumps(notification) + "\n")
        output = io.StringIO()

        with patch("sys.stdin", mock_stdin):
            with patch("sys.stdout", output):
                server.run()

        # No output should have been written for the notification
        assert output.getvalue() == ""

    def test_null_id_is_refused_not_dropped(self, server, store):
        """``"id": null`` is not a notification: refused with -32600, the call
        not run. A response carrying a null id gets no answer."""
        lines = [
            {"jsonrpc": "2.0", "id": None, "method": "tools/call", "params": {
                "name": "record",
                "arguments": {"content": "never stored", "episode_type": "observation"}}},
            {"jsonrpc": "2.0", "id": None, "result": {}},
            {"jsonrpc": "2.0", "id": None},
            {"jsonrpc": "2.0", "id": 7, "method": "ping"},
        ]
        mock_stdin = io.StringIO("".join(json.dumps(m) + "\n" for m in lines))
        output = io.StringIO()

        with patch("sys.stdin", mock_stdin):
            with patch("sys.stdout", output):
                server.run()

        replies = [json.loads(line) for line in output.getvalue().splitlines()]
        assert [r["id"] for r in replies] == [None, None, 7]
        assert replies[0]["error"]["code"] == -32600
        assert replies[1]["error"]["code"] == -32600
        assert store.status().total_episodes == 0


# -- Spore tools (prospective-intention layer) --


def _call(server, name, arguments=None):
    """Drive a tool through the real dispatch path (exercises the
    exception -> is_error conversion in _handle_tools_call)."""
    return server._handle_tools_call({"name": name, "arguments": arguments or {}})


class TestSporeTools:
    def test_all_spore_tools_registered_and_in_integrity(self, server):
        names = {t["name"] for t in TOOLS}
        expected = {
            "spore_add", "spore_get", "spore_list", "spore_touch",
            "spore_update", "spore_descend", "spore_ascend", "spore_surface",
        }
        assert expected <= names
        assert expected <= set(server._tool_handlers)

    def test_spore_store_is_sibling_of_db(self, server, store):
        # <stem>.spores.json beside the episodic db, mirroring continuity.
        assert server._spore_store.path == store.path.parent / f"{store.path.stem}.spores.json"

    def test_add_then_list_then_get(self, server):
        r = _call(server, "spore_add", {"type": "task", "text": "ship the MCP surface", "tier": "hot", "salience": 2})
        assert not _is_error(r)
        assert "spore-001" in _text_from_result(r)

        r = _call(server, "spore_list", {})
        assert not _is_error(r)
        assert "ship the MCP surface" in _text_from_result(r)

        r = _call(server, "spore_get", {"spore_id": "spore-001"})
        assert not _is_error(r)
        body = json.loads(_text_from_result(r))
        assert body["id"] == "spore-001"
        assert body["tier"] == "hot"
        # get annotates computed germination (the tool description promises it).
        assert body["germination"] == "growing"

    def test_list_invalid_enum_is_error_not_empty(self, server):
        _call(server, "spore_add", {"type": "task", "text": "real task"})
        # A typo'd filter must error loudly, not silently return "no matches".
        r = _call(server, "spore_list", {"type": "tasks"})
        assert _is_error(r)
        assert "invalid type" in _text_from_result(r)

    def test_surface_non_boolean_top_of_mind_does_not_enable_tom(self, server):
        _call(server, "spore_add", {"type": "task", "text": "hot one", "tier": "hot"})
        _call(server, "spore_add", {"type": "task", "text": "parked one", "tier": "parked"})
        # The string "false" is truthy in Python; `is True` must keep it OFF, so
        # this returns ALL open spores (including the parked one), not the ToM subset.
        r = _call(server, "spore_surface", {"top_of_mind": "false"})
        assert not _is_error(r)
        text = _text_from_result(r)
        assert "hot one" in text and "parked one" in text

    def test_add_invalid_salience_is_error(self, server):
        # 2.9 must NOT be silently coerced to 2 (no int() masking in the tool).
        assert _is_error(_call(server, "spore_add", {"type": "task", "text": "x", "salience": 2.9}))

    def test_add_invalid_type_is_error(self, server):
        r = _call(server, "spore_add", {"type": "nonsense", "text": "x"})
        assert _is_error(r)

    def test_add_missing_text_is_error(self, server):
        r = _call(server, "spore_add", {"type": "task"})
        assert _is_error(r)

    def test_get_missing_and_nonexistent(self, server):
        assert _is_error(_call(server, "spore_get", {}))
        assert _is_error(_call(server, "spore_get", {"spore_id": "spore-999"}))

    def test_touch_updates_seen(self, server):
        _call(server, "spore_add", {"type": "task", "text": "t"})
        r = _call(server, "spore_touch", {"spore_id": "spore-001"})
        assert not _is_error(r)
        assert "Touched spore-001" in _text_from_result(r)

    def test_update_only_passes_given_fields(self, server):
        _call(server, "spore_add", {"type": "question", "text": "q", "domain": "design"})
        r = _call(server, "spore_update", {"spore_id": "spore-001", "tier": "hot"})
        assert not _is_error(r)
        # domain left intact (not cleared) because it wasn't passed
        body = json.loads(_text_from_result(_call(server, "spore_get", {"spore_id": "spore-001"})))
        assert body["tier"] == "hot"
        assert body["domain"] == "design"

    def test_update_no_fields_is_error(self, server):
        _call(server, "spore_add", {"type": "task", "text": "t"})
        assert _is_error(_call(server, "spore_update", {"spore_id": "spore-001"}))

    def test_update_clears_with_empty_string(self, server):
        _call(server, "spore_add", {"type": "task", "text": "t", "pointer": "p/x"})
        _call(server, "spore_update", {"spore_id": "spore-001", "pointer": ""})
        body = json.loads(_text_from_result(_call(server, "spore_get", {"spore_id": "spore-001"})))
        assert body["pointer"] is None

    def test_a_v1_store_is_an_error_result_naming_the_migration(self, server, store):
        # the stored document of schema v1 (open rows under 'spores') is refused, not read
        # as empty: the tool result is an error carrying the instruction
        spore_file = store.path.parent / f"{store.path.stem}.spores.json"
        spore_file.write_text(json.dumps({"spores": [], "resolved": [], "schema_version": 1}))
        for tool, args in (("spore_list", {}), ("intention_list", {}),
                           ("spore_add", {"type": "task", "text": "t"})):
            result = _call(server, tool, args)
            assert _is_error(result), tool
            assert "migrate-key" in _text_from_result(result), tool

    def test_descend_valid_and_invalid_kind(self, server):
        _call(server, "spore_add", {"type": "task", "text": "t"})
        # 'answered' is a question-kind, invalid for a task
        assert _is_error(_call(server, "spore_descend", {"spore_id": "spore-001", "kind": "answered"}))
        r = _call(server, "spore_descend", {"spore_id": "spore-001", "kind": "done"})
        assert not _is_error(r)
        assert "resolved down" in _text_from_result(r)
        # resolved spore no longer open
        assert "No open spores" in _text_from_result(_call(server, "spore_list", {}))

    def test_ascend_records_ref_and_requires_ref(self, server):
        _call(server, "spore_add", {"type": "thought", "text": "an idea"})
        assert _is_error(_call(server, "spore_ascend", {"spore_id": "spore-001", "kind": "essay"}))
        r = _call(server, "spore_ascend", {"spore_id": "spore-001", "kind": "essay", "ref": "essays/idea.md"})
        assert not _is_error(r)
        assert "essays/idea.md" in _text_from_result(r)

    def test_surface_top_of_mind(self, server):
        _call(server, "spore_add", {"type": "task", "text": "hot one", "tier": "hot"})
        # A freshly-added spore is 'growing' (seen today) regardless of tier, so to
        # test exclusion use 'parked' — germination='parked', tier != hot.
        _call(server, "spore_add", {"type": "task", "text": "parked one", "tier": "parked"})
        r = _call(server, "spore_surface", {"top_of_mind": True})
        assert not _is_error(r)
        text = _text_from_result(r)
        assert "hot one" in text           # tier == hot -> included
        assert "parked one" not in text    # parked: not hot, not growing -> excluded


class TestWrapCancelOwnershipOverMCP:
    """AM-WRAPCANCEL-CAS at the transport. Alex De Groodt's A3 (spore-699).

    The store-side compare-and-swap is useless to the caller it was written for
    unless the agent holding the token can reach it — and the agent IS the
    person Alex was. Shipping the guard library-only would be the same
    lands-somewhere-not-everywhere shape this release exists to close.
    """

    def _open_wrap(self, server, store):
        server._tool_record({"content": "One", "episode_type": "observation"})
        server._tool_prepare_wrap({})
        return store.load_wrap_snapshot()["token"]

    def test_the_owner_token_cancels(self, server, store):
        token = self._open_wrap(server, store)
        result = server._handle_tools_call(
            {"name": "wrap_cancel", "arguments": {"wrap_token": token}}
        )
        assert not _is_error(result)
        assert token in _text_from_result(result)
        assert store.load_wrap_snapshot() is None

    def test_a_peers_wrap_is_refused_and_left_intact(self, server, store):
        self._open_wrap(server, store)
        result = server._handle_tools_call(
            {"name": "wrap_cancel", "arguments": {"wrap_token": "b" * 32}}
        )
        text = _text_from_result(result)
        assert _is_error(result)
        assert "does not match the wrap in progress, which may be another session's, or one prepared since your token" in text, text
        assert "Nothing was changed" in text, text
        # codex 1211e: a tokenless retry ends whatever is open when it runs; the path
        # offered is a fresh inspection and the inspected token.
        assert "again WITHOUT wrap_token to override" not in text, text
        assert "wrap-status`" in text and "with THAT wrap_token" in text, text
        # ⭐ The refusal must leave the owner's wrap completely intact.
        assert store.load_wrap_snapshot() is not None

    def test_an_already_finished_wrap_says_so_rather_than_blaming_a_peer(
        self, server, store
    ):
        """"Already gone" and "someone else owns it" are different facts and the
        caller acts differently on each — the first is retry-safe, the second
        means backing off."""
        result = server._handle_tools_call(
            {"name": "wrap_cancel", "arguments": {"wrap_token": "c" * 32}}
        )
        text = _text_from_result(result)
        assert _is_error(result)
        assert "already completed" in text, text
        assert "another session's" not in text.lower(), (
            "blamed a peer for a wrap that simply finished: " + text
        )

    def test_a_malformed_token_is_rejected_before_anything_is_cleared(
        self, server, store
    ):
        self._open_wrap(server, store)
        result = server._handle_tools_call(
            {"name": "wrap_cancel", "arguments": {"wrap_token": "not-a-token"}}
        )
        assert _is_error(result)
        assert "32-character hex" in _text_from_result(result)
        # A bad argument must not be a destructive no-op.
        assert store.load_wrap_snapshot() is not None

    def test_omitting_the_token_still_cancels_whatever_is_current(
        self, server, store
    ):
        """The recovery path Alex needed: cancelling a wrap you did NOT open,
        where you have no token to prove anything with."""
        self._open_wrap(server, store)
        result = server._handle_tools_call(
            {"name": "wrap_cancel", "arguments": {}}
        )
        assert not _is_error(result)
        assert store.load_wrap_snapshot() is None

    def test_a_trailing_newline_token_is_rejected_not_treated_as_a_mismatch(
        self, server, store
    ):
        """`re.match` accepts a 33-char token ending in a newline because `$`
        matches before a final one. The agent then got a misleading ownership
        mismatch for a malformed argument. codex + glm, L3."""
        self._open_wrap(server, store)
        result = server._handle_tools_call(
            {"name": "wrap_cancel", "arguments": {"wrap_token": "a" * 32 + "\n"}}
        )
        text = _text_from_result(result)
        assert _is_error(result)
        assert "32-character hex" in text, text
        assert "another session's" not in text.lower(), text
        assert store.load_wrap_snapshot() is not None

    def test_partial_state_offers_the_override_not_a_false_all_clear(
        self, server, store
    ):
        """⛔ THE L3 CONSENSUS FINDING AT THE TRANSPORT. Partial metadata can
        match no token, so reporting it as "nothing in progress" leaves
        `wrap_started_at` standing and the next prepare_wrap fails — Alex's
        original three-day lockout, through the guard written to prevent it."""
        self._open_wrap(server, store)
        store._conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            ("wrap_token", ""),
        )
        store._conn.commit()

        result = server._handle_tools_call(
            {"name": "wrap_cancel", "arguments": {"wrap_token": "a" * 32}}
        )
        text = _text_from_result(result)
        assert _is_error(result)
        assert "PARTIAL" in text, text
        assert "partial=true" in text, (
            "no recovery path offered for a state no token can match: " + text
        )
        assert "already completed" not in text, (
            "reported a half-written store as an already-finished wrap: " + text
        )
        # And the override must genuinely clear it, or it is still a lockout.
        result = server._handle_tools_call({"name": "wrap_cancel", "arguments": {}})
        assert not _is_error(result)
        assert store._get_metadata("wrap_started_at") == ""


class TestRequiresUserInteraction:
    """Claude Code asks the person on every call of a tool whose list entry carries
    ``_meta["anthropic/requiresUserInteraction"]`` (measured against this server in a real
    session and an unattended ``claude -p`` run, 2026-11-29). Only the erasing tool carries it."""

    KEY = "anthropic/requiresUserInteraction"

    def test_delete_episode_carries_the_flag_in_tools_list(self, server):
        tools = {t["name"]: t for t in server._handle_tools_list({})["tools"]}
        assert tools["delete_episode"]["_meta"] == {self.KEY: True}

    def test_no_other_tool_asks_the_person_on_every_call(self, server):
        flagged = {t["name"] for t in server._handle_tools_list({})["tools"] if self.KEY in t.get("_meta", {})}
        assert flagged == {"delete_episode"}

    def test_removing_or_changing_the_flag_changes_the_integrity_hash(self):
        from anneal_memory.integrity import hash_tool
        tool = next(t for t in TOOLS if t["name"] == "delete_episode")
        bare = {k: v for k, v in tool.items() if k != "_meta"}
        false = {**tool, "_meta": {self.KEY: False}}
        assert hash_tool(tool) != hash_tool(bare)
        assert hash_tool(tool) != hash_tool(false)

    def test_a_tool_without_meta_hashes_as_before(self):
        import hashlib
        from anneal_memory.integrity import hash_tool
        tool = next(t for t in TOOLS if t["name"] == "status")
        old = json.dumps({"description": tool["description"], "inputSchema": tool["inputSchema"]},
                         sort_keys=True, separators=(",", ":"))
        assert hash_tool(tool) == hashlib.sha256(old.encode("utf-8")).hexdigest()
