"""Skills over MCP: the JSON-RPC shapes of the modern era (revision 2026-07-28).

Drives ``Server.run()`` over a fake stdin/stdout, because the new messages are
told apart from the legacy ones in the run loop, not in a handler.
"""

from __future__ import annotations

import hashlib
import io
import json

import pytest

from anneal_memory import mcp_skills
from anneal_memory.server import Server
from anneal_memory.store import Store

META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
}


@pytest.fixture
def server(tmp_path):
    store = Store(path=tmp_path / "test.db", project_name="T")
    yield Server(store)
    store.close()


def _talk(server, monkeypatch, *messages: dict) -> list[dict]:
    """Send each message as one line; return the replies in order."""
    stdin = io.StringIO("".join(json.dumps(m) + "\n" for m in messages))
    stdout = io.StringIO()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    server.run()
    return [json.loads(line) for line in stdout.getvalue().splitlines()]


def _req(id_, method, params=None, *, modern=True):
    params = dict(params or {})
    if modern:
        params["_meta"] = META
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}


def test_discover_declares_the_skills_extension(server, monkeypatch):
    (reply,) = _talk(server, monkeypatch, _req(1, "server/discover"))
    result = reply["result"]
    assert result["resultType"] == "complete"
    assert result["supportedVersions"] == ["2026-07-28"]
    assert result["capabilities"]["extensions"] == {"io.modelcontextprotocol/skills": {}}
    assert "resources" in result["capabilities"]
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "anneal-memory"
    assert result["ttlMs"] >= 0 and result["cacheScope"] == "public"


def test_discover_answers_without_meta(server, monkeypatch):
    """A probe that carries no meta is still a modern probe (it is how a client asks)."""
    (reply,) = _talk(server, monkeypatch, _req(1, "server/discover", modern=False))
    assert reply["result"]["supportedVersions"] == ["2026-07-28"]


def test_skills_list_manifest_matches_the_served_bytes(server, monkeypatch):
    listed, read = _talk(
        server, monkeypatch,
        _req(1, "skills/list"),
        _req(2, "resources/read", {"uri": "skill://wrap/SKILL.md"}),
    )
    entry = listed["result"]["skills"][0]
    assert listed["result"]["resultType"] == "complete"
    assert entry["uri"] == "skill://wrap/SKILL.md"
    assert entry["frontmatter"]["name"] == "wrap"
    assert entry["frontmatter"]["description"]
    (res,) = entry["resources"]
    served = read["result"]["contents"][0]
    assert served["uri"] == "skill://wrap/SKILL.md"
    assert served["mimeType"] == "text/markdown"
    raw = served["text"].encode("utf-8")
    assert res["size"] == len(raw)
    assert res["digest"] == "sha256:" + hashlib.sha256(raw).hexdigest()
    assert served["text"].startswith("---\nname: wrap\n")
    assert read["result"]["ttlMs"] > 0 and read["result"]["cacheScope"] == "public"


def test_skills_get_returns_the_same_entry_under_skill(server, monkeypatch):
    listed, got = _talk(
        server, monkeypatch,
        _req(1, "skills/list"),
        _req(2, "skills/get", {"uri": "skill://wrap/SKILL.md"}),
    )
    assert got["result"]["skill"] == listed["result"]["skills"][0]
    assert got["result"]["resultType"] == "complete"


@pytest.mark.parametrize("method", ["skills/get", "resources/read"])
def test_unknown_skill_uri_is_invalid_params(server, monkeypatch, method):
    (reply,) = _talk(server, monkeypatch, _req(1, method, {"uri": "skill://nope/SKILL.md"}))
    assert reply["error"]["code"] == -32602
    assert "result" not in reply


def test_modern_tools_list_and_call_carry_result_type(server, monkeypatch):
    listed, called = _talk(
        server, monkeypatch,
        _req(1, "tools/list"),
        _req(2, "tools/call", {"name": "status", "arguments": {}}),
    )
    assert listed["result"]["resultType"] == "complete" and listed["result"]["ttlMs"] > 0
    assert called["result"]["resultType"] == "complete"
    assert "ttlMs" not in called["result"]  # a tool call is never cacheable


def test_a_read_of_live_state_is_not_cacheable(server, monkeypatch):
    (reply,) = _talk(server, monkeypatch, _req(1, "resources/read", {"uri": "anneal://continuity"}))
    assert reply["result"]["ttlMs"] == 0 and reply["result"]["cacheScope"] == "private"


def test_an_unsupported_version_is_refused_with_the_supported_list(server, monkeypatch):
    bad = _req(1, "tools/list")
    bad["params"]["_meta"] = {"io.modelcontextprotocol/protocolVersion": "1900-01-01"}
    (reply,) = _talk(server, monkeypatch, bad)
    assert reply["error"]["code"] == -32022
    assert reply["error"]["data"] == {"supported": ["2026-07-28"], "requested": "1900-01-01"}


def test_the_legacy_era_is_unchanged(server, monkeypatch):
    init, tools, skills = _talk(
        server, monkeypatch,
        _req(1, "initialize", {"protocolVersion": "2024-11-05"}, modern=False),
        _req(2, "tools/list", modern=False),
        _req(3, "skills/list", modern=False),
    )
    assert init["result"]["protocolVersion"] == "2024-11-05"
    assert "extensions" not in init["result"]["capabilities"]
    assert "resultType" not in tools["result"] and "ttlMs" not in tools["result"]
    assert skills["error"]["code"] == -32601  # skills exist only in the modern era


def test_no_skill_directory_means_no_extension_declared(server, monkeypatch, tmp_path):
    monkeypatch.setattr(mcp_skills, "_SKILLS_DIR", tmp_path / "absent")
    (reply,) = _talk(server, monkeypatch, _req(1, "server/discover"))
    assert "extensions" not in reply["result"]["capabilities"]


def test_a_skill_whose_name_is_not_its_directory_is_refused(tmp_path, monkeypatch):
    bad = tmp_path / "skills" / "wrap"
    bad.mkdir(parents=True)
    (bad / "SKILL.md").write_text("---\nname: other\ndescription: x\n---\nbody\n")
    monkeypatch.setattr(mcp_skills, "_SKILLS_DIR", tmp_path / "skills")
    with pytest.raises(ValueError, match="directory name"):
        mcp_skills.list_skills()
