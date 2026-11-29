"""Skills over MCP (extension ``io.modelcontextprotocol/skills``): the skills
this package serves, and the three messages that carry them.

A skill is a ``SKILL.md`` (flat YAML frontmatter ``name`` and ``description``,
then markdown) that lives under ``anneal_memory/skills/<name>/``. The server
lists each one with a manifest of ``{uri, digest, size}`` computed from the
exact bytes it later serves, so a client can verify what it loads. Nothing here
is a security boundary: the digest binds a user's approval to content, it does
not make the content trustworthy.

Zero dependencies, so there is no YAML parser: a skill's frontmatter is a flat
block of ``key: value`` lines whose values are plain one-line text from a small
alphabet (letters, digits, spaces and ``. , ; ( ) ' " / _ + -``, starting with a
letter, and not a word YAML reads as a boolean or null). Anything else makes the
skill unservable. That is a fail-closed rule, not a parser: it never tries to
read a shape it was not written for. A skill that needs more is a reason to add a
real parser, not to widen this rule.

A skill that is unservable is skipped and logged. It never breaks the listing of
the others, ``server/discover``, or any read that is not of that skill.
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger("anneal-memory")

SKILLS_EXTENSION = "io.modelcontextprotocol/skills"
SKILL_URI_SCHEME = "skill://"
_SKILLS_DIR = Path(__file__).parent / "skills"
_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_KEY_RE = re.compile(r"[a-z][a-z0-9_-]*")
_VALUE_RE = re.compile(r"[A-Za-z][A-Za-z0-9 .,;()'\"/_+-]*")
_YAML_WORDS = frozenset({"true", "false", "yes", "no", "on", "off", "y", "n", "null"})


class UnknownSkill(LookupError):
    """The URI names no skill this server serves."""


def _frontmatter(text: str) -> dict[str, str]:
    """The flat ``key: value`` frontmatter of a SKILL.md; raises ``ValueError``."""
    lines = text.split("\n")
    if lines[0] != "---":
        raise ValueError("SKILL.md does not begin with a frontmatter block")
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line == "---":
            return fields
        key, sep, value = line.partition(": ")
        if (not sep or not _KEY_RE.fullmatch(key) or key in fields
                or not _VALUE_RE.fullmatch(value) or value != value.rstrip()
                or value.lower() in _YAML_WORDS):
            raise ValueError(f"unsupported frontmatter line for key {key!r}")
        fields[key] = value
    raise ValueError("SKILL.md frontmatter is never closed")


def _read_skill(path: Path) -> tuple[str, bytes, dict[str, Any]]:
    """One SKILL.md as ``(uri, raw bytes, listing entry)``; raises ``ValueError``."""
    stray = sorted(
        p.name for p in path.parent.iterdir()
        if p.name != "SKILL.md" and not p.name.startswith(".") and p.name != "__pycache__")
    if stray:
        # The manifest must list every supporting file; this reader lists only
        # SKILL.md, so a skill with more files is refused rather than served short.
        raise ValueError(f"supporting files are not served yet: {stray}")
    raw = path.read_bytes()
    fields = _frontmatter(raw.decode("utf-8"))
    name = fields.get("name", "")
    description = fields.get("description", "")
    if (name != path.parent.name or not _NAME_RE.fullmatch(name) or len(name) > 64
            or name in _YAML_WORDS or not description or len(description) > 1024):
        raise ValueError(
            "frontmatter name must equal the directory name (lowercase letters, digits "
            "and single hyphens, at most 64) and a description of 1 to 1024 characters "
            "must be present")
    uri = f"{SKILL_URI_SCHEME}{name}/SKILL.md"
    return uri, raw, {
        "uri": uri,
        "frontmatter": fields,
        "resources": [{
            "uri": uri,
            "digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
            "size": len(raw),
        }],
    }


def _load() -> dict[str, tuple[bytes, dict[str, Any]]]:
    """Every servable packaged skill: ``uri -> (raw bytes, listing entry)``.

    Read on each call, not cached: the files are small, and a packaged skill
    that changes must change its digest in the next listing. A skill that cannot
    be served is logged and left out.
    """
    skills: dict[str, tuple[bytes, dict[str, Any]]] = {}
    if not _SKILLS_DIR.is_dir():
        return skills
    for path in sorted(_SKILLS_DIR.glob("*/SKILL.md")):
        try:
            uri, raw, entry = _read_skill(path)
        except (ValueError, OSError) as e:  # UnicodeDecodeError is a ValueError
            logger.warning("skill %s is not served: %s", path.parent.name, e)
            continue
        skills[uri] = (raw, entry)
    return skills


def list_skills() -> list[dict[str, Any]]:
    """The ``skills`` array of a ``skills/list`` result."""
    return [entry for _raw, entry in _load().values()]


def get_skill(uri: str) -> dict[str, Any]:
    """The ``skill`` entry of a ``skills/get`` result; raises ``UnknownSkill``."""
    found = _load().get(uri)
    if found is None:
        raise UnknownSkill(uri)
    return found[1]


def read_skill_text(uri: str) -> str | None:
    """The exact text served for ``resources/read``, or ``None`` if not a skill file."""
    found = _load().get(uri)
    return None if found is None else found[0].decode("utf-8")
