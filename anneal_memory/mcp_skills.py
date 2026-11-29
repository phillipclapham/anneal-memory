"""Skills over MCP (extension ``io.modelcontextprotocol/skills``): the skills
this package serves, and the three messages that carry them.

A skill is a ``SKILL.md`` (flat YAML frontmatter ``name`` and ``description``,
then markdown) that lives under ``anneal_memory/skills/<name>/``. The server
lists each one with a manifest of ``{uri, digest, size}`` computed from the
exact bytes it later serves, so a client can verify what it loads. Nothing here
is a security boundary: the digest binds a user's approval to content, it does
not make the content trustworthy.

Zero dependencies, so the frontmatter reader takes only what a skill here
needs: flat ``key: value`` lines, one line each. A skill that outgrows that is
a reason to change this reader, not to guess at YAML.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

SKILLS_EXTENSION = "io.modelcontextprotocol/skills"
SKILL_URI_SCHEME = "skill://"
_SKILLS_DIR = Path(__file__).parent / "skills"
_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class UnknownSkill(LookupError):
    """The URI names no skill this server serves."""


def _frontmatter(text: str) -> dict[str, str]:
    """The flat ``key: value`` frontmatter of a SKILL.md, verbatim values."""
    lines = text.split("\n")
    if not lines or lines[0].rstrip() != "---":
        raise ValueError("SKILL.md does not begin with a frontmatter block")
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line.rstrip() == "---":
            return fields
        key, sep, value = line.partition(":")
        value = value.strip()
        # Anything YAML would read differently from the raw text is refused, so
        # the ``frontmatter`` listed is what a YAML reader of the file would see.
        if (not sep or not key or key != key.strip() or key in fields
                or value[:1] in {'"', "'", "#", "|", ">", "[", "{", "&", "*", "!"}
                or " #" in value or not value):
            raise ValueError(f"unsupported frontmatter line: {key!r}")
        fields[key] = value
    raise ValueError("SKILL.md frontmatter is never closed")


def _load() -> dict[str, tuple[bytes, dict[str, Any]]]:
    """Read every packaged skill: ``uri -> (raw bytes, listing entry)``.

    Read on each call, not cached: the files are small and a packaged skill
    that changes must change its digest in the next listing.
    """
    skills: dict[str, tuple[bytes, dict[str, Any]]] = {}
    if not _SKILLS_DIR.is_dir():
        return skills
    for path in sorted(_SKILLS_DIR.glob("*/SKILL.md")):
        extra = sorted(p.name for p in path.parent.iterdir() if p.name != "SKILL.md")
        if extra:
            # The manifest must list every supporting file; this reader lists only
            # SKILL.md, so a skill with more files is refused rather than served short.
            raise ValueError(f"{path.parent}: supporting files are not served yet: {extra}")
        raw = path.read_bytes()
        fields = _frontmatter(raw.decode("utf-8"))
        name = fields.get("name")
        description = fields.get("description", "")
        if (name != path.parent.name or not _NAME_RE.fullmatch(name or "")
                or len(name or "") > 64 or not description or len(description) > 1024):
            raise ValueError(
                f"{path}: frontmatter name must equal the directory name (lowercase "
                "letters, digits and single hyphens, at most 64) and a description of "
                "1 to 1024 characters must be present"
            )
        uri = f"{SKILL_URI_SCHEME}{name}/SKILL.md"
        skills[uri] = (
            raw,
            {
                "uri": uri,
                "frontmatter": fields,
                "resources": [
                    {
                        "uri": uri,
                        "digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
                        "size": len(raw),
                    }
                ],
            },
        )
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
