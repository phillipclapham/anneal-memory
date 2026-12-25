"""What the published artifacts are allowed to contain.

⛔ WHY THIS FILE EXISTS. Until 2026-09-04 there was no
``[tool.hatch.build.targets.sdist]`` section, so the sdist took hatchling's
default — the entire VCS tree. Measured at 06e5858 by building it: 1,436,684
bytes carrying 39 ``project_memory/`` files, including six overnight review
reports that enumerate OPEN, UNFIXED defects in the shipped product by file and
line, plus three files holding the operator's absolute home path. The wheel was
never affected, which is exactly why it survived nine releases: the artifact
almost everyone consumes was clean, and the one that was not is the one nobody
opens. A PyPI sdist cannot be reliably unpublished, so this is catchable once.

⚠ THIS TEST ASSERTS ON HATCHLING'S REAL FILE-SELECTION API — the same code path
that decides the tarball's contents — and NOT on the text of pyproject.toml.
Grepping the config for the string ``project_memory`` would be a guard that
cannot see its own subject: it would pass on a config that names the directory
in a comment and ships it anyway, and it would fail on a correct config that
excludes it by some other rule. The oracle was validated against the artifact
rather than assumed: at 06e5858 the API reproduced the real tarball's file list
exactly, 112 of 112.

⚠ SCOPE. This gate WAS local-only: CI installs the package under build
isolation, so ``hatchling`` was not importable on the matrix and every test
here skipped there — a guard present everywhere except where it is enforced,
protecting an artifact that cannot be unpublished. The CI workflow now
installs ``hatchling`` alongside pytest, so it fires on the matrix too. The
``importorskip`` below stays as the honest fallback for a checkout without it
(and note that a SKIP is not a PASS: if this ever starts skipping in CI again,
the gate is gone and nothing will say so).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import anneal_memory

REPO_ROOT = Path(anneal_memory.__file__).resolve().parent.parent


def _requires_source_tree() -> None:
    """Skip when running against an installed package rather than the repo."""
    if not (REPO_ROOT / "pyproject.toml").exists():
        pytest.skip("not a source checkout — no pyproject.toml to select from")


def _sdist_distribution_paths() -> set[str]:
    """Every path the sdist will contain, via hatchling's own selection API.

    Two sources, because hatchling has two and using only the first would
    under-report. ``recurse_included_files()`` applies the configured
    ``include`` allowlist. ``get_default_build_data()['force_include']`` is the
    set hatchling adds unconditionally at build time — pyproject.toml, the
    ``readme =`` target, the license, and every VCS ignore file — which bypasses
    ``include`` entirely so that an sdist can reproduce the same VCS-exclusion
    behaviour when rebuilt. Derived from the API, never hardcoded: if hatchling
    changes what it forces, this follows it instead of going stale.

    PKG-INFO is generated into the tarball by the backend and is not a selected
    file, so it does not appear here.
    """
    _requires_source_tree()
    sdist = pytest.importorskip(
        "hatchling.builders.sdist",
        reason="hatchling is a build dependency; not present under CI's build isolation",
    )
    builder = sdist.SdistBuilder(str(REPO_ROOT))
    paths = {f.distribution_path for f in builder.recurse_included_files()}
    paths |= set(builder.get_default_build_data()["force_include"].values())
    return paths


# The declared publishable surface, graded one entry at a time against the
# property recorded in pyproject.toml: an sdist carries what a consumer needs to
# build, install, test and legally redistribute this package from source, plus
# what the shipped README links to.
#
# ⚠ THIS IS DEFAULT-DENY AND THE FAILURE IS THE FEATURE. Add a top-level entry
# to the repo and this test goes red until someone states whether it ships. That
# is the whole difference between this and an exclusion aimed at one directory
# name: a denylist only ever catches the leak you already found, and
# ``project_memory/`` was not predictable before it existed.
_GITHUB_MAIN = "https://github.com/phillipclapham/anneal-memory/blob/main/"
EXPECTED_SDIST_TOP_LEVEL = {
    # the package, and the tests that prove it
    "anneal_memory",
    "tests",
    # README links every one of these; the suite hard-asserts the last two
    "docs",
    "examples",
    "skill",
    # the description, the record, the licence
    "README.md",
    "CHANGELOG.md",
    # the 3.x -> 4.0 guide the README, CHANGELOG and migrate-check text send upgraders to
    "MIGRATING_TO_4.md",
    "LICENSE",
    # asserted on by tests/test_integrity.py
    "server.json",
    # the README's logo
    "logo-400.png",
    # the repo-root copy; the package's own copy lives under anneal_memory/
    "tool-integrity.json",
    # forced by hatchling regardless of `include` — see _sdist_distribution_paths
    "pyproject.toml",
    ".gitignore",
}


class TestSdistShipsOnlyThePublishableSurface:
    def test_top_level_entries_are_exactly_the_declared_set(self):
        # hatchling's own distribution_path uses os.sep, so on Windows it
        # returns backslash-separated paths. Normalize before splitting: the
        # actual sdist/wheel archive always uses "/" internally per the
        # zip/tar spec regardless of host OS, so this is a check-portability
        # fix, not a statement about the published artifact.
        top_level = {p.replace("\\", "/").split("/")[0] for p in _sdist_distribution_paths()}

        leaked = top_level - EXPECTED_SDIST_TOP_LEVEL
        assert not leaked, (
            f"The sdist would publish undeclared top-level entries: {sorted(leaked)}. "
            "Nothing enters the published sdist without a decision. Either add it to "
            "`include` in [tool.hatch.build.targets.sdist] AND to "
            "EXPECTED_SDIST_TOP_LEVEL with the reason it must ship, or leave it out. "
            "Remember what the sdist is: a public, effectively permanent artifact."
        )

        missing = EXPECTED_SDIST_TOP_LEVEL - top_level
        assert not missing, (
            f"The sdist no longer ships declared entries: {sorted(missing)}. "
            "An sdist that omits something the build, the test suite or the README "
            "needs is a worse defect than the leak this allowlist was written to "
            "close. Check the `include` patterns in pyproject.toml."
        )

    def test_every_top_level_markdown_file_the_readme_and_changelog_link_ships(self):
        """A root-level .md file the README or CHANGELOG links ships in the sdist
        (MIGRATING_TO_4.md was linked and left out once)."""
        _requires_source_tree()
        published = {p.replace("\\", "/") for p in _sdist_distribution_paths()}
        linked: set[str] = set()
        for doc in ("README.md", "CHANGELOG.md"):
            text = (REPO_ROOT / doc).read_text(encoding="utf-8")
            for target in re.findall(r"\]\(([^)#\s]+\.md)(?:#[^)]*)?\)", text):
                target = target.removeprefix(_GITHUB_MAIN)
                if "://" not in target and "/" not in target:
                    linked.add(target)
        assert "MIGRATING_TO_4.md" in linked  # the pattern still finds the link it exists for
        missing = sorted(linked - published)
        assert not missing, f"linked from the README or CHANGELOG but not in the sdist: {missing}"

    def test_every_readme_link_works_from_the_package_page(self):
        """The README is the PyPI description, where a relative link or image goes
        nowhere. An absolute link into the repository names a path that is here."""
        _requires_source_tree()
        text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        targets = re.findall(r"\]\(([^)\s]+)\)|(?:src|href)=\"([^\"]+)\"", text)
        targets = [a or b for a, b in targets]
        assert [t for t in targets if not t.startswith(("https://", "#", "mailto:"))] == []
        roots = (_GITHUB_MAIN, _GITHUB_MAIN.replace("/blob/", "/tree/"),
                 "https://raw.githubusercontent.com/phillipclapham/anneal-memory/main/")
        inside = [t.removeprefix(r).split("#")[0] for t in targets for r in roots if t.startswith(r)]
        assert "docs/library-quickstart.md" in inside and "logo-400.png" in inside
        ours = ("github.com/phillipclapham/anneal-memory/",  # a mistyped branch or form
                "raw.githubusercontent.com/phillipclapham/anneal-memory/")
        assert [t for t in targets
                if any(o in t for o in ours) and not t.startswith(roots)] == []
        assert [p for p in inside if not (REPO_ROOT / p).exists()] == []

    def test_no_internal_project_tracking_is_published(self):
        """The reported site, checked as a consequence rather than a premise.

        This assertion is deliberately redundant with the exactness test above —
        it names ``project_memory/`` only so that the failure message explains
        the stakes to whoever trips it. The test that does the real work is the
        one that knows nothing about this directory's name.
        """
        published = _sdist_distribution_paths()
        tracked = sorted(p for p in published if p.startswith("project_memory/"))
        assert not tracked, (
            f"{len(tracked)} project-tracking files would be published to PyPI, e.g. "
            f"{tracked[:3]}. These are review receipts naming unfixed defects and "
            "absolute operator paths. An sdist cannot be reliably unpublished."
        )


class TestWheelSurfaceIsUnchanged:
    """The wheel was always safe; pin it so a future sdist edit cannot widen it.

    ``packages = ["anneal_memory"]`` is what kept nine releases' wheels clean
    while the sdist leaked. This asserts that invariant directly instead of
    trusting that the two targets stay independent.
    """

    def test_wheel_contains_only_the_package(self):
        _requires_source_tree()
        wheel = pytest.importorskip(
            "hatchling.builders.wheel",
            reason="hatchling is a build dependency; not present under CI's build isolation",
        )
        builder = wheel.WheelBuilder(str(REPO_ROOT))
        # See test_top_level_entries_are_exactly_the_declared_set: hatchling's
        # distribution_path uses os.sep, so normalize before splitting.
        top_level = {
            f.distribution_path.replace("\\", "/").split("/")[0]
            for f in builder.recurse_included_files()
        }
        assert top_level == {"anneal_memory"}, (
            f"The wheel's top-level surface changed: {sorted(top_level)}. It must "
            "contain the package and nothing else."
        )
