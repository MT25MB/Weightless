"""The package version and the project metadata must not drift."""

from __future__ import annotations

import tomllib
from pathlib import Path

from weightless import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = REPO_ROOT / "CHANGELOG.md"
# Keep a Changelog's categories; "notes" is this project's extra section.
CHANGELOG_CATEGORIES = {
    "added", "changed", "deprecated", "removed", "fixed", "security", "notes",
}


def test_package_version_matches_pyproject():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert __version__ == data["project"]["version"]
    assert __version__ == "0.1.0"


def test_the_changelog_documents_the_package_version():
    text = CHANGELOG.read_text(encoding="utf-8")

    assert f"## [{__version__}]" in text
    assert "## [Unreleased]" in text


def test_the_changelog_uses_known_categories():
    text = CHANGELOG.read_text(encoding="utf-8")
    headings = {
        line.removeprefix("### ").strip().casefold()
        for line in text.splitlines()
        if line.startswith("### ")
    }

    assert headings
    assert headings <= CHANGELOG_CATEGORIES, headings - CHANGELOG_CATEGORIES
