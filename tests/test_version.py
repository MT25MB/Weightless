"""The package version and the project metadata must not drift."""

from __future__ import annotations

import tomllib
from pathlib import Path

from weightless import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_version_matches_pyproject():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert __version__ == data["project"]["version"]
    assert __version__ == "0.1.0"
