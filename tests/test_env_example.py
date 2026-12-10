"""The environment template must match exactly what the code reads."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = REPO_ROOT / ".env.example"
GITIGNORE = REPO_ROOT / ".gitignore"
SOURCES = (
    REPO_ROOT / "src" / "weightless" / "router.py",
    REPO_ROOT / "scripts" / "export_quant.py",
)
ENV_READ_RE = re.compile(r"environ\.get\(\s*[\"']([A-Z][A-Z0-9_]+)[\"']")


def documented_names() -> set[str]:
    names = set()
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, _ = line.partition("=")
        if separator:
            names.add(name.strip())
    return names


def code_env_names() -> set[str]:
    names: set[str] = set()
    for path in SOURCES:
        names.update(ENV_READ_RE.findall(path.read_text(encoding="utf-8")))
    return names


def test_env_example_documents_exactly_the_code_variables():
    assert documented_names() == code_env_names()
    assert {"WEIGHTLESS_HOME", "WEIGHTLESS_OLLAMA", "LLAMA_CPP_DIR"} <= documented_names()


def test_env_example_is_not_gitignored():
    lines = [line.strip() for line in GITIGNORE.read_text(encoding="utf-8").splitlines()]

    assert ".env" in lines
    assert ".env.*" in lines
    assert "!.env.example" in lines
