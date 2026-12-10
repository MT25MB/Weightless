"""Offline tests for the storage and ledger gate."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from scripts import gate_storage_and_ledger as gsl

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_repo(root: Path, gitignore: str | None = None) -> Path:
    repo = root / "repo"
    repo.mkdir()
    for command in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "tests@example.com"],
        ["git", "config", "user.name", "tests"],
    ):
        subprocess.run(command, cwd=repo, check=True, capture_output=True)
    if gitignore is not None:
        (repo / ".gitignore").write_text(gitignore, encoding="utf-8")
    return repo


def test_gitignore_requires_every_pattern():
    assert gsl.gitignore_problems(gsl.FIXTURE_GITIGNORE) == []
    problems = gsl.gitignore_problems("artifacts/\n")
    assert "missing .gitignore pattern: *.gguf" in problems
    assert "missing .gitignore pattern: runs/" in problems


def test_comments_and_blank_lines_do_not_count():
    text = "# *.gguf is commented out\n\n*.gguf\n"
    problems = gsl.gitignore_problems(text, required=("*.gguf", "*.safetensors"))
    assert problems == ["missing .gitignore pattern: *.safetensors"]


def test_a_missing_gitignore_fails(tmp_path):
    result = gsl.check_gitignore(tmp_path / ".gitignore", mock=False)

    assert result["ok"] is False
    assert result["problems"][0].startswith(".gitignore not found")


def test_the_real_gitignore_declares_every_pattern():
    result = gsl.check_gitignore(REPO_ROOT / ".gitignore", mock=False)

    assert result["ok"] is True, result["problems"]


def test_tracked_heavy_files_are_blocked(tmp_path):
    repo = make_repo(tmp_path, gsl.FIXTURE_GITIGNORE)
    (repo / "model.gguf").write_bytes(b"w" * 16)
    subprocess.run(["git", "add", "-f", "model.gguf"], cwd=repo, check=True, capture_output=True)
    (repo / "README.md").write_text("hi", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True, capture_output=True)

    gate = gsl.build_gate(repo, tmp_path / "none", tmp_path / "none.json", mock=False)

    assert gate["git"]["ok"] is False
    assert gate["ok"] is False


def test_unignored_heavy_files_are_blocked_but_ignored_ones_are_not(tmp_path):
    repo = make_repo(tmp_path, gsl.FIXTURE_GITIGNORE)
    (repo / "artifacts").mkdir()
    (repo / "artifacts" / "heavy.gguf").write_bytes(b"w" * 16)

    allowed = gsl.build_gate(repo, tmp_path / "none", tmp_path / "none.json", mock=False)
    assert allowed["workspace"]["ok"] is True
    assert len(allowed["workspace"]["ignored"]) == 1

    (repo / "stray.onnx").write_bytes(b"w" * 16)
    blocked = gsl.build_gate(repo, tmp_path / "none", tmp_path / "none.json", mock=False)
    assert blocked["workspace"]["ok"] is False
    assert blocked["ok"] is False


def test_placeholder_numbers_fail_the_ledger_section(tmp_path):
    repo = make_repo(tmp_path, gsl.FIXTURE_GITIGNORE)
    site = tmp_path / "site.json"
    site.write_text(
        json.dumps({"tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5.0}], "candidates": []}),
        encoding="utf-8",
    )

    gate = gsl.build_gate(repo, tmp_path / "none", site, mock=False)

    assert gate["ledger"]["ok"] is False
    assert gate["ok"] is False


def test_mock_mode_labels_the_skipped_git_checks(tmp_path, capsys):
    code = gsl.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    payload = json.loads((tmp_path / gsl.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["git"]["skipped"] == "mock"
    assert payload["workspace"]["label"].startswith("unmeasured:")
    assert payload["ok"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gsl.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_the_real_repo_passes(tmp_path, capsys):
    code = gsl.main(["--output-dir", str(tmp_path)])

    assert code == 0
    out = capsys.readouterr().out
    assert "storage and ledger verified" in out
