"""The contamination branch of pre_commit_gate.ps1: opt-in, bounded, and loud.

A synthetic repo root keeps runs fast: the other gates are trivial stubs that
exit 0, so the only variable is the real contamination audit and the gate's
path validation.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import check_quality as cq

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE = REPO_ROOT / "scripts" / "pre_commit_gate.ps1"
AUDIT = REPO_ROOT / "scripts" / "audit_contamination.py"


def powershell() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


def make_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "local_outputs").mkdir()
    (root / "scripts" / "sync_site.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    (root / "scripts" / "check_quality.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    shutil.copy(AUDIT, root / "scripts" / "audit_contamination.py")
    (root / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    return root


def write_rows(root: Path, *rows: dict) -> str:
    path = root / "local_outputs" / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return r"local_outputs\rows.jsonl"


def run_gate(root: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            powershell(),
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-File", str(GATE),
            "-RepoRoot", str(root),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_the_contamination_inputs_are_opt_in():
    text = GATE.read_text(encoding="utf-8")

    assert "[string[]]$ContaminationInputs" in text
    block = text[text.index("if ($ContaminationInputs.Count -gt 0)"):]
    assert "audit_contamination.py" in block
    assert any(
        output_arg in block
        for output_arg in ("'--output', 'local_outputs/quarantine.jsonl'",
                           "'--output', 'local_outputs\\quarantine.jsonl'")
    )
    assert "exit $code" in block
    assert text.count("audit_contamination.py") == 1


def test_the_gate_keeps_powershell_51_syntax():
    text = GATE.read_text(encoding="utf-8")

    assert "&&" not in text
    assert "||" not in text
    assert "??" not in text
    assert not re.search(r"\?\s[^:\r\n]*:", text), "ternary operator found"


@pytest.mark.skipif(powershell() is None, reason="PowerShell is not installed")
def test_a_clean_fixture_passes(tmp_path):
    root = make_root(tmp_path)
    target = write_rows(root, {"prompt": "find logs"}, {"prompt": "count files"})

    completed = run_gate(root, "-ContaminationInputs", target)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "PASS  contamination audit" in completed.stdout
    assert (root / "local_outputs" / "quarantine.jsonl").is_file()


@pytest.mark.skipif(powershell() is None, reason="PowerShell is not installed")
def test_a_contaminated_fixture_fails(tmp_path):
    root = make_root(tmp_path)
    target = write_rows(root, {"prompt": "find logs"}, {"prompt": "find logs"})

    completed = run_gate(root, "-ContaminationInputs", target)

    assert completed.returncode != 0
    assert "FAIL  contamination audit" in completed.stdout


@pytest.mark.skipif(powershell() is None, reason="PowerShell is not installed")
@pytest.mark.parametrize(
    "escaping",
    [r"C:\temp\rows.jsonl", r"artifacts\benchmarks\rows.jsonl", r"docs\data\benchmarks.js"],
)
def test_escaping_paths_are_rejected(tmp_path, escaping):
    root = make_root(tmp_path)

    completed = run_gate(root, "-ContaminationInputs", escaping)

    assert completed.returncode != 0
    assert "FAIL  contamination input" in completed.stdout


def test_the_repo_guards_hold(tmp_path):
    ledger = REPO_ROOT / "docs" / "data" / "benchmarks.json"
    bundle = REPO_ROOT / "docs" / "data" / "benchmarks.js"
    before = (
        hashlib.sha256(ledger.read_bytes()).hexdigest(),
        hashlib.sha256(bundle.read_bytes()).hexdigest(),
    )

    assert cq.check_pending_coercion(REPO_ROOT) == []
    assert cq.check_bucket_parity(REPO_ROOT) == []
    if shutil.which("git") is not None:
        listed = subprocess.run(
            ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        ).stdout
        assert [line for line in listed.splitlines() if re.search(r"\.(gguf|safetensors|bin|pt)$", line)] == []
    assert (
        hashlib.sha256(ledger.read_bytes()).hexdigest(),
        hashlib.sha256(bundle.read_bytes()).hexdigest(),
    ) == before
