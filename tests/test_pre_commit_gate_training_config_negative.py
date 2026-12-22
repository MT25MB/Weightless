"""End-to-end negative cases for pre_commit_gate.ps1 -TrainingConfigPath.

A synthetic repo root keeps each run fast: the weight audit finds no weights,
and the sync/quality/pytest gates are trivial stubs that exit 0, so the only
variable is the real training config validator and the gate's exit handling.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE = REPO_ROOT / "scripts" / "pre_commit_gate.ps1"
VALIDATOR = REPO_ROOT / "scripts" / "validate_training_config.py"
REAL_CONFIG = REPO_ROOT / "configs" / "training" / "orpo_qlora_v0_4.json"


def powershell() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


def make_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "sync_site.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    (root / "scripts" / "check_quality.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    shutil.copy(VALIDATOR, root / "scripts" / "validate_training_config.py")
    (root / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    return root


def run_gate(root: Path, config_path: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            powershell(),
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-File", str(GATE),
            "-RepoRoot", str(root),
            "-TrainingConfigPath", config_path,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def mutated_config(mutate) -> dict:
    payload = json.loads(REAL_CONFIG.read_text(encoding="utf-8"))
    mutate(payload)
    return payload


@pytest.mark.skipif(powershell() is None, reason="PowerShell is not installed")
def test_a_missing_config_path_fails(tmp_path):
    root = make_root(tmp_path)

    completed = run_gate(root, str(tmp_path / "missing.json"))

    assert completed.returncode != 0
    assert "FAIL" in completed.stdout


@pytest.mark.skipif(powershell() is None, reason="PowerShell is not installed")
@pytest.mark.parametrize(
    ("mutate", "label"),
    [
        (lambda payload: payload.pop("masking"), "missing required key"),
        (lambda payload: payload["sequence"].update(max_seq_len=2048), "num_ctx ceiling"),
        (
            lambda payload: payload["input"]["failure_buckets"].__setitem__(0, "made_up"),
            "non-canonical buckets",
        ),
        (lambda payload: payload["output"].update(root=r"C:\temp\runs"), "C: target"),
        (
            lambda payload: payload["output"].update(root="artifacts/benchmarks/runs"),
            "ledger target",
        ),
        (
            lambda payload: payload["output"]["exports"].update(
                q4_k_m="local_outputs/runs/x/student.gguf"
            ),
            "weight extension",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_invalid_configs_fail(tmp_path, mutate, label):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(mutated_config(mutate)), encoding="utf-8")
    root = make_root(tmp_path)

    completed = run_gate(root, str(path))

    assert completed.returncode != 0, label
    assert "FAIL  training config" in completed.stdout, label


@pytest.mark.skipif(powershell() is None, reason="PowerShell is not installed")
def test_a_valid_config_passes_and_writes_nothing(tmp_path):
    hooks = REPO_ROOT / ".git" / "hooks"
    hooks_before = sorted(item.name for item in hooks.iterdir())
    ledger = REPO_ROOT / "docs" / "data" / "benchmarks.json"
    bundle = REPO_ROOT / "docs" / "data" / "benchmarks.js"
    before = (
        hashlib.sha256(ledger.read_bytes()).hexdigest(),
        hashlib.sha256(bundle.read_bytes()).hexdigest(),
    )
    root = make_root(tmp_path)

    completed = run_gate(root, str(REAL_CONFIG))

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "PASS  training config" in completed.stdout
    assert sorted(item.name for item in hooks.iterdir()) == hooks_before
    assert (
        hashlib.sha256(ledger.read_bytes()).hexdigest(),
        hashlib.sha256(bundle.read_bytes()).hexdigest(),
    ) == before
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    pending = [row for row in payload["tiers"] if row["measured"] is False]
    assert {row["tier"] for row in pending} >= {
        "tier1_constrained_cpu",
        "tier2_extreme_edge",
    }
