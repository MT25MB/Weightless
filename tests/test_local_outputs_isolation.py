"""local_outputs/ stays untracked and the benchmark ledger stays untouched."""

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
SAMPLES = (
    "distill_batch.jsonl",
    "orpo_triplets.jsonl",
    "edge_snapshots/tier1.json",
    "runs/run_01/adapter.safetensors",
)


def git(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *arguments],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def digest(path: Path) -> list[tuple[str, str]]:
    if path.is_file():
        return [(str(path), hashlib.sha256(path.read_bytes()).hexdigest())]
    return [
        (str(item), hashlib.sha256(item.read_bytes()).hexdigest())
        for item in sorted(path.rglob("*"))
        if item.is_file()
    ]


@pytest.mark.parametrize("relative", SAMPLES)
def test_local_outputs_paths_are_ignored(relative):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")

    completed = git("check-ignore", "-v", f"local_outputs/{relative}")

    assert completed.returncode == 0, completed.stderr
    assert "local_outputs/" in completed.stdout


def test_nothing_under_local_outputs_is_tracked():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")

    assert git("ls-files", "local_outputs").stdout.strip() == ""


def test_no_weight_files_are_tracked():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")

    heavy = [
        line
        for line in git("ls-files").stdout.splitlines()
        if re.search(r"\.(gguf|safetensors|bin|pt)$", line)
    ]

    assert heavy == []


def test_the_guard_writes_nothing():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    hooks = REPO_ROOT / ".git" / "hooks"
    hooks_before = sorted(item.name for item in hooks.iterdir())
    artifacts = REPO_ROOT / "artifacts" / "benchmarks"
    bundle = REPO_ROOT / "docs" / "data" / "benchmarks.js"
    before = (digest(artifacts), digest(bundle))

    for relative in SAMPLES:
        git("check-ignore", "-q", f"local_outputs/{relative}")

    assert (digest(artifacts), digest(bundle)) == before
    assert sorted(item.name for item in hooks.iterdir()) == hooks_before


def test_pending_rows_and_bucket_parity_are_intact():
    assert cq.check_pending_coercion(REPO_ROOT) == []
    assert cq.check_bucket_parity(REPO_ROOT) == []
    payload = json.loads(
        (REPO_ROOT / "docs" / "data" / "benchmarks.json").read_text(encoding="utf-8-sig")
    )
    pending = {row["tier"]: row for row in payload["tiers"] if row["measured"] is False}
    for tier in ("tier1_constrained_cpu", "tier2_extreme_edge"):
        assert pending[tier]["p95_latency_ms"] is None
        assert pending[tier]["tokens_per_second"] is None
