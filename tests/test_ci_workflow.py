"""Offline checks on the GitHub Actions CI workflow's contracted behavior."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"


@pytest.fixture(scope="module")
def checks_job() -> dict:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return workflow["jobs"]["checks"]


def run_commands(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_ci_runs_the_required_gates(checks_job):
    commands = run_commands(checks_job)

    assert "python -m pytest" in commands
    assert "scripts/sync_site.py --check" in commands
    assert "scripts/check_quality.py" in commands


def test_ci_checks_the_committed_site_files(checks_job):
    commands = run_commands(checks_job)

    for name in (
        "docs/index.html",
        "docs/styles.css",
        "docs/main.js",
        "docs/data/benchmarks.js",
        "docs/data/benchmarks.json",
    ):
        assert f"test -f {name}" in commands


def test_ci_is_offline_and_lightweight(checks_job):
    assert checks_job["runs-on"] == "ubuntu-latest"
    serialized = json.dumps(checks_job["steps"])

    for forbidden in ("ollama", "secrets.", "D:\\\\", "Weightless\\\\v0.1.0"):
        assert forbidden not in serialized, forbidden

    setup = next(
        step
        for step in checks_job["steps"]
        if str(step.get("uses", "")).startswith("actions/setup-python")
    )
    assert str(setup["with"]["python-version"]) == "3.11"


def test_ci_triggers_on_push_and_pull_request():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    # PyYAML reads the bare `on:` key as the boolean True.
    triggers = workflow[True] if True in workflow else workflow["on"]

    assert set(triggers) >= {"push", "pull_request"}
