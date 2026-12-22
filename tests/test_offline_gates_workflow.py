"""The offline-gates workflow stays CPU-only, offline and weight-free."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "offline-gates.yml"
DISTILL_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "distill"
BUCKETS = {"wrapper_leak", "schema_syntax_error", "policy_violation", "semantic_miss"}


def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def triggers() -> dict:
    # PyYAML resolves the bare `on` key to the boolean True (YAML 1.1).
    return workflow().get("on") or workflow().get(True)


def steps() -> list[dict]:
    return workflow()["jobs"]["offline-gates"]["steps"]


def run_text() -> str:
    return "\n".join(str(step.get("run", "")) for step in steps())


def test_triggers_cover_push_pr_and_manual():
    assert set(triggers()) == {"push", "pull_request", "workflow_dispatch"}
    assert triggers()["push"]["branches"] == ["main"]
    assert triggers()["pull_request"]["branches"] == ["main"]


def test_the_contamination_input_is_optional_and_forwarded():
    manual = triggers()["workflow_dispatch"]
    config_input = manual["inputs"]["contamination_inputs"]

    assert config_input["required"] is False
    assert config_input["default"] == ""
    step = next(item for item in steps() if item.get("name") == "Opt-in contamination gate")
    assert "inputs.contamination_inputs" in step["if"]
    assert "scripts/pre_commit_gate.ps1" in step["run"]
    assert "-ContaminationInputs" in step["run"]
    assert "local_outputs/" in step["run"]


def test_the_training_config_input_is_optional_and_forwarded():
    manual = triggers()["workflow_dispatch"]
    config_input = manual["inputs"]["training_config_path"]

    assert config_input["required"] is False
    assert config_input["default"] == ""
    step = next(
        item
        for item in steps()
        if item.get("name") == "Opt-in training config gate"
    )
    assert "inputs.training_config_path" in step["if"]
    assert "scripts/pre_commit_gate.ps1" in step["run"]
    assert "-TrainingConfigPath" in step["run"]


def test_the_job_is_cpu_only_and_offline():
    payload = workflow()
    assert payload["jobs"]["offline-gates"]["runs-on"] == "ubuntu-latest"
    assert payload["permissions"] == {"contents": "read"}
    text = run_text().lower()
    for forbidden in (
        "ollama pull",
        "ollama serve",
        "huggingface-cli",
        "hf download",
        "curl http",
        "wget http",
    ):
        assert forbidden not in text, forbidden


def test_the_weight_guard_forbids_tracked_and_staged_weights():
    guard = next(
        step["run"]
        for step in steps()
        if "heavy weights" in step.get("name", "").lower()
    )
    assert "\\.(gguf|safetensors|bin|pt)$" in guard
    assert "git ls-files" in guard
    assert "--cached" in guard
    assert ".gitignore" in guard


def test_the_distill_dry_run_uses_a_fixture():
    text = run_text()
    assert "build_distill_pairs.py --dry-run" in text
    assert "--report tests/fixtures/distill/failed_eval.json" in text


def test_the_dataset_audit_runs_and_checks_the_truncation_guard():
    text = run_text()
    assert "audit_distill_dataset.py --data tests/fixtures/distill/clean_pairs.jsonl" in text
    assert "truncation_flags: 1" in text


def test_the_ledger_stays_read_only():
    text = run_text()
    assert "gates-before.sha256" in text
    assert "gates-after.sha256" in text
    assert "docs/data" in text
    assert "artifacts/benchmarks" in text
    # check_quality enforces bucket parity and pending-row non-coercion.
    assert "python scripts/check_quality.py" in text


def test_the_workflow_uses_only_powershell_51_syntax():
    """PowerShell-facing expressions avoid 5.1-incompatible operators.

    The bash steps may use bash operators (``|| true``); the guard is about
    what is handed to PowerShell.
    """
    if_expression = next(
        item["if"] for item in steps() if item.get("name") == "Opt-in training config gate"
    )
    pwsh_lines = "\n".join(
        line
        for line in WORKFLOW.read_text(encoding="utf-8").splitlines()
        if "pwsh" in line
    )
    code = if_expression + "\n" + pwsh_lines

    assert "&&" not in code
    assert "||" not in code
    assert "??" not in code
    assert not re.search(r"\?\s[^:\r\n]*:", code), "ternary operator found"


def test_the_clean_fixture_covers_every_failure_bucket():
    rows = [
        json.loads(line)
        for line in (DISTILL_FIXTURES / "clean_pairs.jsonl")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if line.strip()
    ]
    assert {row["failure_bucket"] for row in rows} == BUCKETS
