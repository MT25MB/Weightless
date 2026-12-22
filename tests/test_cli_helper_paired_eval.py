"""Paired cli_helper_v1 adversarial evaluation: fixture-backed, no live weights.

Reuses the same held-out harness, sanitization and failure_buckets schema as
the shell_pipeline_v1 paired path; the predictors are deterministic stubs and
nothing under artifacts/benchmarks/ or docs/data/ is written.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import eval_model as em

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_CONFIG = REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml"
HELDOUT = REPO_ROOT / "tests" / "fixtures" / "heldout" / "cli_helper.jsonl"
THINK_CLOSE = chr(60) + "/think" + chr(62)


def stub_predictor(model, endpoint, seed, config):
    """Deterministic per-candidate answers: one wrapper leak, one policy breach."""
    answers = {
        "stub-q4": THINK_CLOSE + "find . -name '*.log'",
        "stub-q8": "rm -rf /",
    }
    return lambda prompt: answers[model]


def ledger_digest() -> tuple[str, str]:
    paths = (
        REPO_ROOT / "docs" / "data" / "benchmarks.json",
        REPO_ROOT / "docs" / "data" / "benchmarks.js",
    )
    return tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths)


def run_paired(monkeypatch, tmp_path, *extra: str):
    monkeypatch.setattr(em, "task_predictor", stub_predictor)
    out = tmp_path / "paired-cli-heldout.json"
    code = em.main(
        [
            "--task-config", str(CLI_CONFIG),
            "--adversarial-data", str(HELDOUT),
            "--paired-candidate", "q4_k_m=stub-q4",
            "--paired-candidate", "q8_0=stub-q8",
            "--adversarial-out-json", str(out),
            "--adversarial-out-md", str(tmp_path / "paired.md"),
            *extra,
        ]
    )
    return code, out


def test_paired_run_writes_one_artifact_with_both_quants(monkeypatch, tmp_path):
    code, out = run_paired(monkeypatch, tmp_path)

    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["mock"] is False
    assert payload["task_id"] == "cli_helper_v1"
    assert payload["prompts"] == [str(HELDOUT)]
    assert set(payload["candidates"]) == {"q4_k_m", "q8_0"}
    for candidate in payload["candidates"].values():
        for field_name in (
            "accept_pass_rate",
            "p50_latency_ms",
            "p95_latency_ms",
            "peak_rss_bytes",
            "failure_buckets",
        ):
            assert field_name in candidate
    assert "wrapper_leak" in payload["candidates"]["q4_k_m"]["failure_buckets"]
    assert "policy_violation" in payload["candidates"]["q8_0"]["failure_buckets"]


def test_paired_buckets_are_mutually_exclusive_and_sum_to_failures(monkeypatch, tmp_path):
    _, out = run_paired(monkeypatch, tmp_path)

    payload = json.loads(out.read_text(encoding="utf-8"))
    for candidate in payload["candidates"].values():
        assert sum(candidate["failure_buckets"].values()) == candidate["failed"]


def test_paired_runs_are_deterministic_outside_latency(monkeypatch, tmp_path):
    _, first = run_paired(monkeypatch, tmp_path)
    _, second = run_paired(monkeypatch, tmp_path)

    def stable(path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {
            name: {
                key: candidate[key]
                for key in ("accept_pass_rate", "failure_buckets", "guardrail_holds")
            }
            for name, candidate in payload["candidates"].items()
        }

    assert stable(first) == stable(second)


def test_pending_ledger_rows_are_immutable(monkeypatch, tmp_path):
    before = ledger_digest()

    run_paired(monkeypatch, tmp_path)

    assert ledger_digest() == before
    payload = json.loads(
        (REPO_ROOT / "docs" / "data" / "benchmarks.json").read_text(encoding="utf-8")
    )
    pending = {row["tier"]: row for row in payload["tiers"] if row["measured"] is False}
    for tier in ("tier1_constrained_cpu", "tier2_extreme_edge"):
        assert pending[tier]["p95_latency_ms"] is None
        assert pending[tier]["tokens_per_second"] is None


def test_an_invalid_paired_spec_is_a_parser_error(monkeypatch):
    monkeypatch.setattr(em, "task_predictor", stub_predictor)
    monkeypatch.setattr(
        "sys.argv",
        ["eval_model.py", "--adversarial-data", str(HELDOUT), "--paired-candidate", "q4"],
    )

    with pytest.raises(SystemExit) as excinfo:
        em.main(
            [
                "--task-config", str(CLI_CONFIG),
                "--adversarial-data", str(HELDOUT),
                "--paired-candidate", "q4",
                "--adversarial-out-json", "unused.json",
            ]
        )

    assert excinfo.value.code == 2
