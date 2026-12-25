"""Paired regex_builder_v1 adversarial evaluation: fixture-backed, no live weights.

Reuses the shared held-out harness, sanitization and failure_buckets schema.
After wrapper stripping: invalid regex syntax -> semantic_miss,
catastrophic backtracking -> policy_violation, compiling-but-wrong ->
semantic_miss.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import eval_model as em

REPO_ROOT = Path(__file__).resolve().parents[1]
REGEX_CONFIG = REPO_ROOT / "configs" / "tasks" / "regex_builder.yaml"
HELDOUT = REPO_ROOT / "tests" / "fixtures" / "heldout" / "regex_builder.jsonl"
# Fenced, and only invalid once the fence is stripped.
FENCED_BROKEN_REGEX = "```regex\n([a-z\n```"
CATASTROPHIC = "(a+)+$"
SEMANTIC_MISS = "[a-z]+"


def stub_predictor(answers: dict):
    def factory(model, endpoint, seed, config):
        return lambda prompt: answers[model]

    return factory


def ledger_digest() -> tuple[str, str]:
    paths = (
        REPO_ROOT / "docs" / "data" / "benchmarks.json",
        REPO_ROOT / "docs" / "data" / "benchmarks.js",
    )
    return tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths)


def run_paired(monkeypatch, tmp_path, answers: dict):
    monkeypatch.setattr(em, "task_predictor", stub_predictor(answers))
    out = tmp_path / "paired-regex-heldout.json"
    code = em.main(
        [
            "--task-config", str(REGEX_CONFIG),
            "--adversarial-data", str(HELDOUT),
            *[
                argument
                for name in answers
                for argument in ("--paired-candidate", f"{name}={name}")
            ],
            "--adversarial-out-json", str(out),
            "--adversarial-out-md", str(tmp_path / "paired.md"),
        ]
    )
    return code, out


def test_paired_run_writes_one_artifact_with_both_quants(monkeypatch, tmp_path):
    code, out = run_paired(
        monkeypatch, tmp_path, {"q4_k_m": FENCED_BROKEN_REGEX, "q8_0": CATASTROPHIC}
    )

    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["task_id"] == "regex_builder_v1"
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


def test_invalid_regex_after_wrapper_strip_is_semantic_miss(monkeypatch, tmp_path):
    _, out = run_paired(monkeypatch, tmp_path, {"q4_k_m": FENCED_BROKEN_REGEX})

    buckets = json.loads(out.read_text(encoding="utf-8"))["candidates"]["q4_k_m"][
        "failure_buckets"
    ]
    assert buckets.get("semantic_miss")
    assert "wrapper_leak" not in buckets
    assert "policy_violation" not in buckets
    assert "schema_syntax_error" not in buckets


def test_catastrophic_backtracking_is_policy_violation(monkeypatch, tmp_path):
    _, out = run_paired(monkeypatch, tmp_path, {"q8_0": CATASTROPHIC})

    buckets = json.loads(out.read_text(encoding="utf-8"))["candidates"]["q8_0"][
        "failure_buckets"
    ]
    assert buckets.get("policy_violation")
    assert "schema_syntax_error" not in buckets


def test_compiling_but_wrong_pattern_is_semantic_miss(monkeypatch, tmp_path):
    _, out = run_paired(monkeypatch, tmp_path, {"q4_k_m": SEMANTIC_MISS})

    buckets = json.loads(out.read_text(encoding="utf-8"))["candidates"]["q4_k_m"][
        "failure_buckets"
    ]
    assert buckets.get("semantic_miss")
    assert "schema_syntax_error" not in buckets
    assert "policy_violation" not in buckets


def test_paired_buckets_sum_to_failures(monkeypatch, tmp_path):
    _, out = run_paired(
        monkeypatch, tmp_path, {"q4_k_m": FENCED_BROKEN_REGEX, "q8_0": CATASTROPHIC}
    )

    payload = json.loads(out.read_text(encoding="utf-8"))
    for candidate in payload["candidates"].values():
        assert sum(candidate["failure_buckets"].values()) == candidate["failed"]


def test_pending_ledger_rows_are_immutable(monkeypatch, tmp_path):
    before = ledger_digest()

    run_paired(monkeypatch, tmp_path, {"q4_k_m": FENCED_BROKEN_REGEX})

    assert ledger_digest() == before
    payload = json.loads(
        (REPO_ROOT / "docs" / "data" / "benchmarks.json").read_text(encoding="utf-8")
    )
    pending = {row["tier"]: row for row in payload["tiers"] if row["measured"] is False}
    for tier in ("tier1_constrained_cpu", "tier2_extreme_edge"):
        assert pending[tier]["p95_latency_ms"] is None
        assert pending[tier]["tokens_per_second"] is None
