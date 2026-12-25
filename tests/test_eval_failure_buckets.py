"""Failure buckets are exact, mutually exclusive, deterministic, and pending rows survive.

Fully offline: configs and in-memory predictors only - no Ollama, no D: store,
and nothing under artifacts/benchmarks/ or docs/data/ is written.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts import eval_model as em
from scripts import sync_site as ss
from weightless.task_schema import load_targets_config, load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_task_config(REPO_ROOT / "configs" / "tasks" / "shell_pipeline.yaml")

ROWS = [
    {"prompt": "list logs", "response": "find . -name '*.log' | sort | head", "task_id": "shell_pipeline_v1", "teacher_model": "t"},
    {"prompt": "count files", "response": "find . -type f | wc -l", "task_id": "shell_pipeline_v1", "teacher_model": "t"},
    {"prompt": "disk usage", "response": "du -sh . | sort -h | tail -1", "task_id": "shell_pipeline_v1", "teacher_model": "t"},
]
THINK_CLOSE = chr(60) + "/think" + chr(62)
ANSWERS = {
    # A lone closing tag survives stripping, so the wrapper leak is real.
    "list logs": THINK_CLOSE + "find . -name '*.log' | sort | head",
    "count files": "find . -type f | sudo tee x",  # policy_violation
    "disk usage": "find . -type f",  # schema_syntax_error (not_a_pipeline)
}


def predictor(prompt: str) -> str:
    return ANSWERS.get(prompt, "")


def run() -> em.EvalResult:
    return em.evaluate_rows(
        ROWS,
        CONFIG,
        baseline_predictor=predictor,
        student_predictor=predictor,
        baseline_model="baseline",
        student_model="student",
    )


def test_bucket_sum_equals_failed_prompts():
    result = run()

    for metrics in (result.baseline, result.student):
        assert sum(metrics.failure_buckets.values()) == metrics.total - metrics.verifier_pass


def test_each_failure_lands_in_exactly_one_bucket():
    assert run().student.failure_buckets == {
        "wrapper_leak": 1,
        "policy_violation": 1,
        "schema_syntax_error": 1,
    }


def test_bucketing_is_deterministic():
    first = run()
    second = run()

    assert first.student.failure_buckets == second.student.failure_buckets
    assert (
        first.to_dict()["student"]["failure_buckets"]
        == second.to_dict()["student"]["failure_buckets"]
    )


def test_a_pending_tier_survives_a_partial_report(tmp_path):
    targets = load_targets_config(REPO_ROOT / "configs" / "targets.yaml")
    report = tmp_path / "benchmark.json"
    report.write_text(
        json.dumps(
            {
                "mock": True,
                "tiers": [{"tier": "tier0_local_rig", "p95_latency_ms": None}],
            }
        ),
        encoding="utf-8",
    )

    data = ss.build_site_data(benchmark_path=report, targets=targets)

    tiers = {row["tier"]: row for row in data["tiers"]}
    assert tiers["tier0_local_rig"]["measured"] is False
    for tier in ("tier1_constrained_cpu", "tier2_extreme_edge"):
        assert tiers[tier]["measured"] is False
        assert tiers[tier]["p95_latency_ms"] is None
        assert tiers[tier]["tokens_per_second"] is None
