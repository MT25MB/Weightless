"""Paired json_formatter_v1 adversarial evaluation: fixture-backed, no live weights.

Reuses the shared held-out harness, sanitization and failure_buckets schema.
A malformed JSON answer that only becomes malformed *after* wrapper stripping
must land in schema_syntax_error, never wrapper_leak; wrapper residue that
survives stripping is the only thing that counts as wrapper_leak.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import eval_model as em

REPO_ROOT = Path(__file__).resolve().parents[1]
JSON_CONFIG = REPO_ROOT / "configs" / "tasks" / "json_formatter.yaml"
HELDOUT = REPO_ROOT / "tests" / "fixtures" / "heldout" / "json_formatter.jsonl"
THINK_CLOSE = chr(60) + "/think" + chr(62)
VALID_JSON = '{"event": "e", "user": "u", "ip": "127.0.0.1", "timestamp": "t"}'
# Valid JSON once the fence is stripped, malformed afterwards.
FENCED_BROKEN_JSON = "```json\n" + '{"event": ' + "\n```"
# A think residue that survives stripping, wrapped around otherwise valid JSON.
WRAPPER_RESIDUE = THINK_CLOSE + VALID_JSON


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
    out = tmp_path / "paired-json-heldout.json"
    code = em.main(
        [
            "--task-config", str(JSON_CONFIG),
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
        monkeypatch,
        tmp_path,
        {"q4_k_m": "```json\n" + VALID_JSON + "\n```", "q8_0": FENCED_BROKEN_JSON},
    )

    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["task_id"] == "json_formatter_v1"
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


def test_malformed_json_after_wrapper_strip_is_schema_syntax_error(monkeypatch, tmp_path):
    _, out = run_paired(monkeypatch, tmp_path, {"q4_k_m": FENCED_BROKEN_JSON})

    buckets = json.loads(out.read_text(encoding="utf-8"))["candidates"]["q4_k_m"][
        "failure_buckets"
    ]
    assert buckets.get("schema_syntax_error")
    assert "wrapper_leak" not in buckets


def test_wrapper_residue_is_wrapper_leak(monkeypatch, tmp_path):
    _, out = run_paired(monkeypatch, tmp_path, {"q8_0": WRAPPER_RESIDUE})

    buckets = json.loads(out.read_text(encoding="utf-8"))["candidates"]["q8_0"][
        "failure_buckets"
    ]
    assert buckets.get("wrapper_leak")
    assert "schema_syntax_error" not in buckets


def test_paired_buckets_sum_to_failures(monkeypatch, tmp_path):
    _, out = run_paired(
        monkeypatch, tmp_path, {"q4_k_m": FENCED_BROKEN_JSON, "q8_0": WRAPPER_RESIDUE}
    )

    payload = json.loads(out.read_text(encoding="utf-8"))
    for candidate in payload["candidates"].values():
        assert sum(candidate["failure_buckets"].values()) == candidate["failed"]


def test_pending_ledger_rows_are_immutable(monkeypatch, tmp_path):
    before = ledger_digest()

    run_paired(monkeypatch, tmp_path, {"q4_k_m": FENCED_BROKEN_JSON})

    assert ledger_digest() == before
    payload = json.loads(
        (REPO_ROOT / "docs" / "data" / "benchmarks.json").read_text(encoding="utf-8")
    )
    pending = {row["tier"]: row for row in payload["tiers"] if row["measured"] is False}
    for tier in ("tier1_constrained_cpu", "tier2_extreme_edge"):
        assert pending[tier]["p95_latency_ms"] is None
        assert pending[tier]["tokens_per_second"] is None
