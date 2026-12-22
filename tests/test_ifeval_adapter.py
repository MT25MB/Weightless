"""Offline tests for the frontier benchmark adapter (ifeval_v1)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import eval_frontier as ef

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_mock(tmp_path: Path, *extra: str):
    out = tmp_path / "frontier.json"
    code = ef.main(
        ["--benchmark", "ifeval_v1", "--mock", "--out", str(out), "--allow-c-drive", *extra]
    )
    return code, out


def read_candidates(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def stable_cases(path: Path) -> list[tuple]:
    return [
        (case["prompt"], case["prediction"], case["gate_reason"], case["failure_bucket"], case["ok"])
        for case in read_candidates(path)["q4_k_m"]["cases"]
    ]


def test_mock_snapshot_scores_the_fixture_deterministically(tmp_path):
    code, out = run_mock(tmp_path)

    assert code == 0
    q4 = read_candidates(out)["q4_k_m"]
    assert q4["total"] == 7
    assert q4["failed"] == 5
    assert q4["failure_buckets"] == {
        "schema_syntax_error": 2,
        "semantic_miss": 1,
        "wrapper_leak": 1,
        "policy_violation": 1,
    }
    assert q4["accept_pass_rate"] == round(2 / 7, 3)


def test_mock_scoring_is_deterministic(tmp_path):
    _, first = run_mock(tmp_path)
    _, second = run_mock(tmp_path)

    assert stable_cases(first) == stable_cases(second)


def test_paired_quants_are_classified_independently(tmp_path):
    data = tmp_path / "ifeval.jsonl"
    data.write_text(
        json.dumps(
            {
                "prompt": "Reply with JSON",
                "response": "{\"ok\": true}",
                "responses": {"q4_k_m": "here you go", "q8_0": "{\"ok\": true}"},
                "checks": [{"kind": "valid_json"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "frontier.json"

    code = ef.main(
        [
            "--benchmark", "ifeval_v1", "--mock", "--data", str(data),
            "--out", str(out), "--allow-c-drive",
            "--paired-candidate", "q4_k_m=stub-q4",
            "--paired-candidate", "q8_0=stub-q8",
        ]
    )

    assert code == 0
    candidates = read_candidates(out)
    assert candidates["q4_k_m"]["failure_buckets"] == {"schema_syntax_error": 1}
    assert candidates["q8_0"]["failure_buckets"] == {}


def test_unrun_frontier_benchmarks_stay_pending(tmp_path):
    _, out = run_mock(tmp_path)

    payload = json.loads(out.read_text(encoding="utf-8"))
    for name in ("gsm8k_v1", "mbpp_v1"):
        stub = payload["pending_benchmarks"][name]
        assert stub["measured"] is False
        for field in (
            "pass_rate",
            "p50_latency_ms",
            "p95_latency_ms",
            "peak_rss_bytes",
            "failure_buckets",
        ):
            assert stub[field] is None
    for tier in ("tier1_constrained_cpu", "tier2_extreme_edge"):
        row = payload["pending_tiers"][tier]
        assert row["measured"] is False
        assert row["p95_latency_ms"] is None
        assert row["verifier_pass_rate"] is None


def test_the_ledger_is_never_mutated(tmp_path):
    ledger = REPO_ROOT / "docs" / "data" / "benchmarks.json"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()

    run_mock(tmp_path)

    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == before
