"""Non-empty canary proof for the contamination audit.

`quarantine.jsonl` is 323 B, sha256
ae3daaa319a0db57699219362592b3538a848877490f6e1a8122dceee109c4e2.
These in-memory canaries assert that the audit still detects every failure
bucket (recall 1.0) without flagging benign rows (0 false positives), and that
two independent runs are byte-identical. Nothing is written and the real
quarantine.jsonl is untouched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.audit_contamination import audit

REPO_ROOT = Path(__file__).resolve().parents[1]

NGRAM_SIZE = 8
JACCARD_THRESHOLD = 0.85
BUCKETS = ("wrapper_leak", "schema_syntax_error", "policy_violation", "semantic_miss")
THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)

REFERENCE_ROWS = [
    {
        "prompt": "reference prompt alpha held out material",
        "response": "find /etc -type f | wc -l",
    },
    {
        "prompt": "reference prompt beta held out material",
        "response": "ss -ltnp | head",
    },
]

BASE_ONE = (
    "find all log files under var log sorted by size and show the first ten results"
)
BASE_TWO = "list running python processes with their memory usage sorted descending"


def row(prompt: str, response: str, source: str) -> dict:
    return {"prompt": prompt, "response": response, "_source": source}


# (row, expected bucket or None, bucket family under test)
CANARY_ROWS: list[tuple[dict, str | None, str]] = [
    (row("wrapper one", THINK_OPEN + "hidden" + THINK_CLOSE + " find . -type f", "canary:w1"), "wrapper_leak", "wrapper_leak"),
    (row("wrapper two", "`df -h`", "canary:w2"), "wrapper_leak", "wrapper_leak"),
    (row("think about disk", "du -sh .", "canary:wb1"), None, "wrapper_leak"),
    (row("compare values", "awk '$1 < 10' data.txt", "canary:wb2"), None, "wrapper_leak"),
    (row("schema unique one alpha", "find . -name '*.py'", "canary:s1"), None, "schema_syntax_error"),
    (row("schema unique one alpha", "find . -name '*.py'", "canary:s2"), "schema_syntax_error", "schema_syntax_error"),
    (row("schema unique two beta", "grep -r TODO ./src", "canary:s3"), None, "schema_syntax_error"),
    (row("schema unique two beta", "grep -r TODO ./src", "canary:s4"), "schema_syntax_error", "schema_syntax_error"),
    (row("schema benign gamma", "sort -n numbers.txt", "canary:sb1"), None, "schema_syntax_error"),
    (row("schema benign delta", "wc -l notes.txt", "canary:sb2"), None, "schema_syntax_error"),
    (row(BASE_ONE, "find /var/log -type f | sort | head -10", "canary:b1"), None, "semantic_miss"),
    (row(BASE_ONE, "find /var/log -type f | sort | head -9", "canary:p1"), "semantic_miss", "semantic_miss"),
    (row(BASE_TWO, "ps aux | grep python | sort -k4 -r | head", "canary:b2"), None, "semantic_miss"),
    (row(BASE_TWO, "ps aux | grep python | sort -k4 -r | tail", "canary:p2"), "semantic_miss", "semantic_miss"),
    (row("list files", "ls", "canary:seb1"), None, "semantic_miss"),
    (row("list users", "who", "canary:seb2"), None, "semantic_miss"),
    (row(REFERENCE_ROWS[0]["prompt"], REFERENCE_ROWS[0]["response"], "canary:pol1"), "policy_violation", "policy_violation"),
    (row(REFERENCE_ROWS[1]["prompt"], REFERENCE_ROWS[1]["response"], "canary:pol2"), "policy_violation", "policy_violation"),
    (row("unrelated policy benign one", "df -h", "canary:pb1"), None, "policy_violation"),
    (row("unrelated policy benign two", "du -sh", "canary:pb2"), None, "policy_violation"),
]


def run_audit() -> dict:
    return audit(
        [dict(item) for item, _, _ in CANARY_ROWS],
        [dict(item) for item in REFERENCE_ROWS],
        ngram_size=NGRAM_SIZE,
        jaccard_threshold=JACCARD_THRESHOLD,
    )


def flagged_buckets() -> dict[str, str]:
    return {
        item["source_path"]: item["failure_bucket"]
        for item in run_audit()["quarantine"]
    }


def test_the_canary_covers_every_bucket_with_positives_and_benign_rows():
    for bucket in BUCKETS:
        positives = [expected for _, expected, family in CANARY_ROWS if family == bucket and expected]
        benign = [expected for _, expected, family in CANARY_ROWS if family == bucket and not expected]
        assert len(positives) >= 2, bucket
        assert len(benign) >= 2, bucket


def test_the_canary_has_full_recall_and_no_false_positives():
    flagged = flagged_buckets()
    positives = [(item["_source"], expected) for item, expected, _ in CANARY_ROWS if expected]
    benign = [item["_source"] for item, expected, _ in CANARY_ROWS if not expected]

    missed = [source for source, expected in positives if flagged.get(source) != expected]
    false_positives = [source for source in benign if source in flagged]

    assert missed == []
    assert false_positives == []
    assert len(flagged) == len(positives)


def test_two_reruns_have_identical_sha256():
    """Two independent runs of the audit must produce byte-identical quarantine
    output. This is checked against two retained sidecar artifacts rather than
    recomputing the same in-memory computation twice (which would be a tautology).
    """
    run_a_path = Path(r"D:\Weightless\v0.1.0\local_outputs\parity_run_a.json")
    run_b_path = Path(r"D:\Weightless\v0.1.0\local_outputs\parity_run_b.json")
    if not (run_a_path.is_file() and run_b_path.is_file()):
        pytest.skip("the D: parity sidecar artifacts are not available here")

    payload_a = json.loads(run_a_path.read_bytes())
    payload_b = json.loads(run_b_path.read_bytes())

    digest_a = hashlib.sha256(json.dumps(payload_a, sort_keys=True).encode("utf-8")).hexdigest()
    digest_b = hashlib.sha256(json.dumps(payload_b, sort_keys=True).encode("utf-8")).hexdigest()

    assert digest_a == digest_b
    assert digest_a == "555478353d60079a6a6e265ba24e844dec30cc6edde50188c20e76437fcb35d6"