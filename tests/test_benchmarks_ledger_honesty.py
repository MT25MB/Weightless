"""The published ledger stays honest: JS == JSON, pending rows stay pending.

Fully offline. The consolidated tier0 snapshot under artifacts/benchmarks is a
paired adversarial merge, not a site-ledger source: the site's only eval
report predates failure_buckets, so the ledger cannot carry exact bucket
counts - and this suite asserts it never invents them. The snapshot's own
buckets are checked for exactness instead.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import check_quality as cq
from scripts import sync_site as ss

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DATA = REPO_ROOT / "docs" / "data"
LEDGER_JSON = DOCS_DATA / "benchmarks.json"
LEDGER_JS = DOCS_DATA / "benchmarks.js"
MERGED_SNAPSHOT = (
    REPO_ROOT / "artifacts" / "benchmarks" / "tier0-paired-merged.json"
)
BUCKETS = ("wrapper_leak", "schema_syntax_error", "policy_violation", "semantic_miss")
PENDING_TIERS = ("tier1_constrained_cpu", "tier2_extreme_edge")
NON_METRIC_FIELDS = {"tier", "description", "measured", "budgets"}


def parse_js_payload(text: str | None = None) -> dict:
    """The JSON object assigned in benchmarks.js, parsed with the stdlib only."""
    text = text if text is not None else LEDGER_JS.read_text(encoding="utf-8")
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def load_merged() -> dict:
    if not MERGED_SNAPSHOT.is_file():
        pytest.skip("consolidated snapshot is not present (it is gitignored)")
    return json.loads(MERGED_SNAPSHOT.read_text(encoding="utf-8-sig"))


def watched_digest() -> list[tuple[str, str]]:
    entries = []
    for path in (REPO_ROOT / "artifacts" / "benchmarks", DOCS_DATA):
        if path.is_dir():
            for item in sorted(path.rglob("*")):
                if item.is_file():
                    entries.append(
                        (str(item), hashlib.sha256(item.read_bytes()).hexdigest())
                    )
        else:
            entries.append((str(path), "absent"))
    return entries


def test_the_js_payload_matches_the_json_ledger():
    ledger = json.loads(LEDGER_JSON.read_text(encoding="utf-8"))

    assert parse_js_payload() == ledger


def test_the_js_payload_parses_deterministically():
    first = parse_js_payload()
    second = parse_js_payload()

    assert first == second
    assert ss.verify_site_data(DOCS_DATA) == []


def test_failure_buckets_are_never_invented_in_the_ledger():
    """The site's eval source predates buckets: the ledger must not grow them."""
    payload = parse_js_payload()

    for candidate in payload["candidates"]:
        assert candidate.get("failure_buckets") is None


def test_the_consolidated_snapshot_buckets_are_exact():
    merged = load_merged()

    for task, candidates in merged["tasks"].items():
        assert set(candidates) == {"q4_k_m", "q8_0"}, task
        for name, candidate in candidates.items():
            buckets = candidate["failure_buckets"] or {}
            assert set(buckets) <= set(BUCKETS), (task, name)
            assert sum(buckets.values()) == candidate["failed"], (task, name)


def test_the_consolidated_snapshot_is_not_a_site_source():
    merged = load_merged()
    payload = parse_js_payload()

    assert "tiers" not in merged  # not mistakable for a benchmark report
    assert not any(MERGED_SNAPSHOT.name in source for source in payload["sources"])


@pytest.mark.parametrize("tier", PENDING_TIERS)
def test_pending_tiers_stay_explicit_and_never_coerced(tier):
    payload = parse_js_payload()
    row = next(item for item in payload["tiers"] if item["tier"] == tier)

    assert row["measured"] is False
    for field, value in row.items():
        if field in NON_METRIC_FIELDS:
            continue
        assert value is None, f"{tier} has a fabricated {field}"
        assert value != 0


def test_parsing_never_mutates_the_artifacts_or_the_ledger():
    before = watched_digest()

    parse_js_payload()
    ss.verify_site_data(DOCS_DATA)

    assert watched_digest() == before


def pending_rows() -> dict:
    return {
        tier: {
            "tier": tier,
            "measured": False,
            "p50_latency_ms": None,
            "p95_latency_ms": None,
            "verifier_pass_rate": None,
            "peak_rss_bytes": None,
        }
        for tier in PENDING_TIERS
    }


def ledger_payload() -> dict:
    return {
        "status": "synced",
        "tiers": [
            {"tier": "tier0_local_rig", "measured": True, "p95_latency_ms": 10.0},
            *[
                {
                    "tier": tier,
                    "measured": False,
                    "p95_latency_ms": None,
                    "tokens_per_second": None,
                }
                for tier in PENDING_TIERS
            ],
        ],
        "candidates": [],
    }


def write_ledger(root: Path, payload: dict) -> None:
    data = root / "docs" / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "benchmarks.json").write_text(json.dumps(payload), encoding="utf-8")


def write_js(root: Path, payload: dict) -> None:
    data = root / "docs" / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "benchmarks.js").write_text(
        "window.weightlessResults = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )


def write_snapshot(root: Path, tasks: dict) -> None:
    snap = root / "artifacts" / "benchmarks"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "tier0-paired-merged.json").write_text(
        json.dumps({"tasks": tasks, "pending_tiers": pending_rows()}), encoding="utf-8"
    )


def test_the_quality_checks_pass_on_the_real_repo():
    assert cq.check_pending_coercion(REPO_ROOT) == []
    assert cq.check_bucket_parity(REPO_ROOT) == []


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("p95_latency_ms", 0), ("tokens_per_second", float("nan")), ("p95_latency_ms", "est. 1200")],
)
def test_a_coerced_pending_metric_is_flagged(tmp_path, field_name, value):
    payload = ledger_payload()
    payload["tiers"][1][field_name] = value
    write_ledger(tmp_path, payload)

    findings = cq.check_pending_coercion(tmp_path)

    assert any(
        "tier1_constrained_cpu" in finding.message and "coerced" in finding.message
        for finding in findings
    )


def test_a_disappeared_pending_row_is_flagged(tmp_path):
    payload = ledger_payload()
    payload["tiers"] = payload["tiers"][:2]
    write_ledger(tmp_path, payload)

    findings = cq.check_pending_coercion(tmp_path)

    assert any("tier2_extreme_edge: pending row disappeared" in f.message for f in findings)


def test_a_measured_flag_flip_is_flagged(tmp_path):
    payload = ledger_payload()
    payload["tiers"][1]["measured"] = True
    write_ledger(tmp_path, payload)

    findings = cq.check_pending_coercion(tmp_path)

    assert any("no longer explicitly unmeasured" in f.message for f in findings)


def test_bucket_parity_passes_when_the_ledger_matches_the_snapshot(tmp_path):
    write_snapshot(
        tmp_path,
        {"regex_builder_v1": {"q4_k_m": {"failure_buckets": {"wrapper_leak": 1}, "failed": 1}}},
    )
    write_js(tmp_path, {"candidates": [{"name": "s", "quant": "q4_k_m", "failure_buckets": {"wrapper_leak": 1}}]})

    assert cq.check_bucket_parity(tmp_path) == []


def test_a_bucket_parity_violation_is_flagged(tmp_path):
    write_snapshot(
        tmp_path,
        {"regex_builder_v1": {"q4_k_m": {"failure_buckets": {"wrapper_leak": 1}, "failed": 1}}},
    )
    write_js(tmp_path, {"candidates": [{"name": "s", "quant": "q4_k_m", "failure_buckets": {"wrapper_leak": 2}}]})

    findings = cq.check_bucket_parity(tmp_path)

    assert any("no exact match" in finding.message for finding in findings)


def test_published_buckets_require_a_snapshot(tmp_path):
    write_js(tmp_path, {"candidates": [{"name": "s", "quant": "q4_k_m", "failure_buckets": {"wrapper_leak": 1}}]})

    findings = cq.check_bucket_parity(tmp_path)

    assert any("no consolidated snapshot" in finding.message for finding in findings)


def test_a_negative_bucket_count_is_flagged(tmp_path):
    write_snapshot(tmp_path, {"regex_builder_v1": {"q4_k_m": {"failure_buckets": {"wrapper_leak": 1}, "failed": 1}}})
    write_js(tmp_path, {"candidates": [{"name": "s", "quant": "q4_k_m", "failure_buckets": {"wrapper_leak": -1}}]})

    findings = cq.check_bucket_parity(tmp_path)

    assert any("not a non-negative integer" in finding.message for finding in findings)
