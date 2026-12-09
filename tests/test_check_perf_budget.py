"""Offline tests for the performance-budget checker."""

from __future__ import annotations

import json

from scripts import check_perf_budget as cpb


def report(**tiers) -> dict:
    return {
        "mock": False,
        "tiers": [
            {
                "tier": name,
                "p95_latency_ms": values.get("p95_latency_ms", 100.0),
                "tokens_per_second": values.get("tokens_per_second", 50.0),
                "peak_rss_bytes": values.get("peak_rss_mib", 200) * 1024**2,
            }
            for name, values in tiers.items()
        ],
    }


def write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_ceiling_and_floor_metrics_are_checked():
    budget = {
        "default": {"p95_latency_ms": 150.0, "tokens_per_second": 60.0, "peak_rss_mib": 256},
        "tiers": {},
    }
    findings = cpb.check(report(tier0={"p95_latency_ms": 120.0, "tokens_per_second": 40.0}), budget)
    by_metric = {finding["metric"]: finding for finding in findings}

    assert by_metric["p95_latency_ms"]["ok"] is True
    assert by_metric["tokens_per_second"]["ok"] is False
    assert by_metric["peak_rss_mib"]["ok"] is True


def test_per_tier_overrides_replace_defaults():
    budget = {"default": {"p95_latency_ms": 100.0}, "tiers": {"slow": {"p95_latency_ms": 500.0}}}
    findings = cpb.check(
        report(fast={"p95_latency_ms": 200.0}, slow={"p95_latency_ms": 200.0}), budget
    )
    by_tier = {finding["tier"]: finding for finding in findings}

    assert by_tier["fast"]["ok"] is False
    assert by_tier["slow"]["ok"] is True


def test_unbudgeted_metrics_are_skipped():
    findings = cpb.check(report(tier0={}), {"default": {"p95_latency_ms": 150.0}, "tiers": {}})

    assert [finding["metric"] for finding in findings] == ["p95_latency_ms"]


def test_budget_file_is_validated(tmp_path):
    path = write_json(tmp_path / "budget.json", {"p95_latency_ms": 100, "tiers": {"t": {"tokens_per_second": 5}}})
    budget = cpb.load_budget(path)

    assert budget["default"] == {"p95_latency_ms": 100}
    assert budget["tiers"] == {"t": {"tokens_per_second": 5}}


def test_violation_sets_exit_code_and_dry_run_does_not(tmp_path, capsys):
    path = write_json(tmp_path / "r.json", report(tier0={"p95_latency_ms": 9999.0}))
    budget = write_json(tmp_path / "budget.json", {"p95_latency_ms": 100})

    assert cpb.main(["--report", str(path), "--budget-file", str(budget)]) == 1
    assert cpb.main(["--report", str(path), "--budget-file", str(budget), "--dry-run"]) == 0

    out = capsys.readouterr().out
    assert "OVER" in out
    assert "[dry-run]" in out


def test_default_budget_uses_the_readme_tier0_gate(tmp_path):
    path = write_json(tmp_path / "r.json", report(tier0={"p95_latency_ms": 1499.0}))

    assert cpb.main(["--report", str(path)]) == 0
