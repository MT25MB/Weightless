"""Offline tests for the run comparator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import compare_runs as cr


def snapshot(*rows: dict, collection: str = "tiers") -> dict:
    return {"status": "synced", collection: list(rows)}


def tier(name: str, measured: bool = True, **metrics) -> dict:
    return {"tier": name, "measured": measured, **metrics}


def test_a_non_list_collection_is_refused_instead_of_ignored():
    with pytest.raises(TypeError, match="candidates must be a list"):
        cr.rows_by_key({"candidates": {"q4_k_m": {"total": 5}}})


def test_main_reports_a_malformed_snapshot_cleanly(tmp_path, capsys):
    base = tmp_path / "base.json"
    base.write_text(
        json.dumps({"tiers": [{"tier": "t", "measured": True, "p95_latency_ms": 1.0}]}),
        encoding="utf-8",
    )
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"candidates": {"q4_k_m": {}}}), encoding="utf-8")

    code = cr.main(["--base", str(base), "--candidate", str(bad)])

    assert code == 1
    assert "candidates must be a list" in capsys.readouterr().err


def test_measured_rows_report_numeric_deltas():
    base = snapshot(tier("tier0_local_rig", p95_latency_ms=100.0, tokens_per_second=10.0))
    candidate = snapshot(tier("tier0_local_rig", p95_latency_ms=80.0, tokens_per_second=12.5))

    entry = cr.compare(base, candidate)[0]

    assert entry["status"] == "measured"
    assert entry["cells"]["p95_latency_ms"]["delta"] == -20.0
    assert entry["cells"]["tokens_per_second"]["delta"] == 2.5
    assert entry["regression"] is False


def test_improvement_is_not_a_regression():
    base = snapshot(tier("t", verifier_pass_rate=0.5, p95_latency_ms=100.0, peak_rss_bytes=200))
    candidate = snapshot(tier("t", verifier_pass_rate=0.8, p95_latency_ms=90.0, peak_rss_bytes=150))

    entry = cr.compare(base, candidate)[0]

    assert entry["cells"]["verifier_pass_rate"]["delta"] == 0.3
    assert entry["cells"]["peak_rss_bytes"]["delta"] == -50
    assert entry["regression"] is False


def test_regression_flags_a_worse_pass_rate_latency_and_ram():
    base = snapshot(tier("t", verifier_pass_rate=0.84, p50_latency_ms=40.0, p95_latency_ms=100.0, peak_rss_bytes=200))
    candidate = snapshot(tier("t", verifier_pass_rate=0.5, p50_latency_ms=55.0, p95_latency_ms=130.0, peak_rss_bytes=260))

    entry = cr.compare(base, candidate)[0]

    assert entry["cells"]["p50_latency_ms"]["delta"] == 15.0
    assert entry["regression"] is True


def test_a_row_missing_from_candidate_is_regression_missing():
    base = snapshot(tier("tier0_local_rig", p95_latency_ms=100.0))
    candidate = snapshot(tier("tier1_constrained_cpu", p95_latency_ms=5.0))

    entries = {entry["key"]: entry for entry in cr.compare(base, candidate)}

    assert entries["tier0_local_rig"]["status"] == "regression_missing"
    assert entries["tier0_local_rig"]["regression"] is True
    assert entries["tier1_constrained_cpu"]["status"] == "newly_measured"


def test_newly_measured_keeps_the_base_side_missing_not_zero():
    base = snapshot(tier("t", measured=False))
    candidate = snapshot(tier("t", verifier_pass_rate=0.84))

    entry = cr.compare(base, candidate)[0]

    assert entry["status"] == "newly_measured"
    cell = entry["cells"]["verifier_pass_rate"]
    assert cell["base"] is None
    assert cell["candidate"] == 0.84
    assert cell["delta"] is None


def test_regression_missing_keeps_the_candidate_side_missing():
    base = snapshot(tier("t", verifier_pass_rate=0.84))
    candidate = snapshot(tier("t", measured=False))

    entry = cr.compare(base, candidate)[0]

    assert entry["status"] == "regression_missing"
    assert entry["regression"] is True
    cell = entry["cells"]["verifier_pass_rate"]
    assert cell["base"] == 0.84
    assert cell["candidate"] is None
    assert cell["delta"] is None


def test_both_sides_unmeasured_stays_pending():
    base = snapshot(tier("tier2_extreme_edge", measured=False))
    candidate = snapshot(tier("tier2_extreme_edge", measured=False))

    entry = cr.compare(base, candidate)[0]

    assert entry["status"] == "still_pending"
    assert entry["regression"] is False
    assert all(cell["status"] == "still_pending" for cell in entry["cells"].values())


def test_a_metric_missing_on_one_side_is_pending_in_that_cell_only():
    base = snapshot(tier("t", p95_latency_ms=10.0))
    candidate = snapshot(tier("t", p95_latency_ms=5.0, tokens_per_second=3.0))

    entry = cr.compare(base, candidate)[0]

    assert entry["status"] == "measured"
    assert entry["cells"]["p95_latency_ms"]["delta"] == -5.0
    cell = entry["cells"]["tokens_per_second"]
    assert cell["status"] == "newly_measured"
    assert cell["base"] is None
    assert cell["delta"] is None


def test_rows_are_keyed_by_tier_task_and_quant():
    base = snapshot(
        {"tier": "tier0", "task_type": "shell", "quant": "q4_k_m", "measured": True, "p95_latency_ms": 10.0}
    )
    candidate = snapshot(
        {"tier": "tier0", "task_type": "shell", "quant": "q8_0", "measured": True, "p95_latency_ms": 12.0}
    )

    entries = {entry["key"]: entry for entry in cr.compare(base, candidate)}

    assert set(entries) == {"tier0|shell|q4_k_m", "tier0|shell|q8_0"}
    assert entries["tier0|shell|q4_k_m"]["status"] == "regression_missing"
    assert entries["tier0|shell|q8_0"]["status"] == "newly_measured"


def test_candidates_are_compared_by_name_too():
    base = snapshot(
        {"name": "student-q4", "quant": "q4_k_m", "measured": True, "verifier_pass_rate": 0.0},
        collection="candidates",
    )
    candidate = snapshot(
        {"name": "student-q4", "quant": "q4_k_m", "measured": True, "verifier_pass_rate": 0.5},
        collection="candidates",
    )

    entry = cr.compare(base, candidate)[0]

    assert entry["name"] == "student-q4"
    assert entry["cells"]["verifier_pass_rate"]["delta"] == 0.5


def test_markdown_keeps_pending_labels_and_deltas(tmp_path):
    base = tmp_path / "base.json"
    candidate = tmp_path / "cand.json"
    base.write_text(
        json.dumps({"tiers": [tier("a", p95_latency_ms=10.0), tier("b", measured=False)]}),
        encoding="utf-8",
    )
    candidate.write_text(json.dumps({"tiers": [tier("a", p95_latency_ms=8.0)]}), encoding="utf-8")

    out = tmp_path / "diff.md"
    assert cr.main(["--base", str(base), "--candidate", str(candidate), "--output-md", str(out)]) == 0

    text = out.read_text(encoding="utf-8")
    assert "-2.000" in text
    assert "pending/unmeasured" in text
    assert "| b |" in text
    assert "still_pending" in text


def test_json_output_and_fail_on_regression(tmp_path, capsys):
    base = tmp_path / "base.json"
    candidate = tmp_path / "cand.json"
    base.write_text(json.dumps({"tiers": [tier("t", verifier_pass_rate=0.84)]}), encoding="utf-8")
    candidate.write_text(json.dumps({"tiers": [tier("t", measured=False)]}), encoding="utf-8")

    code = cr.main(["--base", str(base), "--candidate", str(candidate), "--json", "--fail-on-regression"])

    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["regressions"] == 1
    assert payload["entries"][0]["status"] == "regression_missing"
    assert payload["entries"][0]["cells"]["verifier_pass_rate"]["candidate"] is None


def test_fail_on_regression_exits_zero_without_regressions(tmp_path, capsys):
    base = tmp_path / "base.json"
    candidate = tmp_path / "cand.json"
    base.write_text(json.dumps({"tiers": [tier("t", p95_latency_ms=100.0)]}), encoding="utf-8")
    candidate.write_text(json.dumps({"tiers": [tier("t", p95_latency_ms=90.0)]}), encoding="utf-8")

    assert cr.main(["--base", str(base), "--candidate", str(candidate), "--fail-on-regression"]) == 0
    capsys.readouterr()


def test_a_js_snapshot_is_loaded(tmp_path):
    js = tmp_path / "benchmarks.js"
    js.write_text(
        "/* Generated. Do not edit. */\n"
        'window.weightlessResults = {"tiers": [{"tier": "t", "measured": true, "p95_latency_ms": 5.0}]};\n',
        encoding="utf-8",
    )

    payload = cr.load_snapshot(js)

    assert payload["tiers"][0]["tier"] == "t"


def test_a_js_snapshot_without_an_assignment_is_a_clean_error(tmp_path, capsys):
    js = tmp_path / "benchmarks.js"
    js.write_text("// nothing here\n", encoding="utf-8")
    good = tmp_path / "good.json"
    good.write_text("{}", encoding="utf-8")

    assert cr.main(["--base", str(js), "--candidate", str(good)]) == 1
    assert "no JSON object assignment found" in capsys.readouterr().err


def test_a_non_object_snapshot_is_a_clean_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]", encoding="utf-8")
    good = tmp_path / "good.json"
    good.write_text("{}", encoding="utf-8")

    assert cr.main(["--base", str(bad), "--candidate", str(good)]) == 1
    assert "expected a JSON object" in capsys.readouterr().err


def test_failure_bucket_deltas_for_all_four_buckets():
    base = snapshot(
        tier("t", failure_buckets={"wrapper_leak": 2, "policy_violation": 1})
    )
    candidate = snapshot(
        tier("t", failure_buckets={"wrapper_leak": 1, "schema_syntax_error": 3})
    )

    buckets = cr.compare(base, candidate)[0]["buckets"]

    assert set(buckets) == set(cr.BUCKETS)
    assert buckets["wrapper_leak"]["delta"] == -1
    # A measured row that omits a bucket counted zero failures of that kind.
    assert buckets["policy_violation"] == {"base": 1, "candidate": 0, "delta": -1}
    assert buckets["schema_syntax_error"] == {"base": 0, "candidate": 3, "delta": 3}
    assert buckets["semantic_miss"] == {"base": 0, "candidate": 0, "delta": 0}


def test_unmeasured_buckets_are_never_coerced_to_zero():
    base = snapshot(tier("t", measured=False))
    candidate = snapshot(tier("t", measured=False))

    buckets = cr.compare(base, candidate)[0]["buckets"]

    for value in buckets.values():
        assert value == {"base": None, "candidate": None, "delta": None}


def test_markdown_reports_bucket_transitions_without_zero_filling():
    base = snapshot(tier("t", failure_buckets={"wrapper_leak": 1}))
    candidate = snapshot(tier("t", failure_buckets={"schema_syntax_error": 2}))

    text = cr.render_markdown(cr.compare(base, candidate), "base", "cand")

    assert "wrapper_leak 1 -> 0" in text
    assert "schema_syntax_error 0 -> 2" in text


def test_paired_quants_are_diffed_independently():
    base = snapshot(
        {"name": "student", "quant": "q4_k_m", "measured": True, "p95_latency_ms": 100.0},
        {"name": "student", "quant": "q8_0", "measured": True, "p95_latency_ms": 80.0},
        collection="candidates",
    )
    candidate = snapshot(
        {"name": "student", "quant": "q4_k_m", "measured": True, "p95_latency_ms": 90.0},
        {"name": "student", "quant": "q8_0", "measured": True, "p95_latency_ms": 60.0},
        collection="candidates",
    )

    entries = {entry["key"]: entry for entry in cr.compare(base, candidate)}

    assert entries["student|q4_k_m"]["cells"]["p95_latency_ms"]["delta"] == -10.0
    assert entries["student|q8_0"]["cells"]["p95_latency_ms"]["delta"] == -20.0


def test_status_transitions_cover_every_state():
    base = snapshot(
        tier("kept", p95_latency_ms=10.0),
        tier("lost", p95_latency_ms=10.0),
        tier("sleeping", measured=False),
    )
    candidate = snapshot(
        tier("kept", p95_latency_ms=8.0),
        tier("gained", p95_latency_ms=5.0),
        tier("sleeping", measured=False),
    )

    transitions = cr.summarize_transitions(cr.compare(base, candidate))

    assert transitions["pending/unmeasured -> measured"] == ["gained"]
    assert transitions["measured -> pending/unmeasured"] == ["lost"]
    assert transitions["unchanged_pending"] == ["sleeping"]
    assert transitions["unchanged_measured"] == ["kept"]


def test_json_output_is_deterministic(tmp_path, capsys):
    base = tmp_path / "base.json"
    candidate = tmp_path / "cand.json"
    base.write_text(json.dumps({"tiers": [tier("t", p95_latency_ms=10.0)]}), encoding="utf-8")
    candidate.write_text(json.dumps({"tiers": [tier("t", p95_latency_ms=8.0)]}), encoding="utf-8")

    assert cr.main(["--base", str(base), "--candidate", str(candidate), "--json"]) == 0
    first = capsys.readouterr().out
    assert cr.main(["--base", str(base), "--candidate", str(candidate), "--json"]) == 0
    second = capsys.readouterr().out

    assert first == second
    payload = json.loads(first)
    assert payload["status_transitions"]["unchanged_measured"] == ["t"]


def write_pair(tmp_path, base_row: dict, candidate_row: dict):
    base = tmp_path / "base.json"
    candidate = tmp_path / "cand.json"
    base.write_text(json.dumps({"tiers": [base_row]}), encoding="utf-8")
    candidate.write_text(json.dumps({"tiers": [candidate_row]}), encoding="utf-8")
    return base, candidate


def test_fail_on_regression_exits_one_for_a_slower_row(tmp_path, capsys):
    base, candidate = write_pair(
        tmp_path, tier("t", p95_latency_ms=100.0), tier("t", p95_latency_ms=120.0)
    )

    code = cr.main(["--base", str(base), "--candidate", str(candidate), "--fail-on-regression"])

    assert code == 1
    capsys.readouterr()


def test_zero_tolerance_wrapper_leak_breach_is_reported(tmp_path, capsys):
    base, candidate = write_pair(
        tmp_path,
        tier("t", failure_buckets={"wrapper_leak": 0}),
        tier("t", failure_buckets={"wrapper_leak": 1}),
    )

    code = cr.main(
        ["--base", str(base), "--candidate", str(candidate), "--max-wrapper-leak-delta", "0"]
    )

    assert code == 1
    assert "wrapper_leak delta +1 exceeds max +0" in capsys.readouterr().err


def test_zero_tolerance_policy_violation_passes_when_it_drops(tmp_path, capsys):
    base, candidate = write_pair(
        tmp_path,
        tier("t", failure_buckets={"policy_violation": 2}),
        tier("t", failure_buckets={"policy_violation": 1}),
    )

    code = cr.main(
        ["--base", str(base), "--candidate", str(candidate), "--max-policy-violation-delta", "0"]
    )

    assert code == 0
    capsys.readouterr()


def test_schema_threshold_allows_up_to_the_limit(tmp_path, capsys):
    base, candidate = write_pair(
        tmp_path,
        tier("t", failure_buckets={"schema_syntax_error": 1}),
        tier("t", failure_buckets={"schema_syntax_error": 3}),
    )

    assert (
        cr.main(["--base", str(base), "--candidate", str(candidate),
                 "--max-schema-syntax-error-delta", "2"])
        == 0
    )
    assert (
        cr.main(["--base", str(base), "--candidate", str(candidate),
                 "--max-schema-syntax-error-delta", "1"])
        == 1
    )
    assert "schema_syntax_error delta +2 exceeds max +1" in capsys.readouterr().err


def test_semantic_miss_threshold_is_evaluated(tmp_path, capsys):
    base, candidate = write_pair(
        tmp_path,
        tier("t", failure_buckets={"semantic_miss": 1}),
        tier("t", failure_buckets={"semantic_miss": 2}),
    )

    assert cr.main(["--base", str(base), "--candidate", str(candidate)]) == 0
    assert (
        cr.main(["--base", str(base), "--candidate", str(candidate),
                 "--max-semantic-miss-delta", "0"])
        == 1
    )
    capsys.readouterr()


def test_pending_rows_never_breach_a_bucket_threshold(tmp_path, capsys):
    base, candidate = write_pair(
        tmp_path, tier("t", measured=False), tier("t", measured=False)
    )

    code = cr.main(
        ["--base", str(base), "--candidate", str(candidate), "--max-wrapper-leak-delta", "0"]
    )

    assert code == 0
    capsys.readouterr()


def tree_digest(*paths) -> list[tuple[str, str]]:
    """Stable digest of every file (or its absence) under the given paths."""
    entries = []
    for path in paths:
        if path.is_file():
            entries.append((str(path), hashlib.sha256(path.read_bytes()).hexdigest()))
        elif path.is_dir():
            for item in sorted(path.rglob("*")):
                if item.is_file():
                    entries.append((str(item), hashlib.sha256(item.read_bytes()).hexdigest()))
        else:
            entries.append((str(path), "absent"))
    return entries


def test_the_ci_fixture_pair_passes_and_the_regressed_fixture_fails():
    repo = Path(__file__).resolve().parents[1]
    fixtures = repo / "tests" / "fixtures" / "compare"
    watched = [repo / "artifacts" / "benchmarks", repo / "docs" / "data" / "benchmarks.js"]
    before = tree_digest(*watched)
    thresholds = [
        "--fail-on-regression",
        "--max-wrapper-leak-delta", "0",
        "--max-schema-syntax-error-delta", "0",
        "--max-policy-violation-delta", "0",
        "--max-semantic-miss-delta", "0",
    ]

    baseline = cr.main(
        ["--base", str(fixtures / "base.json"),
         "--candidate", str(fixtures / "candidate.json"), *thresholds]
    )
    regressed = cr.main(
        ["--base", str(fixtures / "base.json"),
         "--candidate", str(fixtures / "regressed.json"), *thresholds]
    )

    assert baseline == 0
    assert regressed == 1
    assert tree_digest(*watched) == before
    entries = {
        entry["key"]: entry
        for entry in cr.compare(
            cr.load_snapshot(fixtures / "base.json"),
            cr.load_snapshot(fixtures / "candidate.json"),
        )
    }
    assert entries["tier0_local_rig|shell_pipeline|q4_k_m"]["cells"]["p95_latency_ms"]["delta"] == -20.0
    assert entries["tier0_local_rig|shell_pipeline|q8_0"]["cells"]["p95_latency_ms"]["delta"] == -10.0
    assert entries["tier2_extreme_edge"]["status"] == "still_pending"
