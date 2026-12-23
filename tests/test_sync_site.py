"""Offline tests for syncing benchmark/eval reports into the site data."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts import sync_site as ss
from weightless.task_schema import load_targets_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def targets():
    return load_targets_config()


def test_site_paths_do_not_follow_the_working_directory(tmp_path, monkeypatch):
    """Repo reads resolve from the module location, never the cwd or a mirror."""
    monkeypatch.chdir(tmp_path)

    assert ss.SITE_DATA_DIR == REPO_ROOT / "docs" / "data"
    assert ss.verify_site_data() == []


def write_report(tmp_path: Path, name: str, payload: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_sample_data_has_no_invented_measurements(targets):
    data = ss.build_site_data(targets=targets)

    assert data["status"] == "sample"
    assert data["sources"] == []
    assert "pending" in data["note"].lower()
    assert len(data["tiers"]) == len(targets.tiers)
    assert all(tier["measured"] is False for tier in data["tiers"])
    assert all(tier["p95_latency_ms"] is None for tier in data["tiers"])
    assert [candidate["role"] for candidate in data["candidates"]] == [
        "baseline",
        "student",
        "quantized",
    ]
    assert all(
        candidate["verifier_pass_rate"] is None for candidate in data["candidates"]
    )


def test_benchmark_report_is_normalized(tmp_path, targets):
    path = write_report(
        tmp_path,
        "benchmark.json",
        {
            "model_path": "artifacts/student-q4",
            "all_tiers_pass": False,
            "system": {"cpu_logical_cores": 12, "runtime_backend": "cpu"},
            "tiers": [
                {
                    "tier": "tier1_constrained_cpu",
                    "p95_latency_ms": 12.5,
                    "tokens_per_second": 42.0,
                    "verifier_pass_rate": 0.75,
                    "exact_match_rate": 0.5,
                    "format_valid_rate": 1.0,
                    "safety_compliance_rate": 1.0,
                    "peak_rss_bytes": 1024,
                    "peak_rss_human": "1.0 KiB",
                    "artifact_bytes": 2048,
                    "artifact_human": "2.0 KiB",
                    "passed": False,
                    "budgets": {
                        "ram_gb": 2,
                        "max_p95_latency_ms": 4000,
                        "min_task_accuracy": 0.9,
                    },
                    "extra_field": "ignored",
                }
            ],
        },
    )

    data = ss.build_site_data(benchmark_path=path, targets=targets)

    assert data["status"] == "synced"
    assert data["sources"] == [str(path)]
    tier = data["tiers"][0]
    assert tier["tier"] == "tier1_constrained_cpu"
    assert tier["verifier_pass_rate"] == 0.75
    assert tier["measured"] is True
    assert "extra_field" not in tier
    assert data["system"] == {"cpu_logical_cores": 12, "runtime_backend": "cpu"}
    assert data["model_path"] == "artifacts/student-q4"


def test_mock_reports_stay_unmeasured(tmp_path, targets):
    benchmark = write_report(
        tmp_path,
        "benchmark-mock.json",
        {
            "mock": True,
            "model_path": "artifacts/mock",
            "tiers": [
                {
                    "tier": "tier1_constrained_cpu",
                    "p95_latency_ms": 0.1,
                    "verifier_pass_rate": 1.0,
                }
            ],
        },
    )
    evaluation = write_report(
        tmp_path,
        "eval-mock.json",
        {
            "mock": True,
            "candidates": [
                {"name": "student", "role": "student", "verifier_pass_rate": 1.0}
            ],
        },
    )

    data = ss.build_site_data(
        benchmark_path=benchmark, eval_path=evaluation, targets=targets
    )

    assert data["status"] == "mock"
    assert "not model measurements" in data["note"]
    assert all(tier["measured"] is False for tier in data["tiers"])
    assert all(candidate["measured"] is False for candidate in data["candidates"])
    assert all(item["measured"] is False for item in data["ingestion"])


def test_real_report_beside_a_mock_report_stays_synced(tmp_path, targets):
    write_report(tmp_path, "a-benchmark-mock.json", {"mock": True, "tiers": [{"tier": "mock"}]})
    write_report(
        tmp_path,
        "b-benchmark-real.json",
        {"tiers": [{"tier": "tier1_constrained_cpu", "p95_latency_ms": 9.0}]},
    )

    data = ss.build_site_data(report_dir=tmp_path, targets=targets)

    assert data["status"] == "synced"
    assert data["tiers"][0]["tier"] == "tier1_constrained_cpu"
    assert data["tiers"][0]["measured"] is True
    measured = {Path(item["path"]).name: item["measured"] for item in data["ingestion"]}
    assert measured["a-benchmark-mock.json"] is False
    assert measured["b-benchmark-real.json"] is True


def test_artifact_comparison_report_is_normalized(tmp_path, targets):
    path = write_report(
        tmp_path,
        "compare.json",
        {
            "all_artifacts_pass": True,
            "artifacts": [
                {
                    "name": "student-0.5B-q4_k_m",
                    "role": "quantized",
                    "artifact_bytes": 4096,
                    "p95_latency_ms": 3.0,
                    "verifier_pass_rate": 1.0,
                    "format_valid_rate": 1.0,
                    "safety_compliance_rate": 1.0,
                    "tiers_passed": 4,
                    "tiers_total": 4,
                }
            ],
        },
    )

    data = ss.build_site_data(benchmark_path=path, targets=targets)

    assert data["artifacts"][0]["role"] == "quantized"
    assert data["artifacts"][0]["measured"] is True
    # No tier rows in this report, so the clearly labelled placeholders stay.
    assert all(tier["measured"] is False for tier in data["tiers"])


def test_eval_candidate_report_is_normalized(tmp_path, targets):
    path = write_report(
        tmp_path,
        "eval.json",
        {
            "task_id": "cli_helper_v1",
            "test_rows": 2,
            "candidates": [
                {
                    "name": "student-0.5B-f16",
                    "role": "student",
                    "format_valid_rate": 1.0,
                    "verifier_pass_rate": 1.0,
                    "artifact_human": "512 MiB",
                }
            ],
        },
    )

    data = ss.build_site_data(eval_path=path, targets=targets)

    candidate = data["candidates"][0]
    assert candidate["name"] == "student-0.5B-f16"
    assert candidate["verifier_pass_rate"] == 1.0
    assert candidate["measured"] is True


def test_eval_result_report_maps_baseline_and_student(tmp_path, targets):
    path = write_report(
        tmp_path,
        "eval-single.json",
        {
            "task_id": "cli_helper_v1",
            "test_rows": 2,
            "baseline": {
                "model": "tiny",
                "total": 2,
                "verifier_pass": 1,
                "verifier_pass_rate": 0.5,
            },
            "student": {
                "model": "student",
                "total": 2,
                "verifier_pass": 2,
                "verifier_pass_rate": 1.0,
            },
        },
    )

    data = ss.build_site_data(eval_path=path, targets=targets)

    assert [candidate["name"] for candidate in data["candidates"]] == [
        "tiny",
        "student",
    ]
    assert [candidate["role"] for candidate in data["candidates"]] == [
        "baseline",
        "student",
    ]


def test_suite_candidate_report_keeps_tasks(tmp_path, targets):
    path = write_report(
        tmp_path,
        "suite.json",
        {
            "candidates": [
                {"name": "student", "role": "student", "verifier_pass_rate": 1.0}
            ],
            "tasks": [
                {
                    "task_id": "cli_helper_v1",
                    "candidates": [
                        {
                            "name": "student",
                            "role": "student",
                            "verifier_pass_rate": 1.0,
                        }
                    ],
                }
            ],
        },
    )

    data = ss.build_site_data(eval_path=path, targets=targets)

    assert data["tasks"][0]["task_id"] == "cli_helper_v1"
    assert data["tasks"][0]["candidates"][0]["name"] == "student"


def test_check_validates_a_committed_payload_without_sources(tmp_path, targets):
    report = write_report(
        tmp_path, "benchmark.json", {"tiers": [{"tier": "tier1", "p95_latency_ms": 9.0}]}
    )
    out = tmp_path / "site"
    ss.write_site_data(ss.build_site_data(benchmark_path=report, targets=targets), out)

    assert ss.main(["--check", "--out-dir", str(out)]) == 0

    (out / "benchmarks.js").write_text(
        "window.weightlessResults = {broken};", encoding="utf-8"
    )
    assert ss.main(["--check", "--out-dir", str(out)]) == 1


def test_write_site_data_outputs_json_and_js(tmp_path, targets):
    data = ss.build_site_data(targets=targets)

    json_path, js_path = ss.write_site_data(data, tmp_path)

    assert json.loads(json_path.read_text(encoding="utf-8")) == data
    script = js_path.read_text(encoding="utf-8")
    assert "window.weightlessResults =" in script
    assert "Do not edit by hand" in script


def test_render_js_escapes_javascript_line_separators():
    script = ss.render_js({"model_path": "a" + chr(0x2028) + "b" + chr(0x2029) + "c"})

    assert chr(0x2028) not in script
    assert chr(0x2029) not in script
    assert "\\u2028" in script and "\\u2029" in script


def test_candidate_entry_falls_back_to_the_model_field():
    entry = ss.candidate_entry({"model": "student-q4", "verifier_pass_rate": 1.0})

    assert entry["name"] == "student-q4"
    assert entry["measured"] is True


def test_check_detects_missing_and_stale_data(tmp_path, targets):
    data = ss.build_site_data(targets=targets)

    assert ss.data_is_current(data, tmp_path) is False
    ss.write_site_data(data, tmp_path)
    assert ss.data_is_current(data, tmp_path) is True
    assert ss.data_is_current({**data, "status": "synced"}, tmp_path) is False


def test_main_check_and_dry_run(tmp_path, capsys):
    assert ss.main(["--out-dir", str(tmp_path), "--check"]) == 1
    assert ss.main(["--out-dir", str(tmp_path), "--dry-run"]) == 0
    assert not (tmp_path / ss.JSON_NAME).exists()
    assert ss.main(["--out-dir", str(tmp_path)]) == 0
    assert ss.main(["--out-dir", str(tmp_path), "--check"]) == 0
    assert "up to date" in capsys.readouterr().out


def test_classify_report():
    assert ss.classify_report({"tiers": []}) == "benchmark"
    assert ss.classify_report({"artifacts": []}) == "benchmark"
    assert ss.classify_report({"candidates": []}) == "eval"
    assert ss.classify_report({"baseline": {}, "student": {}}) == "eval"
    assert ss.classify_report({"tasks": []}) == "eval"
    with pytest.raises(ValueError, match="unrecognized report"):
        ss.classify_report({"something": []})


def test_latest_report_is_ingested(tmp_path, targets):
    reports = tmp_path / "reports"
    reports.mkdir()
    older = write_report(reports, "old.json", {"tiers": [{"tier": "old-tier"}]})
    newest = write_report(
        reports,
        "eval.json",
        {
            "candidates": [
                {"name": "student", "role": "student", "verifier_pass_rate": 1.0}
            ]
        },
    )
    os.utime(older, (1, 1))

    latest = ss.latest_report(reports)
    data = ss.build_site_data(targets=targets, latest_path=latest)

    assert latest == newest
    assert data["candidates"][0]["name"] == "student"
    assert data["candidates"][0]["measured"] is True


def test_latest_report_empty_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no JSON reports"):
        ss.latest_report(tmp_path)


def test_main_latest_requires_reports(tmp_path):
    with pytest.raises(SystemExit):
        ss.main(
            [
                "--latest",
                "--reports-dir", str(tmp_path / "missing"),
                "--out-dir", str(tmp_path / "out"),
            ]
        )


def test_latest_smoke_summary_keeps_measured_flags(tmp_path, targets):
    path = write_report(
        tmp_path,
        "site-summary.json",
        {
            "kind": "pipeline-smoke",
            "status": "smoke",
            "tiers": [
                {"tier": "mock-tier", "verifier_pass_rate": 1.0, "measured": False}
            ],
        },
    )
    assert (
        ss.classify_report(json.loads(path.read_text(encoding="utf-8"))) == "summary"
    )

    data = ss.build_site_data(targets=targets, latest_path=path)

    assert data["status"] == "smoke"
    assert data["tiers"][0]["tier"] == "mock-tier"
    assert data["tiers"][0]["measured"] is False


def test_gguf_sizes_survive_the_site_sync(tmp_path, targets):
    path = write_report(
        tmp_path,
        "benchmark.json",
        {
            "artifacts": [
                {
                    "name": "student-q4_k_m",
                    "role": "quantized",
                    "artifact_bytes": 1024,
                    "artifact_human": "1.0 KiB",
                    "gguf_files": [
                        {"quant": "q4_k_m", "bytes": 1024, "human": "1.0 KiB"}
                    ],
                    "gguf_total_bytes": 1024,
                    "task_type": "shell",
                }
            ]
        },
    )

    data = ss.build_site_data(benchmark_path=path, targets=targets)

    artifact = data["artifacts"][0]
    assert artifact["measured"] is True
    assert artifact["gguf_files"][0]["quant"] == "q4_k_m"
    assert artifact["gguf_total_bytes"] == 1024
    assert artifact["task_type"] == "shell"


def test_from_dir_merges_reports_and_keeps_measured_labels(tmp_path, targets):
    reports = tmp_path / "reports"
    reports.mkdir()
    write_report(
        reports,
        "smoke.json",
        {
            "kind": "pipeline-smoke",
            "status": "smoke",
            "tiers": [
                {"tier": "mock-tier", "verifier_pass_rate": 1.0, "measured": False}
            ],
        },
    )
    write_report(
        reports,
        "benchmark.json",
        {
            "generated_at": "2026-12-06T00:00:00Z",
            "tiers": [{"tier": "tier1_constrained_cpu", "p95_latency_ms": 12.5}],
        },
    )
    write_report(
        reports,
        "eval.json",
        {
            "candidates": [
                {
                    "name": "student-q8_0",
                    "role": "quantized",
                    "verifier_pass_rate": 0.9,
                }
            ]
        },
    )

    data = ss.build_site_data(targets=targets, report_dir=reports)

    assert data["status"] == "synced"
    assert data["tiers"][0]["tier"] == "tier1_constrained_cpu"
    assert data["tiers"][0]["measured"] is True
    assert data["candidates"][0]["name"] == "student-q8_0"
    assert data["candidates"][0]["measured"] is True
    kinds = [item["kind"] for item in data["ingestion"]]
    assert set(kinds) == {"summary", "benchmark", "eval"}
    assert all(
        item["measured"] for item in data["ingestion"] if item["kind"] != "summary"
    )


def test_from_dir_summary_only_is_smoke(tmp_path, targets):
    reports = tmp_path / "reports"
    reports.mkdir()
    write_report(
        reports,
        "smoke.json",
        {
            "kind": "pipeline-smoke",
            "status": "smoke",
            "tiers": [
                {"tier": "mock-tier", "verifier_pass_rate": 1.0, "measured": False}
            ],
        },
    )

    data = ss.build_site_data(targets=targets, report_dir=reports)

    assert data["status"] == "smoke"
    assert data["tiers"][0]["measured"] is False


def test_from_dir_skips_invalid_json(tmp_path, targets):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "broken.json").write_text("not json", encoding="utf-8")
    write_report(reports, "benchmark.json", {"tiers": [{"tier": "t"}]})

    data = ss.build_site_data(targets=targets, report_dir=reports)

    assert data["status"] == "synced"
    assert [item["path"] for item in data["ingestion"]] == [
        str(reports / "benchmark.json")
    ]


def test_gitignore_keeps_site_data_but_not_weights():
    ignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "data/" in ignore
    assert "!docs/data/" in ignore
    assert (REPO_ROOT / "docs" / "data" / "benchmarks.json").is_file()


def test_verify_site_data_checks_references_and_parse(tmp_path, targets):
    site = tmp_path / "docs"
    site.mkdir()
    (site / "index.html").write_text(
        '<script src="data/benchmarks.js"></script>', encoding="utf-8"
    )
    out = site / "data"
    ss.write_site_data(ss.build_site_data(targets=targets), out)

    assert ss.verify_site_data(out) == []

    (site / "index.html").write_text("<p>no scripts</p>", encoding="utf-8")
    assert any("does not reference" in item for item in ss.verify_site_data(out))

    (out / ss.JSON_NAME).write_text("not json", encoding="utf-8")
    assert any("not valid JSON" in item for item in ss.verify_site_data(out))


def test_main_verifies_written_payload(tmp_path):
    site = tmp_path / "docs"
    site.mkdir()
    (site / "index.html").write_text(
        '<script src="data/benchmarks.js"></script>', encoding="utf-8"
    )
    out = site / "data"

    assert ss.main(["--out-dir", str(out)]) == 0
    assert (out / ss.JSON_NAME).is_file()


def test_pipeline_summary_merges_as_smoke(tmp_path, targets):
    path = write_report(
        tmp_path,
        "site_summary.json",
        {
            "status": "smoke",
            "measured": False,
            "tiers": [
                {
                    "tier": "tier1_constrained_cpu",
                    "verifier_pass_rate": 1.0,
                    "mock": True,
                }
            ],
            "candidates": [
                {"name": "student", "role": "student", "verifier_pass_rate": 1.0}
            ],
        },
    )

    data = ss.build_site_data(summary_path=path, targets=targets)

    assert data["status"] == "smoke"
    assert "not model measurements" in data["note"]
    assert data["tiers"][0]["tier"] == "tier1_constrained_cpu"
    assert data["tiers"][0]["measured"] is False
    assert data["candidates"][0]["measured"] is False


def test_real_report_overrides_the_smoke_summary(tmp_path, targets):
    summary = write_report(
        tmp_path,
        "site_summary.json",
        {
            "status": "smoke",
            "tiers": [{"tier": "smoke-tier", "p95_latency_ms": 1.0}],
        },
    )
    benchmark = write_report(
        tmp_path,
        "benchmark.json",
        {"tiers": [{"tier": "real-tier", "p95_latency_ms": 99.0}]},
    )

    data = ss.build_site_data(
        benchmark_path=benchmark, summary_path=summary, targets=targets
    )

    assert data["status"] == "synced"
    assert data["tiers"][0]["tier"] == "real-tier"
    assert data["tiers"][0]["p95_latency_ms"] == 99.0


def test_check_detects_drift_against_report_sources(tmp_path):
    reports = tmp_path / "benchmarks"
    reports.mkdir()
    report = write_report(
        reports,
        "benchmark.json",
        {
            "mock": False,
            "model_path": "student-q4_k_m.gguf",
            "tiers": [{"tier": "tier0_local_rig", "p95_latency_ms": 9.0}],
        },
    )
    out = tmp_path / "site"
    assert ss.main(["--from-dir", str(reports), "--out-dir", str(out)]) == 0
    assert ss.main(["--check", "--from-dir", str(reports), "--out-dir", str(out)]) == 0

    payload = json.loads(report.read_text(encoding="utf-8"))
    payload["tiers"][0]["p95_latency_ms"] = 12.0
    report.write_text(json.dumps(payload), encoding="utf-8")

    assert ss.main(["--check", "--from-dir", str(reports), "--out-dir", str(out)]) == 1


def test_an_invalid_report_file_reports_an_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")

    code = ss.main(["--benchmark", str(bad), "--out-dir", str(tmp_path / "site")])

    captured = capsys.readouterr()
    assert code == 1
    assert "invalid JSON" in captured.err
    assert "Traceback" not in captured.err


def test_an_unrecognized_latest_report_names_the_file(tmp_path, capsys):
    reports = tmp_path / "benchmarks"
    reports.mkdir()
    (reports / "profile.json").write_text(
        json.dumps({"results": []}), encoding="utf-8"
    )

    code = ss.main(
        ["--latest", "--reports-dir", str(reports), "--out-dir", str(tmp_path / "site")]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "profile.json" in captured.err
    assert "unrecognized report" in captured.err
    assert "Traceback" not in captured.err


def test_verify_site_data_flags_numbers_on_unmeasured_rows(tmp_path):
    out = tmp_path / "site"
    ss.write_site_data(
        {
            "status": "synced",
            "tiers": [{"tier": "t", "measured": False, "p95_latency_ms": 5.0}],
        },
        out,
    )

    problems = ss.verify_site_data(out)

    assert any("p95_latency_ms" in problem for problem in problems)


def test_check_rejects_a_dishonest_committed_payload(tmp_path):
    out = tmp_path / "site"
    ss.write_site_data(
        {
            "status": "synced",
            "tiers": [{"tier": "t", "measured": False, "p95_latency_ms": 5.0}],
        },
        out,
    )

    assert ss.main(["--check", "--out-dir", str(out)]) == 1


def test_check_accepts_an_honest_committed_payload(tmp_path):
    out = tmp_path / "site"
    ss.write_site_data(
        {
            "status": "synced",
            "tiers": [{"tier": "t", "measured": False, "p95_latency_ms": None}],
        },
        out,
    )

    assert ss.main(["--check", "--out-dir", str(out)]) == 0


def test_check_fails_on_an_invalid_committed_payload(tmp_path, capsys):
    out = tmp_path / "site"
    out.mkdir()
    (out / "benchmarks.json").write_text("{broken", encoding="utf-8")

    code = ss.main(["--check", "--out-dir", str(out)])

    assert code == 1
    assert "stale" in capsys.readouterr().err


def test_the_payload_and_script_are_deterministic(targets):
    first = ss.build_site_data(targets=targets)
    second = ss.build_site_data(targets=targets)

    assert first == second
    assert ss.render_js(first) == ss.render_js(second)


def test_an_explicitly_unmeasured_tier_stays_unmeasured(tmp_path, targets):
    path = write_report(
        tmp_path,
        "benchmark.json",
        {
            "mock": False,
            "tiers": [
                {"tier": "measured_one", "p95_latency_ms": 5.0, "measured": True},
                {"tier": "pending_one", "p95_latency_ms": None, "measured": False},
            ],
        },
    )

    data = ss.build_site_data(benchmark_path=path, targets=targets)

    by_name = {row["tier"]: row for row in data["tiers"]}
    assert by_name["measured_one"]["measured"] is True
    assert by_name["pending_one"]["measured"] is False
    assert by_name["pending_one"]["p95_latency_ms"] is None


def test_an_explicitly_unmeasured_candidate_stays_unmeasured(tmp_path, targets):
    path = write_report(
        tmp_path,
        "eval.json",
        {
            "mock": False,
            "candidates": [
                {"name": "measured-student", "verifier_pass_rate": 1.0},
                {"name": "pending-student", "measured": False},
            ],
        },
    )

    data = ss.build_site_data(eval_path=path, targets=targets)

    by_name = {row["name"]: row for row in data["candidates"]}
    assert by_name["measured-student"]["measured"] is True
    assert by_name["pending-student"]["measured"] is False
    assert by_name["pending-student"]["verifier_pass_rate"] is None


def test_row_measured_truth_table():
    assert ss.row_measured(False, {}) is False
    assert ss.row_measured(False, {"measured": True}) is False
    assert ss.row_measured(True, {}) is True
    assert ss.row_measured(True, {"measured": False}) is False
    assert ss.row_measured(True, {"measured": True}) is True


def test_non_object_report_rows_are_skipped():
    normalized = ss.normalize_benchmark(
        {"mock": False, "tiers": ["junk", 3], "artifacts": [None], "system": "x"}
    )

    assert normalized["tiers"] == []
    assert normalized["artifacts"] == []
    assert normalized["system"] is None


def test_data_is_current_is_false_for_a_corrupt_file(tmp_path, targets):
    data = ss.build_site_data(targets=targets)
    ss.write_site_data(data, tmp_path)
    (tmp_path / ss.JSON_NAME).write_text("{not json", encoding="utf-8")

    assert ss.data_is_current(data, tmp_path) is False


def test_render_js_round_trips_the_payload(targets):
    data = ss.build_site_data(targets=targets)
    text = ss.render_js(data)

    assert text.startswith("/* Generated by scripts/sync_site.py")
    assert json.loads(text[text.index("{") : text.rindex("}") + 1]) == data


def test_a_deeply_nested_report_is_a_clean_error(tmp_path):
    path = tmp_path / "deep.json"
    path.write_text("[" * 100000 + "]" * 100000, encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON"):
        ss.load_json(path)


def test_verify_site_data_flags_a_js_payload_that_differs(tmp_path):
    out = tmp_path / "site"
    ss.write_site_data({"status": "synced", "tiers": []}, out)
    (out / ss.JS_NAME).write_text(
        ss.render_js({"status": "synced", "tiers": [{"tier": "t"}]}), encoding="utf-8"
    )

    problems = ss.verify_site_data(out)

    assert any("does not match" in problem for problem in problems)


def test_a_partial_benchmark_report_keeps_pending_tier_placeholders(tmp_path, targets):
    path = write_report(
        tmp_path,
        "benchmark.json",
        {
            "model_path": "artifacts/student-q4",
            "all_tiers_pass": False,
            "tiers": [
                {
                    "tier": "tier0_local_rig",
                    "p95_latency_ms": 12.5,
                    "tokens_per_second": 42.0,
                    "verifier_pass_rate": 0.75,
                    "exact_match_rate": 0.5,
                    "format_valid_rate": 1.0,
                    "safety_compliance_rate": 1.0,
                    "peak_rss_bytes": 1024,
                    "artifact_bytes": 2048,
                    "passed": False,
                }
            ],
        },
    )

    data = ss.build_site_data(benchmark_path=path, targets=targets)

    assert data["tiers"][0]["tier"] == "tier0_local_rig"
    pending = {row["tier"] for row in data["tiers"] if not row["measured"]}
    assert pending == {
        "tier0_ryzen5900x_32gb_8gbvram",
        "tier1_constrained_cpu",
        "tier2_extreme_edge",
    }
