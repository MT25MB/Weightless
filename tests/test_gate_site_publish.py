"""Offline tests for the site publish gate."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts import gate_site_publish as gsp
from scripts.gate_storage_and_ledger import gitignore_problems

REPO_ROOT = Path(__file__).resolve().parents[1]


def write_js(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"window.x = {json.dumps(payload)};", encoding="utf-8")
    return path


def args_for(*extra: str):
    return gsp.build_parser().parse_args(list(extra))


def test_classify_tier_covers_every_state():
    assert gsp.classify_tier({"measured": True, "p95_latency_ms": 1.0}) == "measured"
    assert gsp.classify_tier({"p95_latency_ms": 1.0}) == "measured"
    assert gsp.classify_tier({"measured": False, "p95_latency_ms": 1.0}) == "unmeasured_with_metrics"
    assert gsp.classify_tier({"measured": False, "status": "pending"}) == "labelled"
    assert gsp.classify_tier({"measured": False}) == "labelled"
    assert gsp.classify_tier({"tier": "x"}) == "unlabelled"


def test_the_real_site_payload_accounts_for_every_tier():
    payload = gsp.load_js_payload(gsp.DEFAULT_SITE_DATA)

    result = gsp.tier_coverage(payload)

    assert payload is not None
    assert result["ok"] is True, result["problems"]
    assert set(result["tiers"]) == set(gsp.HARDWARE_TIERS)
    statuses = {name: value["status"] for name, value in result["tiers"].items()}
    # Every tier is accounted for: measured, or explicitly labelled pending
    # with no metrics (never absent, unlabelled, or unmeasured-with-metrics).
    assert set(statuses.values()) <= {"measured", "labelled"}
    assert statuses["tier0_local_rig"] == "measured"
    assert statuses["tier0_ryzen5900x_32gb_8gbvram"] == "measured"


def test_absent_tiers_are_labelled_not_invented():
    result = gsp.tier_coverage({"tiers": [{"tier": "tier0_local_rig", "measured": True, "p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_bytes": 1}], "candidates": []})

    assert result["ok"] is True
    assert result["tiers"]["tier1_constrained_cpu"] == {
        "status": "absent",
        "label": "unmeasured: tier1_constrained_cpu absent from the site payload",
    }


def test_unlabelled_and_unmeasured_with_metrics_are_problems():
    payload = {
        "tiers": [
            {"tier": "tier0_local_rig"},
            {"tier": "tier1_constrained_cpu", "measured": False, "p95_latency_ms": 5.0},
        ]
    }

    result = gsp.tier_coverage(payload)

    assert result["ok"] is False
    assert "tier0_local_rig: unlabelled" in result["problems"]
    assert "tier1_constrained_cpu: unmeasured_with_metrics" in result["problems"]


def test_no_payload_labels_every_tier():
    result = gsp.tier_coverage(None)

    assert result["ok"] is True
    assert result["label"] == "unmeasured: no site payload"
    assert all(value["status"] == "absent" for value in result["tiers"].values())


def test_task_ids_in_real_reports_are_known(local_reports):
    result = gsp.report_task_ids(gsp.DEFAULT_BENCHMARKS_DIR)

    assert result["ok"] is True, result["unknown"]
    assert result["reports"] > 0


def test_unknown_task_ids_are_flagged_and_missing_ones_labelled(tmp_path):
    (tmp_path / "report.json").write_text(
        json.dumps({"task_id": "mystery_v1", "per_example": [{"task_id": "cli_helper_v1"}]}),
        encoding="utf-8",
    )

    result = gsp.report_task_ids(tmp_path)

    assert result["ok"] is False
    assert result["unknown"] == ["report.json: mystery_v1"]
    assert result["counts"]["cli_helper_v1"] == 1
    labels = {item["row"] for item in result["labels"]}
    assert labels == {
        "task:identity",
        "task:json_formatter_v1",
        "task:regex_builder_v1",
        "task:sql_query_v1",
        "task:shell_pipeline_v1",
    }


def test_the_real_sync_site_check_passes():
    result = gsp.sqsr.site_stage(args_for("--mock"), lambda command, **kwargs: SimpleNamespace(returncode=0))

    assert result["ok"] is True
    assert result["rows"][0]["step"] == "check"


def test_a_failing_site_check_fails_the_gate():
    result = gsp.sqsr.site_stage(args_for("--mock"), lambda command, **kwargs: SimpleNamespace(returncode=1))

    assert result["ok"] is False


def test_quality_stage_records_the_exit():
    assert gsp.sqsr.quality_stage(lambda command, **kwargs: SimpleNamespace(returncode=0))["ok"] is True
    assert gsp.sqsr.quality_stage(lambda command, **kwargs: SimpleNamespace(returncode=1))["ok"] is False


def test_mock_run_writes_the_report(tmp_path):
    output = tmp_path / "out"

    code = gsp.main(["--mock", "--output-dir", str(output)])

    assert code == 0
    payload = json.loads((output / gsp.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["stages"]["tiers"]["ok"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gsp.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_gitignore_excludes_weights_and_caches():
    problems = gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8"))

    assert problems == []
