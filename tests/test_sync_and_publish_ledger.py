"""Offline tests for the ledger publish composition."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import sync_and_publish_ledger as spl
from scripts.gate_site_publish import HARDWARE_TIERS

REPO_ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra: str):
    return spl.build_parser().parse_args(list(extra))


def stub_runner(exit_code: int = 0):
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=exit_code)

    return runner, calls


def test_the_real_site_payload_accounts_for_every_tier():
    runner, _ = stub_runner(0)

    report = spl.build(args_for("--quants", "q4_k_m"), runner)

    tiers = report["stages"]["tiers"]
    assert tiers["ok"] is True, tiers["problems"]
    assert set(tiers["tiers"]) == set(HARDWARE_TIERS)
    statuses = {name: value["status"] for name, value in tiers["tiers"].items()}
    # Every tier is accounted for: measured, or explicitly labelled pending
    # with no metrics (never absent, unlabelled, or unmeasured-with-metrics).
    assert set(statuses.values()) <= {"measured", "labelled"}
    assert statuses["tier0_local_rig"] == "measured"


def test_mock_run_labels_tier_coverage():
    runner, _ = stub_runner(0)

    report = spl.build(args_for("--mock"), runner)

    tiers = report["stages"]["tiers"]
    assert tiers["label"].startswith("unmeasured:")
    assert set(tiers["tiers"]) == set(HARDWARE_TIERS)


def test_placeholders_of_the_real_payloads_are_honest():
    runner, _ = stub_runner(0)

    report = spl.build(args_for("--quants", "q8_0"), runner)

    assert report["stages"]["placeholders"]["ok"] is True


def test_manifest_lists_weights_as_excluded():
    runner, _ = stub_runner(0)

    report = spl.build(args_for("--mock"), runner)

    manifest = report["stages"]["manifest"]
    assert manifest["ok"] is True
    assert manifest["weights_hashed"] == 0
    assert manifest["excluded_weights"] >= 1


def test_mock_site_stage_only_checks():
    runner, calls = stub_runner(0)

    report = spl.build(args_for("--mock"), runner)

    site_rows = report["stages"]["site"]["rows"]
    assert [row["step"] for row in site_rows] == ["check"]
    assert calls and calls[0][-1] == "--check"


def test_pytest_is_not_nested_in_mock_mode():
    runner, _ = stub_runner(0)

    report = spl.build(args_for("--mock"), runner)

    assert report["stages"]["pytest"]["label"] == "unmeasured: pytest not nested in mock mode"


def test_quality_records_its_exit():
    runner, _ = stub_runner(1)

    report = spl.build(args_for("--mock"), runner)

    assert report["stages"]["quality"]["ok"] is False
    assert report["ok"] is False


def test_weights_are_skipped_in_mock():
    runner, _ = stub_runner(0)

    report = spl.build(args_for("--mock"), runner)

    assert report["stages"]["weights"]["skipped"] == "mock"


def test_mock_main_writes_the_report(tmp_path):
    output = tmp_path / "out"

    code = spl.main(["--mock", "--output-dir", str(output)])

    assert code == 0
    payload = json.loads((output / spl.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["stages"]) == {
        "paths", "tiers", "placeholders", "manifest", "site", "pytest", "quality", "weights"
    }


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = spl.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "--reports-dir" in out


def test_c_drive_model_dir_is_allowed_only_in_mock():
    runner, _ = stub_runner(0)
    strict = spl.build(args_for("--model-dir", r"C:\temp\models", "--output-dir", r"D:\x"), runner)
    lenient = spl.build(
        args_for("--mock", "--model-dir", r"C:\temp\models", "--output-dir", r"D:\x"), runner
    )

    assert strict["stages"]["paths"]["ok"] is False
    assert lenient["stages"]["paths"]["ok"] is True


def test_unknown_quant_is_rejected():
    with pytest.raises(SystemExit):
        spl.main(["--mock", "--quants", "q2_k"])
