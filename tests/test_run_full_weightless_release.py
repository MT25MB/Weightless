"""Offline tests for the full Weightless release runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_full_weightless_release as rfr

REPO_ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra: str):
    return rfr.build_parser().parse_args(list(extra))


def stub_runner(exit_code: int = 0):
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=exit_code)

    return runner, calls


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path, capsys):
    code = rfr.main(["--dry-run", "--work-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "distill: cli_helper" in out
    assert "bench: 4 tiers x 2 variants" in out


def test_golden_evaluation_passes_on_the_real_fixtures(tmp_path):
    result = rfr.eval_stage(list(rfr.TASKS), tmp_path / "none")

    assert result["golden"]["rows"] == 18
    assert result["golden"]["fixture_errors"] == 0
    assert result["golden"]["regressions"] == 0
    assert result["parity"] == {"ok": True, "label": "unmeasured: no parity report found"}
    assert result["ok"] is True


def test_a_parity_report_is_audited(tmp_path):
    write_json(
        tmp_path / "compare.json",
        {
            "parity_reference": "q8_0",
            "candidates": [{"name": "q8_0"}, {"name": "q4_k_m"}],
            "parity": [
                {"name": "q4_k_m", "total": 6, "agreement": 5, "verifier_regressions": 1,
                 "agreement_rate": 0.833, "verifier_regression_rate": 0.167},
            ],
        },
    )

    result = rfr.eval_stage(["cli_helper"], tmp_path)

    assert result["parity"]["ok"] is True
    assert result["ok"] is True


def test_a_bad_parity_report_fails_eval(tmp_path):
    write_json(
        tmp_path / "compare.json",
        {
            "parity_reference": "q8_0",
            "candidates": [{"name": "q8_0"}, {"name": "q4_k_m"}],
            "parity": [
                {"name": "q4_k_m", "total": 6, "agreement": 99, "agreement_rate": 1.0},
            ],
        },
    )

    result = rfr.eval_stage(["cli_helper"], tmp_path)

    assert result["parity"]["ok"] is False
    assert result["ok"] is False


def test_manifest_stage_lists_weights_as_excluded():
    result = rfr.manifest_stage(args_for("--mock"))

    assert result["ok"] is True
    assert result["weights_hashed"] == 0
    assert result["excluded_weights"] >= 1


def test_bench_matrix_marks_missing_cells_pending(tmp_path):
    report = rfr.build(args_for("--mock", "--count", "4", "--work-dir", str(tmp_path)), stub_runner(0)[0])

    matrix = report["stages"]["bench"]
    assert matrix["measured"] + matrix["pending"] == len(matrix["cells"])
    assert matrix["measured"] == 1  # only the mock fixture cell
    assert all(matrix["cells"][key]["label"].startswith("unmeasured:") for key in matrix["pending_cells"])


def test_heavy_stages_are_labelled_in_mock(tmp_path):
    report = rfr.build(args_for("--mock", "--count", "4", "--work-dir", str(tmp_path)), stub_runner(0)[0])

    assert report["stages"]["teacher"]["label"].startswith("unmeasured:")
    assert report["stages"]["profile"]["label"] == "unmeasured: profile not run in mock mode"
    assert report["stages"]["git"]["skipped"] == "mock"


def test_a_full_mock_release_completes(tmp_path):
    runner, _ = stub_runner(0)
    report = rfr.build(args_for("--mock", "--count", "4", "--work-dir", str(tmp_path)), runner)

    assert report["ok"] is True
    assert set(report["stages"]) >= {
        "paths", "teacher", "distill", "export", "eval", "bench", "profile",
        "manifest", "site", "quality", "honesty", "git",
    }
    assert all(value == "ok" for value in report["summary"].values())
    assert (tmp_path / "build" / "multitask" / "splits" / "train.jsonl").is_file()


def test_a_c_drive_work_dir_fails_outside_mock(tmp_path):
    args = args_for("--work-dir", r"C:\temp\release")
    args.tasks = ["cli_helper"]
    args.variants = ["q4_k_m"]

    report = rfr.build(args, stub_runner(0)[0])

    assert report["stages"]["paths"]["ok"] is False
    assert report["ok"] is False


def test_a_failing_downstream_stage_fails_the_release(tmp_path):
    runner, _ = stub_runner(1)
    report = rfr.build(args_for("--mock", "--count", "4", "--work-dir", str(tmp_path)), runner)

    assert report["stages"]["site"]["ok"] is False
    assert report["ok"] is False


def test_main_mock_writes_the_report(tmp_path):
    code = rfr.main(["--mock", "--count", "4", "--work-dir", str(tmp_path)])

    assert code == 0
    payload = json.loads((tmp_path / rfr.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True


def test_unknown_task_variant_and_bad_count_are_rejected():
    with pytest.raises(SystemExit):
        rfr.main(["--mock", "--tasks", "nope"])
    with pytest.raises(SystemExit):
        rfr.main(["--mock", "--variants", "q2_k"])
    with pytest.raises(SystemExit):
        rfr.main(["--mock", "--count", "0"])
