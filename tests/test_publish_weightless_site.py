"""Offline tests for the Weightless site publisher."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import publish_weightless_site as pws

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ARTIFACTS = Path(r"D:\Weightless\v0.1.0\artifacts\student-cli")


def args_for(*extra: str):
    return pws.build_parser().parse_args(list(extra))


def stub_runner(exit_code: int = 0):
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=exit_code)

    return runner, calls


def test_the_real_gitignore_declares_every_pattern():
    assert pws.gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8")) == []


def test_a_gitignore_missing_patterns_is_flagged():
    assert "missing .gitignore pattern: *.gguf" in pws.gitignore_problems("runs/\n")


def test_placeholders_of_the_real_payloads_are_honest():
    result = pws.placeholder_section(pws.DEFAULT_BENCHMARKS_DIR, pws.DEFAULT_SITE_DATA, mock=False)

    assert result["ok"] is True, result["problems"]


def test_manifest_stage_lists_weights_as_excluded():
    result = pws.manifest_stage(args_for("--mock"))

    assert result["ok"] is True
    assert result["weights_hashed"] == 0
    assert result["excluded_weights"] >= 1


def test_manifest_stage_verifies_real_metadata():
    if not LOCAL_ARTIFACTS.is_dir():
        pytest.skip("local artifacts are not present")
    args = args_for("--model-dir", str(LOCAL_ARTIFACTS))

    result = pws.manifest_stage(args)

    assert result["ok"] is True, result.get("problems")
    assert result["weights_hashed"] == 0
    assert result["excluded_weights"] >= 1


def test_manifest_stage_reports_a_missing_artifact_dir(tmp_path):
    result = pws.manifest_stage(args_for("--model-dir", str(tmp_path / "empty")))

    assert result["ok"] is False
    assert result["problems"][0].startswith("no manifest-bearing artifact directory")


def test_site_stage_only_checks_in_mock_mode():
    runner, calls = stub_runner(0)

    result = pws.sqsr.site_stage(args_for("--mock"), runner)

    assert result["ok"] is True
    assert len(calls) == 1
    assert calls[0][-1] == "--check"


def test_pytest_is_not_nested_in_mock_mode():
    result = pws.pytest_stage(args_for("--mock"), stub_runner(0)[0])

    assert result["ok"] is True
    assert result["label"] == "unmeasured: pytest not nested in mock mode"


def test_quality_records_the_exit_code():
    assert pws.sqsr.quality_stage(stub_runner(0)[0])["ok"] is True
    assert pws.sqsr.quality_stage(stub_runner(1)[0])["ok"] is False


def test_mock_run_writes_the_report(tmp_path, capsys):
    output = tmp_path / "out"

    code = pws.main(["--mock", "--output-dir", str(output)])

    assert code == 0
    payload = json.loads((output / pws.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["stages"]) == {
        "paths", "gitignore", "placeholders", "manifest", "site", "pytest", "quality"
    }


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = pws.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "--reports-dir" in out


def test_c_drive_model_dir_is_allowed_only_in_mock(tmp_path):
    strict = pws.build(args_for("--model-dir", r"C:\temp\models", "--output-dir", str(tmp_path)), stub_runner(0)[0])
    lenient = pws.build(
        args_for("--mock", "--model-dir", r"C:\temp\models", "--output-dir", str(tmp_path)),
        stub_runner(0)[0],
    )

    assert strict["stages"]["paths"]["ok"] is False
    assert lenient["stages"]["paths"]["ok"] is True
