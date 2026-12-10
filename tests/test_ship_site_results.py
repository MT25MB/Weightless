"""Offline tests for the site results shipper."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts import ship_site_results as ssr

REPO_ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra: str):
    return ssr.build_parser().parse_args(list(extra))


def stub_runner(exit_code: int = 0):
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=exit_code)

    return runner, calls


def test_the_real_gitignore_declares_every_pattern():
    assert ssr.gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8")) == []


def test_a_gitignore_missing_patterns_is_flagged():
    problems = ssr.gitignore_problems("artifacts/\n")

    assert "missing .gitignore pattern: *.gguf" in problems
    assert "missing .gitignore pattern: *.pt" in problems


def test_placeholders_of_the_real_payloads_are_honest():
    result = ssr.placeholder_section(ssr.DEFAULT_BENCHMARKS_DIR, ssr.DEFAULT_SITE_DATA, mock=False)

    assert result["ok"] is True, result["problems"]


def test_mock_site_stage_labels_the_publish_and_checks():
    runner, calls = stub_runner(0)

    result = ssr.site_stage(args_for("--mock"), runner)

    assert result["ok"] is True
    assert result["publish_label"].startswith("unmeasured:")
    assert [row["step"] for row in result["rows"]] == ["check"]
    assert len(calls) == 1 and calls[0][-1] == "--check"


def test_dry_run_site_stage_also_only_checks():
    runner, _calls = stub_runner(0)

    result = ssr.site_stage(args_for("--dry-run"), runner)

    assert [row["step"] for row in result["rows"]] == ["check"]


def test_a_real_publish_ingests_the_reports_dir():
    runner, calls = stub_runner(0)

    result = ssr.site_stage(args_for(), runner)

    assert [row["step"] for row in result["rows"]] == ["publish", "check"]
    publish = calls[0]
    assert "--reports-dir" in publish
    assert publish[publish.index("--reports-dir") + 1] == str(ssr.DEFAULT_BENCHMARKS_DIR)


def test_a_failing_check_fails_the_stage():
    runner, _ = stub_runner(1)

    result = ssr.site_stage(args_for("--mock"), runner)

    assert result["ok"] is False
    assert result["problems"] == ["check failed"]


def test_pytest_is_not_nested_in_mock_mode():
    result = ssr.pytest_stage(args_for("--mock"), stub_runner(0)[0])

    assert result["ok"] is True
    assert result["label"] == "unmeasured: pytest not nested in mock mode"


def test_pytest_runs_and_records_its_exit():
    runner, calls = stub_runner(0)
    assert ssr.pytest_stage(args_for(), runner)["exit"] == 0
    assert calls[0][1:] == ["-m", "pytest", "-q"]
    assert ssr.pytest_stage(args_for(), stub_runner(1)[0])["ok"] is False


def test_quality_runs_the_non_test_checks():
    runner, calls = stub_runner(0)

    result = ssr.quality_stage(runner)

    assert result["ok"] is True
    assert calls[0][-1] == "--skip-tests"


def test_the_real_sync_site_check_passes():
    result = ssr.site_stage(args_for("--mock"), ssr.subprocess.run)

    assert result["ok"] is True, result["problems"]


def test_mock_run_writes_the_report(tmp_path):
    output = tmp_path / "out"

    code = ssr.main(["--mock", "--output-dir", str(output)])

    assert code == 0
    payload = json.loads((output / ssr.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["stages"]["pytest"]["label"].startswith("unmeasured:")


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = ssr.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "--reports-dir" in out


def test_c_drive_model_dir_is_allowed_only_in_mock(tmp_path):
    runner, _ = stub_runner(0)
    strict = ssr.build(args_for("--model-dir", r"C:\temp\models", "--output-dir", str(tmp_path)), runner)
    lenient = ssr.build(
        args_for("--mock", "--model-dir", r"C:\temp\models", "--output-dir", str(tmp_path)), runner
    )

    assert strict["stages"]["paths"]["ok"] is False
    assert lenient["stages"]["paths"]["ok"] is True
