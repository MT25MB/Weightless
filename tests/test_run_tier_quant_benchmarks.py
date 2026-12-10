"""Offline tests for the tier and quant benchmark runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_tier_quant_benchmarks as rtq
from scripts.gate_storage_and_ledger import gitignore_problems

REPO_ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra: str):
    return rtq.build_parser().parse_args(list(extra))


def normalized_args(*extra: str):
    args = args_for(*extra)
    args.tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    args.variants = [item.strip().casefold() for item in args.variants.split(",") if item.strip()]
    args.tiers = [item.strip() for item in args.tiers.split(",") if item.strip()]
    return args


def stub_runner(exit_code: int = 0):
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=exit_code)

    return runner, calls


def test_the_command_matrix_covers_every_tier_and_variant():
    args = normalized_args()

    commands = rtq.command_matrix(args)

    assert len(commands["bench"]) == len(rtq.sqsr.TIERS)
    assert {command[command.index("--target-group") + 1] for command in commands["bench"]} == set(rtq.sqsr.TIERS)
    assert len(commands["profile"]) == len(rtq.VARIANTS)
    assert {command[command.index("--quant") + 1] for command in commands["profile"]} == set(rtq.VARIANTS)
    assert all("--report-dir" in command for command in commands["bench"] + commands["profile"])


def test_mock_run_is_labelled_and_matrix_marks_pending(tmp_path):
    report = rtq.build(
        normalized_args(
            "--mock", "--benchmarks-dir", str(tmp_path), "--model-dir", str(tmp_path / "models")
        )
    )

    assert report["ok"] is True
    assert report["stages"]["bench"]["label"] == "unmeasured: bench not run in mock mode"
    assert report["stages"]["profile"]["label"] == "unmeasured: profile not run in mock mode"
    matrix = report["stages"]["matrix"]
    assert matrix["measured"] == 1
    assert matrix["pending"] == len(rtq.sqsr.TIERS) * len(rtq.VARIANTS) - 1
    assert all(matrix["cells"][key]["label"].startswith("unmeasured:") for key in matrix["pending_cells"])
    assert len(report["stages"]["bench"]["commands"]) == len(rtq.sqsr.TIERS)


def test_verifiers_gate_the_golden_rows():
    result = rtq.verifier_stage(list(rtq.TASKS))

    assert result["ok"] is True
    assert result["regressions"] == 0
    assert result["fixture_errors"] == []
    assert sum(entry["rows"] for entry in result["per_task"].values()) == 18


def test_reports_are_written_as_json_and_markdown(tmp_path):
    report = rtq.build(
        normalized_args(
            "--mock", "--benchmarks-dir", str(tmp_path), "--model-dir", str(tmp_path / "models")
        )
    )

    paths = rtq.write_reports(report, tmp_path)

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    markdown = paths["markdown"].read_text(encoding="utf-8")
    assert payload["mock"] is True
    assert "| Tier | Variant | Status | Detail |" in markdown
    assert "| pending |" in markdown
    assert "## Task verifiers" in markdown
    assert "Measured cells: 1 | pending cells: 7" in markdown


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rtq.main(["--dry-run", "--benchmarks-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "bench: " in out
    assert "profile: " in out


def test_main_mock_writes_reports(tmp_path):
    code = rtq.main(
        ["--mock", "--benchmarks-dir", str(tmp_path), "--model-dir", str(tmp_path / "models")]
    )

    assert code == 0
    assert (tmp_path / rtq.JSON_NAME).is_file()
    assert (tmp_path / rtq.MD_NAME).is_file()


def test_a_c_drive_model_dir_fails_outside_mock(tmp_path):
    runner, _ = stub_runner(0)
    args = normalized_args("--benchmarks-dir", str(tmp_path), "--model-dir", r"C:\temp\models")

    report = rtq.build(args, runner)

    assert report["stages"]["paths"]["ok"] is False
    assert report["ok"] is False


def test_a_c_drive_model_dir_is_labelled_in_mock(tmp_path):
    report = rtq.build(
        normalized_args(
            "--mock", "--benchmarks-dir", str(tmp_path), "--model-dir", r"C:\temp\models"
        )
    )

    assert report["stages"]["paths"]["ok"] is True
    assert report["stages"]["paths"]["label"].startswith("mock: C: paths allowed")


def test_real_commands_record_their_exit_codes(tmp_path):
    runner, calls = stub_runner(0)
    args = normalized_args("--benchmarks-dir", str(tmp_path), "--model-dir", r"D:\Weightless\v0.1.0")

    report = rtq.build(args, runner)

    assert len(calls) == len(rtq.sqsr.TIERS) + len(rtq.VARIANTS)
    assert all(row["exit"] == 0 for row in report["stages"]["bench"]["rows"])
    assert report["stages"]["bench"]["ok"] is True


def test_a_failing_command_fails_the_stage(tmp_path):
    runner, _ = stub_runner(3)
    args = normalized_args("--benchmarks-dir", str(tmp_path), "--model-dir", r"D:\Weightless\v0.1.0")

    report = rtq.build(args, runner)

    assert report["stages"]["profile"]["ok"] is False
    assert report["ok"] is False


def test_gitignore_excludes_weights_and_caches():
    problems = gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8"))

    assert problems == []


def test_unknown_task_variant_or_tier_is_rejected():
    with pytest.raises(SystemExit):
        rtq.main(["--mock", "--tasks", "nope"])
    with pytest.raises(SystemExit):
        rtq.main(["--mock", "--variants", "q2_k"])
    with pytest.raises(SystemExit):
        rtq.main(["--mock", "--tiers", "tier9"])


def test_build_normalizes_raw_tiers():
    args = args_for("--tiers", "tier0_local_rig")

    report = rtq.build(args, stub_runner(0)[0])

    assert report["tiers"] == ["tier0_local_rig"]
    assert len(report["stages"]["bench"]["rows"]) == 1
