"""Offline tests for the benchmark suite runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_benchmark_suite as rbs
from scripts.gate_storage_and_ledger import gitignore_problems

REPO_ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra: str):
    return rbs.build_parser().parse_args(list(extra))


def normalized(*extra: str):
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


def test_the_plan_covers_every_family():
    plan = rbs.build_plan(list(rbs.TASKS), list(rbs.VARIANTS), Path("bench"), list(rbs.sqsr.TIERS))

    assert len(plan["eval"]) == len(rbs.TASKS) * 2
    assert len(plan["bench"]) == len(rbs.sqsr.TIERS)
    assert len(plan["profile"]) == len(rbs.VARIANTS)
    assert plan["total"] == len(plan["eval"]) + len(plan["bench"]) + len(plan["profile"])


def test_eval_commands_pair_golden_and_parity():
    plan = rbs.build_plan(["cli_helper"], list(rbs.VARIANTS), Path("bench"), ["tier0_local_rig"])
    golden, parity = plan["eval"]

    assert "--golden" in golden and "--fail-on-regression" in golden
    assert "--compare" in parity and "--parity" in parity
    candidates = [parity[index + 1] for index, part in enumerate(parity) if part == "--candidate"]
    assert any(candidate.startswith("q4_k_m=") for candidate in candidates)
    assert any(candidate.startswith("q8_0=") for candidate in candidates)


def test_bench_commands_name_each_tier():
    plan = rbs.build_plan(["cli_helper"], ["q4_k_m"], Path("bench"), list(rbs.sqsr.TIERS))

    groups = {command[command.index("--target-group") + 1] for command in plan["bench"]}
    assert groups == set(rbs.sqsr.TIERS)


def test_verifiers_gate_the_golden_rows():
    result = rbs.verifier_stage(list(rbs.TASKS))

    assert result == {"ok": True, "rows": 18, "regressions": 0, "fixture_errors": 0}


def test_mock_run_labels_every_command_family_and_keeps_pending_cells(tmp_path):
    report = rbs.build(normalized("--mock", "--benchmarks-dir", str(tmp_path), "--model-dir", str(tmp_path / "m")))

    assert report["ok"] is True
    for family in ("eval", "bench", "profile"):
        assert report["stages"][family]["label"] == f"unmeasured: {family} not run in mock mode"
    matrix = report["stages"]["matrix"]
    assert matrix["measured"] == 1
    assert matrix["pending"] == len(matrix["cells"]) - 1
    assert report["summary"]["planned_commands"] == 6 + 4 + 2


def test_real_commands_record_their_exits(tmp_path):
    runner, calls = stub_runner(0)
    args = normalized("--benchmarks-dir", str(tmp_path), "--model-dir", r"D:\Weightless\v0.1.0", "--ollama-dir", r"D:\OllamaModels")

    report = rbs.build(args, runner)

    assert len(calls) == 12
    assert report["stages"]["eval"]["ok"] is True
    assert report["ok"] is True


def test_a_failing_command_fails_the_suite(tmp_path):
    runner, _ = stub_runner(2)
    args = normalized("--benchmarks-dir", str(tmp_path), "--model-dir", r"D:\Weightless\v0.1.0", "--ollama-dir", r"D:\OllamaModels")

    report = rbs.build(args, runner)

    assert report["stages"]["profile"]["ok"] is False
    assert report["ok"] is False


def test_dry_run_prints_every_command_and_writes_nothing(tmp_path, capsys):
    code = rbs.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert out.count("eval: ") == 6
    assert out.count("bench: ") == 4
    assert out.count("profile: ") == 2
    assert "planned commands: 12" in out


def test_mock_main_writes_the_report(tmp_path):
    code = rbs.main(
        ["--mock", "--benchmarks-dir", str(tmp_path), "--model-dir", str(tmp_path / "m"), "--output-dir", str(tmp_path / "out")]
    )

    assert code == 0
    payload = json.loads((tmp_path / "out" / rbs.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["plan"]["total"] == 12


def test_c_drive_model_dir_fails_outside_mock(tmp_path):
    runner, _ = stub_runner(0)
    args = normalized("--benchmarks-dir", str(tmp_path), "--model-dir", r"C:\temp\models")

    report = rbs.build(args, runner)

    assert report["stages"]["paths"]["ok"] is False
    assert report["ok"] is False


def test_gitignore_excludes_weights_and_caches():
    problems = gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8"))

    assert problems == []


def test_unknown_task_variant_or_tier_is_rejected():
    with pytest.raises(SystemExit):
        rbs.main(["--mock", "--tasks", "nope"])
    with pytest.raises(SystemExit):
        rbs.main(["--mock", "--variants", "q2_k"])
    with pytest.raises(SystemExit):
        rbs.main(["--mock", "--tiers", "tier9"])
