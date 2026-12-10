"""Offline tests for the site benchmark publisher."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import publish_site_benchmarks as psb

REPO_ROOT = Path(__file__).resolve().parents[1]


def parser_args(*extra: str):
    return psb.build_parser().parse_args(list(extra))


def stub_runner(exit_code: int = 0):
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=exit_code)

    return runner, calls


def test_paths_must_route_to_d():
    ok = psb.check_paths(Path(r"D:\Weightless\v0.1.0"), REPO_ROOT / "docs" / "data" / "benchmarks.js")
    bad = psb.check_paths(Path(r"C:\tmp"), REPO_ROOT / "docs" / "data" / "benchmarks.js")

    assert ok["ok"] is True
    assert ok["site_exists"] is True
    assert bad["ok"] is False
    assert "routed to C:" in bad["problems"][0]


def test_heavy_stages_are_labelled_in_mock_mode():
    args = parser_args("--mock")
    args.quants, args.tasks = ["q4_k_m"], ["cli_helper"]

    result = psb.heavy_stage("eval", args.tasks, args)

    assert result["ok"] is True
    assert result["label"] == "unmeasured: eval not run in mock mode"
    command = result["commands"]["cli_helper"]
    assert "--compare" in command and "--parity" in command
    assert any("cli_helper.jsonl" in part for part in command)


def test_a_real_heavy_stage_runs_every_task():
    runner, calls = stub_runner(0)
    args = parser_args()
    args.quants, args.tasks = ["q4_k_m"], ["cli_helper", "regex_builder"]

    result = psb.heavy_stage("bench", args.tasks, args, runner)

    assert result["ok"] is True
    assert len(calls) == 2
    assert all("--report-dir" in call for call in calls)
    assert [row["exit"] for row in result["rows"]] == [0, 0]


def test_a_failing_heavy_stage_is_a_problem():
    runner, _ = stub_runner(3)
    args = parser_args()
    args.quants, args.tasks = ["q4_k_m"], ["cli_helper"]

    result = psb.heavy_stage("profile", args.tasks, args, runner)

    assert result["ok"] is False
    assert result["problems"] == ["cli_helper: profile exited 3"]


def test_test_data_prefers_the_build_output_then_golden(tmp_path):
    task = "cli_helper"
    assert psb.test_data_for(task, tmp_path) == psb.GOLDEN_DIR / f"{task}.jsonl"
    held_out = tmp_path / "build" / task / "test.jsonl"
    held_out.parent.mkdir(parents=True)
    held_out.write_text("", encoding="utf-8")
    assert psb.test_data_for(task, tmp_path) == held_out


def test_manifest_stage_lists_weights_as_excluded():
    result = psb.manifest_stage(parser_args("--mock"))

    assert result["ok"] is True
    assert result["weights_hashed"] == 0
    assert result["excluded_weights"] >= 2


def test_site_stage_only_checks_in_mock_mode():
    runner, calls = stub_runner(0)

    result = psb.site_stage(parser_args("--mock"), runner)

    assert result["ok"] is True
    assert len(calls) == 1
    assert calls[0][-1] == "--check"
    assert result["rows"][0]["step"] == "check"


def test_site_stage_publishes_then_checks_in_a_real_run(tmp_path):
    import json

    runner, calls = stub_runner(0)
    bench = tmp_path / "benchmarks"
    bench.mkdir()
    (bench / "q4.json").write_text(
        json.dumps(
            {
                "mock": False,
                "model_path": "student-q4_k_m.gguf",
                "tiers": [{"tier": "tier0_local_rig", "artifact_bytes": 1024}],
            }
        ),
        encoding="utf-8",
    )
    args = parser_args()
    args.benchmarks_dir = bench

    result = psb.site_stage(args, runner)

    assert result["ok"] is True
    assert [row["step"] for row in result["rows"]] == ["publish", "check"]
    assert "--check" not in calls[0]


def test_a_failing_site_check_is_a_problem():
    runner, _ = stub_runner(1)

    result = psb.site_stage(parser_args("--mock"), runner)

    assert result["ok"] is False
    assert result["problems"] == ["check: exit 1"]


def test_the_real_sync_site_check_passes():
    result = psb.site_stage(parser_args("--mock"))

    assert result["ok"] is True, result["problems"]


def test_git_stage_is_skipped_in_mock():
    assert psb.git_stage(parser_args("--mock"))["skipped"] == "mock"


def test_a_full_mock_build_passes(tmp_path):
    runner, _ = stub_runner(0)
    args = parser_args("--mock")
    args.quants, args.tasks = ["q4_k_m", "q8_0"], ["cli_helper"]

    report = psb.build(args, runner)

    assert report["ok"] is True
    assert set(report["stages"]) == set(psb.STAGES)
    assert report["stages"]["site"]["ok"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = psb.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "eval: cli_helper" in out


def test_main_mock_writes_the_report(tmp_path):
    output = tmp_path / "out"

    code = psb.main(["--mock", "--tasks", "cli_helper", "--output-dir", str(output)])

    assert code == 0
    payload = json.loads((output / psb.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["stages"]["eval"]["label"].startswith("unmeasured:")


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        psb.main(["--mock", "--quants", "q2_k"])
    with pytest.raises(SystemExit):
        psb.main(["--mock", "--tasks", "nope"])


def test_publish_uses_explicit_sources(tmp_path):
    runner, calls = stub_runner(0)
    bench = tmp_path / "benchmarks"
    bench.mkdir()
    (bench / "q4.json").write_text(
        json.dumps({"mock": False, "model_path": "student-q4_k_m.gguf", "tiers": [{"tier": "tier0_local_rig", "artifact_bytes": 1024}]}),
        encoding="utf-8",
    )
    args = parser_args()
    args.benchmarks_dir = bench

    result = psb.site_stage(args, runner)

    assert result["ok"] is True
    publish = calls[0]
    assert "--benchmark" in publish
    assert "--reports-dir" not in publish
