"""Offline tests for the benchmark release publisher entry point."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts import publish_benchmark_release as pbr

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"


def args_for(*extra: str):
    return pbr.build_parser().parse_args(list(extra))


def stub_runner(code: int = 0):
    calls: list[list[str]] = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=code)

    return runner, calls


def test_defaults_route_the_model_dir_to_d():
    args = args_for()

    assert args.model_dir == Path(r"D:\Weightless\v0.1.0")
    assert args.benchmarks_dir == REPO_ROOT / "artifacts" / "benchmarks"
    assert args.site_data == SITE_DATA
    assert args.quants == "q4_k_m,q8_0"


def test_an_unknown_quant_exits_2(capsys):
    runner, _ = stub_runner()

    code = pbr.main(["--mock", "--quants", "nope"], runner=runner)

    assert code == 2
    assert "unknown quant" in capsys.readouterr().err


def test_a_c_model_dir_fails_outside_mock(tmp_path):
    runner, _ = stub_runner()

    report = pbr.build(args_for("--model-dir", r"C:\temp\weightless"), runner)

    assert report["stages"]["paths"]["ok"] is False
    assert "C:" in report["stages"]["paths"]["problems"][0]


def test_a_c_model_dir_is_labelled_in_mock(tmp_path):
    runner, _ = stub_runner()

    report = pbr.build(
        args_for(
            "--mock",
            "--model-dir", r"C:\temp\weightless",
            "--benchmarks-dir", str(tmp_path / "bench"),
        ),
        runner,
    )

    assert report["stages"]["paths"]["ok"] is True
    assert report["stages"]["paths"]["labels"][0]["label"].startswith("mock:")


def test_mock_main_writes_the_publisher_report(tmp_path):
    runner, _ = stub_runner()

    code = pbr.main(
        ["--mock", "--output-dir", str(tmp_path), "--benchmarks-dir", str(tmp_path / "bench")],
        runner=runner,
    )

    assert code == 0
    assert (tmp_path / pbr.REPORT_NAME).is_file()
    assert not (tmp_path / "release-site-benchmarks.json").exists()
    payload = json.loads((tmp_path / pbr.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["stages"]["bench"]["label"].startswith("unmeasured:")
    assert payload["stages"]["profile"]["label"].startswith("unmeasured:")


def test_mock_only_runs_the_site_check(tmp_path):
    runner, calls = stub_runner()

    pbr.build(
        args_for(
            "--mock", "--output-dir", str(tmp_path), "--benchmarks-dir", str(tmp_path / "bench")
        ),
        runner,
    )

    site_calls = [command for command in calls if command[1].endswith("sync_site.py")]
    assert len(site_calls) == 1
    assert "--check" in site_calls[0]
    assert "--benchmark" not in site_calls[0]


def test_a_dishonest_unmeasured_row_fails_the_honesty_stage(tmp_path):
    runner, _ = stub_runner()
    bench = tmp_path / "benchmarks"
    bench.mkdir()
    (bench / "bad.json").write_text(
        json.dumps(
            {
                "mock": True,
                "model_path": "student-q4_k_m.gguf",
                "tiers": [
                    {"tier": "tier0_local_rig", "measured": False, "p95_latency_ms": 5.0}
                ],
            }
        ),
        encoding="utf-8",
    )

    report = pbr.build(
        args_for(
            "--model-dir", str(tmp_path / "model"),
            "--benchmarks-dir", str(bench),
            "--output-dir", str(tmp_path / "out"),
        ),
        runner,
    )

    honesty = report["stages"]["honesty"]
    assert honesty["ok"] is False
    assert any("p95_latency_ms" in problem for problem in honesty["problems"])


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = pbr.main(["--dry-run", "--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "sync_site --check" in out


def test_the_real_gitignore_ignores_weights_and_run_dirs():
    from scripts.run_eval_parity_check import gitignore_problems

    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert gitignore_problems(text) == []
    for pattern in ("*.gguf", "*.safetensors", "*.bin", "*.pt", "runs/", "artifacts/"):
        assert pattern in text.splitlines()
