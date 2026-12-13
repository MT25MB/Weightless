"""Offline tests for the site benchmark release runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import release_site_benchmarks as rsb

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"


def args_for(*extra: str):
    return rsb.build_parser().parse_args(list(extra))


def stub_runner(code: int = 0):
    calls: list[list[str]] = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=code)

    return runner, calls


def write_benchmark(
    path: Path, quant: str = "q4_k_m", *, mock: bool = False, tier: str = "tier0_local_rig"
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mock": mock,
        "model_path": f"student-{quant}.gguf",
        "tiers": [
            {
                "tier": tier,
                "artifact_bytes": 1024,
                "p95_latency_ms": 5.0,
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_comparison(path: Path) -> Path:
    path.write_text(
        json.dumps({"mock": False, "parity": [{"name": "q8_0", "total": 1}]}),
        encoding="utf-8",
    )
    return path


def test_defaults_route_the_model_dir_to_d():
    args = rsb.normalize(args_for())

    assert args.model_dir == Path(r"D:\Weightless\v0.1.0")
    assert args.quants == ["q4_k_m", "q8_0"]
    assert args.tiers == list(rsb.TIERS)
    assert args.site_data == SITE_DATA
    assert args.benchmarks_dir == REPO_ROOT / "artifacts" / "benchmarks"
    assert rsb.resolve_output_dir(args) == (
        Path(r"D:\Weightless\v0.1.0") / "reports" / "release-site-benchmarks"
    )


def test_an_unknown_quant_is_rejected():
    with pytest.raises(ValueError, match="unknown quant"):
        rsb.normalize(args_for("--quants", "q4_k_m,q2_k"))


def test_an_unknown_tier_is_rejected():
    with pytest.raises(ValueError, match="unknown tier"):
        rsb.normalize(args_for("--tiers", "tier0_local_rig,nope"))


def test_a_c_model_dir_fails_outside_mock():
    result = rsb.paths_stage(args_for("--model-dir", r"C:\temp\models"))

    assert result["ok"] is False
    assert "C:" in result["problems"][0]


def test_a_c_model_dir_is_labelled_in_mock():
    result = rsb.paths_stage(args_for("--mock", "--model-dir", r"C:\temp\models"))

    assert result["ok"] is True
    assert result["labels"][0]["label"].startswith("mock:")


def test_bench_runs_once_per_tier_into_the_benchmarks_dir(tmp_path):
    runner, calls = stub_runner()
    args = rsb.normalize(args_for("--benchmarks-dir", str(tmp_path)))

    result = rsb.bench_stage(args, runner)

    assert result["ok"] is True
    assert len(calls) == len(rsb.TIERS)
    for command, tier in zip(calls, rsb.TIERS):
        assert command[1].endswith("bench_targets.py")
        assert command[command.index("--target-group") + 1] == tier
        assert command[command.index("--report-dir") + 1] == str(tmp_path)


def test_a_failing_bench_command_fails_the_stage():
    runner, _ = stub_runner(code=1)
    args = rsb.normalize(args_for())

    result = rsb.bench_stage(args, runner)

    assert result["ok"] is False
    assert len(result["problems"]) == len(rsb.TIERS)


def test_profile_covers_the_requested_quants(tmp_path):
    runner, calls = stub_runner()
    args = rsb.normalize(
        args_for("--benchmarks-dir", str(tmp_path), "--quants", "q4_k_m,q8_0")
    )

    rsb.profile_stage(args, runner)

    command = calls[0]
    assert command[command.index("--quant") + 1] == "Q4_K_M,Q8_0"
    assert command[command.index("--model-dir") + 1] == str(
        Path(r"D:\Weightless\v0.1.0")
    )
    assert command[command.index("--report-dir") + 1] == str(tmp_path)


def test_mock_does_not_run_bench_or_profile(tmp_path):
    runner, calls = stub_runner()
    args = args_for(
        "--mock",
        "--output-dir",
        str(tmp_path),
        "--benchmarks-dir",
        str(tmp_path / "bench"),
    )

    report = rsb.build(args, runner)

    assert report["ok"] is True
    assert report["stages"]["bench"]["label"].startswith("unmeasured:")
    assert report["stages"]["profile"]["label"].startswith("unmeasured:")
    assert report["stages"]["bench"]["commands"]
    names = [Path(command[1]).name for command in calls]
    assert "bench_targets.py" not in names
    assert "profile_quants.py" not in names


def test_site_stage_publishes_explicit_sources_then_checks(tmp_path):
    bench = tmp_path / "benchmarks"
    write_benchmark(bench / "q4.json")
    write_comparison(bench / "compare.json")
    runner, calls = stub_runner()
    site = tmp_path / "site" / "benchmarks.js"
    args = rsb.normalize(
        args_for("--benchmarks-dir", str(bench), "--site-data", str(site))
    )

    result = rsb.site_stage(args, runner)

    assert result["ok"] is True
    assert [row["step"] for row in result["rows"]] == ["publish", "check"]
    publish, check = calls
    assert "--benchmark" in publish and "--eval" in publish
    assert publish[publish.index("--out-dir") + 1] == str(site.parent)
    assert "--check" in check


def test_site_stage_refuses_to_publish_without_reports(tmp_path):
    runner, calls = stub_runner()
    args = rsb.normalize(
        args_for(
            "--benchmarks-dir", str(tmp_path / "empty"),
            "--site-data", str(tmp_path / "site" / "benchmarks.js"),
        )
    )

    result = rsb.site_stage(args, runner)

    assert result["publish_label"].startswith("unmeasured:")
    assert len(calls) == 1
    assert "--check" in calls[0]


def test_mock_site_stage_only_checks():
    runner, calls = stub_runner()
    args = rsb.normalize(args_for("--mock", "--site-data", str(SITE_DATA)))

    result = rsb.site_stage(args, runner)

    assert result["publish_label"] is None
    assert len(calls) == 1
    assert "--check" in calls[0]


def test_a_failing_site_check_fails_the_stage():
    runner, _ = stub_runner(code=1)
    args = rsb.normalize(args_for("--mock", "--site-data", str(SITE_DATA)))

    result = rsb.site_stage(args, runner)

    assert result["ok"] is False
    assert "check: exit 1" in result["problems"]


def test_the_site_check_reuses_the_published_sources(tmp_path):
    bench = tmp_path / "benchmarks"
    write_benchmark(bench / "q4.json")
    write_comparison(bench / "compare.json")
    runner, calls = stub_runner()
    site = tmp_path / "site" / "benchmarks.js"
    args = rsb.normalize(
        args_for("--benchmarks-dir", str(bench), "--site-data", str(site))
    )

    rsb.site_stage(args, runner)

    publish, check = calls
    for flag in ("--benchmark", "--eval"):
        assert flag in check
        assert check[check.index(flag) + 1] == publish[publish.index(flag) + 1]
    assert check[check.index("--out-dir") + 1] == str(site.parent)


def test_an_unmeasured_tier_row_with_numbers_fails_honesty(tmp_path):
    bench = tmp_path / "benchmarks"
    bench.mkdir()
    (bench / "bad.json").write_text(
        json.dumps(
            {
                "mock": True,
                "model_path": "x.gguf",
                "tiers": [
                    {"tier": "tier0_local_rig", "measured": False, "p95_latency_ms": 5.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    runner, _ = stub_runner()
    args = rsb.normalize(
        args_for(
            "--benchmarks-dir", str(bench),
            "--model-dir", str(tmp_path / "model"),
            "--output-dir", str(tmp_path / "out"),
        )
    )

    report = rsb.build(args, runner)

    honesty = report["stages"]["honesty"]
    assert honesty["ok"] is False
    assert any("p95_latency_ms" in problem for problem in honesty["problems"])


def test_the_matrix_keeps_unmeasured_cells_labelled(tmp_path):
    args = rsb.normalize(args_for("--benchmarks-dir", str(tmp_path)))

    result = rsb.matrix_stage(args)

    assert result["measured"] == 0
    assert result["pending"] == len(rsb.TIERS) * len(rsb.QUANTS)
    for cell in result["cells"].values():
        assert cell["measured"] is False
        assert cell["label"].startswith("unmeasured:")
        assert "metrics" not in cell


def test_the_matrix_reads_a_measured_report(tmp_path):
    write_benchmark(tmp_path / "q4.json", tier="tier0_local_rig")
    args = rsb.normalize(args_for("--benchmarks-dir", str(tmp_path)))

    result = rsb.matrix_stage(args)

    assert result["cells"]["tier0_local_rig:q4_k_m"]["measured"] is True
    assert result["cells"]["tier0_local_rig:q8_0"]["measured"] is False


def test_the_mock_manifest_hashes_no_weights(tmp_path):
    args = rsb.normalize(args_for("--mock", "--output-dir", str(tmp_path)))

    result = rsb.manifest_stage(args)

    assert result["ok"] is True
    assert result["weights_hashed"] == 0
    assert result["excluded_weights"] >= 1
    assert not (tmp_path / "release-manifest.json").exists()


def test_git_is_skipped_in_mock():
    assert rsb.git_stage(args_for("--mock")) == {
        "ok": True,
        "skipped": "mock",
        "files": [],
    }


def test_mock_main_writes_the_report(tmp_path):
    runner, _ = stub_runner()

    code = rsb.main(
        [
            "--mock",
            "--output-dir",
            str(tmp_path),
            "--benchmarks-dir",
            str(tmp_path / "bench"),
        ],
        runner=runner,
    )

    assert code == 0
    payload = json.loads((tmp_path / rsb.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["stages"]) == {
        "paths",
        "bench",
        "profile",
        "matrix",
        "manifest",
        "site",
        "pytest",
        "quality",
        "honesty",
        "git",
    }
    assert payload["stages"]["pytest"]["label"].startswith("unmeasured:")


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rsb.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "sync_site --check" in out
    assert "weights/GGUFs excluded" in out


def test_an_invalid_quant_exits_2(capsys):
    runner, _ = stub_runner()

    code = rsb.main(["--mock", "--quants", "nope"], runner=runner)

    assert code == 2
    assert "unknown quant" in capsys.readouterr().err


def test_a_real_run_writes_the_release_manifest(tmp_path):
    artifact_dir = tmp_path / "model" / "artifacts" / "student-multi-v6"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "config.json").write_text("{}", encoding="utf-8")
    (artifact_dir / "student.q4_k_m.gguf").write_bytes(b"weights")
    out = tmp_path / "out"
    args = rsb.normalize(
        args_for(
            "--model-dir", str(tmp_path / "model"),
            "--output-dir", str(out),
        )
    )

    result = rsb.manifest_stage(args)

    assert result["ok"] is True, result.get("problems")
    manifest_path = out / "release-manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["weights"] == []
    excluded = [entry["path"] for entry in manifest["excluded_files"]]
    assert len(excluded) == 1 and excluded[0].endswith("student.q4_k_m.gguf")
    assert not [entry for entry in manifest["checksums"] if entry["path"].endswith(".gguf")]
