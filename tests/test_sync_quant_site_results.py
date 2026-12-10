"""Offline tests for the quant site results sync."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import sync_quant_site_results as sqs


def write_report(path: Path, tier: str, quant: str, *, mock: bool = False, **metrics) -> Path:
    row = {"tier": tier, **metrics}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"mock": mock, "model_path": f"student-{quant}.gguf", "tiers": [row]}
        ),
        encoding="utf-8",
    )
    return path


def args_for(*extra: str):
    return sqs.build_parser().parse_args(list(extra))


def test_matrix_records_measured_metrics_per_cell(tmp_path):
    write_report(
        tmp_path / "bench.json", "tier0_local_rig", "q4_k_m",
        p95_latency_ms=776.5, tokens_per_second=58.6, peak_rss_bytes=206 * 1024**2,
        artifact_bytes=397807584, format_valid_rate=1.0, safety_compliance_rate=0.9,
        verifier_pass_rate=0.8, exact_match_rate=0.7,
    )

    matrix = sqs.results_matrix(tmp_path, list(sqs.TIERS), ["q4_k_m", "q8_0"], mock=False)

    cell = matrix["cells"]["tier0_local_rig:q4_k_m"]
    assert cell["measured"] is True
    assert cell["metrics"]["p95_latency_ms"] == 776.5
    assert cell["metrics"]["exact_match_rate"] == 0.7
    assert "peak_rss_bytes" in cell["metrics"]
    pending = matrix["cells"]["tier0_local_rig:q8_0"]
    assert pending == {
        "measured": False,
        "label": "unmeasured: no measured report for tier0_local_rig/q8_0",
    }


def test_matrix_covers_every_tier_and_variant(tmp_path):
    matrix = sqs.results_matrix(tmp_path, list(sqs.TIERS), list(sqs.VARIANTS), mock=False)

    assert len(matrix["cells"]) == len(sqs.TIERS) * len(sqs.VARIANTS)
    assert matrix["measured"] == 0
    assert matrix["pending"] == len(matrix["cells"])
    assert all(cell["label"].startswith("unmeasured:") for cell in matrix["cells"].values())


def test_the_newest_report_wins(tmp_path):
    old = write_report(tmp_path / "old.json", "tier0_local_rig", "q8_0", p95_latency_ms=100.0)
    new = write_report(tmp_path / "new.json", "tier0_local_rig", "q8_0", p95_latency_ms=200.0)
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))

    matrix = sqs.results_matrix(tmp_path, ["tier0_local_rig"], ["q8_0"], mock=False)

    assert matrix["cells"]["tier0_local_rig:q8_0"]["report"] == "new.json"
    assert matrix["cells"]["tier0_local_rig:q8_0"]["metrics"]["p95_latency_ms"] == 200.0


def test_mock_reports_are_never_read_as_measurements(tmp_path):
    write_report(tmp_path / "mock.json", "tier0_local_rig", "q4_k_m", mock=True, p95_latency_ms=1.0)

    entries = sqs.read_measured_entries(tmp_path)

    assert entries == []


def test_mock_matrix_uses_fixtures_and_labels_the_rest():
    matrix = sqs.results_matrix(Path("unused"), list(sqs.TIERS), list(sqs.VARIANTS), mock=True)

    measured = matrix["cells"]["tier0_local_rig:q4_k_m"]
    assert measured["measured"] is True
    assert measured["report"] == "mock-tier0.json"
    assert matrix["measured"] == 1
    assert matrix["pending"] == len(sqs.TIERS) * len(sqs.VARIANTS) - 1
    for key in matrix["pending_cells"]:
        assert matrix["cells"][key]["label"].startswith("unmeasured:")


def test_heavy_stages_are_labelled_in_mock_with_their_commands():
    args = args_for("--mock")
    args.variants = ["q4_k_m"]
    args.tiers = list(sqs.TIERS)

    bench = sqs.command_stage("bench", args, runner=None)

    assert bench["ok"] is True
    assert bench["label"] == "unmeasured: bench not run in mock mode"
    commands = bench["commands"]
    assert len(commands) == len(sqs.TIERS)
    assert all("--target-group" in command for command in commands)
    assert {command[command.index("--target-group") + 1] for command in commands} == set(sqs.TIERS)


def test_site_stage_only_checks_in_mock_mode():
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    result = sqs.site_stage(args_for("--mock"), runner)

    assert result["ok"] is True
    assert len(calls) == 1
    assert calls[0][-1] == "--check"


def test_the_real_sync_site_check_passes():
    result = sqs.site_stage(args_for("--mock"), runner=lambda command, **kwargs: SimpleNamespace(returncode=0))

    assert result["ok"] is True


def test_quality_stage_records_the_exit_code():
    passing = sqs.quality_stage(lambda command, **kwargs: SimpleNamespace(returncode=0))
    failing = sqs.quality_stage(lambda command, **kwargs: SimpleNamespace(returncode=1))

    assert passing["ok"] is True
    assert failing["ok"] is False
    assert failing["exit"] == 1
    assert passing["command"][-1] == "--skip-tests"


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = sqs.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "matrix: 8 tier x variant cells" in out


def test_mock_main_writes_the_report(tmp_path, monkeypatch):
    monkeypatch.setattr(sqs, "quality_stage", lambda runner: {"ok": True, "exit": 0})

    code = sqs.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    payload = json.loads((tmp_path / sqs.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["stages"]["matrix"]["measured"] == 1
    assert payload["stages"]["eval"]["label"].startswith("unmeasured:")


def test_unknown_variant_or_tier_is_rejected():
    with pytest.raises(SystemExit):
        sqs.main(["--mock", "--variants", "q2_k"])
    with pytest.raises(SystemExit):
        sqs.main(["--mock", "--tiers", "tier9"])


def write_quant_report(path, quant, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mock": False, "model_path": f"student-{quant}.gguf", "tiers": [{"tier": "tier0_local_rig", "artifact_bytes": 1024}], **extra}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_publish_uses_explicit_sources(tmp_path):
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    bench = tmp_path / "benchmarks"
    q4 = write_quant_report(bench / "q4.json", "q4_k_m")
    comparison = write_quant_report(bench / "compare.json", "q8_0", parity=[{"name": "q4_k_m", "total": 1}])
    args = args_for()
    args.benchmarks_dir = bench
    result = sqs.site_stage(args, runner)

    assert result["ok"] is True
    publish = calls[0]
    assert publish[publish.index("--benchmark") + 1] == q4.as_posix()
    assert publish[publish.index("--eval") + 1] == comparison.as_posix()


def test_no_reports_means_no_publish(tmp_path):
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    args = args_for()
    args.benchmarks_dir = tmp_path / "empty"
    result = sqs.site_stage(args, runner)

    assert result["ok"] is True
    assert result["publish_label"] == "unmeasured: no reports available to publish"
    assert [row["step"] for row in result["rows"]] == ["check"]
