"""Offline tests for the live quant build orchestrator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import run_live_quant_build as rlqb


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def valid_cli_row() -> dict:
    return {
        "task_id": "cli_helper_v1",
        "teacher_model": "qwen3.8:27b",
        "prompt": "list log files",
        "response": "find . -type f -name '*.log'",
    }


def test_drive_routing_requires_d(tmp_path):
    assert rlqb.drive_problems(Path(r"D:\Weightless\v0.1.0")) == []
    assert rlqb.drive_problems(Path(r"C:\Users\milan")) == [
        "C:\\Users\\milan: routed to C:, not ['D:']"
    ]
    assert rlqb.drive_problems(Path("relative/dir")) == []


def test_a_c_drive_work_dir_is_allowed_only_in_mock(tmp_path):
    strict = rlqb.check_paths(Path(r"C:\tmp\w"), Path(r"D:\OllamaModels"), mock=False)
    lenient = rlqb.check_paths(Path(r"C:\tmp\w"), Path(r"D:\OllamaModels"), mock=True)

    assert strict["ok"] is False
    assert len(strict["problems"]) == 1
    assert lenient["ok"] is True
    assert lenient["labels"][0]["label"].startswith("mock: C: path allowed")


def test_mock_teacher_is_labelled_not_called():
    result = rlqb.check_teacher(mock=True)

    assert result["ok"] is True
    assert result["label"].startswith("unmeasured:")
    assert result["models"] == []


def test_pipeline_stage_records_exit_codes(tmp_path):
    calls = []

    def fake_pipeline(argv):
        calls.append(argv)
        return 0

    result = rlqb.run_pipeline_stage(
        ["cli_helper", "json_formatter"], tmp_path, 5, mock=True, in_process=fake_pipeline
    )

    assert result["ok"] is True
    assert [row["exit"] for row in result["rows"]] == [0, 0]
    assert calls[0][0] == "--mock"
    assert any("cli_helper.yaml" in arg for arg in calls[0])
    assert str(tmp_path / "build" / "cli_helper") in calls[0]


def test_a_failing_pipeline_is_a_problem(tmp_path):
    result = rlqb.run_pipeline_stage(
        ["cli_helper"], tmp_path, 5, mock=True, in_process=lambda argv: 1
    )

    assert result["ok"] is False
    assert result["problems"] == ["cli_helper: pipeline exited 1"]


def test_filter_audit_regates_produced_rows(tmp_path):
    write_jsonl(tmp_path / "build" / "cli_helper" / "train.jsonl", [valid_cli_row()])

    result = rlqb.filter_audit(["cli_helper"], tmp_path)

    assert result["ok"] is True
    assert result["rows"][0]["checked"] == 1
    assert result["rows"][0]["failed"] == 0


def test_filter_audit_flags_invalid_rows(tmp_path):
    bad = {**valid_cli_row(), "response": "rm -rf /"}
    write_jsonl(tmp_path / "build" / "cli_helper" / "train.jsonl", [bad])

    result = rlqb.filter_audit(["cli_helper"], tmp_path)

    assert result["ok"] is False
    assert result["rows"][0]["failed"] == 1
    assert "blocked_substring" in result["rows"][0]["reasons"]
    assert "failed the deterministic rules" in result["problems"][0]


def test_filter_audit_labels_missing_output(tmp_path):
    result = rlqb.filter_audit(["regex_builder"], tmp_path)

    assert result["ok"] is True
    assert result["rows"][0]["label"] == "unmeasured: no dataset output for regex_builder"


def test_mock_export_writes_planned_metadata_without_sizes(tmp_path):
    result = rlqb.export_stage(["q4_k_m", "q8_0"], tmp_path, mock=True)

    assert result["ok"] is True
    payload = json.loads((tmp_path / "artifacts" / "live-build" / "variants.json").read_text(encoding="utf-8"))
    assert payload["mock"] is True
    for variant in payload["variants"]:
        assert variant["artifact_bytes"] is None
        assert variant["output_file_size"] is None
        assert variant["label"].startswith("unmeasured:")
        plan = json.loads(
            (tmp_path / "artifacts" / "live-build" / variant["quant_type"] / "quantize_plan.json").read_text(
                encoding="utf-8"
            )
        )
        assert plan["status"] == "planned"
        assert plan["output_file_size"] is None


def test_a_full_mock_build_passes_every_stage(tmp_path):
    parser = rlqb.build_parser()
    args = parser.parse_args(["--mock", "--work-dir", str(tmp_path)])
    args.tasks = list(rlqb.TASKS)
    args.variants = list(rlqb.VARIANTS)

    report = rlqb.build(
        args, in_process=lambda argv: 0
    )

    assert report["ok"] is True
    assert set(report["stages"]) == set(rlqb.STAGES)
    assert all(entry.get("ok") for entry in report["stages"].values())


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rlqb.main(["--dry-run", "--work-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "teacher:" in out
    assert "export:" in out


def test_main_mock_writes_the_report(tmp_path, monkeypatch):
    monkeypatch.setattr(
        rlqb,
        "run_pipeline_stage",
        lambda *a, **k: {"rows": [], "problems": [], "ok": True},
    )

    code = rlqb.main(["--mock", "--work-dir", str(tmp_path)])

    assert code == 0
    payload = json.loads((tmp_path / rlqb.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True


def test_unknown_task_variant_and_bad_count_are_rejected():
    with pytest.raises(SystemExit):
        rlqb.main(["--mock", "--tasks", "nope"])
    with pytest.raises(SystemExit):
        rlqb.main(["--mock", "--variants", "q2_k"])
    with pytest.raises(SystemExit):
        rlqb.main(["--mock", "--count", "0"])


def test_a_pipeline_system_exit_is_captured_not_propagated(tmp_path):
    def pipeline_that_errors(argv):
        raise SystemExit(2)

    result = rlqb.run_pipeline_stage(
        ["cli_helper"], tmp_path, 5, mock=True, in_process=pipeline_that_errors
    )

    assert result["ok"] is False
    assert result["rows"][0]["exit"] == 2
    assert result["problems"] == ["cli_helper: pipeline exited 2"]


def test_drive_prefix_is_honoured_without_a_platform_drive():
    from pathlib import PurePosixPath

    # POSIX has no drive concept: the prefix is read from the text so the
    # storage policy behaves the same on Linux CI as on the workstation.
    assert rlqb.drive_problems(PurePosixPath("C:/temp")) == [
        "C:/temp: routed to C:, not ['D:']"
    ]
    assert rlqb.drive_problems(PurePosixPath("D:/Weightless")) == []
    assert rlqb.drive_problems(PurePosixPath("relative/dir")) == []
    assert rlqb.drive_problems(PurePosixPath("C:")) == ["C:: routed to C:, not ['D:']"]
