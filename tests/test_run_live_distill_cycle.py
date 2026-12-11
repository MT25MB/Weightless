"""Offline tests for the live distillation cycle runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import run_live_distill_cycle as rldc

REPO_ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra: str):
    return rldc.build_parser().parse_args(list(extra))


def test_defaults_route_heavy_data_to_d():
    args = args_for()

    assert args.work_dir == Path(r"D:\Weightless\v0.1.0")
    assert args.ollama_dir == Path(r"D:\OllamaModels")
    assert args.samples_per_task == rldc.DEFAULT_SAMPLES_PER_TASK
    assert args.tasks == "cli_helper,json_formatter,regex_builder"
    assert args.variants == "q4_k_m,q8_0"


def test_an_unknown_task_is_rejected():
    with pytest.raises(ValueError, match="unknown task"):
        rldc.split_list("cli_helper,nope", rldc.TASKS, "task")


def test_an_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="unknown variant"):
        rldc.split_list("q4_k_m,q2_k", rldc.VARIANTS, "variant")


def test_a_c_work_dir_fails_outside_mock():
    result = rldc.storage_stage(args_for("--work-dir", r"C:\temp\weightless"))

    assert result["ok"] is False
    assert "C:" in result["problems"][0]


def test_a_c_work_dir_is_labelled_in_mock():
    result = rldc.storage_stage(args_for("--mock", "--work-dir", r"C:\temp\weightless"))

    assert result["ok"] is True
    assert result["labels"][0]["label"].startswith("mock:")


def test_mock_cycle_logs_verifier_rejections(tmp_path):
    report = rldc.build(
        args_for(
            "--mock",
            "--work-dir", str(tmp_path),
            "--samples-per-task", "8",
        )
    )

    filter_stage = report["distill"]["stages"]["filter"]
    assert filter_stage["rejected"] > 0
    assert filter_stage["reasons"]
    assert report["distill"]["summary"]["kept"] > 0
    assert report["distill"]["stages"]["split"]["sizes"]["train"] > 0
    assert report["ok"] is True


def test_mock_training_and_teacher_are_labelled(tmp_path):
    report = rldc.build(
        args_for("--mock", "--work-dir", str(tmp_path), "--samples-per-task", "8")
    )

    assert report["distill"]["stages"]["teacher"]["label"].startswith("unmeasured:")
    assert report["distill"]["stages"]["train"]["label"].startswith("unmeasured:")
    assert report["export"]["mock"] is True


def test_mock_export_is_planned_without_sizes(tmp_path):
    rldc.build(args_for("--mock", "--work-dir", str(tmp_path), "--samples-per-task", "8"))

    payload = json.loads(
        (tmp_path / "artifacts" / "live-build" / "variants.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["mock"] is True
    assert [variant["quant_type"] for variant in payload["variants"]] == [
        "q4_k_m",
        "q8_0",
    ]
    assert all(variant["artifact_bytes"] is None for variant in payload["variants"])
    assert all(variant["export_status"] == "planned" for variant in payload["variants"])
    assert all(
        variant["label"].startswith("unmeasured:") for variant in payload["variants"]
    )


def test_main_writes_the_report_in_mock(tmp_path):
    code = rldc.main(
        ["--mock", "--work-dir", str(tmp_path), "--samples-per-task", "8"]
    )

    assert code == 0
    report_path = tmp_path / "reports" / "live-distill-cycle" / rldc.REPORT_NAME
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload) >= {"storage", "distill", "export"}


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rldc.main(["--dry-run", "--mock", "--work-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "80/10/10" in out
    assert "export: ['q4_k_m', 'q8_0']" in out


def test_samples_per_task_must_be_positive():
    with pytest.raises(ValueError, match="samples-per-task"):
        rldc.plan(args_for("--samples-per-task", "0"))


def test_the_real_gitignore_ignores_weights_and_run_dirs():
    from scripts.run_eval_parity_check import gitignore_problems

    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert gitignore_problems(text) == []
    for pattern in ("*.gguf", "*.safetensors", "*.bin", "*.pt", "runs/", "artifacts/"):
        assert pattern in text.splitlines()
