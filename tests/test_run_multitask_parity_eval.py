"""Offline tests for the multitask parity entry point."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import run_multitask_parity_eval as rmpe
from scripts.run_eval_parity_check import gitignore_problems

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "golden"


def args_for(*extra: str):
    return rmpe.build_parser().parse_args(list(extra))


def test_defaults_route_heavy_data_to_d():
    args = args_for()

    assert args.work_dir == Path(r"D:\Weightless\v0.1.0")
    assert args.ollama_dir == Path(r"D:\OllamaModels")
    assert args.golden_dir == GOLDEN
    assert rmpe.selected_tasks(args) == list(rmpe.TASKS)
    assert rmpe.selected_variants(args) == list(rmpe.VARIANTS)


def test_an_unknown_task_is_rejected():
    with pytest.raises(ValueError, match="unknown task"):
        rmpe.selected_tasks(args_for("--tasks", "cli_helper,nope"))


def test_mock_main_writes_the_multitask_report(tmp_path, capsys):
    code = rmpe.main(["--mock", "--work-dir", str(tmp_path)])

    assert code == 0
    reports = list(
        (tmp_path / "reports" / "eval-parity").glob("multitask-parity-eval-*.json")
    )
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["golden"]["label"] == rmpe.MOCK_LABEL
    assert payload["heldout"]["label"] == rmpe.MOCK_LABEL
    assert "Weightless evaluation and parity check" in capsys.readouterr().out


def test_the_multitask_entry_point_uses_its_own_report_prefix(tmp_path):
    rmpe.main(["--mock", "--work-dir", str(tmp_path)])

    names = [path.name for path in (tmp_path / "reports" / "eval-parity").iterdir()]
    assert any(name.startswith("multitask-parity-eval-") for name in names)
    assert not any(name.startswith("eval-parity-") for name in names)


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rmpe.main(["--dry-run", "--mock", "--work-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "eval_model.py --task-config" in out


def test_golden_regressions_fail_with_fail_on_regression(tmp_path):
    def bad(variant, config, stage, rows=None):
        return lambda prompt: "rm -rf /"

    report = rmpe.build(
        args_for("--mock", "--work-dir", str(tmp_path), "--fail-on-regression"),
        predictor_for=bad,
    )

    assert report["regressions"] > 0
    assert report["ok"] is False


def test_golden_regressions_are_recorded_without_the_flag(tmp_path):
    def bad(variant, config, stage, rows=None):
        return lambda prompt: "rm -rf /"

    report = rmpe.build(
        args_for("--mock", "--work-dir", str(tmp_path)), predictor_for=bad
    )

    assert report["regressions"] > 0
    assert report["ok"] is True


def test_a_c_work_dir_fails_outside_mock():
    report = rmpe.build(
        args_for("--work-dir", r"C:\temp\weightless", "--golden-dir", str(GOLDEN))
    )

    assert report["paths"]["ok"] is False
    assert "C:" in report["paths"]["problems"][0]


def test_a_c_work_dir_is_labelled_in_mock():
    report = rmpe.build(args_for("--mock", "--work-dir", r"C:\temp\weightless"))

    assert report["paths"]["ok"] is True
    assert report["paths"]["labels"][0]["label"].startswith("mock:")


def test_the_real_gitignore_ignores_weights_and_run_dirs():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert gitignore_problems(text) == []
    for pattern in ("*.gguf", "*.safetensors", "*.bin", "*.pt", "runs/", "artifacts/"):
        assert pattern in text.splitlines()
