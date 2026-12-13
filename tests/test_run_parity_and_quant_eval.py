"""Offline tests for the parity and quantization evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts import run_parity_and_quant_eval as rpq

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "golden"


def args_for(*extra: str):
    return rpq.build_parser().parse_args(list(extra))


def stub_runner(code: int = 0):
    calls: list[list[str]] = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=code)

    return runner, calls


def test_defaults_route_heavy_data_to_d():
    args = args_for()

    assert args.work_dir == Path(r"D:\Weightless\v0.1.0")
    assert args.ollama_dir == Path(r"D:\OllamaModels")
    assert args.golden_dir == GOLDEN
    assert args.benchmarks_dir == REPO_ROOT / "artifacts" / "benchmarks"
    assert args.tasks == "cli_helper,json_formatter,regex_builder"
    assert args.variants == "q4_k_m,q8_0"
    assert rpq.resolve_output_dir(args) == (
        Path(r"D:\Weightless\v0.1.0") / "reports" / "parity-quant-eval"
    )


def test_an_unknown_variant_exits_2(tmp_path, capsys):
    runner, _ = stub_runner()

    code = rpq.main(["--mock", "--variants", "nope"], runner=runner)

    assert code == 2
    assert "unknown variant" in capsys.readouterr().err


def test_a_c_work_dir_fails_outside_mock(tmp_path):
    runner, _ = stub_runner()

    report = rpq.build(
        args_for(
            "--work-dir", r"C:\temp\weightless",
            "--benchmarks-dir", str(tmp_path / "bench"),
        ),
        runner,
    )

    assert report["parity"]["paths"]["ok"] is False
    assert report["ok"] is False


def test_a_c_work_dir_is_labelled_in_mock(tmp_path):
    runner, _ = stub_runner()

    report = rpq.build(
        args_for(
            "--mock",
            "--work-dir", r"C:\temp\weightless",
            "--benchmarks-dir", str(tmp_path / "bench"),
        ),
        runner,
    )

    assert report["parity"]["paths"]["ok"] is True
    assert report["parity"]["paths"]["labels"][0]["label"].startswith("mock:")
    assert report["ok"] is True


def test_mock_labels_parity_and_does_not_run_profile(tmp_path):
    runner, calls = stub_runner()

    report = rpq.build(
        args_for("--mock", "--benchmarks-dir", str(tmp_path / "bench")), runner
    )

    assert report["parity"]["golden"]["label"] == rpq.rep.MOCK_LABEL
    assert report["parity"]["heldout"]["label"] == rpq.rep.MOCK_LABEL
    assert report["profile"]["label"].startswith("unmeasured:")
    assert report["profile"]["commands"]
    assert not [command for command in calls if command[1].endswith("profile_quants.py")]


def test_the_profile_command_covers_the_requested_quants(tmp_path):
    command = rpq.rsb.profile_commands(
        rpq.profile_args(args_for("--benchmarks-dir", str(tmp_path / "bench")))
    )[0]
    assert command[command.index("--quant") + 1] == "Q4_K_M,Q8_0"
    assert command[command.index("--model-dir") + 1] == str(
        Path(r"D:\Weightless\v0.1.0")
    )
    assert command[command.index("--report-dir") + 1] == str(tmp_path / "bench")


def test_mock_main_writes_the_combined_report(tmp_path):
    runner, _ = stub_runner()

    code = rpq.main(
        ["--mock", "--work-dir", str(tmp_path), "--benchmarks-dir", str(tmp_path / "bench")],
        runner=runner,
    )

    assert code == 0
    reports = list(tmp_path.glob("**/parity-quant-eval-*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload) >= {"parity", "profile", "tasks", "variants"}


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rpq.main(["--dry-run", "--mock", "--work-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "== parity evaluation ==" in out
    assert "== quantization profile ==" in out
    assert "profile_quants.py" in out


def test_real_mode_keeps_unmeasured_parity_rows_labelled(tmp_path):
    runner, _ = stub_runner()

    report = rpq.build(
        args_for(
            "--work-dir", str(tmp_path / "work"),
            "--benchmarks-dir", str(tmp_path / "bench"),
            "--golden-dir", str(GOLDEN),
        ),
        runner,
    )

    heldout = report["parity"]["heldout"]["per_task"][0]
    assert heldout["measured"] is False
    assert heldout["rows"] is None
    assert heldout["label"].startswith("unmeasured:")
    golden = report["parity"]["golden"]["per_task"][0]
    assert golden["candidates"][0]["label"].startswith("unmeasured:")


def test_golden_regressions_gate_the_combined_result(tmp_path):
    def bad(variant, config, stage, rows=None):
        return lambda prompt: "rm -rf /"

    base = ["--mock", "--benchmarks-dir", str(tmp_path / "bench")]
    loose = rpq.build(args_for(*base), stub_runner()[0], predictor_for=bad)
    strict = rpq.build(
        args_for(*base, "--fail-on-regression"), stub_runner()[0], predictor_for=bad
    )

    assert loose["parity"]["regressions"] > 0
    assert loose["ok"] is True
    assert strict["ok"] is False


def test_the_real_gitignore_ignores_weights_and_run_dirs():
    from scripts.run_eval_parity_check import gitignore_problems

    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert gitignore_problems(text) == []
    for pattern in ("*.gguf", "*.safetensors", "*.bin", "*.pt", "runs/", "artifacts/"):
        assert pattern in text.splitlines()
