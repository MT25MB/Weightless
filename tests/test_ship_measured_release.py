"""Offline tests for the measured release and site publisher entry point."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts import ship_measured_release as smr
from scripts.run_eval_parity_check import MOCK_LABEL

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "golden"


def args_for(*extra: str):
    return smr.build_parser().parse_args(list(extra))


def stub_runner(code: int = 0):
    calls: list[list[str]] = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=code)

    return runner, calls


def test_defaults_route_heavy_data_to_d():
    args = args_for()

    assert args.model_dir == Path(r"D:\Weightless\v0.1.0")
    assert args.ollama_dir == Path(r"D:\OllamaModels")
    assert args.benchmarks_dir == REPO_ROOT / "artifacts" / "benchmarks"
    assert args.tasks == "cli_helper,json_formatter,regex_builder"
    assert args.variants == "q4_k_m,q8_0"


def test_quants_is_an_alias_of_variants():
    assert args_for("--quants", "q8_0").variants == args_for("--variants", "q8_0").variants


def test_an_unknown_task_exits_2(capsys):
    runner, _ = stub_runner()

    code = smr.main(["--mock", "--tasks", "nope"], runner=runner)

    assert code == 2
    assert "unknown task" in capsys.readouterr().err


def test_a_c_model_dir_fails_outside_mock(tmp_path):
    runner, _ = stub_runner()

    report = smr.build(
        args_for(
            "--model-dir", r"C:\temp\weightless",
            "--benchmarks-dir", str(tmp_path / "bench"),
            "--output-dir", str(tmp_path / "out"),
        ),
        runner,
    )

    assert report["parity"]["paths"]["ok"] is False
    assert report["tiers"]["stages"]["paths"]["ok"] is False
    assert report["ok"] is False


def test_a_c_model_dir_is_labelled_in_mock(tmp_path):
    runner, _ = stub_runner()

    report = smr.build(
        args_for(
            "--mock",
            "--model-dir", r"C:\temp\weightless",
            "--benchmarks-dir", str(tmp_path / "bench"),
            "--output-dir", str(tmp_path / "out"),
        ),
        runner,
    )

    assert report["parity"]["paths"]["labels"][0]["label"].startswith("mock:")
    assert report["tiers"]["stages"]["paths"]["labels"][0]["label"].startswith("mock:")
    assert report["ok"] is True


def test_mock_main_writes_the_ship_report(tmp_path):
    runner, _ = stub_runner()

    code = smr.main(
        ["--mock", "--output-dir", str(tmp_path), "--benchmarks-dir", str(tmp_path / "bench")],
        runner=runner,
    )

    assert code == 0
    reports = list(tmp_path.glob("ship-measured-release-*.json"))
    assert len(reports) == 1
    assert not list(tmp_path.glob("parity-tier-bench-*.json"))
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True


def test_mock_labels_both_halves(tmp_path):
    runner, _ = stub_runner()

    report = smr.build(
        args_for("--mock", "--benchmarks-dir", str(tmp_path / "bench")), runner
    )

    assert report["parity"]["golden"]["label"] == MOCK_LABEL
    assert report["parity"]["heldout"]["label"] == MOCK_LABEL
    assert report["tiers"]["stages"]["bench"]["label"].startswith("unmeasured:")
    assert report["tiers"]["stages"]["profile"]["label"].startswith("unmeasured:")


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = smr.main(["--dry-run", "--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "== parity evaluation ==" in out
    assert "== tier benchmarks ==" in out


def test_real_mode_keeps_unmeasured_rows_labelled_and_honest(tmp_path):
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

    report = smr.build(
        args_for(
            "--model-dir", str(tmp_path / "model"),
            "--benchmarks-dir", str(bench),
            "--output-dir", str(tmp_path / "out"),
            "--golden-dir", str(GOLDEN),
        ),
        runner,
    )

    assert report["tiers"]["stages"]["honesty"]["ok"] is False
    heldout = report["parity"]["heldout"]["per_task"][0]
    assert heldout["measured"] is False
    assert heldout["rows"] is None
    assert heldout["label"].startswith("unmeasured:")


def test_golden_regressions_gate_the_combined_result(tmp_path):
    def bad(variant, config, stage, rows=None):
        return lambda prompt: "rm -rf /"

    base = ["--mock", "--output-dir", str(tmp_path), "--benchmarks-dir", str(tmp_path / "bench")]
    loose = smr.build(args_for(*base), stub_runner()[0], predictor_for=bad)
    strict = smr.build(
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
