"""Offline tests for the evaluation and parity runner."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts import eval_model as em
from scripts import run_eval_parity_check as rep
from scripts.filter_data import RowValidator
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "golden"


def args_for(*extra: str):
    return rep.build_parser().parse_args(list(extra))


def task_config(name: str = "cli_helper"):
    return load_task_config(REPO_ROOT / "configs" / "tasks" / f"{name}.yaml")


def test_defaults_route_heavy_data_to_d():
    args = args_for()

    assert args.work_dir == Path(r"D:\Weightless\v0.1.0")
    assert args.ollama_dir == Path(r"D:\OllamaModels")
    assert args.golden_dir == GOLDEN
    assert rep.selected_tasks(args) == list(rep.TASKS)
    assert rep.selected_variants(args) == list(rep.VARIANTS)


def test_an_unknown_task_is_rejected():
    with pytest.raises(ValueError, match="unknown task"):
        rep.selected_tasks(args_for("--tasks", "cli_helper,nope"))


def test_an_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="unknown variant"):
        rep.selected_variants(args_for("--variants", "q4_k_m,q2_k"))


def test_candidate_specs_map_variants_to_models():
    mapping = rep.parse_candidates(["q4_k_m=weightless-v6-q4", "q8_0=weightless-v6-q8"])

    assert mapping == {"q4_k_m": "weightless-v6-q4", "q8_0": "weightless-v6-q8"}


def test_a_bad_candidate_spec_is_rejected():
    with pytest.raises(ValueError, match="VARIANT=MODEL"):
        rep.parse_candidates(["q4_k_m"])


def test_a_c_work_dir_fails_outside_mock():
    result = rep.check_storage(
        Path(r"C:\temp\weightless"), Path(r"D:\OllamaModels"), mock=False
    )

    assert result["ok"] is False
    assert "C:" in result["problems"][0]


def test_a_c_work_dir_is_labelled_in_mock():
    result = rep.check_storage(
        Path(r"C:\temp\weightless"), Path(r"D:\OllamaModels"), mock=True
    )

    assert result["ok"] is True
    assert result["labels"][0]["label"].startswith("mock:")


def test_d_paths_are_accepted():
    result = rep.check_storage(
        Path(r"D:\Weightless\v0.1.0"), Path(r"D:\OllamaModels"), mock=False
    )

    assert result["ok"] is True


def test_a_c_ollama_dir_fails_outside_mock():
    result = rep.check_storage(
        Path(r"D:\Weightless\v0.1.0"), Path(r"C:\OllamaModels"), mock=False
    )

    assert result["ok"] is False
    assert "C:" in result["problems"][0]


def test_the_real_gitignore_ignores_weights_and_run_dirs():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert rep.gitignore_problems(text) == []
    for pattern in ("*.gguf", "*.safetensors", "*.bin", "*.pt", "runs/", "artifacts/"):
        assert pattern in text.splitlines()
    for cache in (".hf_cache/", "hf-cache/"):
        assert cache in text.splitlines()


def test_a_gitignore_missing_patterns_is_flagged():
    problems = rep.gitignore_problems("runs/\n")

    for pattern in ("*.gguf", "*.safetensors", "*.bin", "*.pt", "artifacts/", "data/"):
        assert f"missing .gitignore pattern: {pattern}" in problems


def test_the_stripping_self_check_passes():
    assert rep.stripping_self_check()["ok"] is True


def test_a_fenced_predictor_is_stripped_before_scoring():
    raw = "```bash\nfind . -type f\n```"

    assert rep.stripped(lambda prompt: raw)("p") == "find . -type f"


def test_a_think_block_is_stripped_before_scoring():
    raw = rep.THINK_OPEN + "weigh this" + rep.THINK_CLOSE + "find . -type f"

    assert rep.stripped(lambda prompt: raw)("p") == "find . -type f"


def test_golden_fixtures_pass_their_task_rules():
    for name in rep.TASKS:
        config = task_config(name)
        validator = RowValidator(config, dedupe=False)
        rows = em.load_golden_rows(GOLDEN / f"{name}.jsonl")

        assert rows, name
        assert [validator.validate(row) for row in rows] == [None] * len(rows), name


def test_a_bad_predictor_is_reported_as_a_golden_regression():
    config = task_config("cli_helper")

    result = rep.golden_stage(
        [("cli_helper", config)],
        ["q4_k_m"],
        GOLDEN,
        lambda variant, cfg, stage, rows=None: (lambda prompt: "rm -rf /"),
        mock=False,
    )

    candidate = result["per_task"][0]["candidates"][0]
    assert candidate["verifier_pass"] == 0
    assert candidate["regressions"] == candidate["total"] > 0
    assert result["regressions"] > 0


def test_fail_on_regression_gates_the_report(tmp_path):
    def bad(variant, config, stage, rows=None):
        return lambda prompt: "rm -rf /"

    base = ["--mock", "--work-dir", str(tmp_path), "--golden-dir", str(GOLDEN)]
    loose = rep.build(args_for(*base), predictor_for=bad)
    strict = rep.build(args_for(*base, "--fail-on-regression"), predictor_for=bad)

    assert loose["regressions"] > 0
    assert loose["ok"] is True
    assert strict["ok"] is False


def test_parity_counts_regressions_against_the_q8_reference():
    config = task_config("cli_helper")

    def factory(variant, cfg, stage, rows=None):
        if variant == "q8_0":
            return lambda prompt: em.MOCK_SUITE_RESPONSES[cfg.task_type]
        return lambda prompt: "rm -rf /"

    result = rep.heldout_stage(
        [("cli_helper", config)],
        ["q4_k_m", "q8_0"],
        factory,
        mock=True,
        test_data_dir=None,
    )

    entry = result["per_task"][0]
    assert entry["parity_reference"] == "student-q8_0"
    assert entry["parity"][0]["name"] == "student-q4_k_m"
    assert entry["parity"][0]["verifier_regressions"] > 0
    assert result["parity_regressions"] > 0


def test_heldout_without_data_is_unmeasured_and_number_free():
    config = task_config("cli_helper")

    result = rep.heldout_stage(
        [("cli_helper", config)],
        ["q4_k_m"],
        lambda *args, **kwargs: None,
        mock=False,
        test_data_dir=None,
    )

    entry = result["per_task"][0]
    assert entry["measured"] is False
    assert entry["label"].startswith("unmeasured:")
    assert entry["rows"] is None
    assert entry["candidates"] == [] and entry["parity"] == []


def test_golden_without_a_model_is_unmeasured():
    config = task_config("cli_helper")

    result = rep.golden_stage(
        [("cli_helper", config)],
        ["q4_k_m"],
        GOLDEN,
        lambda *args, **kwargs: None,
        mock=False,
    )

    candidate = result["per_task"][0]["candidates"][0]
    assert candidate["measured"] is False
    assert candidate["label"].startswith("unmeasured:")


def test_mock_main_writes_a_labelled_report(tmp_path, capsys):
    code = rep.main(["--mock", "--work-dir", str(tmp_path)])

    assert code == 0
    reports = list((tmp_path / "reports" / "eval-parity").glob("eval-parity-*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["note"] == rep.MOCK_LABEL
    assert payload["stripping"]["ok"] is True
    assert payload["golden"]["measured"] is False
    assert payload["golden"]["label"] == rep.MOCK_LABEL
    assert payload["heldout"]["measured"] is False
    assert all(entry["label"] == rep.MOCK_LABEL for entry in payload["golden"]["per_task"])
    assert all(entry["label"] == rep.MOCK_LABEL for entry in payload["heldout"]["per_task"])
    assert payload["paths"]["ok"] is True
    # A C: work dir is only possible on Windows; there it must be labelled.
    if os.name == "nt":
        assert payload["paths"]["labels"]
    assert "Weightless evaluation and parity check" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rep.main(["--dry-run", "--mock", "--work-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "eval_model.py --task-config" in out
    assert "parity:" in out


def test_a_missing_golden_dir_fails(tmp_path):
    code = rep.main(
        [
            "--mock",
            "--work-dir",
            str(tmp_path),
            "--golden-dir",
            str(tmp_path / "empty"),
        ]
    )

    assert code == 1
    payload = json.loads(
        next((tmp_path / "reports" / "eval-parity").glob("eval-parity-*.json")).read_text(
            encoding="utf-8"
        )
    )
    assert payload["ok"] is False
    assert any("golden file not found" in problem for problem in payload["problems"])
