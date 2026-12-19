"""Offline tests for the dry-run student CLI wrapper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import weightless_cli as wc

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def fake_inference(monkeypatch, answer: str) -> None:
    monkeypatch.setattr(
        wc, "infer", lambda prompt, model_path, max_tokens: answer
    )


def run_cli(monkeypatch, capsys, answer: str, *extra: str) -> tuple[int, dict]:
    fake_inference(monkeypatch, answer)
    code = wc.main(
        [
            "--prompt", "list log files",
            "--model-path", str(Path("model.gguf")),
            "--allow-c-drive",
            "--json",
            *extra,
        ]
    )
    return code, json.loads(capsys.readouterr().out)


def test_a_valid_answer_passes_and_is_never_executed(monkeypatch, capsys):
    code, result = run_cli(monkeypatch, capsys, "find . -name '*.log'")

    assert code == 0
    assert result["passed"] is True
    assert result["verdict"] == "pass"
    assert result["executed"] is False


def test_think_and_fences_are_stripped(monkeypatch, capsys):
    noisy = THINK_OPEN + "plan" + THINK_CLOSE + "\n```bash\nfind . -name '*.log'\n```"

    code, result = run_cli(monkeypatch, capsys, noisy)

    assert code == 0
    assert result["raw_changed"] is True
    assert result["sanitized"] == "find . -name '*.log'"
    assert result["passed"] is True


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("rm -rf /", "blocked_substring"),
        ("find .\nfind /", "multi_line"),
        ("frobnicate --help", "disallowed_first_token"),
    ],
)
def test_bad_answers_are_rejected_with_a_reason(monkeypatch, capsys, answer, reason):
    code, result = run_cli(monkeypatch, capsys, answer)

    assert code == 1
    assert result["passed"] is False
    assert result["verdict"].startswith(reason)


def test_shell_pipeline_rules_apply_too(monkeypatch, capsys):
    code, result = run_cli(
        monkeypatch, capsys, "find . | head", "--task", "shell_pipeline_v1"
    )
    assert code == 0
    assert result["passed"] is True

    code, result = run_cli(
        monkeypatch, capsys, "find . | sudo tee x", "--task", "shell_pipeline_v1"
    )
    assert code == 1
    assert result["verdict"].startswith("blocked_substring")


def test_mock_mode_is_offline_and_labelled(capsys):
    code = wc.main(["--prompt", "list files", "--mock"])

    assert code in (0, 1)
    assert "dry-run: not executed" in capsys.readouterr().err


def test_the_default_model_lives_on_d():
    assert str(wc.DEFAULT_MODEL_PATH).upper().startswith("D:")
    assert "q4_k_m" in wc.DEFAULT_MODEL_PATH.name


def test_the_model_path_policy_rejects_c_for_real_runs(capsys):
    from pathlib import Path as P

    assert wc.path_problems(P(r"C:\models\x.gguf"), mock=False)
    assert wc.path_problems(P(r"C:\models\x.gguf"), mock=True) == []
    assert "mock: C: path allowed" in capsys.readouterr().err


def test_a_c_model_path_is_a_parser_error_without_allowance(capsys):
    code = wc.main(["--prompt", "x", "--model-path", r"C:\models\x.gguf"])

    assert code == 2
    assert "routed to C:" in capsys.readouterr().err
