"""Offline tests for the single-prompt inference runner."""

from __future__ import annotations

import builtins

import pytest

from runtime import runner


def test_clean_command_strips_fences_and_keeps_first_line():
    assert runner.clean_command("```bash\nfind . -name '*.log'\nls\n```") == "find . -name '*.log'"
    assert runner.clean_command("`df -h`") == "df -h"
    assert runner.clean_command(" \n ") == ""


def test_infer_mock_is_offline_and_returns_safe_command():
    command = runner.infer("Find all .log files larger than 100MB", None, 64, True)
    assert command.startswith("find")
    assert "`" not in command
    assert "\n" not in command


def test_main_mock_prints_only_command(capsys):
    code = runner.main(["--mock", "--prompt", "show processes"])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.strip().startswith("ps ")
    assert captured.err == ""


def test_model_path_required_without_mock(capsys):
    code = runner.main(["--prompt", "anything"])
    captured = capsys.readouterr()
    assert code == 1
    assert "--model-path" in captured.err


def test_missing_model_path_reports_error(tmp_path, capsys):
    code = runner.main(["--prompt", "anything", "--model-path", str(tmp_path / "nope")])
    assert code == 1
    assert "model path not found" in capsys.readouterr().err


def test_local_generate_error_is_actionable(monkeypatch, tmp_path):
    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "transformers":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    with pytest.raises(runner.RunnerError, match="--mock"):
        runner.local_generate("prompt", tmp_path, 8)

def test_non_gguf_model_file_is_rejected_clearly(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"x")
    with pytest.raises(runner.RunnerError, match="unsupported model file") as excinfo:
        runner.infer("anything", weights, 8, mock=False, device="cpu")
    assert ".gguf" in str(excinfo.value)
