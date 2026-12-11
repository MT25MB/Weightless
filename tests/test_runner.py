"""Offline tests for the single-prompt inference runner."""

from __future__ import annotations

import builtins
import json
import subprocess

import pytest

from runtime import runner


def test_clean_command_strips_fences_and_keeps_first_line():
    assert runner.clean_command("```bash\nfind . -name '*.log'\nls\n```") == "find . -name '*.log'"
    assert runner.clean_command("`df -h`") == "df -h"
    assert runner.clean_command(" \n ") == ""


def test_clean_command_strips_a_think_block():
    think_open = chr(60) + "think" + chr(62)
    think_close = chr(60) + "/think" + chr(62)
    raw = think_open + "reasoning line" + think_close + "\nfind . -type f"

    assert runner.clean_command(raw) == "find . -type f"


def test_clean_command_drops_an_unclosed_think_block():
    think_open = chr(60) + "think" + chr(62)
    raw = "find . -type f\n" + think_open + "still reasoning"

    assert runner.clean_command(raw) == "find . -type f"


def test_a_think_only_answer_is_empty():
    think_open = chr(60) + "think" + chr(62)
    think_close = chr(60) + "/think" + chr(62)

    assert runner.clean_command(think_open + "only reasoning" + think_close) == ""


def test_an_unexpected_gguf_completion_is_reported(monkeypatch, tmp_path):
    from types import SimpleNamespace

    class FakeLlama:
        def __init__(self, **kwargs):
            pass

        def create_completion(self, *args, **kwargs):
            return {}

    monkeypatch.setitem(
        __import__("sys").modules, "llama_cpp", SimpleNamespace(Llama=FakeLlama)
    )
    gguf = tmp_path / "student.gguf"
    gguf.write_bytes(b"x")

    with pytest.raises(runner.RunnerError, match="unexpected llama.cpp completion"):
        runner.infer("hi", gguf, 8, False, backend="llama_cpp", device="cpu")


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


def test_llama_cli_backend_runs_subprocess(monkeypatch, tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"x")
    monkeypatch.setattr(runner, "find_llama_cli", lambda: "C:/tools/llama-cli.exe")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(
            command, 0, "Request: hi\nCommand: find .\n", ""
        )

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    assert runner.infer("hi", gguf, 8, False, backend="llama_cli") == "find ."
    command = calls[0][0]
    assert command[0] == "C:/tools/llama-cli.exe"
    assert "-no-cnv" in command
    assert command[command.index("-n") + 1] == "8"


def test_llama_cli_missing_reports_error(monkeypatch, tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"x")
    monkeypatch.setattr(runner, "find_llama_cli", lambda: None)

    with pytest.raises(runner.RunnerError, match="llama-cli"):
        runner.infer("hi", gguf, 8, False, backend="llama_cli")


def test_llama_cli_prompt_echo_is_not_returned(monkeypatch, tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"x")
    monkeypatch.setattr(runner, "find_llama_cli", lambda: "llama-cli")

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 0, "Request: hi\nCommand:\nfind . -type f\n", ""
        )

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    assert runner.infer("hi", gguf, 8, False, backend="llama_cli") == "find . -type f"


def test_llama_server_backend_posts_completion(monkeypatch, tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"x")
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            return json.dumps({"content": "df -h"}).encode()

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        return FakeResponse()

    monkeypatch.setattr(runner.urllib.request, "urlopen", fake_urlopen)

    assert (
        runner.infer(
            "disk",
            gguf,
            8,
            False,
            backend="llama_server",
            server_url="http://127.0.0.1:8080",
        )
        == "df -h"
    )
    assert captured["url"] == "http://127.0.0.1:8080/completion"
    assert captured["payload"]["n_predict"] == 8
    assert captured["payload"]["temperature"] == 0


def test_llama_server_requires_url(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"x")

    with pytest.raises(runner.RunnerError, match="server-url"):
        runner.local_generate("hi", gguf, 8, backend="llama_server")


def test_resolve_backend_prefers_available_tools(monkeypatch, tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"x")

    monkeypatch.setattr(
        runner, "module_available", lambda name: name == "llama_cpp"
    )
    assert runner.resolve_backend(gguf) == "llama_cpp"

    monkeypatch.setattr(runner, "module_available", lambda name: False)
    monkeypatch.setattr(runner, "find_llama_cli", lambda: "/usr/bin/llama-cli")
    assert runner.resolve_backend(gguf) == "llama_cli"

    monkeypatch.setattr(runner, "find_llama_cli", lambda: None)
    assert runner.resolve_backend(gguf, server_url="http://x") == "llama_server"
    assert runner.resolve_backend(gguf) == "llama_cpp"
    assert runner.resolve_backend(tmp_path) == "transformers"


def test_an_oversized_server_response_is_rejected(monkeypatch):
    class FakeResponse:
        def read(self, limit=-1):
            return b"x" * (limit if limit and limit != -1 else 10)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(runner, "MAX_RESPONSE_BYTES", 16, raising=False)
    monkeypatch.setattr(runner.urllib.request, "urlopen", lambda request, timeout=None: FakeResponse())

    with pytest.raises(runner.RunnerError, match="exceeds"):
        runner._llama_server_generate("http://127.0.0.1:1", "p", 8)
