"""Unit tests for offline/mock generation, prompt formatting, and resume logic."""

from __future__ import annotations

import argparse
import json

import pytest

from scripts import filter_data
from scripts import generate_data as gd
from weightless.task_schema import load_task_config, load_teacher_config


@pytest.fixture
def config():
    return load_task_config()


def test_mock_mode_deterministic_and_never_uses_network(config, monkeypatch):
    def network_guard(url, payload):
        raise AssertionError("mock mode must not open a network connection")

    monkeypatch.setattr(gd, "request_completion", network_guard)

    def generate_all():
        return [
            gd.generate_response(
                gd.format_teacher_prompt(config, prompt),
                mock=True,
                endpoint="http://127.0.0.1:1",
                model="mock-teacher",
                seed=42,
            )
            for prompt in gd.expand_seed_prompts(config.seed_prompts, 7, 42)
        ]

    assert generate_all() == generate_all()


def test_mock_responses_pass_filter_rules(config):
    validator = filter_data.RowValidator(config)
    for prompt in gd.expand_seed_prompts(config.seed_prompts, 10, 42):
        row = {
            "prompt": prompt,
            "response": gd.deterministic_mock_response(gd.format_teacher_prompt(config, prompt)),
            "task_id": config.task_id,
            "teacher_model": "mock-teacher",
        }
        assert validator.validate(row) is None


def test_prompt_formatting_uses_task_template(config):
    formatted = gd.format_teacher_prompt(config, "show disk usage")
    assert "Request: show disk usage" in formatted
    assert "Output ONLY a single Linux/POSIX shell command" in formatted
    assert "{prompt}" not in formatted


def test_prompt_expansion_is_deterministic_and_distinct(config):
    first = gd.expand_seed_prompts(config.seed_prompts, 60, 42)
    assert first == gd.expand_seed_prompts(config.seed_prompts, 60, 42)
    assert len(set(first)) == 60
    assert "[variant 1]" in first[-1]


def test_build_request_supports_both_endpoint_styles(config):
    url, payload = gd.build_request("http://localhost:8000/v1/", "teacher", "hello", 7)
    assert url == "http://localhost:8000/v1/chat/completions"
    assert payload["messages"][0]["content"] == "hello"
    assert payload["seed"] == 7
    assert gd.extract_response({"choices": [{"message": {"content": "find ."}}]}) == "find ."

    url, payload = gd.build_request("http://localhost:11434", "teacher", "hello", 7)
    assert url == "http://localhost:11434/api/generate"
    assert payload["prompt"] == "hello"
    assert payload["stream"] is False
    assert gd.extract_response({"response": "ps aux"}) == "ps aux"


def test_teacher_config_defaults_and_cli_overrides():
    teacher = load_teacher_config()
    args = argparse.Namespace(endpoint=None, model=None, seed=None)
    defaults = gd.resolve_settings(args, teacher)
    assert defaults.endpoint == "http://localhost:11434/v1"
    assert defaults.model == "qwen3.8:27b"
    assert defaults.seed == 42

    override = gd.resolve_settings(
        argparse.Namespace(endpoint="http://127.0.0.1:8000/v1", model="qwen3:30b-a3b", seed=7),
        teacher,
    )
    assert override.endpoint == "http://127.0.0.1:8000/v1"
    assert override.model == "qwen3:30b-a3b"
    assert override.seed == 7


def test_strip_think_tags_removes_reasoning_blocks():
    think_block = (
        "<thinking>\n"
        "I need to find log files over 100MB.\n"
        "First I'll use find with size and mtime filters.\n"
        "The command should be safe.\n"
        "</thinking>\n"
        "find . -type f -name '*.log' -size +100M -mtime -7\n"
    )
    assert gd.strip_think_tags(think_block) == "find . -type f -name '*.log' -size +100M -mtime -7"


def test_clean_response_think_strip_removes_blocks():
    think_block = (
        "<thinking>\n"
        "I need to list processes.\n"
        "</thinking>\n"
        "ps aux --sort=-%mem | head -n 10\n"
    )
    assert (
        gd.clean_response(think_block, think_strip=True)
        == "ps aux --sort=-%mem | head -n 10"
    )


def test_generate_response_uses_think_strip(monkeypatch):
    calls = []

    def fake_request(url, payload, timeout=None):
        calls.append(payload)
        return {"response": "ps aux"}

    monkeypatch.setattr(gd, "request_completion", fake_request)
    gd.generate_response(
        "teacher prompt",
        mock=False,
        endpoint="http://localhost:11434",
        model="m",
        seed=1,
        think_strip=True,
    )
    assert len(calls) == 1


def test_build_request_uses_teacher_sampling_settings():
    _, payload = gd.build_request(
        "http://localhost:11434/v1", "teacher", "hello", 42,
        num_ctx=2048, temperature=0.2,
    )
    assert payload["num_ctx"] == 2048
    assert payload["temperature"] == pytest.approx(0.2)
    assert payload["seed"] == 42

    _, native = gd.build_request(
        "http://localhost:11434", "teacher", "hello", 42,
        num_ctx=2048, temperature=0.2,
    )
    assert native["options"]["num_ctx"] == 2048
    assert native["options"]["temperature"] == pytest.approx(0.2)


def test_checkpoint_sidecar_records_progress(tmp_path, config):
    out = tmp_path / "raw.jsonl"
    summary = gd.generate_dataset(
        config,
        out_path=out,
        count=5,
        seed=42,
        endpoint="http://localhost:11434/v1",
        model="qwen2.5-coder:32b",
        mock=True,
        checkpoint_every=2,
    )
    checkpoint = out.with_name("raw.jsonl.checkpoint.json")
    progress = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert summary.generated == 5
    assert progress["rows_written"] == 5
    assert progress["model"] == "qwen2.5-coder:32b"
    assert len(out.read_text(encoding="utf-8").splitlines()) == 5


def test_response_cleanup_strips_fence_and_backticks():
    assert gd.clean_response("```bash\nfind .\n```") == "find ."
    assert gd.clean_response("`df -h`") == "df -h"


def test_retries_with_exponential_backoff(monkeypatch):
    calls: list[str] = []

    def flaky(url, payload, timeout=None):
        calls.append(url)
        if len(calls) < 3:
            raise OSError("transient failure")
        return {"response": "df -h"}

    monkeypatch.setattr(gd, "request_completion", flaky)
    delays: list[float] = []
    result = gd.generate_response(
        "teacher prompt",
        mock=False,
        endpoint="http://localhost:11434",
        model="m",
        seed=1,
        sleep_fn=delays.append,
    )

    assert result == "df -h"
    assert len(calls) == 3
    assert delays == [0.25, 0.5]


def test_exhausted_retries_raise_generation_error(monkeypatch):
    def down(url, payload, timeout=None):
        raise OSError("server down")

    monkeypatch.setattr(gd, "request_completion", down)
    with pytest.raises(gd.GenerationError, match="after 3 attempts"):
        gd.generate_response(
            "teacher prompt",
            mock=False,
            endpoint="http://localhost:11434",
            model="m",
            seed=1,
            sleep_fn=lambda _: None,
        )


def test_resume_skips_existing_prompts_and_is_idempotent(tmp_path, config, capsys):
    out = tmp_path / "raw.jsonl"
    first_prompt = gd.expand_seed_prompts(config.seed_prompts, 3, 42)[0]
    out.write_text(
        json.dumps(
            {
                "task_id": config.task_id,
                "teacher_model": "mock-teacher",
                "prompt": first_prompt,
                "response": gd.deterministic_mock_response(first_prompt),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    args = ["--mock", "--out", str(out), "--count", "3", "--seed", "42"]
    assert gd.main(args) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["prompt"] == first_prompt
    assert len({row["prompt"] for row in rows}) == 3

    assert gd.main(args) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3
    assert "already_present=3" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path):
    out = tmp_path / "nested" / "raw.jsonl"
    assert gd.main(["--mock", "--dry-run", "--out", str(out), "--count", "2"]) == 0
    assert not out.exists()
    assert not out.parent.exists()


def test_existing_prompt_loader_ignores_malformed_lines_and_normalizes(tmp_path):
    out = tmp_path / "raw.jsonl"
    out.write_text(
        '{"prompt": "abc"}\nnot-json\n{"prompt": "  ABC   "}\n{"response": "no prompt"}\n',
        encoding="utf-8",
    )
    assert gd.load_existing_prompts(out) == {filter_data.normalize_prompt("abc")}

def test_build_request_instruct_parameters():
    _, payload = gd.build_request(
        "http://localhost:11434/v1", "teacher", "hello", 42, enable_thinking=False
    )
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}

    _, native = gd.build_request(
        "http://localhost:11434", "teacher", "hello", 42, enable_thinking=False
    )
    assert native["think"] is False
    assert "chat_template_kwargs" not in native

    _, default = gd.build_request("http://localhost:11434/v1", "teacher", "hello", 42)
    assert "chat_template_kwargs" not in default

    _, enabled = gd.build_request(
        "http://localhost:11434", "teacher", "hello", 42, enable_thinking=True
    )
    assert "think" not in enabled


def test_teacher_config_enables_instruct_mode_by_default():
    teacher = load_teacher_config()
    assert teacher.enable_thinking is False
    assert teacher.num_ctx == 2048
