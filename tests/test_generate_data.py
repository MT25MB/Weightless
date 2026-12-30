"""Unit tests for offline/mock generation, prompt formatting, and resume logic."""

from __future__ import annotations

import argparse
import json
import urllib.error
from pathlib import Path

import pytest

from scripts import filter_data
from scripts import generate_data as gd
from weightless.task_schema import load_task_config, load_teacher_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "configs" / "tasks"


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
    assert url == "http://localhost:11434/api/chat"
    assert payload["messages"][0]["content"] == "hello"
    assert payload["stream"] is False
    assert gd.extract_response({"message": {"content": "ps aux"}}) == "ps aux"

    url, legacy = gd.build_request(
        "http://localhost:11434/api/generate", "teacher", "hello", 7
    )
    assert url == "http://localhost:11434/api/generate"
    assert legacy["prompt"] == "hello"
    assert gd.extract_response({"response": "ps aux"}) == "ps aux"


def test_generate_response_rejects_non_loopback_endpoint(config):
    """SSRF defense: a non-loopback teacher endpoint is refused before any network call."""
    with pytest.raises(gd.GenerationError, match="local-first policy"):
        gd.generate_response(
            "some prompt",
            mock=False,
            endpoint="http://evil.example.com/api/chat",
            model="teacher",
            seed=42,
        )


def test_teacher_config_defaults_and_cli_overrides():
    teacher = load_teacher_config()
    args = argparse.Namespace(endpoint=None, model=None, seed=None)
    defaults = gd.resolve_settings(args, teacher)
    assert defaults.endpoint == "http://localhost:11434"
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
        num_ctx=2048, temperature=0.7, top_p=0.8, presence_penalty=1.5,
    )
    assert payload["num_ctx"] == 2048
    assert payload["temperature"] == pytest.approx(0.7)
    assert payload["top_p"] == pytest.approx(0.8)
    assert payload["presence_penalty"] == pytest.approx(1.5)
    assert payload["seed"] == 42
    # top_k is an Ollama-native option; OpenAI-compatible servers do not take it.
    assert "top_k" not in payload

    _, native = gd.build_request(
        "http://localhost:11434", "teacher", "hello", 42,
        num_ctx=2048, temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5,
    )
    assert native["options"]["num_ctx"] == 2048
    assert native["options"]["temperature"] == pytest.approx(0.7)
    assert native["options"]["top_p"] == pytest.approx(0.8)
    assert native["options"]["top_k"] == 20
    assert native["options"]["presence_penalty"] == pytest.approx(1.5)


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
    assert progress["schema_version"] == gd.CHECKPOINT_SCHEMA_VERSION
    assert progress["last_prompt"]
    assert len(out.read_text(encoding="utf-8").splitlines()) == 5
    # The sidecar is written to a temp file and swapped in, so a crash never
    # leaves a half-written checkpoint and no temp file survives a clean run.
    assert not checkpoint.with_name(checkpoint.name + ".tmp").exists()


def test_mock_dataset_run_is_reproducible(tmp_path, config):
    """Same seed and arguments produce byte-identical rows, checkpointing included."""
    outputs = []
    for name in ("first", "second"):
        out = tmp_path / name / "raw.jsonl"
        summary = gd.generate_dataset(
            config,
            out_path=out,
            count=8,
            seed=7,
            endpoint="http://localhost:11434/v1",
            model="teacher",
            mock=True,
            checkpoint_every=1,
        )
        assert summary.failed == 0
        assert summary.generated == 8
        outputs.append(out.read_text(encoding="utf-8"))
    assert outputs[0] == outputs[1]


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


def test_template_paraphrases_use_config_variations(config):
    variants = gd.template_paraphrases(config, "find log files", 3, 42)

    assert len(variants) == 3
    assert len(set(variants)) == 3
    assert all("find log files" in variant for variant in variants)
    assert variants == gd.template_paraphrases(config, "find log files", 3, 42)


def test_paraphrases_in_mock_mode_never_use_network(config, monkeypatch):
    def network_guard(*args, **kwargs):
        raise AssertionError("mock paraphrases must not open a network connection")

    monkeypatch.setattr(gd, "request_completion", network_guard)
    kwargs = {
        "mock": True,
        "endpoint": "http://127.0.0.1:1",
        "model": "mock-teacher",
    }
    first = gd.paraphrase_prompts(
        config, ["Find all .log files larger than 100MB"], 2, 42, **kwargs
    )
    second = gd.paraphrase_prompts(
        config, ["Find all .log files larger than 100MB"], 2, 42, **kwargs
    )

    assert first == second
    assert first == gd.template_paraphrases(
        config, "Find all .log files larger than 100MB", 2, 42
    )


def test_paraphrases_come_from_the_teacher_when_not_mock(config):
    seen: list[str] = []

    def fake_request(url, payload):
        seen.append(payload["messages"][0]["content"])
        return {
            "choices": [
                {"message": {"content": "  Please list every log file over 100 MB  "}}
            ]
        }

    variants = gd.paraphrase_prompts(
        config,
        ["Find all .log files larger than 100MB"],
        1,
        42,
        mock=False,
        endpoint="http://localhost:8000/v1",
        model="teacher",
        request_fn=fake_request,
        sleep_fn=lambda _: None,
    )

    assert variants == ["Please list every log file over 100 MB"]
    assert "Rewrite the request" in seen[0]


def test_paraphrases_fall_back_to_templates_on_teacher_error(config):
    def failing_request(url, payload):
        raise OSError("server down")

    variants = gd.paraphrase_prompts(
        config,
        ["Find log files"],
        2,
        42,
        mock=False,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=failing_request,
        sleep_fn=lambda _: None,
    )

    assert variants == gd.template_paraphrases(config, "Find log files", 2, 42)


def test_hard_prompts_are_deterministic_and_bounded(config):
    first = gd.build_hard_prompts(config, "list listening ports", 3, 7)

    assert first == gd.build_hard_prompts(config, "list listening ports", 3, 7)
    assert len(first) == 3
    assert len(set(first)) == 3
    assert all("list listening ports" in prompt for prompt in first)
    assert len(gd.build_hard_prompts(config, "x", 50, 7)) == len(
        gd.HARD_PROMPT_TEMPLATES["shell"]
    )


def test_hard_prompts_match_task_type(config):
    json_config = load_task_config(TASKS_DIR / "json_formatter.yaml")
    regex_config = load_task_config(TASKS_DIR / "regex_builder.yaml")

    shell = gd.build_hard_prompts(config, "same request", 5, 7)
    json_prompts = gd.build_hard_prompts(json_config, "same request", 5, 7)
    regex_prompts = gd.build_hard_prompts(regex_config, "same request", 5, 7)

    assert set(shell) != set(json_prompts)
    assert set(json_prompts) != set(regex_prompts)
    assert all(
        "Hard case (" in prompt for prompt in shell + json_prompts + regex_prompts
    )
    assert any("unsafe" in prompt for prompt in shell)
    assert any("ambiguous" in prompt for prompt in shell)
    assert any("schema" in prompt or "JSON" in prompt for prompt in json_prompts)
    assert any("anchor" in prompt for prompt in regex_prompts)


def test_generate_dataset_adds_paraphrases_and_hard_prompts(tmp_path, config):
    out = tmp_path / "raw.jsonl"

    summary = gd.generate_dataset(
        config,
        out_path=out,
        count=2,
        seed=42,
        endpoint="http://localhost:11434/v1",
        model="mock-teacher",
        mock=True,
        paraphrases=1,
        hard_prompts=1,
    )

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert summary.requested == 6
    assert summary.generated == 6
    assert len({row["prompt"] for row in rows}) == 6


def test_mine_failures_from_eval_report(tmp_path, config):
    report = tmp_path / "eval.json"
    report.write_text(
        json.dumps(
            {
                "per_example": [
                    {
                        "prompt": "Find log files",
                        "reference": "find . -name '*.log'",
                        "student": "bad",
                        "student_verifier_pass": False,
                        "student_verifier_reason": "multi_line",
                        "student_exact_match": False,
                    },
                    {
                        "prompt": "List ports",
                        "reference": "ss -ltn",
                        "student": "ss -ltn",
                        "student_verifier_pass": True,
                        "student_exact_match": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    failures = gd.load_failure_rows([report])
    training, tests = gd.mine_failure_examples(
        config,
        failures,
        mock=True,
        endpoint="http://127.0.0.1:1",
        model="mock-teacher",
        seed=42,
    )

    assert len(training) == 1
    assert training[0]["prompt"] == "Find log files"
    assert training[0]["source"] == "mined_failure"
    assert training[0]["failure_reason"] == "multi_line"
    assert tests[0]["expected_response"] == training[0]["response"]


def test_failure_hints_cover_known_reasons():
    assert "one line" in gd.failure_hint("multi_line")
    assert "JSON" in gd.failure_hint("missing_key:event")
    assert gd.failure_hint("unknown_reason") == gd.DEFAULT_FAILURE_HINT


def test_main_mines_rejected_rows_in_mock_mode(tmp_path, config, capsys):
    rejected = tmp_path / "rejected.jsonl"
    rejected.write_text(
        json.dumps(
            {
                "task_id": config.task_id,
                "teacher_model": "teacher",
                "prompt": "Find all .log files larger than 100MB",
                "response": "```bash\nfind . -name '*.log'\n```",
                "reject_reason": "markdown_fence",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "mined.jsonl"
    test_out = tmp_path / "mined_test.jsonl"
    args = [
        "--mock",
        "--count",
        "0",
        "--out",
        str(out),
        "--mine-failures",
        str(rejected),
        "--mine-test-out",
        str(test_out),
    ]

    assert gd.main(args) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["failure_reason"] == "markdown_fence"
    assert rows[0]["source"] == "mined_failure"
    tests = [
        json.loads(line) for line in test_out.read_text(encoding="utf-8").splitlines()
    ]
    assert tests[0]["prompt"] == rows[0]["prompt"]
    assert "mined_failures=1 examples=1" in capsys.readouterr().out

    # Mining the same failures again resumes instead of duplicating rows.
    assert gd.main(args) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1


def test_main_dry_run_does_not_write_mined_rows(tmp_path, config, capsys):
    rejected = tmp_path / "rejected.jsonl"
    rejected.write_text(
        json.dumps(
            {
                "task_id": config.task_id,
                "prompt": "Find log files",
                "response": "bad",
                "reject_reason": "multi_line",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "mined.jsonl"

    code = gd.main(
        ["--mock", "--dry-run", "--count", "0", "--out", str(out),
         "--mine-failures", str(rejected)]
    )

    assert code == 0
    assert not out.exists()
    assert "would mine 1 failure row" in capsys.readouterr().out


def test_strip_think_tags_handles_think_and_thinking():
    think_open = chr(60) + "think" + chr(62)
    think_close = chr(60) + "/think" + chr(62)
    thinking_open = chr(60) + "thinking" + chr(62)
    thinking_close = chr(60) + "/thinking" + chr(62)
    assert (
        gd.strip_think_tags(f"{think_open}\nhidden\n{think_close}\nfind . -type f")
        == "find . -type f"
    )
    assert (
        gd.strip_think_tags(f"{thinking_open}plan{thinking_close}\nps aux") == "ps aux"
    )


def test_strip_think_tags_removes_unclosed_blocks():
    think_open = chr(60) + "think" + chr(62)
    think_close = chr(60) + "/think" + chr(62)
    thinking_open = chr(60) + "thinking" + chr(62)

    # An unclosed block runs to the end of the output.
    assert gd.strip_think_tags(f"{think_open}still reasoning") == ""
    # Everything before the unclosed block is kept.
    assert gd.strip_think_tags(f"answer {thinking_open}more\nlines") == "answer"
    # Closed blocks are still removed in place.
    assert gd.strip_think_tags(f"{think_open}done{think_close}final") == "final"


def test_clean_response_strips_think_tag():
    think_open = chr(60) + "think" + chr(62)
    think_close = chr(60) + "/think" + chr(62)

    assert (
        gd.clean_response(f"{think_open}why{think_close}\ndf -h", think_strip=True)
        == "df -h"
    )


def test_chat_response_with_think_tags_is_stripped(monkeypatch):
    think_open = chr(60) + "think" + chr(62)
    think_close = chr(60) + "/think" + chr(62)

    def fake_request(url, payload, timeout=None):
        assert url == "http://localhost:11434/api/chat"
        return {"message": {"content": f"{think_open}hmm{think_close}\nss -ltn"}}

    monkeypatch.setattr(gd, "request_completion", fake_request)

    assert (
        gd.generate_response(
            "teacher prompt",
            mock=False,
            endpoint="http://localhost:11434",
            model="m",
            seed=1,
            think_strip=True,
        )
        == "ss -ltn"
    )


def test_build_request_sets_concise_token_limits():
    _, openai = gd.build_request(
        "http://localhost:8000/v1", "teacher", "hello", 1, max_tokens=64
    )
    assert openai["max_tokens"] == 64

    _, native = gd.build_request(
        "http://localhost:11434", "teacher", "hello", 1, max_tokens=64
    )
    assert native["options"]["num_predict"] == 64


def test_batching_checkpoints_each_batch(tmp_path, config):
    out = tmp_path / "raw.jsonl"

    summary = gd.generate_dataset(
        config,
        out_path=out,
        count=5,
        seed=42,
        endpoint="http://localhost:11434/v1",
        model="mock-teacher",
        mock=True,
        batch_size=2,
    )

    progress = json.loads(
        (tmp_path / "raw.jsonl.checkpoint.json").read_text(encoding="utf-8")
    )
    assert summary.generated == 5
    assert progress["batch_size"] == 2
    assert progress["batches_completed"] == 3
    assert progress["schema_version"] == gd.CHECKPOINT_SCHEMA_VERSION


def test_resume_skips_precheck_rejected_prompts(tmp_path, config):
    out = tmp_path / "raw.jsonl"
    calls = []

    def bad_teacher(url, payload):
        calls.append(payload)
        return {"response": "find .\nsecond line"}

    kwargs = {
        "out_path": out,
        "count": 2,
        "seed": 42,
        "endpoint": "http://localhost:11434",
        "model": "teacher",
        "request_fn": bad_teacher,
        "sleep_fn": lambda _: None,
    }

    first = gd.generate_dataset(config, **kwargs)
    assert first.generated == 0
    assert first.rejected == 2
    assert len(calls) == 2

    second = gd.generate_dataset(config, **kwargs)
    assert second.generated == 0
    assert second.rejected == 0
    assert second.already_rejected == 2
    assert len(calls) == 2

    progress = json.loads(
        (tmp_path / "raw.jsonl.checkpoint.json").read_text(encoding="utf-8")
    )
    assert len(progress["rejected"]) == 2

    retried = gd.generate_dataset(config, retry_rejected=True, **kwargs)
    assert retried.rejected == 2
    assert len(calls) == 4


def test_precheck_can_be_disabled(tmp_path, config):
    out = tmp_path / "raw.jsonl"

    def bad_teacher(url, payload):
        return {"response": "find .\nsecond line"}

    summary = gd.generate_dataset(
        config,
        out_path=out,
        count=2,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=bad_teacher,
        sleep_fn=lambda _: None,
        precheck=False,
    )

    assert summary.generated == 2
    assert summary.rejected == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2


def test_checkpoint_loader_tolerates_corrupt_file(tmp_path):
    out = tmp_path / "raw.jsonl"
    (tmp_path / "raw.jsonl.checkpoint.json").write_text("not json", encoding="utf-8")

    state = gd.load_generation_state(out)

    assert state.rejected == {}
    assert state.batches_completed == 0


def test_think_blocks_are_stripped_before_schema_validation(tmp_path):
    config = load_task_config(TASKS_DIR / "json_formatter.yaml")
    open_tag = chr(60) + "think" + chr(62)
    close_tag = chr(60) + "/think" + chr(62)

    def teacher(url, payload):
        return {
            "message": {
                "content": open_tag + "plan" + close_tag + '{"event": "x"}'
            }
        }

    summary = gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=1,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=teacher,
        sleep_fn=lambda _: None,
        think_strip=True,
        rejected_path=tmp_path / "rejected.jsonl",
    )

    assert summary.thinking_stripped == 1
    assert summary.rejected == 1
    rejected = json.loads(
        (tmp_path / "rejected.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert rejected["reject_reason"].startswith("missing_key")


def test_interrupted_run_resumes_without_duplicates(tmp_path, config):
    out = tmp_path / "raw.jsonl"
    calls = {"count": 0}

    def interrupting(url, payload):
        calls["count"] += 1
        if calls["count"] == 2:
            raise KeyboardInterrupt
        return {"message": {"content": "find . -maxdepth 1 -type f"}}

    with pytest.raises(KeyboardInterrupt):
        gd.generate_dataset(
            config,
            out_path=out,
            count=3,
            seed=42,
            endpoint="http://localhost:11434",
            model="teacher",
            request_fn=interrupting,
            sleep_fn=lambda _: None,
        )

    assert len(out.read_text(encoding="utf-8").splitlines()) == 1
    assert (tmp_path / "raw.jsonl.checkpoint.json").is_file()

    summary = gd.generate_dataset(
        config,
        out_path=out,
        count=3,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=lambda url, payload: {
            "message": {"content": "find . -maxdepth 1 -type f"}
        },
        sleep_fn=lambda _: None,
    )

    assert summary.already_present == 1
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert len({json.loads(line)["prompt"] for line in lines}) == 3


def test_num_ctx_cli_overrides_teacher(tmp_path, monkeypatch):
    captured = {}

    def fake_generate(*args, **kwargs):
        captured.update(kwargs)
        return gd.GenerationSummary(1, 0, 0, 0)

    monkeypatch.setattr(gd, "generate_dataset", fake_generate)

    code = gd.main(
        ["--mock", "--out", str(tmp_path / "raw.jsonl"), "--count", "1",
         "--num-ctx", "512"]
    )

    assert code == 0
    assert captured["num_ctx"] == 512


def test_num_ctx_must_be_positive(tmp_path):
    with pytest.raises(SystemExit):
        gd.main(
            ["--mock", "--out", str(tmp_path / "raw.jsonl"), "--num-ctx", "0"]
        )


def test_default_output_path_uses_storage(monkeypatch):
    captured = {}

    def fake_generate(*args, **kwargs):
        captured.update(kwargs)
        return gd.GenerationSummary(1, 0, 0, 0)

    monkeypatch.setattr(gd, "generate_dataset", fake_generate)

    assert gd.main(["--mock", "--count", "1"]) == 0
    assert captured["out_path"] == (
        gd.REPO_ROOT / "data" / "raw" / "cli_helper_v1.jsonl"
    )


def test_storage_paths_anchor_relative_and_keep_absolute(tmp_path):
    """Relative SSD paths resolve from the repo root; absolute ones pass through."""
    assert gd.resolve_storage_path(Path("data")) == gd.REPO_ROOT / "data"
    assert gd.resolve_storage_path(tmp_path) == tmp_path


def test_seed_prompt_cli_is_repeatable():
    args = gd.build_parser().parse_args(
        ["--seed-prompt", "one", "--seed-prompt", "two"]
    )

    assert args.seed_prompt == ["one", "two"]


def test_extra_seed_prompts_reach_expansion(tmp_path, config, monkeypatch):
    captured = {}

    def fake_expand(seeds, count, seed):
        captured["seeds"] = list(seeds)
        return ["find . -maxdepth 1 -type f"] * count

    monkeypatch.setattr(gd, "expand_seed_prompts", fake_expand)

    gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=2,
        seed=42,
        endpoint="http://localhost:11434/v1",
        model="mock-teacher",
        mock=True,
        extra_seeds=["check who owns port 8080"],
    )

    assert "check who owns port 8080" in captured["seeds"]


def test_summary_counts_thinking_stripped(tmp_path, config):
    think_open = chr(60) + "think" + chr(62)
    think_close = chr(60) + "/think" + chr(62)

    def teacher(url, payload):
        return {
            "message": {
                "content": (
                    f"{think_open}reasoning{think_close}\n"
                    "find . -maxdepth 1 -type f"
                )
            }
        }

    summary = gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=2,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=teacher,
        sleep_fn=lambda _: None,
        think_strip=True,
    )

    assert summary.thinking_stripped == 2
    assert summary.total_generated == 2
    assert summary.generated == 2
    rows = [
        json.loads(line)
        for line in (tmp_path / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all("reasoning" not in row["response"] for row in rows)


def test_summary_text_reports_each_counter():
    summary = gd.GenerationSummary(
        4,
        1,
        2,
        0,
        already_rejected=1,
        rejected=1,
        thinking_stripped=1,
        task_id="cli_helper_v1",
    )

    text = summary.summary_text()

    assert "task=cli_helper_v1" in text
    assert "total_generated=3" in text
    assert "thinking_stripped=1" in text
    assert "filtered_kept=2" in text
    assert "filtered_rejected=1" in text


def test_teacher_request_is_bounded_and_non_thinking():
    teacher = load_teacher_config()

    url, payload = gd.build_request(
        teacher.endpoint,
        teacher.model,
        "prompt",
        teacher.seed,
        num_ctx=teacher.num_ctx,
        temperature=teacher.temperature,
        top_p=teacher.top_p,
        top_k=teacher.top_k,
        presence_penalty=teacher.presence_penalty,
        max_tokens=teacher.max_tokens,
        enable_thinking=teacher.enable_thinking,
    )

    assert url == "http://localhost:11434/api/chat"
    assert payload["options"]["num_ctx"] == 2048
    assert payload["options"]["num_predict"] == 192
    assert payload["options"]["top_p"] == pytest.approx(0.8)
    assert payload["options"]["presence_penalty"] == pytest.approx(1.5)
    assert payload["think"] is False


def test_dataset_requests_carry_instruct_and_sampling_settings(tmp_path, config):
    """The config-level thinking and sampling settings reach the wire request."""
    captured: dict = {}

    def teacher(url, payload):
        captured.update(payload)
        return {"response": "find . -maxdepth 1 -type f"}

    summary = gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=1,
        seed=42,
        endpoint="http://localhost:11434/v1",
        model="teacher",
        request_fn=teacher,
        sleep_fn=lambda _: None,
        num_ctx=2048,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        presence_penalty=1.5,
        enable_thinking=False,
        think_strip=True,
    )

    assert summary.generated == 1
    assert captured["num_ctx"] == 2048
    assert captured["temperature"] == pytest.approx(0.7)
    assert captured["top_p"] == pytest.approx(0.8)
    assert captured["presence_penalty"] == pytest.approx(1.5)
    assert captured["chat_template_kwargs"] == {"enable_thinking": False}
    assert "top_k" not in captured


def test_paraphrase_request_is_bounded(config):
    captured = {}

    def fake_request(url, payload):
        captured.update(payload)
        return {"choices": [{"message": {"content": "rewritten request"}}]}

    gd.paraphrase_prompts(
        config,
        ["Find log files"],
        1,
        42,
        mock=False,
        endpoint="http://localhost:8000/v1",
        model="teacher",
        request_fn=fake_request,
        sleep_fn=lambda _: None,
        num_ctx=2048,
        temperature=0.2,
        max_tokens=64,
    )

    assert captured["num_ctx"] == 2048
    assert captured["max_tokens"] == 64
    assert captured["temperature"] == pytest.approx(0.2)


def test_mine_failure_request_is_bounded(config):
    captured = {}

    def fake_request(url, payload):
        captured.update(payload)
        return {"choices": [{"message": {"content": "find . -type f"}}]}

    gd.mine_failure_examples(
        config,
        [{"prompt": "p", "response": "bad", "reject_reason": "multi_line"}],
        mock=False,
        endpoint="http://localhost:8000/v1",
        model="teacher",
        seed=1,
        request_fn=fake_request,
        sleep_fn=lambda _: None,
        num_ctx=2048,
        max_tokens=64,
    )

    assert captured["num_ctx"] == 2048
    assert captured["max_tokens"] == 64


@pytest.mark.parametrize(
    ("config_name", "corrected"),
    [
        ("cli_helper.yaml", "find . -type f"),
        (
            "json_formatter.yaml",
            '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
        ),
        ("regex_builder.yaml", r"[a-z]+@[a-z]+\.[a-z]+"),
    ],
)
def test_mined_examples_are_task_valid(config_name, corrected):
    config = load_task_config(TASKS_DIR / config_name)

    def fake_request(url, payload):
        return {"choices": [{"message": {"content": corrected}}]}

    failures = [
        {
            "prompt": "original prompt",
            "response": "bad answer",
            "reject_reason": "multi_line",
        }
    ]

    training, tests = gd.mine_failure_examples(
        config,
        failures,
        mock=False,
        endpoint="http://localhost:8000/v1",
        model="teacher",
        seed=1,
        request_fn=fake_request,
        sleep_fn=lambda _: None,
    )

    assert len(training) == 1
    assert training[0]["task_id"] == config.task_id
    assert filter_data.RowValidator(config, dedupe=False).validate(training[0]) is None
    assert tests[0]["expected_response"] == corrected


def test_majority_response_picks_the_common_answer():
    chosen = gd.majority_response(["find  .", "find .", "grep x"], 0.5)

    assert chosen is not None
    assert chosen[0] == "find  ."
    assert chosen[1] == pytest.approx(2 / 3)
    assert gd.majority_response(["a", "b"], 1.0) is None
    assert gd.majority_response([], 0.5) is None


def test_multi_sample_majority_is_kept(tmp_path, config):
    answers = iter(["find . -type f", "find . -type f", "grep x ."])

    def teacher(url, payload):
        return {"message": {"content": next(answers)}}

    summary = gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=1,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=teacher,
        sleep_fn=lambda _: None,
        samples=3,
    )

    assert summary.generated == 1
    row = json.loads(
        (tmp_path / "raw.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert row["response"] == "find . -type f"
    assert row["sample_agreement"] == pytest.approx(2 / 3, abs=1e-3)


def test_multi_sample_inconsistency_is_rejected(tmp_path, config):
    answers = iter(["find . -type f", "find . -type d", "grep x ."])

    def teacher(url, payload):
        return {"message": {"content": next(answers)}}

    summary = gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=1,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=teacher,
        sleep_fn=lambda _: None,
        samples=3,
        consistency_threshold=1.0,
    )

    assert summary.generated == 0
    assert summary.rejected == 1
    state = json.loads(
        (tmp_path / "raw.jsonl.checkpoint.json").read_text(encoding="utf-8")
    )
    assert state["rejected"][0]["reason"] == "inconsistent_response"


def test_mock_multi_sample_is_deterministic(tmp_path, config):
    summary = gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=2,
        seed=42,
        endpoint="http://localhost:11434/v1",
        model="mock-teacher",
        mock=True,
        samples=3,
    )

    assert summary.generated == 2
    assert summary.rejected == 0


@pytest.mark.parametrize(
    "extra",
    [
        ["--samples", "0"],
        ["--consistency-threshold", "0"],
        ["--consistency-threshold", "1.5"],
    ],
)
def test_sample_flags_are_validated(tmp_path, extra):
    with pytest.raises(SystemExit):
        gd.main(["--mock", "--out", str(tmp_path / "raw.jsonl"), *extra])


def test_all_tasks_batch_writes_one_file_per_task(tmp_path, capsys):
    out = tmp_path / "raw"

    code = gd.main(
        ["--mock", "--all-tasks", "--out", str(out), "--count", "2", "--no-precheck"]
    )

    assert code == 0
    printed = capsys.readouterr().out
    for task_id in ("cli_helper_v1", "json_formatter_v1", "regex_builder_v1"):
        path = out / f"{task_id}.jsonl"
        assert len(path.read_text(encoding="utf-8").splitlines()) == 2
        assert path.with_name(path.name + ".checkpoint.json").is_file()
        assert f"task={task_id}" in printed


def test_all_tasks_batch_resumes_without_duplicates(tmp_path, capsys):
    out = tmp_path / "raw"
    args = [
        "--mock", "--all-tasks", "--out", str(out),
        "--count", "2", "--no-precheck",
    ]

    assert gd.main(args) == 0
    capsys.readouterr()
    assert gd.main(args) == 0

    printed = capsys.readouterr().out
    assert printed.count("already_present=2") == 3
    for task_id in ("cli_helper_v1", "json_formatter_v1", "regex_builder_v1"):
        path = out / f"{task_id}.jsonl"
        assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_all_tasks_rejects_mining(tmp_path):
    with pytest.raises(SystemExit):
        gd.main(
            ["--mock", "--all-tasks", "--out", str(tmp_path / "raw"),
             "--mine-failures", str(tmp_path / "rejected.jsonl")]
        )


def test_request_completion_hints_when_teacher_is_down(monkeypatch):
    def boom(*args, **kwargs):
        raise urllib.error.URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr(gd.urllib.request, "urlopen", boom)

    with pytest.raises(gd.GenerationError, match="local teacher"):
        gd.request_completion("http://localhost:11434/api/chat", {})


@pytest.mark.parametrize(
    ("config_name", "expected"),
    [
        ("cli_helper.yaml", 96),
        ("json_formatter.yaml", 128),
        ("regex_builder.yaml", 160),
    ],
)
def test_response_token_budget_by_task(config_name, expected):
    config = load_task_config(TASKS_DIR / config_name)

    assert gd.response_token_budget(config, 192) == expected
    assert gd.response_token_budget(config, 32) == 32
    assert gd.response_token_budget(config, None) == expected


def test_max_attempts_is_honoured(monkeypatch):
    calls = []

    def failing(url, payload, timeout=None):
        calls.append(url)
        raise OSError("down")

    monkeypatch.setattr(gd, "request_completion", failing)

    with pytest.raises(gd.GenerationError, match="after 1 attempts"):
        gd.generate_response(
            "prompt",
            mock=False,
            endpoint="http://localhost:11434",
            model="m",
            seed=1,
            sleep_fn=lambda _: None,
            max_attempts=1,
        )

    assert len(calls) == 1


def test_rejected_rows_are_saved_to_jsonl(tmp_path, config):
    def bad_teacher(url, payload):
        return {"message": {"content": "find .\nsecond line"}}

    rejected_path = tmp_path / "rejected.jsonl"

    summary = gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=1,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=bad_teacher,
        sleep_fn=lambda _: None,
        rejected_path=rejected_path,
    )

    assert summary.rejected == 1
    rejected = [
        json.loads(line)
        for line in rejected_path.read_text(encoding="utf-8").splitlines()
    ]
    assert rejected[0]["reject_reason"] == "multi_line"
    assert rejected[0]["response"] == "find .\nsecond line"


def test_rejected_path_defaults_next_to_output(tmp_path):
    assert gd.rejected_path_for(tmp_path / "raw.jsonl") == (
        tmp_path / "raw.rejected.jsonl"
    )
    assert gd.rejected_path_for(
        tmp_path / "raw.jsonl", tmp_path / "r.jsonl"
    ) == tmp_path / "r.jsonl"
    assert gd.rejected_path_for(None) is None


def test_all_tasks_rejects_explicit_rejected_out(tmp_path):
    with pytest.raises(SystemExit):
        gd.main(
            [
                "--mock", "--all-tasks", "--out", str(tmp_path / "raw"),
                "--rejected-out", str(tmp_path / "r.jsonl"),
            ]
        )


def test_check_teacher_mock_is_offline(monkeypatch, capsys):
    def network_guard(*args, **kwargs):
        raise AssertionError("--check-teacher --mock must stay offline")

    monkeypatch.setattr(gd.urllib.request, "urlopen", network_guard)

    assert gd.main(["--check-teacher", "--mock"]) == 0
    assert "mock mode" in capsys.readouterr().out


def test_check_teacher_lists_configured_model(monkeypatch, capsys):
    monkeypatch.setattr(
        gd,
        "list_teacher_models",
        lambda endpoint, timeout=5.0: ["qwen3.8:27b", "other"],
    )

    assert gd.main(["--check-teacher"]) == 0
    printed = capsys.readouterr().out
    assert "qwen3.8:27b" in printed
    assert "OK: qwen3.8:27b is available" in printed


def test_check_teacher_reports_missing_model(monkeypatch, capsys):
    monkeypatch.setattr(
        gd, "list_teacher_models", lambda endpoint, timeout=5.0: ["other"]
    )

    assert gd.main(["--check-teacher"]) == 1
    assert "ollama pull qwen3.8:27b" in capsys.readouterr().err


def test_check_teacher_reports_unreachable(monkeypatch, capsys):
    def failing(endpoint, timeout=5.0):
        raise gd.GenerationError("cannot reach the local teacher")

    monkeypatch.setattr(gd, "list_teacher_models", failing)

    assert gd.main(["--check-teacher"]) == 1
    assert "cannot reach" in capsys.readouterr().err


def test_list_teacher_models_parses_ollama_and_openai(monkeypatch):
    captured = {}

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            return json.dumps(self.payload).encode()

    def ollama_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        return FakeResponse({"models": [{"name": "qwen3.8:27b"}]})

    monkeypatch.setattr(gd.urllib.request, "urlopen", ollama_urlopen)
    assert gd.list_teacher_models("http://localhost:11434") == ["qwen3.8:27b"]
    assert captured["url"] == "http://localhost:11434/api/tags"

    def openai_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        return FakeResponse({"data": [{"id": "qwen3.8:27b"}]})

    monkeypatch.setattr(gd.urllib.request, "urlopen", openai_urlopen)
    assert gd.list_teacher_models("http://localhost:11434/v1") == ["qwen3.8:27b"]
    assert captured["url"] == "http://localhost:11434/v1/models"


def test_thinking_residue_is_rejected(tmp_path, config):
    close_tag = chr(60) + "/think" + chr(62)

    def teacher(url, payload):
        return {"message": {"content": close_tag + "\nfind . -type f"}}

    summary = gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=1,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=teacher,
        sleep_fn=lambda _: None,
        think_strip=True,
        rejected_path=tmp_path / "rejected.jsonl",
    )

    assert summary.generated == 0
    assert summary.rejected == 1
    assert summary.rejection_reasons["thinking_leak"] == 1
    rejected = json.loads(
        (tmp_path / "rejected.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert rejected["reject_reason"] == "thinking_leak"


def test_think_residue_re_is_shared():
    assert gd.THINK_RESIDUE_RE is filter_data.THINK_RESIDUE_RE


def test_generation_triage_groups_reasons():
    summary = gd.GenerationSummary(
        3,
        0,
        0,
        0,
        rejected=3,
        rejection_reasons=gd.Counter(
            {
                "multi_line": 1,
                "invalid_json": 1,
                "blocked_substring:rm -rf /": 1,
            }
        ),
    )

    line = summary.triage_line()

    assert "format=1" in line
    assert "malformed_json=1" in line
    assert "unsafe=1" in line


@pytest.mark.parametrize(
    ("config_name", "bad_response", "expected_reason"),
    [
        ("cli_helper.yaml", "rm -rf /", "blocked_substring"),
        ("json_formatter.yaml", '{"event": "x"}', "missing_key"),
        ("regex_builder.yaml", "[unclosed", "invalid_regex"),
    ],
)
def test_precheck_rejects_bad_output_for_each_task(
    tmp_path, config_name, bad_response, expected_reason
):
    config = load_task_config(TASKS_DIR / config_name)

    def teacher(url, payload):
        return {"message": {"content": bad_response}}

    rejected_path = tmp_path / "rejected.jsonl"
    summary = gd.generate_dataset(
        config,
        out_path=tmp_path / "raw.jsonl",
        count=1,
        seed=42,
        endpoint="http://localhost:11434",
        model="teacher",
        request_fn=teacher,
        sleep_fn=lambda _: None,
        rejected_path=rejected_path,
    )

    assert summary.generated == 0
    assert summary.rejected == 1
    assert expected_reason in rejected_path.read_text(encoding="utf-8")


def test_an_oversized_completion_response_is_rejected(monkeypatch):
    class FakeResponse:
        def read(self, limit=-1):
            return b"x" * (limit if limit and limit != -1 else 10)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(gd, "MAX_RESPONSE_BYTES", 16, raising=False)
    monkeypatch.setattr(gd.urllib.request, "urlopen", lambda request, timeout=None: FakeResponse())

    with pytest.raises(gd.GenerationError, match="exceeds"):
        gd.request_completion("http://127.0.0.1:1/api/generate", {})


def test_clean_response_strips_tilde_fences():
    assert gd.clean_response("~~~bash\nfind . -type f\n~~~") == "find . -type f"


def test_load_generation_state_starts_fresh_on_a_non_utf8_checkpoint(tmp_path):
    out = tmp_path / "raw.jsonl"
    gd.checkpoint_path(out).write_bytes(b"\xff\xfe\x00garbage")

    state = gd.load_generation_state(out)

    assert state.batches_completed == 0
    assert state.rejected == {}


def test_load_existing_prompts_skips_a_truncated_utf8_tail(tmp_path):
    out = tmp_path / "raw.jsonl"
    complete = json.dumps({"prompt": "list log files"}) + "\n"
    out.write_bytes(complete.encode("utf-8") + b'{"prompt": "cut \xe2\x82')

    assert gd.load_existing_prompts(out) == {
        filter_data.normalize_prompt("list log files")
    }


def test_a_fenced_answer_after_a_think_block_is_normalized(tmp_path, config):
    think = gd._LT + "think" + gd._GT + "done" + gd._LT + "/think" + gd._GT

    def request_fn(url, payload):
        return {"response": "```\nfind . -type f\n```" + think}

    out = tmp_path / "raw.jsonl"
    summary = gd.generate_dataset(
        config,
        out,
        1,
        42,
        "http://127.0.0.1:1",
        "teacher",
        request_fn=request_fn,
        sleep_fn=lambda seconds: None,
        think_strip=True,
        max_attempts=1,
    )

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert summary.generated == 1
    assert summary.rejected == 0
    assert rows[0]["response"] == "find . -type f"


def test_strip_think_tags_handles_attributed_tags():
    open_attr = gd._LT + 'think reason="x"' + gd._GT
    close = gd._LT + "/think" + gd._GT

    assert gd.strip_think_tags(open_attr + "secret" + close + "find .") == "find ."


def test_nested_think_residue_never_reaches_a_training_row(config):
    think_open = gd._LT + "think" + gd._GT
    think_close = gd._LT + "/think" + gd._GT
    nested = (
        think_open + "outer" + think_open + "inner" + think_close
        + "tail" + think_close + "\nfind . -type f"
    )

    stripped = gd.strip_think_tags(nested)
    row = {
        "prompt": "p",
        "response": stripped,
        "task_id": config.task_id,
        "teacher_model": "t",
    }

    assert gd.THINK_RESIDUE_RE.search(stripped)
    assert filter_data.RowValidator(config, dedupe=False).validate(row) == "thinking_leak"


def test_a_remote_endpoint_override_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        gd.main(
            ["--mock", "--dry-run", "--endpoint", "http://example.com:11434", "--count", "1"]
        )

    assert exc.value.code == 2
    assert "loopback" in capsys.readouterr().err


def test_expand_seed_prompts_edges():
    assert gd.expand_seed_prompts([], 5, 42) == []
    with pytest.raises(ValueError, match="count"):
        gd.expand_seed_prompts(["a"], -1, 42)
    prompts = gd.expand_seed_prompts(["a", "b"], 5, 42)
    assert len(prompts) == 5
    assert any("[variant 1]" in prompt for prompt in prompts)
    assert prompts == gd.expand_seed_prompts(["a", "b"], 5, 42)


def test_build_hard_prompts_are_bounded_unique_and_keep_the_prompt(config):
    assert gd.build_hard_prompts(config, "list logs", 0, 42) == []
    prompts = gd.build_hard_prompts(config, "list logs", 4, 42)
    assert len(prompts) == 4
    assert len(set(prompts)) == 4
    assert all("list logs" in prompt for prompt in prompts)
    assert prompts == gd.build_hard_prompts(config, "list logs", 4, 42)


def test_build_repair_prompt_carries_the_reason_and_guidance():
    repair = gd.build_repair_prompt("list logs", None, "markdown_fence")

    assert "list logs" in repair
    assert "(none)" in repair
    assert "markdown_fence" in repair
    assert gd.FAILURE_HINTS["markdown_fence"] in repair
    assert "find ." in gd.build_repair_prompt("p", "find .", "disallowed_first_token")


def test_teacher_requests_carry_no_credentials():
    url, payload = gd.build_request(
        "http://localhost:11434", "qwen3.8:27b", "hello", 42, num_ctx=2048
    )

    assert url == "http://localhost:11434/api/chat"
    text = json.dumps(payload).casefold()
    assert "api_key" not in text
    assert "authorization" not in text
    assert "bearer" not in text
    assert payload["options"]["num_ctx"] == 2048


def test_build_request_shapes_stop_for_both_endpoint_styles():
    url, payload = gd.build_request("http://localhost:11434", "m", "hi", 42, stop=["\n"])
    assert url == "http://localhost:11434/api/chat"
    assert payload["options"]["stop"] == ["\n"]

    url, payload = gd.build_request("http://localhost:8000/v1", "m", "hi", 42, stop=["\n"])
    assert url == "http://localhost:8000/v1/chat/completions"
    assert payload["stop"] == ["\n"]

    url, payload = gd.build_request("http://localhost:11434", "m", "hi", 42)
    assert url == "http://localhost:11434/api/chat"
    assert "stop" not in payload["options"]





def test_dedupe_prompts_keeps_the_first_original_in_order():
    prompts = [
        "Find log files",
        "find  LOG files",
        "Count lines",
        "Find log files",
    ]

    assert gd.dedupe_prompts(prompts) == ["Find log files", "Count lines"]
    assert gd.dedupe_prompts([]) == []
