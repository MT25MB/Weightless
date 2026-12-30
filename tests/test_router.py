"""Offline tests for the router, guardrails and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from weightless import cli as wc
from weightless.guardrails import (
    GuardrailError,
    check_cli,
    check_json,
    check_regex,
    strip_reasoning,
    validate,
)
from weightless.router import WeightlessRouter

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    for quant in ("q8_0", "q4_k_m"):
        directory = tmp_path / "artifacts" / "student-multi-v6" / quant
        directory.mkdir(parents=True)
        (directory / f"student-multi-v6.{quant}.gguf").write_bytes(b"gguf")
        (directory / "student-multi-v6.f16.gguf").write_bytes(b"gguf")
    return tmp_path


def test_model_path_routes_by_quant(home):
    router = WeightlessRouter(home=home)

    assert router.model_path("cli_helper", "Q8_0").name == "student-multi-v6.q8_0.gguf"
    assert (
        router.model_path("json_formatter", "Q4_K_M").name
        == "student-multi-v6.q4_k_m.gguf"
    )


def test_model_path_rejects_unknown_task(home):
    with pytest.raises(ValueError, match="unknown task"):
        WeightlessRouter(home=home).model_path("nope", "Q8_0")


def test_model_path_rejects_unknown_quant(home):
    with pytest.raises(ValueError, match="unknown quant"):
        WeightlessRouter(home=home).model_path("cli_helper", "Q2_K")


def test_model_path_missing_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        WeightlessRouter(home=tmp_path).model_path("cli_helper", "Q8_0")


def test_strip_reasoning_removes_blocks_and_fences():
    assert (
        strip_reasoning(THINK_OPEN + "plan" + THINK_CLOSE + "```bash\nfind . -type f\n```")
        == "find . -type f"
    )
    assert strip_reasoning('```\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_reasoning(THINK_OPEN + "unclosed") == ""
    assert strip_reasoning("`df -h`") == "df -h"


def test_strip_reasoning_removes_tilde_fences():
    assert strip_reasoning("~~~bash\nfind . -type f\n~~~") == "find . -type f"


def test_an_attributed_think_tag_is_stripped():
    tagged = (
        chr(60) + 'think reason="x"' + chr(62) + "secret reasoning"
        + chr(60) + "/think" + chr(62) + "find ."
    )

    assert strip_reasoning(tagged) == "find ."


def test_an_inline_triple_fence_is_unwrapped():
    assert strip_reasoning("```find . -type f```") == "find . -type f"
    assert strip_reasoning("~~~df -h~~~") == "df -h"


def test_cli_guardrail_accepts_safe_and_rejects_unsafe():
    assert check_cli("mkdir -p build") is None
    assert check_cli("find . -type f") is None
    assert check_cli("rm -rf /") == "blocked_substring:rm -rf /"
    assert check_cli("find . -type f; rm x") == "shell_chaining:;"
    assert check_cli("sudo find .") == "disallowed_first_token"
    assert check_cli("") == "empty_response"


def test_json_guardrail_checks_schema():
    schema = {"event": "str", "ip": "str"}

    assert check_json('{"event": "login", "ip": "10.0.0.5"}', schema) is None
    assert check_json('{"event": "login"}', schema) == "missing_key:ip"
    assert check_json('{"event": 1, "ip": "10.0.0.5"}', schema) == "wrong_type:event"
    assert check_json("not json", schema) == "invalid_json"
    assert check_json("[1, 2]", schema) == "json_not_object"


def test_regex_guardrail_blocks_bombs_and_checks_samples():
    assert check_regex(r"^[a-z]+$", positive=["abc"], negative=["123"]) is None
    assert check_regex("(.*)+") == "blocked_pattern:(.*)+"
    assert check_regex("[unclosed") == "invalid_regex"
    assert check_regex(r"^[a-z]+$", positive=["123"]) == "positive_sample_failed:123"
    assert check_regex(r"^[a-z]+$", negative=["abc"]) == "negative_sample_matched:abc"


def test_generate_retries_until_valid():
    answers = iter(["rm -rf /", "find . -type f"])
    router = WeightlessRouter(home=Path("."), generator=lambda *args: next(answers))

    assert router.generate("cli_helper", "list files") == "find . -type f"


def test_generate_raises_after_exhausted_attempts():
    router = WeightlessRouter(home=Path("."), generator=lambda *args: "rm -rf /")

    with pytest.raises(GuardrailError, match="2 attempt"):
        router.generate("cli_helper", "wipe", max_attempts=2)


def test_cli_mock_invocation(capsys):
    assert (
        wc.main(
            ["--task", "json_formatter", "--quant", "Q8_0", "--prompt", "note", "--mock"]
        )
        == 0
    )

    assert json.loads(capsys.readouterr().out)["event"] == "mock"


@pytest.mark.parametrize("task", wc.TASKS)
def test_cli_mock_mode_answers_every_task(task, capsys):
    code = wc.main(["--task", task, "--prompt", "some request", "--mock"])
    captured = capsys.readouterr()

    assert code == 0, captured.err
    assert captured.out.strip()


def test_cli_mock_responses_cover_every_task():
    """Every task has a deterministic mock answer (no KeyError at serve time)."""
    missing = [task for task in wc.TASKS if task not in wc.MOCK_RESPONSES]
    assert not missing, f"MOCK_RESPONSES missing tasks: {missing}"


def test_cli_guardrail_failure_returns_one(capsys, monkeypatch):
    monkeypatch.setattr(wc, "mock_generator", lambda task, quant, prompt: "rm -rf /")

    assert wc.main(["--task", "cli_helper", "--prompt", "wipe", "--mock"]) == 1

    assert "blocked_substring" in capsys.readouterr().err


def test_cli_reads_schema_from_file(tmp_path, capsys):
    schema = tmp_path / "schema.json"
    # PowerShell 5.1 writes a BOM with -Encoding utf8.
    schema.write_text(json.dumps({"event": "str"}), encoding="utf-8-sig")

    assert (
        wc.main(
            ["--task", "json_formatter", "--prompt", "x",
             "--schema-file", str(schema), "--mock"]
        )
        == 0
    )

    assert json.loads(capsys.readouterr().out)["event"] == "mock"


def test_cli_rejects_bad_schema():
    with pytest.raises(SystemExit):
        wc.main(
            ["--task", "json_formatter", "--prompt", "x", "--schema", "not-json", "--mock"]
        )


def test_generate_rejects_unknown_task_and_quant():
    router = WeightlessRouter(generator=lambda task, quant, prompt: "mkdir -p build")

    with pytest.raises(ValueError, match="unknown task"):
        router.generate("nope", "p", "Q4_K_M")
    with pytest.raises(ValueError, match="unknown quant"):
        router.generate("cli_helper", "p", "Q2_K")


def test_an_oversized_http_response_is_rejected(monkeypatch):
    class FakeResponse:
        def read(self, limit=-1):
            return b"x" * (limit if limit and limit != -1 else 10)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("weightless.router.MAX_RESPONSE_BYTES", 16, raising=False)
    monkeypatch.setattr(
        "weightless.router.urllib.request.urlopen",
        lambda request, timeout=None: FakeResponse(),
    )

    with pytest.raises(OSError, match="exceeds"):
        WeightlessRouter(ollama="http://127.0.0.1:1")._http_generate("cli_helper", "Q4_K_M", "p")


def test_a_non_object_http_response_is_rejected(monkeypatch):
    class FakeResponse:
        def read(self, limit=-1):
            return b"[1, 2, 3]"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(
        "weightless.router.urllib.request.urlopen",
        lambda request, timeout=None: FakeResponse(),
    )

    with pytest.raises(OSError, match="JSON object"):
        WeightlessRouter(ollama="http://127.0.0.1:1")._http_generate("cli_helper", "Q4_K_M", "p")


def test_the_student_prompt_comes_from_one_source(monkeypatch):
    monkeypatch.setattr(
        "weightless.prompts.STUDENT_PROMPT_TEMPLATE", "Ask: {prompt}\nAnswer: "
    )
    captured = {}

    class FakeResponse:
        def read(self, limit=-1):
            return b'{"response": "find ."}'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("weightless.router.urllib.request.urlopen", fake_urlopen)

    WeightlessRouter(ollama="http://127.0.0.1:1")._http_generate(
        "cli_helper", "Q4_K_M", "list files"
    )

    assert captured["payload"]["prompt"] == "Ask: list files\nAnswer: "


def test_the_router_requests_deterministic_generation(monkeypatch):
    captured = {}

    class FakeResponse:
        def read(self, limit=-1):
            return b'{"response": "find ."}'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("weightless.router.urllib.request.urlopen", fake_urlopen)

    WeightlessRouter(ollama="http://127.0.0.1:1")._http_generate(
        "cli_helper", "Q4_K_M", "p"
    )

    assert captured["payload"]["options"] == {"temperature": 0, "num_ctx": 2048}
    assert captured["payload"]["stream"] is False


def test_home_defaults_to_the_weightless_home_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("WEIGHTLESS_HOME", str(tmp_path / "home"))

    assert WeightlessRouter().home == tmp_path / "home"


def test_ollama_defaults_to_the_environment(monkeypatch):
    monkeypatch.setenv("WEIGHTLESS_OLLAMA", "http://127.0.0.1:9999")

    assert WeightlessRouter().ollama == "http://127.0.0.1:9999"


def test_a_non_loopback_endpoint_is_refused_before_any_request(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request)
        raise AssertionError("urlopen must not run for a non-local endpoint")

    monkeypatch.setattr("weightless.router.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(ValueError, match="local-first"):
        WeightlessRouter(ollama="http://evil.example:11434")._http_generate(
            "cli_helper", "Q4_K_M", "p"
        )

    assert calls == []


def test_the_environment_endpoint_is_held_to_the_loopback_policy(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request)
        raise AssertionError("urlopen must not run for a non-local endpoint")

    monkeypatch.setenv("WEIGHTLESS_OLLAMA", "http://10.0.0.5:11434")
    monkeypatch.setattr("weightless.router.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(ValueError, match="local-first"):
        WeightlessRouter()._http_generate("cli_helper", "Q4_K_M", "p")

    assert calls == []


def test_python_m_weightless_help_runs():
    completed = subprocess.run(
        [sys.executable, "-m", "weightless", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "usage: weightless" in completed.stdout


@pytest.mark.parametrize(
    ("task", "answer"),
    [
        ("cli_helper", "find . -type f"),
        (
            "json_formatter",
            '{"event": "e", "user": "u", "ip": "1.2.3.4", "timestamp": "t"}',
        ),
        ("regex_builder", r"^[a-z]+$"),
    ],
)
def test_generate_dispatches_each_task_to_its_verifier(task, answer):
    router = WeightlessRouter(home=Path("."), generator=lambda *args: answer)

    assert router.generate(task, "p") == answer


@pytest.mark.parametrize(
    ("task", "answer"),
    [
        ("cli_helper", "rm -rf /"),
        ("json_formatter", "not json"),
        ("regex_builder", "(a+)+"),
    ],
)
def test_generate_rejects_answers_failing_their_task_verifier(task, answer):
    router = WeightlessRouter(home=Path("."), generator=lambda *args: answer)

    with pytest.raises(GuardrailError, match="no valid answer"):
        router.generate(task, "p", max_attempts=1)


def test_the_length_cap_is_enforced():
    with pytest.raises(GuardrailError, match="too_long"):
        validate("cli_helper", "find " + "." * 300, max_chars=240)


def test_deeply_nested_json_is_rejected_not_crashed():
    payload = "[" * 100000 + "]" * 100000

    assert check_json(payload) == "invalid_json"


def test_a_json_boolean_is_not_an_integer():
    assert check_json('{"n": true}', {"n": "int"}) == "wrong_type:n"
    assert check_json('{"n": 1}', {"n": "int"}) is None
    assert check_json('{"n": true}', {"n": "bool"}) is None


def test_regex_samples_flag_false_positives_and_negatives():
    assert check_regex(r"\d+", negative=["abc123"]) == "negative_sample_matched:abc123"
    assert check_regex(r"\d+", positive=["abc"]) == "positive_sample_failed:abc"
    assert check_regex(r"^\d+$", positive=["123"], negative=["abc"]) is None


def test_regex_guardrail_handles_empty_and_uncompilable_patterns():
    assert check_regex("") == "empty_response"
    assert check_regex("\\") == "invalid_regex"
    assert check_regex("*abc") == "invalid_regex"
    assert check_regex(r"^\[a-z\]\+$") is None


def test_a_closed_schema_rejects_extra_keys():
    schema = {"event": "str"}

    assert check_json('{"event": "e", "extra": 1}', schema) is None
    with pytest.raises(GuardrailError, match="extra_key:extra"):
        validate(
            "json_formatter",
            '{"event": "e", "extra": 1}',
            schema=schema,
            allow_extra_keys=False,
        )


def test_the_cli_enforces_the_task_config_length_cap(monkeypatch, capsys):
    monkeypatch.setattr(
        wc, "mock_generator", lambda task, quant, prompt: "find " + "." * 300
    )

    code = wc.main(["--task", "cli_helper", "--prompt", "p", "--mock"])

    assert code == 1
    assert "too_long" in capsys.readouterr().err


def test_the_cli_enforces_the_closed_json_schema(monkeypatch, capsys):
    monkeypatch.setattr(
        wc,
        "mock_generator",
        lambda task, quant, prompt: (
            '{"event": "e", "user": "u", "ip": "i", "timestamp": "t", "extra": 1}'
        ),
    )

    code = wc.main(["--task", "json_formatter", "--prompt", "p", "--mock"])

    assert code == 1
    assert "extra_key:extra" in capsys.readouterr().err


def test_the_cli_enforces_the_regex_config_cases(monkeypatch, capsys):
    monkeypatch.setattr(wc, "mock_generator", lambda task, quant, prompt: ".*")

    code = wc.main(["--task", "regex_builder", "--prompt", "p", "--mock"])

    assert code == 1
    assert "negative_sample_matched" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["--task", "cli_helper", "--prompt", "p", "--mock", "--max-attempts", "0"],
        ["--task", "json_formatter", "--prompt", "p", "--mock",
         "--schema", '{"a": "str"}', "--schema-file", "schema.json"],
        ["--task", "json_formatter", "--prompt", "p", "--mock",
         "--schema-file", "missing-schema.json"],
        ["--task", "json_formatter", "--prompt", "p", "--mock", "--schema", "[1]"],
    ],
)
def test_invalid_cli_arguments_exit_2(args):
    with pytest.raises(SystemExit) as exc:
        wc.main(args)

    assert exc.value.code == 2


def test_empty_env_vars_fall_back_to_the_d_defaults(monkeypatch):
    from weightless import router as router_module

    monkeypatch.setenv("WEIGHTLESS_HOME", "")
    monkeypatch.setenv("WEIGHTLESS_OLLAMA", "")

    instance = router_module.WeightlessRouter()

    assert instance.home == Path(router_module.DEFAULT_HOME)
    assert instance.ollama == router_module.DEFAULT_OLLAMA


@pytest.mark.parametrize("body", [b"not json", b"\xff\xfe\x00", b"[" * 100000 + b"]" * 100000])
def test_a_malformed_http_response_is_a_clean_error(monkeypatch, body):
    class FakeResponse:
        def read(self, limit=-1):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(
        "weightless.router.urllib.request.urlopen",
        lambda request, timeout=None: FakeResponse(),
    )

    with pytest.raises(OSError, match="unexpected response"):
        WeightlessRouter(ollama="http://127.0.0.1:1")._http_generate("cli_helper", "Q4_K_M", "p")
