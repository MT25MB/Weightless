"""Fast offline tests for evaluation metrics and stub predictors."""

from __future__ import annotations

import json

import pytest

from scripts import eval_model as em
from scripts import generate_data as gd
from weightless.task_schema import load_task_config


def make_row(prompt: str, response: str) -> dict:
    return {
        "prompt": prompt,
        "response": response,
        "task_id": "cli_helper_v1",
        "teacher_model": "local-teacher",
    }


@pytest.fixture
def config():
    return load_task_config()


@pytest.fixture
def rows():
    return [
        make_row("find log files", "find . -name '*.log'"),
        make_row("show processes", "ps aux --sort=-%mem"),
    ]


@pytest.fixture
def stub_predictors():
    responses = {
        "find log files": "find . -name '*.log'",
        "show processes": "ps aux --sort=-%mem",
    }
    return (
        lambda prompt: gd.MOCK_FALLBACK,
        lambda prompt: responses[prompt],
    )


def test_structural_match_ignores_flag_and_argument_order():
    assert em.structural_match(
        "find . -name '*.log' -size +100M", "find . -size +100M -name '*.log'"
    )
    assert not em.structural_match("find . -name 'x'", "grep . -name 'x'")
    assert not em.structural_match("find . | head", "find . | head | tail")
    assert not em.structural_match("find . -name 'x'", "find . -name 'y'")


def test_evaluate_rows_with_stub_predictors(config, rows, stub_predictors):
    baseline, student = stub_predictors
    result = em.evaluate_rows(rows, config, baseline, student, "baseline-v1", "student-v1")

    assert result.test_rows == 2
    assert result.baseline.verifier_pass == 2
    assert result.baseline.exact_match == 0
    assert result.student.verifier_pass == 2
    assert result.student.exact_match == 2
    assert result.student.structural_match == 2
    assert result.delta["exact_match_rate"] == pytest.approx(100.0)
    assert result.per_example[0]["student_verifier_reason"] is None


def test_unverifiable_prediction_is_counted_as_failure(config, rows):
    unsafe = lambda prompt: "rm -rf /tmp"  # noqa: E731
    result = em.evaluate_rows(rows, config, unsafe, unsafe, "bad", "bad")
    assert result.student.verifier_pass == 0
    assert result.student.exact_match == 0
    assert all(
        item["student_verifier_reason"].startswith("blocked_substring")
        for item in result.per_example
    )


def test_failing_predictor_does_not_abort_evaluation(config, rows):
    def broken(prompt):
        raise RuntimeError("model unavailable")

    result = em.evaluate_rows(rows, config, broken, broken, "broken", "broken")
    assert result.test_rows == 2
    assert result.student.verifier_pass == 0
    assert all(item["student"] == "" for item in result.per_example)


def test_http_predictor_uses_generated_request(monkeypatch):
    captured = {}

    def fake_request(url, payload, timeout=None):
        captured["url"] = url
        captured["payload"] = payload
        return {"response": "df -h"}

    monkeypatch.setattr(gd, "request_completion", fake_request)
    predictor = em.make_http_predictor("local-teacher", "http://localhost:11434")
    assert predictor("check disk") == "df -h"
    assert captured["url"] == "http://localhost:11434/api/generate"
    assert captured["payload"]["prompt"] == "check disk"


def test_reports_are_written_as_json_and_markdown(tmp_path, config, rows, stub_predictors):
    result = em.evaluate_rows(rows, config, *stub_predictors, "base", "student")
    json_path = tmp_path / "reports" / "eval.json"
    md_path = tmp_path / "reports" / "eval.md"
    em.write_reports(result, json_path, md_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["test_rows"] == 2
    assert payload["student"]["exact_match_rate"] == 1.0
    assert payload["delta_percentage_points"]["exact_match_rate"] == 100.0
    markdown = md_path.read_text(encoding="utf-8")
    assert "| Metric | Baseline (`base`) | Student (`student`) | Delta (pp) |" in markdown
    assert "Verifier pass" in markdown


def test_main_mock_mode_is_offline(tmp_path, monkeypatch):
    def network_guard(url, payload):
        raise AssertionError("mock evaluation must not call a server")

    monkeypatch.setattr(gd, "request_completion", network_guard)
    prompts = [
        "Find all .log files larger than 100MB modified in the last 7 days",
        "Show the top 10 processes by memory usage on Linux",
    ]
    test_data = tmp_path / "test.jsonl"
    test_data.write_text(
        "\n".join(
            json.dumps(make_row(prompt, gd.deterministic_mock_response(prompt)))
            for prompt in prompts
        )
        + "\n",
        encoding="utf-8",
    )
    json_path = tmp_path / "eval.json"
    md_path = tmp_path / "eval.md"

    code = em.main(
        [
            "--test-data",
            str(test_data),
            "--mock",
            "--out-json",
            str(json_path),
            "--out-md",
            str(md_path),
        ]
    )

    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["student"]["exact_match_rate"] == 1.0
    assert payload["baseline"]["exact_match_rate"] == 0.0
    assert md_path.is_file()
