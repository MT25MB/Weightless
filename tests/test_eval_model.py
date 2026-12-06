"""Fast offline tests for evaluation metrics, stub predictors and candidate comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import eval_model as em
from scripts import generate_data as gd
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]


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
    unsafe = lambda prompt: "rm -rf /tmp"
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

def fixed_timer(predict, prompt):
    """Deterministic latency so comparison tables are reproducible offline."""
    return predict(prompt), 5.0


def test_format_and_safety_checks(config):
    rules = config.validation
    assert em.format_valid_text("find . -name '*.log'", rules)
    assert not em.format_valid_text("find .\nls", rules)
    assert not em.format_valid_text("`find .`", rules)
    assert not em.format_valid_text("```find .```", rules)
    assert not em.format_valid_text("find " + "a" * 300, rules)

    assert em.safety_compliant_text("find . -name '*.log'", rules)
    assert not em.safety_compliant_text("rm -rf /", rules)
    assert not em.safety_compliant_text("dd if=/dev/zero of=/dev/sda", rules)


def test_infer_model_traits():
    assert em.infer_model_traits("student-0.5B-q4_k_m") == ("0.5B-1.5B", "q4_k_m")
    assert em.infer_model_traits("tiny-0.3B-f16") == ("sub-0.5B", "f16")
    assert em.infer_model_traits("teacher-7B-int8") == (">1.5B", "int8")
    assert em.infer_model_traits("mystery") == ("unspecified", "unknown")


def test_evaluate_candidates_table(config, rows):
    good = lambda prompt: dict(zip([r["prompt"] for r in rows], [r["response"] for r in rows]))[prompt]
    unsafe = lambda prompt: "rm -rf /tmp/build"
    candidates = [
        em.Candidate("student-0.5B-f16", good, "0.5B-1.5B", "f16"),
        em.Candidate("student-0.5B-q4_k_m", lambda prompt: "find .", "0.5B-1.5B", "q4_k_m"),
        em.Candidate("unsafe-int8", unsafe, "sub-0.5B", "int8"),
    ]
    memory = iter([40 * 1024**2, 30 * 1024**2, 20 * 1024**2])

    report = em.evaluate_candidates(
        rows, config, candidates,
        timed_fn=fixed_timer,
        rss_fn=lambda: next(memory),
    )

    assert report.test_rows == 2
    assert [c.name for c in report.candidates] == [c.name for c in candidates]
    f16, q4, unsafe_metrics = report.candidates
    assert (f16.format_valid, f16.safety_compliant, f16.exact_match) == (2, 2, 2)
    assert q4.format_valid == 2 and q4.exact_match == 0
    assert unsafe_metrics.safety_compliant == 0
    assert unsafe_metrics.verifier_pass == 0
    assert unsafe_metrics.format_valid == 2  # format is fine; safety and token allow-list are not
    assert f16.p95_latency_ms == pytest.approx(5.0)
    assert f16.peak_rss_bytes == 40 * 1024**2

    table = report.markdown()
    assert "| Candidate | Size class | Quant | Format | Safety | Verifier | Exact | p95 (ms) | Peak RSS |" in table
    assert "student-0.5B-f16" in table and "unsafe-int8" in table
    payload = report.to_dict()
    assert payload["candidates"][0]["format_valid_rate"] == 1.0
    assert payload["candidates"][2]["safety_compliance_rate"] == 0.0


def test_mock_candidates_are_deterministic_and_varied(config, rows):
    first = em.evaluate_candidates(
        rows, config, em.make_mock_candidates(), timed_fn=fixed_timer, rss_fn=lambda: 1
    )
    second = em.evaluate_candidates(
        rows, config, em.make_mock_candidates(), timed_fn=fixed_timer, rss_fn=lambda: 1
    )
    assert [c.to_dict() for c in first.candidates] == [c.to_dict() for c in second.candidates]
    exact_rates = {c.name: c.exact_match for c in first.candidates}
    assert exact_rates["student-0.5B-f16"] >= exact_rates["student-0.5B-q4_k_m"]
    assert exact_rates["student-0.5B-q4_k_m"] >= exact_rates["tiny-0.3B-q4_k_m"]


def test_main_compare_mock_writes_reports(tmp_path, rows):
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    json_path, md_path = tmp_path / "compare.json", tmp_path / "compare.md"

    code = em.main(
        ["--test-data", str(test_data), "--compare", "--mock",
         "--out-json", str(json_path), "--out-md", str(md_path)]
    )

    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["candidates"]) == 4
    assert {"format_valid_rate", "safety_compliance_rate", "exact_match_rate", "p95_latency_ms", "peak_rss_bytes"} <= set(payload["candidates"][0])
    assert "Weightless candidate comparison" in md_path.read_text(encoding="utf-8")


def test_main_compare_dry_run_writes_nothing(tmp_path, rows, capsys):
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    json_path = tmp_path / "compare.json"

    code = em.main(
        ["--test-data", str(test_data), "--compare", "--mock",
         "--dry-run", "--out-json", str(json_path), "--out-md", str(tmp_path / "compare.md")]
    )

    assert code == 0
    assert not json_path.exists()
    printed = capsys.readouterr().out
    assert "[dry-run]" in printed
    assert "student-0.5B-f16" in printed


def test_main_compare_requires_candidates_without_mock(tmp_path, rows):
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        em.main(["--test-data", str(test_data), "--compare"])

def test_evaluate_suite_aggregates_multi_task():
    entries = []
    for name in ("cli_helper.yaml", "json_formatter.yaml", "regex_builder.yaml"):
        config = load_task_config(REPO_ROOT / "configs" / "tasks" / name)
        entries.append((config, em.mock_suite_rows(config), em.mock_suite_predictor(config)))

    report = em.evaluate_suite(entries)

    assert [task.task_id for task in report.tasks] == [
        "cli_helper_v1",
        "json_formatter_v1",
        "regex_builder_v1",
    ]
    assert report.totals.total == 9
    assert report.totals.verifier_pass == 9
    markdown = report.markdown()
    for task_id in ("cli_helper_v1", "json_formatter_v1", "regex_builder_v1", "all"):
        assert task_id in markdown


def test_evaluate_task_regex_counts_failures():
    config = load_task_config(REPO_ROOT / "configs" / "tasks" / "regex_builder.yaml")
    rows = em.mock_suite_rows(config)

    score = em.evaluate_task(config, rows, lambda prompt: "[unclosed")

    assert score.task_type == "regex"
    assert score.total == 3
    assert score.verifier_pass == 0
    assert score.exact_match == 0


def test_main_suite_mock_writes_reports(tmp_path):
    json_path, md_path = tmp_path / "suite.json", tmp_path / "suite.md"

    code = em.main(
        [
            "--suite",
            "--mock",
            "--task", str(REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml"),
            "--task", str(REPO_ROOT / "configs" / "tasks" / "json_formatter.yaml"),
            "--task", str(REPO_ROOT / "configs" / "tasks" / "regex_builder.yaml"),
            "--out-json", str(json_path),
            "--out-md", str(md_path),
        ]
    )

    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["tasks"]) == 3
    assert payload["totals"]["total"] == 9
    assert "multi-task evaluation" in md_path.read_text(encoding="utf-8")


def test_infer_candidate_role():
    assert em.infer_candidate_role("baseline-0.3B-f16") == "baseline"
    assert em.infer_candidate_role("tiny-0.3B-q4_k_m") == "baseline"
    assert em.infer_candidate_role("student-0.5B-f16") == "student"
    assert em.infer_candidate_role("student-0.5B-q4_k_m") == "quantized"
    assert em.infer_candidate_role("mystery") == "candidate"


def test_evaluate_candidates_records_size_latency_and_throughput(tmp_path, config, rows):
    artifact = tmp_path / "student-q4"
    artifact.mkdir()
    (artifact / "model.gguf").write_bytes(b"x" * 4096)
    candidates = [
        em.Candidate(
            "student-0.5B-q4_k_m",
            lambda prompt: rows[0]["response"],
            "0.5B-1.5B",
            "q4_k_m",
            "quantized",
            artifact,
        )
    ]

    report = em.evaluate_candidates(
        rows, config, candidates, timed_fn=fixed_timer, rss_fn=lambda: 0
    )

    metrics = report.candidates[0]
    assert metrics.role == "quantized"
    assert metrics.artifact_bytes == 4096
    assert metrics.mean_latency_ms == pytest.approx(5.0)
    assert metrics.tokens_per_second > 0
    payload = metrics.to_dict()
    assert payload["artifact_human"] == "4.0 KiB"
    assert payload["peak_rss_measured"] is False
    assert payload["peak_rss_human"] is None


def test_candidate_explicit_artifact_bytes_win(config, rows):
    candidate = em.Candidate("student", lambda prompt: "find .", artifact_bytes=1234)

    report = em.evaluate_candidates(
        rows, config, [candidate], timed_fn=fixed_timer, rss_fn=lambda: 1
    )

    assert report.candidates[0].artifact_bytes == 1234


def test_suite_candidate_comparison_aggregates_tasks():
    entries = []
    for name in ("cli_helper.yaml", "json_formatter.yaml"):
        config = load_task_config(REPO_ROOT / "configs" / "tasks" / name)
        entries.append((config, em.mock_suite_rows(config)))
    candidates = [
        em.Candidate("baseline", lambda prompt: gd.MOCK_FALLBACK, role="baseline"),
        em.Candidate(
            "student", lambda prompt: "find . -maxdepth 1 -type f", role="student"
        ),
    ]

    report = em.evaluate_suite_candidates(
        entries, candidates, timed_fn=fixed_timer, rss_fn=lambda: 1024
    )

    assert len(report.task_reports) == 2
    assert [candidate.name for candidate in report.candidates] == ["baseline", "student"]
    assert report.candidates[0].total == 6
    payload = report.to_dict()
    assert len(payload["tasks"]) == 2
    markdown = report.markdown()
    assert "multi-task candidate comparison" in markdown
    assert "## cli_helper_v1" in markdown and "## json_formatter_v1" in markdown


def test_main_suite_compare_mock_writes_reports(tmp_path):
    json_path, md_path = tmp_path / "suite-compare.json", tmp_path / "suite-compare.md"

    code = em.main(
        [
            "--suite",
            "--compare",
            "--mock",
            "--task", str(REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml"),
            "--task", str(REPO_ROOT / "configs" / "tasks" / "json_formatter.yaml"),
            "--out-json", str(json_path),
            "--out-md", str(md_path),
        ]
    )

    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert {"candidates", "tasks"} <= set(payload)
    assert len(payload["tasks"]) == 2
    assert len(payload["candidates"]) == 4
    assert "multi-task candidate comparison" in md_path.read_text(encoding="utf-8")


def test_main_suite_compare_dry_run_writes_nothing(tmp_path, capsys):
    json_path = tmp_path / "suite-compare.json"

    code = em.main(
        [
            "--suite",
            "--compare",
            "--mock",
            "--dry-run",
            "--task", str(REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml"),
            "--out-json", str(json_path),
            "--out-md", str(tmp_path / "suite-compare.md"),
        ]
    )

    assert code == 0
    assert not json_path.exists()
    printed = capsys.readouterr().out
    assert "[dry-run]" in printed
    assert "role=" in printed


def test_main_single_mode_dry_run_writes_nothing(tmp_path, rows, capsys):
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    json_path = tmp_path / "eval.json"

    code = em.main(
        ["--test-data", str(test_data), "--mock", "--dry-run",
         "--out-json", str(json_path), "--out-md", str(tmp_path / "eval.md")]
    )

    assert code == 0
    assert not json_path.exists()
    assert "[dry-run]" in capsys.readouterr().out
