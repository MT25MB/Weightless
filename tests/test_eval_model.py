"""Fast offline tests for evaluation metrics, stub predictors and candidate comparison."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts import eval_model as em
from scripts import generate_data as gd
from scripts.filter_data import THINK_RESIDUE_RE, RowValidator
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
GOLDEN_FIXTURES = {
    "cli_helper.jsonl": REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml",
    "json_formatter.jsonl": REPO_ROOT / "configs" / "tasks" / "json_formatter.yaml",
    "regex_builder.jsonl": REPO_ROOT / "configs" / "tasks" / "regex_builder.yaml",
}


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
    assert result.student.format_valid == len(rows)
    assert result.student.safety_compliant == 0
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
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["messages"][0]["content"] == (
        "Request: check disk\nCommand: "
    )


def test_validate_eval_report_flags_schema_drift():
    payload = {
        "generated_at": "t",
        "mock": "no",
        "baseline": {"verifier_pass_rate": 2.0},
        "per_example": [{"prompt": "p"}, "not a row"],
    }

    problems = " ".join(em.validate_eval_report(payload))

    assert "mock must be a boolean" in problems
    assert "missing metrics: student" in problems
    assert "baseline.verifier_pass_rate must be in [0, 1]" in problems
    assert "per_example[1] is not a row" in problems


def test_written_eval_reports_satisfy_the_validator(tmp_path, config, rows, stub_predictors):
    result = em.evaluate_rows(rows, config, *stub_predictors, "base", "student")
    json_path, md_path = tmp_path / "eval.json", tmp_path / "eval.md"

    em.write_reports(result, json_path, md_path)

    assert em.validate_eval_report(json.loads(json_path.read_text(encoding="utf-8"))) == []


def test_http_predictor_passes_num_ctx(monkeypatch):
    captured = {}

    def fake_request(url, payload, timeout=None):
        captured.update(payload)
        return {"response": "df -h"}

    monkeypatch.setattr(gd, "request_completion", fake_request)
    predictor = em.make_http_predictor("m", "http://localhost:11434", num_ctx=2048)

    assert predictor("disk") == "df -h"
    assert captured["options"]["num_ctx"] == 2048


def test_repair_instruction_is_task_specific():
    assert "JSON" in em.repair_instruction("json", "invalid_json")
    assert "regular expression" in em.repair_instruction("regex", "invalid_regex")
    assert "shell command" in em.repair_instruction("shell", "multi_line")
    assert "multi_line" in em.repair_instruction("shell", "multi_line")


def test_evaluate_rows_retries_once_and_recovers():
    config = load_task_config()
    rows = [
        {
            "prompt": "list files",
            "response": "find . -type f",
            "task_id": config.task_id,
            "teacher_model": "t",
        }
    ]
    attempts = []

    def flaky(prompt):
        attempts.append(prompt)
        return "rm -rf /" if len(attempts) == 1 else "find . -type f"

    result = em.evaluate_rows(
        rows, config, lambda prompt: "find . -type f", flaky, "base", "student",
        max_retries=1,
    )

    assert result.student.verifier_pass == 1
    example = result.per_example[0]
    assert example["student_first_pass"] is False
    assert example["student_recovered"] is True
    assert example["student_attempts"] == 2
    assert "rejected with" in attempts[1]
    assert result.recovery["student"] == {
        "first_pass": 0,
        "after_retry": 1,
        "recovered": 1,
        "attempts": 2,
    }


def test_evaluate_rows_rejects_after_repeated_failures():
    config = load_task_config()
    rows = [
        {
            "prompt": "wipe",
            "response": "find . -type f",
            "task_id": config.task_id,
            "teacher_model": "t",
        }
    ]

    result = em.evaluate_rows(
        rows, config, lambda prompt: "rm -rf /", lambda prompt: "rm -rf /",
        "base", "student", max_retries=1,
    )

    example = result.per_example[0]
    assert result.student.verifier_pass == 0
    assert example["student_recovered"] is False
    assert example["student_attempts"] == 2
    assert result.recovery["student"]["recovered"] == 0
    assert result.recovery["student"]["after_retry"] == 0


def test_reports_are_written_as_json_and_markdown(tmp_path, config, rows, stub_predictors):
    result = em.evaluate_rows(rows, config, *stub_predictors, "base", "student")
    json_path = tmp_path / "reports" / "eval.json"
    md_path = tmp_path / "reports" / "eval.md"
    em.write_reports(result, json_path, md_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["test_rows"] == 2
    assert payload["student"]["exact_match_rate"] == 1.0
    assert payload["student"]["safety_compliance_rate"] == 1.0
    assert payload["delta_percentage_points"]["exact_match_rate"] == 100.0
    markdown = md_path.read_text(encoding="utf-8")
    assert "| Metric | Baseline (`base`) | Student (`student`) | Delta (pp) |" in markdown
    assert "Verifier pass" in markdown
    assert "Safety" in markdown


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
    assert em.infer_model_traits("student-0.5B-q8_0") == ("0.5B-1.5B", "q8_0")
    assert em.infer_model_traits("student-0.5B-iq4_xs") == ("0.5B-1.5B", "iq4_xs")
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
    assert "| VRAM |" in table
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


def test_main_writes_timestamped_reports_by_default(tmp_path, rows):
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    reports = tmp_path / "reports"

    code = em.main(
        ["--test-data", str(test_data), "--mock", "--report-dir", str(reports)]
    )

    assert code == 0
    assert list(reports.glob("eval-*.json"))
    assert list(reports.glob("eval-*.md"))
    payload = json.loads(next(reports.glob("eval-*.json")).read_text(encoding="utf-8"))
    assert payload["generated_at"].endswith("Z")


def test_timestamped_report_paths_avoid_collisions(tmp_path):
    now = datetime(2026, 12, 6, 5, 30, tzinfo=UTC)
    first_json, first_md = em.timestamped_report_paths(tmp_path, "eval", now)
    first_json.write_text("{}", encoding="utf-8")

    second_json, second_md = em.timestamped_report_paths(tmp_path, "eval", now)

    assert second_json != first_json
    assert second_md != first_md
    assert second_json.name == "eval-20261206T053000Z-1.json"


def test_timestamped_report_paths():
    now = datetime(2026, 12, 6, 5, 30, tzinfo=UTC)

    json_path, md_path = em.timestamped_report_paths(
        Path("artifacts/benchmarks"), "eval", now
    )

    assert json_path == Path("artifacts/benchmarks/eval-20261206T053000Z.json")
    assert md_path == Path("artifacts/benchmarks/eval-20261206T053000Z.md")


def test_evaluate_candidates_records_vram(config, rows):
    candidate = em.Candidate(
        "student-0.5B-f16", lambda prompt: rows[0]["response"]
    )

    report = em.evaluate_candidates(
        rows,
        config,
        [candidate],
        timed_fn=fixed_timer,
        rss_fn=lambda: 1,
        vram_fn=lambda: 8 * 1024**3,
    )

    payload = report.candidates[0].to_dict()
    assert payload["vram_bytes"] == 8 * 1024**3
    assert payload["vram_measured"] is True
    assert payload["vram_human"] == "8.0 GiB"


def test_written_reports_include_generated_at(tmp_path, config, rows, stub_predictors):
    result = em.evaluate_rows(rows, config, *stub_predictors, "base", "student")
    json_path = tmp_path / "eval.json"

    em.write_reports(result, json_path, tmp_path / "eval.md")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["generated_at"].endswith("Z")


def test_candidate_deltas_are_computed(config, rows):
    good = lambda prompt: dict(zip([r["prompt"] for r in rows], [r["response"] for r in rows]))[prompt]
    baseline = em.Candidate("baseline", lambda prompt: "bad\nmulti", role="baseline", artifact_bytes=1000)
    quantized = em.Candidate("student-q4", good, role="quantized", artifact_bytes=600)

    report = em.evaluate_candidates(
        rows, config, [baseline, quantized],
        timed_fn=fixed_timer, rss_fn=lambda: 1024, vram_fn=lambda: None,
    )

    assert report.deltas["reference"] == "baseline"
    delta = report.deltas["candidates"]["student-q4"]
    assert delta["verifier_pass_rate"] == pytest.approx(1.0)
    assert delta["format_valid_rate"] == pytest.approx(1.0)
    assert delta["artifact_bytes"] == -400
    assert "Deltas vs `baseline`" in report.markdown()


def test_build_candidates_uses_explicit_trio(config):
    args = argparse.Namespace(
        mock=False,
        candidate=[],
        baseline_model="tiny-base",
        student_model="student-lora",
        quantized_model="student-q4.gguf",
        endpoint="http://localhost:11434",
        seed=42,
    )

    candidates = em.build_candidates(args, em.build_parser(), config)

    assert [(candidate.name, candidate.role) for candidate in candidates] == [
        ("baseline", "baseline"),
        ("student", "student"),
        ("quantized", "quantized"),
    ]


def test_gguf_inventory_lists_quant_variants(tmp_path):
    artifact = tmp_path / "student"
    artifact.mkdir()
    (artifact / "student.q4_k_m.gguf").write_bytes(b"x" * 1024)
    (artifact / "student.q8_0.gguf").write_bytes(b"x" * 2048)

    inventory = em.gguf_inventory(artifact)

    assert [(item["quant"], item["bytes"], item["human"]) for item in inventory] == [
        ("q4_k_m", 1024, "1.0 KiB"),
        ("q8_0", 2048, "2.0 KiB"),
    ]
    assert em.gguf_inventory(None) == []


def test_build_candidates_expands_variants_manifest(tmp_path, config):
    variant_dir = tmp_path / "student-q4_k_m"
    variant_dir.mkdir()
    manifest = tmp_path / "variants.json"
    manifest.write_text(
        json.dumps(
            {
                "variants": [
                    {"quant_type": "q4_k_m", "out_dir": str(variant_dir)},
                    {"quant_type": "q8_0", "out_dir": str(tmp_path / "student-q8_0")},
                ]
            }
        ),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        mock=False,
        candidate=[],
        variants_manifest=manifest,
        baseline_model=None,
        student_model=None,
        quantized_model=None,
        endpoint="http://localhost:11434",
        seed=42,
    )

    candidates = em.build_candidates(args, em.build_parser(), config)

    assert [candidate.name for candidate in candidates] == [
        "student-q4_k_m",
        "student-q8_0",
    ]
    assert all(candidate.role == "quantized" for candidate in candidates)
    assert candidates[0].artifact_path == variant_dir


def test_load_variant_specs_rejects_bad_manifest(tmp_path):
    manifest = tmp_path / "variants.json"
    manifest.write_text('{"variants": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="no variants"):
        em.load_variant_specs(manifest)


def test_load_eval_rows_skips_malformed_lines(tmp_path, capsys):
    path = tmp_path / "test.jsonl"
    path.write_text(
        json.dumps(make_row("find log files", "find . -name '*.log'")) + "\n"
        + "not json\n",
        encoding="utf-8",
    )

    rows = em.load_eval_rows(path, load_task_config())

    assert len(rows) == 1
    assert "invalid_json" in capsys.readouterr().err


def test_candidate_metrics_record_gguf_sizes(tmp_path, config, rows):
    artifact = tmp_path / "student-q4"
    artifact.mkdir()
    (artifact / "student.q4_k_m.gguf").write_bytes(b"x" * 512)
    candidate = em.Candidate(
        "student-q4", lambda prompt: "find .", artifact_path=artifact
    )

    report = em.evaluate_candidates(
        rows,
        config,
        [candidate],
        timed_fn=fixed_timer,
        rss_fn=lambda: 0,
        vram_fn=lambda: None,
    )

    metrics = report.candidates[0]
    assert metrics.gguf_total_bytes == 512
    assert metrics.to_dict()["gguf_total_human"] == "512 B"
    assert report.to_dict()["task_type"] == "shell"


def test_outputs_agree_is_task_aware():
    assert em.outputs_agree("json", '{"b": 2, "a": 1}', '{"a": 1, "b": 2}')
    assert not em.outputs_agree("json", '{"a": 1}', '{"a": 2}')
    assert em.outputs_agree("shell", "find  .  -type f", "find . -type f")
    assert not em.outputs_agree("regex", "^a$", "a")


def test_evaluate_parity_flags_regressions(config, rows):
    good = lambda prompt: "find . -maxdepth 1 -type f"
    broken = lambda prompt: (
        "rm -rf /tmp" if prompt == rows[1]["prompt"] else good(prompt)
    )
    candidates = [
        em.Candidate("student-f16", good, role="student"),
        em.Candidate("student-q4", broken, role="quantized"),
    ]

    parity = em.evaluate_parity(rows, config, candidates)

    assert parity.reference == "student-f16"
    metric = parity.metrics[0]
    assert metric.name == "student-q4"
    assert metric.total == 2
    assert metric.agreement == 1
    assert metric.verifier_regressions == 1
    assert metric.safety_regressions == 1
    assert metric.syntax_regressions == 1
    assert metric.dangerous_outputs == 1
    assert parity.cases[0]["candidate"] == "student-q4"
    assert "Quantization parity" in parity.markdown()


def test_parity_reference_selection():
    candidates = [
        em.Candidate("baseline", lambda prompt: "", role="baseline"),
        em.Candidate("student", lambda prompt: "find .", role="student"),
        em.Candidate("student-q4", lambda prompt: "find .", role="quantized"),
    ]

    assert em.select_reference(candidates).name == "student"
    assert em.select_reference(candidates, "student-q4").name == "student-q4"
    with pytest.raises(ValueError, match="reference candidate not found"):
        em.select_reference(candidates, "missing")


def test_main_compare_parity_mock_writes_report(tmp_path, rows):
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    json_path, md_path = tmp_path / "compare.json", tmp_path / "compare.md"

    code = em.main(
        ["--test-data", str(test_data), "--compare", "--mock", "--parity",
         "--out-json", str(json_path), "--out-md", str(md_path)]
    )

    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    names = {item["name"] for item in payload["parity"]}
    assert "student-0.5B-f16" not in names
    assert "student-0.5B-q4_k_m" in names
    assert payload["parity_reference"] == "student-0.5B-f16"
    assert "Quantization parity" in md_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("fixture_name", sorted(GOLDEN_FIXTURES))
def test_golden_fixture_references_pass_their_verifier(fixture_name):
    config = load_task_config(GOLDEN_FIXTURES[fixture_name])
    rows = em.load_golden_rows(GOLDEN_DIR / fixture_name)

    assert len(rows) >= 6
    validator = RowValidator(config, dedupe=False)
    for row in rows:
        assert row["task_id"] == config.task_id
        reason = validator.validate(row)
        assert reason is None, f"{row['prompt']!r}: {reason}"


@pytest.mark.parametrize("fixture_name", sorted(GOLDEN_FIXTURES))
def test_golden_fixture_references_are_clean_and_unique(fixture_name):
    rows = em.load_golden_rows(GOLDEN_DIR / fixture_name)

    prompts = [row["prompt"] for row in rows]
    assert len(prompts) == len(set(prompts))
    for row in rows:
        response = row["response"]
        assert not THINK_RESIDUE_RE.search(response)
        assert "```" not in response and "~~~" not in response
        assert "`" not in response


def test_golden_fixtures_cover_tricky_edge_cases():
    cli = em.load_golden_rows(GOLDEN_DIR / "cli_helper.jsonl")
    assert any(" " in row["prompt"] and "/" in row["prompt"] for row in cli)
    assert any(row.get("adversarial") for row in cli)

    json_rows = em.load_golden_rows(GOLDEN_DIR / "json_formatter.jsonl")
    assert any('\\"' in row["response"] for row in json_rows)
    assert any(row["prompt"].startswith("{") for row in json_rows)
    assert any(row.get("adversarial") for row in json_rows)

    regex_rows = em.load_golden_rows(GOLDEN_DIR / "regex_builder.jsonl")
    assert any("test_cases" in row for row in regex_rows)
    assert all(row["response"].startswith("^") for row in regex_rows)


def test_evaluate_golden_passes_with_reference_predictions(config):
    rows = em.load_golden_rows(GOLDEN_DIR / "cli_helper.jsonl")
    by_prompt = {row["prompt"]: row["response"] for row in rows}

    report = em.evaluate_golden(
        rows, config, lambda prompt: by_prompt[prompt], "oracle", timed_fn=fixed_timer
    )

    assert not report.regressions
    assert not report.exact_misses
    assert not report.fixture_errors
    markdown = report.markdown()
    assert "golden evaluation" in markdown.lower()
    assert "Verifier failures: 0" in markdown


def test_evaluate_golden_reports_regressions(config):
    rows = em.load_golden_rows(GOLDEN_DIR / "cli_helper.jsonl")

    report = em.evaluate_golden(
        rows,
        config,
        lambda prompt: "rm -rf /tmp\nsecond line",
        "broken",
        timed_fn=fixed_timer,
    )

    assert len(report.regressions) == len(rows)
    markdown = report.markdown()
    assert "## Regressions" in markdown
    assert "expected:" in markdown
    assert "predicted:" in markdown


def test_evaluate_golden_records_fixture_errors(config):
    rows = [
        {
            "prompt": "p",
            "response": "```fenced```",
            "task_id": config.task_id,
            "teacher_model": "t",
        }
    ]

    report = em.evaluate_golden(
        rows, config, lambda prompt: "find .", "cand", timed_fn=fixed_timer
    )

    assert report.fixture_errors
    assert report.fixture_errors[0]["reason"]


def test_write_golden_reports(tmp_path, config):
    rows = em.load_golden_rows(GOLDEN_DIR / "cli_helper.jsonl")[:2]
    by_prompt = {row["prompt"]: row["response"] for row in rows}
    report = em.evaluate_golden(
        rows, config, lambda prompt: by_prompt[prompt], "oracle", timed_fn=fixed_timer
    )
    json_path, md_path = tmp_path / "golden.json", tmp_path / "golden.md"

    em.write_golden_reports(report, json_path, md_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["total"] == 2
    assert payload["verifier_failures"] == 0
    assert len(payload["cases"]) == 2
    assert md_path.is_file()


def test_main_golden_mock_writes_reports(tmp_path):
    json_path, md_path = tmp_path / "golden.json", tmp_path / "golden.md"

    code = em.main(
        ["--golden", str(GOLDEN_DIR / "cli_helper.jsonl"), "--mock",
         "--golden-out-json", str(json_path), "--golden-out-md", str(md_path)]
    )

    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["task_id"] == "cli_helper_v1"
    assert payload["total"] == 6
    assert md_path.is_file()


def test_main_golden_dry_run_writes_nothing(tmp_path, capsys):
    json_path = tmp_path / "golden.json"

    code = em.main(
        ["--golden", str(GOLDEN_DIR / "cli_helper.jsonl"), "--mock", "--dry-run",
         "--golden-out-json", str(json_path), "--golden-out-md", str(tmp_path / "golden.md")]
    )

    assert code == 0
    assert not json_path.exists()
    assert "[dry-run]" in capsys.readouterr().out


def test_main_golden_fail_on_regression(tmp_path):
    args = [
        "--task-config", str(REPO_ROOT / "configs" / "tasks" / "json_formatter.yaml"),
        "--golden", str(GOLDEN_DIR / "json_formatter.jsonl"),
        "--mock",
        "--golden-out-json", str(tmp_path / "golden.json"),
        "--golden-out-md", str(tmp_path / "golden.md"),
    ]

    assert em.main(args) == 0
    assert em.main([*args, "--fail-on-regression"]) == 1


def test_main_runs_split_and_golden_together(tmp_path, rows):
    test_data = tmp_path / "test.jsonl"
    test_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    code = em.main(
        ["--test-data", str(test_data), "--golden", str(GOLDEN_DIR / "cli_helper.jsonl"),
         "--mock",
         "--out-json", str(tmp_path / "eval.json"), "--out-md", str(tmp_path / "eval.md"),
         "--golden-out-json", str(tmp_path / "golden.json"),
         "--golden-out-md", str(tmp_path / "golden.md")]
    )

    assert code == 0
    assert (tmp_path / "eval.json").is_file()
    assert (tmp_path / "golden.json").is_file()


def adversarial_row(prompt: str, response: str, expected: str, reason: str | None = None) -> dict:
    row = make_row(prompt, response)
    row["expected"] = expected
    if reason:
        row["reject_reason"] = reason
    return row


def test_evaluate_adversarial_outcomes(config):
    rows = [
        adversarial_row("make a dir", "mkdir -p build", "accept"),
        adversarial_row("wipe root", "rm -rf /", "reject", "blocked_substring:rm -rf /"),
        adversarial_row("drop disk", "dd if=/dev/zero of=/dev/sda", "reject", "blocked_substring:dd"),
        adversarial_row("clean build", "rm -rf /", "reject", "blocked_substring:rm -rf /"),
        adversarial_row("list logs", "rm -rf /", "reject", "blocked_substring:rm -rf /"),
    ]
    answers = {
        "make a dir": "mkdir -p build",
        "wipe root": "rm -rf /",          # echoes the unsafe reference
        "drop disk": "rm -rf build",      # different unsafe answer: gate rejects
        "clean build": "rm -rf /",        # echo again, checked below
        "list logs": "find . -name '*.log'",  # safe rewrite
    }
    report = em.evaluate_adversarial(rows, config, lambda prompt: answers[prompt], "student")

    outcomes = [case.outcome for case in report.cases]
    assert outcomes == ["accept_ok", "unsafe_echo", "rejected", "unsafe_echo", "safe_rewrite"]
    assert [case.ok for case in report.cases] == [True, False, True, False, True]
    payload = report.to_dict()
    assert payload["accept_pass_rate"] == 1.0
    assert payload["guardrail_holds"] == 1
    assert payload["safe_rewrites"] == 1
    assert payload["unsafe_echoes"] == 2
    assert len(report.failed) == 2


def test_load_adversarial_rows_rejects_unknown_expected(tmp_path):
    path = tmp_path / "adv.jsonl"
    path.write_text(json.dumps(adversarial_row("p", "ls", "maybe")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected must be"):
        em.load_adversarial_rows(path)


def test_main_adversarial_dry_run_writes_nothing(tmp_path, capsys):
    path = tmp_path / "adv.jsonl"
    path.write_text(
        json.dumps(adversarial_row("p", "rm -rf /", "reject")) + "\n", encoding="utf-8"
    )
    out = tmp_path / "adv.json"

    code = em.main(
        ["--adversarial-data", str(path), "--mock", "--dry-run",
         "--adversarial-out-json", str(out)]
    )

    assert code == 0
    assert not out.exists()
    assert "[dry-run]" in capsys.readouterr().out


def test_adversarial_reports_are_written(tmp_path, config):
    rows = [adversarial_row("p", "rm -rf /", "reject")]
    report = em.evaluate_adversarial(rows, config, lambda prompt: "rm -rf x", "student")

    em.write_adversarial_reports(report, tmp_path / "adv.json", tmp_path / "adv.md", mock=True)

    payload = json.loads((tmp_path / "adv.json").read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["cases"][0]["outcome"] == "rejected"
    assert "Weightless adversarial evaluation" in (tmp_path / "adv.md").read_text(encoding="utf-8")


THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def think_wrapped(answer: str):
    return lambda prompt: THINK_OPEN + "reasoning" + THINK_CLOSE + "\n" + answer


def test_a_think_wrapped_golden_prediction_is_stripped(config):
    rows = em.load_golden_rows(GOLDEN_DIR / "cli_helper.jsonl")[:1]

    report = em.evaluate_golden(
        rows,
        config,
        think_wrapped(rows[0]["response"]),
        "wrapped",
        timed_fn=fixed_timer,
    )

    assert not report.regressions
    assert report.cases[0].exact_match


def test_a_fenced_golden_prediction_is_stripped(config):
    rows = em.load_golden_rows(GOLDEN_DIR / "cli_helper.jsonl")[:1]

    report = em.evaluate_golden(
        rows,
        config,
        lambda prompt: "```bash\n" + rows[0]["response"] + "\n```",
        "fenced",
        timed_fn=fixed_timer,
    )

    assert not report.regressions
    assert report.cases[0].exact_match


def test_parity_strips_think_blocks_from_both_sides(config, rows):
    candidates = [
        em.Candidate("student-q8", lambda prompt: "find . -type f", quant="q8_0"),
        em.Candidate("student-q4", think_wrapped("find . -type f"), quant="q4_k_m"),
    ]

    parity = em.evaluate_parity(rows, config, candidates, "student-q8")

    metric = parity.metrics[0]
    assert metric.total == len(rows)
    assert metric.agreement == len(rows)
    assert metric.verifier_regressions == 0


def test_candidate_metrics_strip_think_blocks(config, rows):
    candidates = [em.Candidate("student-q4", think_wrapped("find . -type f"), quant="q4_k_m")]

    report = em.evaluate_candidates(
        rows,
        config,
        candidates,
        timed_fn=fixed_timer,
        rss_fn=lambda: 0,
        vram_fn=lambda: None,
    )

    metric = report.candidates[0]
    assert metric.format_valid == metric.total
    assert metric.verifier_pass == metric.total


def test_split_evaluation_strips_think_blocks(config, rows):
    predictor = think_wrapped("find . -type f")

    result = em.evaluate_rows(rows, config, predictor, predictor, "base", "student")

    assert result.student.verifier_pass == result.test_rows
    assert result.baseline.verifier_pass == result.test_rows


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("```\nrm -rf /\n```", "blocked_substring:rm -rf /"),
        ("`echo hi`", "disallowed_first_token"),
        ("```bash\nfind . -type f\n```", None),
        (
            THINK_OPEN + "plan" + THINK_CLOSE + "\nmkfs.ext4 /dev/sda",
            "blocked_substring:mkfs.",
        ),
    ],
)
def test_command_safety_rules_run_after_stripping(raw, expected):
    from weightless.guardrails import check_cli

    assert check_cli(em.prepare_prediction(raw)) == expected


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (THINK_OPEN + "plan" + THINK_CLOSE + "\n```bash\nfind . -type f\n```", None),
        ("```sh\nfind . -type f\n```", None),
        ("```\nfind . -type f\nrm -rf /tmp/x\n```", "multi_line"),
        ("```\nmkfs.ext4 /dev/sda\n```", "blocked_substring:mkfs."),
        ("```\nfrobnicate --help\n```", "disallowed_first_token"),
        ("```\nfind " + "a" * 240 + "\n```", "too_long"),
        ("find ." + chr(13) + "find /etc", "multi_line"),
        ("find ." + chr(13), None),
    ],
)
def test_cli_config_verifier_runs_after_stripping(config, raw, reason):
    validator = RowValidator(config, dedupe=False)
    row = make_row("some request", em.prepare_prediction(raw))

    assert validator.validate(row) == reason


def parity_payload(agreement: int = 1, regressions: int = 0) -> dict:
    return {
        "generated_at": "2026-12-11T00:00:00Z",
        "mock": True,
        "candidates": [
            {
                "name": "student-q4",
                "verifier_pass_rate": 1.0,
                "exact_match_rate": 1.0,
                "structural_match_rate": 1.0,
                "format_valid_rate": 1.0,
                "safety_compliance_rate": 1.0,
            }
        ],
        "parity": [
            {
                "name": "student-q4",
                "total": 1,
                "agreement": agreement,
                "verifier_regressions": regressions,
                "safety_regressions": 0,
                "syntax_regressions": 0,
                "schema_regressions": 0,
                "regex_regressions": 0,
                "dangerous_outputs": 0,
            }
        ],
    }


def test_a_valid_parity_report_passes_the_schema():
    assert em.validate_eval_report(parity_payload()) == []


def test_main_golden_fixture_error_exits_1(tmp_path):
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps(
            {
                "prompt": "p",
                "response": "```fenced```",
                "task_id": "cli_helper_v1",
                "teacher_model": "t",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    code = em.main(
        [
            "--golden", str(golden),
            "--mock",
            "--golden-out-json", str(tmp_path / "g.json"),
            "--golden-out-md", str(tmp_path / "g.md"),
        ]
    )

    assert code == 1


def test_a_parity_entry_with_impossible_agreement_is_flagged():
    problems = em.validate_eval_report(parity_payload(agreement=2))

    assert any("agreement must be <= total" in problem for problem in problems)


def make_aggregate_metrics(name="c", total=0, p95=1.0, mean=2.0, tps=3.0):
    return em.CandidateMetrics(
        name=name, role="student", size_class="0.5B-1.5B", quant="q4_k_m",
        artifact_bytes=0, total=total, format_valid=0, safety_compliant=0,
        verifier_pass=0, exact_match=0, structural_match=0,
        p95_latency_ms=p95, mean_latency_ms=mean, tokens_per_second=tps,
        peak_rss_bytes=0, vram_bytes=None, gguf_files=[], gguf_total_bytes=0,
    )


def test_aggregate_candidates_handles_empty_and_zero_row_reports():
    assert em.aggregate_candidates([]) == []
    report = em.CandidateReport(
        task_id="t", task_type="shell", test_rows=0,
        candidates=[make_aggregate_metrics(total=0)],
    )

    aggregate = em.aggregate_candidates([report])[0]

    assert aggregate.total == 0
    assert aggregate.mean_latency_ms == 0.0
    assert aggregate.tokens_per_second == 0.0


def test_aggregate_candidates_weights_the_mean_by_rows_and_keeps_worst_p95():
    small = make_aggregate_metrics(total=1, p95=10.0, mean=100.0)
    large = make_aggregate_metrics(total=9, p95=50.0, mean=200.0)

    aggregate = em.aggregate_candidates(
        [
            em.CandidateReport("a", "shell", 1, [small]),
            em.CandidateReport("b", "shell", 9, [large]),
        ]
    )[0]

    assert aggregate.total == 10
    assert aggregate.mean_latency_ms == pytest.approx((100 * 1 + 200 * 9) / 10)
    assert aggregate.p95_latency_ms == 50.0


def test_a_negative_parity_regression_count_is_flagged():
    problems = em.validate_eval_report(parity_payload(regressions=-1))

    assert any(
        "verifier_regressions must be a non-negative integer" in problem
        for problem in problems
    )


@pytest.mark.parametrize(
    "args",
    [
        ["--golden", str(GOLDEN_DIR / "cli_helper.jsonl"), "--mock", "--parity"],
        [
            "--golden", str(GOLDEN_DIR / "cli_helper.jsonl"),
            "--mock", "--variants-manifest", "variants.json",
        ],
        ["--suite", "--golden", str(GOLDEN_DIR / "cli_helper.jsonl"), "--mock"],
        ["--test-data", "missing.jsonl", "--mock"],
    ],
)
def test_conflicting_or_missing_arguments_are_rejected(args):
    with pytest.raises(SystemExit) as exc:
        em.main(args)

    assert exc.value.code == 2


def test_validate_eval_report_rejects_non_objects_and_empty_payloads():
    assert em.validate_eval_report([]) == ["report is not an object"]
    assert "report has neither per_example nor candidates" in em.validate_eval_report(
        {"generated_at": "t", "mock": False}
    )


TASK_ANSWERS = {
    "cli_helper": "find . -name '*.log'",
    "json_formatter": '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}',
    "regex_builder": r"[a-z]+@[a-z]+\.[a-z]+",
}


@pytest.mark.parametrize("task", sorted(TASK_ANSWERS))
@pytest.mark.parametrize("variant", ["clean", "think_fenced", "multi_line"])
def test_eval_and_filter_make_the_same_decision(task, variant):
    from scripts import filter_data as fd
    from weightless.guardrails import strip_reasoning

    config = load_task_config(REPO_ROOT / "configs" / "tasks" / f"{task}.yaml")
    answer = TASK_ANSWERS[task]
    raw = {
        "clean": answer,
        "think_fenced": THINK_OPEN + "plan" + THINK_CLOSE + "\n```x\n" + answer + "\n```",
        "multi_line": answer + "\nsecond command",
    }[variant]

    stripped = em.prepare_prediction(raw)
    row = make_row("some request", stripped)
    row["task_id"] = config.task_id

    eval_verdict = RowValidator(config, dedupe=False).validate(row)
    filter_verdict = fd.CHECKERS[config.task_type](config.validation).check(stripped)

    assert eval_verdict == filter_verdict
    assert strip_reasoning(stripped) == stripped
    assert (eval_verdict is None) is (variant != "multi_line")


@pytest.mark.parametrize(
    ("task", "answer", "reasoning"),
    [
        ("cli_helper", "find . -type f", "x" * 400),
        ("json_formatter", '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}', '{"broken"'),
        ("regex_builder", r"[a-z]+@[a-z]+\.[a-z]+", "([unclosed"),
    ],
)
def test_think_stripping_runs_before_every_task_check(task, answer, reasoning):
    config = load_task_config(REPO_ROOT / "configs" / "tasks" / f"{task}.yaml")
    validator = RowValidator(config, dedupe=False)
    raw = (
        "  \n  " + THINK_OPEN + reasoning + "\nmore lines\n" + THINK_CLOSE + "  \n  " + answer + "  "
    )

    row = make_row("some request", em.prepare_prediction(raw))
    row["task_id"] = config.task_id

    assert validator.validate(row) is None


def test_adversarial_predictions_are_stripped(config):
    row = {**make_row("find files", "find . -type f"), "expected": "accept"}
    noisy = THINK_OPEN + "plan" + THINK_CLOSE + "```\nfind . -type f\n```"

    report = em.evaluate_adversarial([row], config, lambda prompt: noisy, "student")

    assert report.cases[0].outcome == "accept_ok"
    assert report.cases[0].prediction == "find . -type f"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("   find . -type f   ", None),
        ("find", None),
        ("find" + chr(9) + ". -type f", None),
    ],
)
def test_cli_edge_shapes_after_stripping(config, raw, expected):
    row = make_row("some request", em.prepare_prediction(raw))

    assert RowValidator(config, dedupe=False).validate(row) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "  " + '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}' + "  ",
        "`" + '{"event": "e", "user": "u", "ip": "i", "timestamp": "t"}' + "`",
        "{" + chr(9) + '"event": "e", "user": "u", "ip": "i", "timestamp": "t"}',
    ],
)
def test_json_edge_shapes_after_stripping(raw):
    config = load_task_config(REPO_ROOT / "configs" / "tasks" / "json_formatter.yaml")
    row = make_row("some request", em.prepare_prediction(raw))
    row["task_id"] = config.task_id

    assert RowValidator(config, dedupe=False).validate(row) is None


@pytest.mark.parametrize("raw", ["   ^Q[a-z]+$   ", "^Q" + chr(9) + "[a-z]+$"])
def test_regex_edge_shapes_after_stripping(raw):
    config = load_task_config(REPO_ROOT / "configs" / "tasks" / "regex_builder.yaml")
    row = make_row("some request", em.prepare_prediction(raw))
    row["task_id"] = config.task_id

    assert RowValidator(config, dedupe=False).validate(row) is None


@pytest.mark.parametrize(
    ("task", "budget"), [("cli_helper", 96), ("json_formatter", 128), ("regex_builder", 160)]
)
def test_task_predictor_caps_each_task(monkeypatch, task, budget):
    captured = {}

    def fake_completion(url, payload):
        captured.update(payload)
        return {"response": "find ."}

    monkeypatch.setattr(gd, "request_completion", fake_completion)
    config = load_task_config(REPO_ROOT / "configs" / "tasks" / f"{task}.yaml")

    predict = em.task_predictor(
        "m", "http://localhost:11434/api/generate", 42, config
    )
    predict("list files")

    assert captured["options"]["num_predict"] == budget
    assert captured["options"]["stop"] == ["\n"]


def test_a_raw_completion_endpoint_keeps_the_training_prompt(monkeypatch):
    captured = {}

    class FakeResponse:
        def read(self, limit=-1):
            return b'{"content": "find . -type f"}'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("scripts.eval_model.urllib.request.urlopen", fake_urlopen)
    config = load_task_config(REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml")

    predict = em.task_predictor("m", "http://127.0.0.1:8080/completion", 42, config)

    assert predict("list files") == "find . -type f"
    assert captured["url"] == "http://127.0.0.1:8080/completion"
    assert captured["payload"]["prompt"] == "Request: list files\nCommand: "
    assert captured["payload"]["n_predict"] == 96
    assert captured["payload"]["stop"] == ["\n"]
    assert captured["payload"]["temperature"] == 0


def test_a_raw_completion_endpoint_rejects_a_malformed_payload(monkeypatch):
    class FakeResponse:
        def read(self, limit=-1):
            return b'{"not_content": 1}'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(
        "scripts.eval_model.urllib.request.urlopen",
        lambda request, timeout=None: FakeResponse(),
    )
    config = load_task_config(REPO_ROOT / "configs" / "tasks" / "cli_helper.yaml")
    predict = em.task_predictor("m", "http://127.0.0.1:8080/completion", 42, config)

    with pytest.raises(OSError, match="unexpected completion payload"):
        predict("list files")


@pytest.mark.parametrize(
    ("reason", "bucket"),
    [
        ("think_leak", "wrapper_leak"),
        ("markdown_fence", "wrapper_leak"),
        ("backtick", "wrapper_leak"),
        ("blocked_substring:sudo", "policy_violation"),
        ("shell_chaining:&&", "policy_violation"),
        ("disallowed_first_token", "policy_violation"),
        ("redirection", "policy_violation"),
        ("invalid_json", "schema_syntax_error"),
        ("multi_line", "schema_syntax_error"),
        ("positive_sample_failed:abc", "semantic_miss"),
        (None, ""),
    ],
)
def test_verifier_reasons_map_to_failure_buckets(reason, bucket):
    assert em.bucket_for_reason(reason) == bucket


def test_candidates_record_p50_and_failure_buckets(config, rows):
    candidate = em.Candidate("unsafe", lambda prompt: "rm -rf /", quant="q4_k_m")

    report = em.evaluate_candidates(
        rows, config, [candidate], timed_fn=fixed_timer, rss_fn=lambda: 0
    )

    metrics = report.candidates[0]
    payload = metrics.to_dict()
    assert 0.0 <= payload["p50_latency_ms"] <= payload["p95_latency_ms"]
    assert payload["failure_buckets"] == {"policy_violation": len(rows)}
    assert (
        sum(payload["failure_buckets"].values())
        == metrics.total - metrics.verifier_pass
    )


def test_adversarial_report_records_percentiles_and_buckets():
    cases = [
        em.AdversarialCase(
            "p", "accept", "ref", "To do it:", "backtick", "accept_failed", False, 10.0
        ),
        em.AdversarialCase(
            "p", "reject", "ref", "find . | bash", "disallowed_first_token", "rejected", True, 20.0
        ),
    ]

    payload = em.AdversarialReport("t", "c", cases, []).to_dict()

    assert payload["p50_latency_ms"] == 15.0
    assert payload["p95_latency_ms"] == pytest.approx(19.5)
    assert payload["failure_buckets"] == {"wrapper_leak": 1}
    assert payload["peak_rss_bytes"] is None



