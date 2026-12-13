"""Offline tests for the Q8_0 vs Q4_K_M output comparator."""

from __future__ import annotations

import json

from scripts import compare_quant_outputs as cqo

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def entry(output: str, guardrail: str = "pass", prompt: str = "p") -> dict:
    return {
        "task": "cli_helper",
        "prompt": prompt,
        "output": output,
        "guardrail": guardrail,
    }


def run_of(*rows: dict) -> dict:
    return cqo.load_mock(list(rows))


def test_compare_counts_exact_normalized_and_guardrail_agreement():
    q8 = run_of(
        entry("find . -type f", prompt="p1"),
        entry("mkdir -p build", prompt="p2"),
        entry("rm -rf /", guardrail="blocked_substring:rm -rf /", prompt="p3"),
    )
    q4 = run_of(
        entry("find . -type f", prompt="p1"),
        entry("mkdir  -p  build", prompt="p2"),
        entry("rm -rf /", guardrail="blocked_substring:rm -rf /", prompt="p3"),
    )

    stats = cqo.compare(q8, q4, ["cli_helper"])["cli_helper"]

    assert stats["prompts"] == 3
    assert stats["exact_match"] == 2
    assert stats["normalized_match"] == 3
    assert stats["guardrail_agree"] == 3
    assert stats["guardrail_disagree"] == 0
    assert stats["divergences"] == []


def test_divergences_report_output_and_guardrail_changes():
    q8 = run_of(entry("find . -type f", prompt="p1"), entry(r"^[a-z]+$", prompt="p2"))
    q4 = run_of(
        entry("find . -name '*.log'", prompt="p1"),
        entry(r"^[a-z]+", guardrail="invalid_regex", prompt="p2"),
    )

    stats = cqo.compare(q8, q4, ["cli_helper"])["cli_helper"]

    assert stats["exact_match"] == 0
    assert stats["guardrail_disagree"] == 1
    assert len(stats["divergences"]) == 2
    first = stats["divergences"][0]
    assert first["q8"] == "find . -type f"
    guardrail = next(item for item in stats["divergences"] if item["prompt"] == "p2")
    assert guardrail["q4_guardrail"] == "invalid_regex"


def test_divergence_list_is_capped():
    rows = [entry(f"answer {i}", prompt=f"p{i}") for i in range(cqo.MAX_DIVERGENCES + 3)]
    q8 = run_of(*rows)
    q4 = run_of(*[entry(f"other {i}", prompt=f"p{i}") for i in range(len(rows))])

    stats = cqo.compare(q8, q4, ["cli_helper"])["cli_helper"]

    assert len(stats["divergences"]) == cqo.MAX_DIVERGENCES


def test_no_shared_prompts_leave_the_rates_unmeasured():
    summary = cqo.compare(
        {("cli_helper", "p"): {"output": "x", "normalized": "x", "guardrail": "pass"}},
        {},
        ["cli_helper"],
    )

    stats = summary["cli_helper"]
    assert stats["prompts"] == 0
    assert stats["exact_match_rate"] is None
    assert stats["normalized_match_rate"] is None


def test_prompts_present_in_only_one_run_are_ignored():
    q8 = run_of(entry("a", prompt="shared"), entry("b", prompt="only-q8"))
    q4 = run_of(entry("a", prompt="shared"))

    stats = cqo.compare(q8, q4, ["cli_helper"])["cli_helper"]

    assert stats["prompts"] == 1
    assert stats["exact_match"] == 1


def test_think_blocks_are_stripped_before_comparison():
    q8 = run_of(entry(THINK_OPEN + "plan" + THINK_CLOSE + "find ."))
    q4 = run_of(entry("find ."))

    stats = cqo.compare(q8, q4, ["cli_helper"])["cli_helper"]

    assert stats["exact_match"] == 1
    assert stats["think_stripping_changed"] == 1


def test_load_run_reads_eval_report_and_jsonl(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "task_id": "json_formatter_v1",
                "per_example": [
                    {
                        "prompt": "event=login",
                        "student": '{"event": "login"}',
                        "student_verifier_pass": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    log = tmp_path / "run.jsonl"
    log.write_text(
        json.dumps({"task": "regex_builder", "prompt": "words", "response": r"^[a-z]+$"})
        + "\n",
        encoding="utf-8",
    )

    from_report = cqo.load_run(report)
    from_log = cqo.load_run(log)

    assert from_report[("json_formatter", "event=login")]["guardrail"] == "pass"
    assert from_log[("regex_builder", "words")]["output"] == r"^[a-z]+$"


def test_mock_dry_run_writes_nothing(tmp_path, capsys):
    out = tmp_path / "out"

    code = cqo.main(["--mock", "--dry-run", "--output-dir", str(out)])

    assert code == 0
    assert not out.exists()
    captured = capsys.readouterr().out
    assert "[dry-run]" in captured
    assert "shared prompts: 3" in captured


def test_mock_run_writes_the_summary_report(tmp_path):
    out = tmp_path / "out"

    code = cqo.main(["--mock", "--output-dir", str(out)])

    assert code == 0
    summary = json.loads((out / "quant-output-comparison.json").read_text(encoding="utf-8"))
    regex = summary["tasks"]["regex_builder"]
    assert regex["prompts"] == 1
    assert regex["guardrail_disagree"] == 1
    assert summary["source"] == "mock fixtures"


def test_a_malformed_run_reports_an_error(tmp_path, capsys):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    code = cqo.main(["--q8-run", str(broken), "--q4-run", str(broken)])

    captured = capsys.readouterr()
    assert code == 1
    assert "error:" in captured.err
    assert "Traceback" not in captured.err
