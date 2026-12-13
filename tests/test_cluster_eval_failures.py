"""Offline tests for eval failure clustering."""

from __future__ import annotations

import json

from scripts import cluster_eval_failures as cef


def write_report(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def example(prompt: str, passed: bool, reason: str | None = None) -> dict:
    return {
        "prompt": prompt,
        "student_verifier_pass": passed,
        "student_verifier_reason": reason,
    }


def test_failures_cluster_by_reason_prefix():
    rows = [
        example("ok one", True),
        example("bad cli", False, "blocked_substring:rm -rf /"),
        example("bad cli 2", False, "blocked_substring:rm -rf /"),
        example("bad json", False, "missing_key:user"),
        example("bad regex", False, "test_case_failed:abc"),
        example("bad regex 2", False, "test_case_failed:zzz"),
    ]

    summary = cef.cluster(rows, top=1)

    assert summary["examples"] == 6
    assert summary["failures"] == 5
    assert summary["pass_rate"] == 0.167
    names = list(summary["clusters"])
    assert names[0] == "blocked_substring"
    assert summary["clusters"]["blocked_substring"]["count"] == 2
    assert summary["clusters"]["test_case_failed"]["count"] == 2
    assert len(summary["clusters"]["test_case_failed"]["examples"]) == 1
    assert summary["clusters"]["missing_key"]["reasons"] == {"missing_key:user": 1}


def test_guardrail_rows_and_plain_pass_flags_are_understood():
    rows = [
        {"prompt": "a", "guardrail": "pass"},
        {"prompt": "b", "guardrail": "invalid_regex"},
        {"prompt": "c", "pass": True},
        {"prompt": "d", "pass": False},
    ]

    summary = cef.cluster(rows)

    assert summary["failures"] == 2
    assert set(summary["clusters"]) == {"failed", "invalid_regex"}


def test_jsonl_and_json_reports_load_the_same(tmp_path):
    rows = [example("a", False, "invalid_regex"), example("b", True)]
    report = write_report(tmp_path / "r.json", {"task_id": "regex_builder_v1", "per_example": rows})
    log = tmp_path / "r.jsonl"
    log.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    from_json = cef.cluster(cef.read_report(report))
    from_jsonl = cef.cluster(cef.read_report(log))

    assert from_json == from_jsonl


def test_dry_run_writes_nothing(tmp_path, capsys):
    report = write_report(tmp_path / "r.json", {"per_example": [example("a", False, "invalid_regex")]})
    out = tmp_path / "clusters.json"

    assert cef.main(["--report", str(report), "--output", str(out), "--dry-run"]) == 0

    assert not out.exists()
    assert "[dry-run] 1/1 failures" in capsys.readouterr().out


def test_output_file_is_written(tmp_path):
    report = write_report(tmp_path / "r.json", {"per_example": [example("a", False, "invalid_regex")]})
    out = tmp_path / "nested" / "clusters.json"

    assert cef.main(["--report", str(report), "--output", str(out)]) == 0

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["clusters"]["invalid_regex"]["count"] == 1


def test_a_malformed_report_reports_an_error(tmp_path, capsys):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    code = cef.main(["--report", str(broken)])

    captured = capsys.readouterr()
    assert code == 1
    assert "error:" in captured.err
    assert "Traceback" not in captured.err
