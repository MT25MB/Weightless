"""Offline tests for the token estimator."""

from __future__ import annotations

import json

from scripts import estimate_tokens as et


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_estimate_text_methods():
    assert et.estimate_text("one two three") == 3
    assert et.estimate_text("abcdefgh", "chars") == 2
    assert et.estimate_text("", "chars") == 0


def test_analyze_sums_fields_per_row():
    rows = [
        {"prompt": "a b", "response": "c d e"},
        {"prompt": "f", "response": "g h"},
    ]

    summary = et.analyze(rows, ("prompt", "response"))

    assert summary["rows"] == 2
    assert summary["total"] == 8
    assert summary["per_field"] == {"prompt": 3, "response": 5}
    assert summary["max"] == 5
    assert summary["mean"] == 4.0


def test_plain_text_file_is_one_record(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello world from a text file", encoding="utf-8")

    rows = et.read_rows(path)
    summary = et.analyze(rows, ("text",))

    assert summary["rows"] == 1
    assert summary["total"] == 6


def test_budget_flag_sets_exit_code(tmp_path, capsys):
    path = write_jsonl(tmp_path / "data.jsonl", [{"prompt": "a b c", "response": "d e"}])

    assert et.main(["--input-path", str(path), "--max-tokens", "10"]) == 0
    assert et.main(["--input-path", str(path), "--max-tokens", "2"]) == 1

    assert "exceeds the 2 budget" in capsys.readouterr().err


def test_json_output(tmp_path, capsys):
    path = write_jsonl(tmp_path / "data.jsonl", [{"prompt": "a b"}])

    assert et.main(["--input-path", str(path), "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2
    assert payload["per_field"]["prompt"] == 2


def test_dry_run_never_fails_on_budget(tmp_path, capsys):
    path = write_jsonl(tmp_path / "data.jsonl", [{"prompt": "a b c"}])

    assert et.main(["--input-path", str(path), "--max-tokens", "1", "--dry-run"]) == 0

    assert "[dry-run]" in capsys.readouterr().out


def test_distribution_stats_are_reported():
    rows = [{"prompt": "a"}, {"prompt": "a b"}, {"prompt": "a b c"}, {"prompt": "a b c d"}]

    summary = et.analyze(rows, ("prompt",))

    assert summary["min"] == 1
    assert summary["median"] == 2.5
    assert summary["p95"] == 4.0
    assert summary["max"] == 4


def test_over_budget_records_are_flagged_individually(tmp_path, capsys):
    path = write_jsonl(
        tmp_path / "data.jsonl",
        [{"prompt": "a b"}, {"prompt": "a b c d e f"}, {"prompt": "a"}],
    )

    assert et.main(["--input-path", str(path), "--max-tokens", "3"]) == 1

    err = capsys.readouterr().err
    assert "record 2" in err
    assert "exceeds the 3 budget" in err
    assert "(1 record(s) over)" in err


def test_an_invalid_jsonl_line_reports_an_error(tmp_path, capsys):
    path = tmp_path / "rows.jsonl"
    path.write_text("{not json\n", encoding="utf-8")

    code = et.main(["--input", str(path)])

    captured = capsys.readouterr()
    assert code == 1
    assert "error:" in captured.err
    assert "Traceback" not in captured.err


def test_a_non_object_jsonl_row_reports_an_error(tmp_path, capsys):
    path = tmp_path / "rows.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")

    code = et.main(["--input", str(path)])

    captured = capsys.readouterr()
    assert code == 1
    assert "JSON object" in captured.err
    assert "Traceback" not in captured.err
