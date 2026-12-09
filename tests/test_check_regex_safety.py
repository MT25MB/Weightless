"""Offline tests for the regex safety checker."""

from __future__ import annotations

import json

from scripts import check_regex_safety as crs

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def write_jsonl(path, rows):
    path.write_text(
        "\n".join(item if isinstance(item, str) else json.dumps(item) for item in rows)
        + "\n",
        encoding="utf-8",
    )
    return path


def test_a_valid_pattern_with_samples_passes():
    result = crs.check_pattern(r"^\d{4}$", ["2026"], ["abcd"])

    assert result["status"] == "valid"
    assert result["reason"] is None
    assert result["severity"] is None


def test_syntax_errors_are_invalid():
    result = crs.check_pattern("[unclosed")

    assert result["status"] == "invalid"
    assert result["reason"].startswith("invalid_regex")
    assert result["severity"] == "medium"


def test_nested_quantifiers_are_unsafe():
    result = crs.check_pattern("(a+)+")

    assert result["status"] == "unsafe"
    assert result["severity"] == "high"
    assert "nested_quantifier" in result["risks"]


def test_quantified_alternation_is_unsafe():
    result = crs.check_pattern("(a|aa)+")

    assert result["status"] == "unsafe"
    assert "quantified_alternation" in result["risks"]


def test_repeated_wildcards_are_unsafe():
    assert "repeated_wildcard" in crs.check_pattern(".*.*x")["risks"]


def test_sample_failures_are_reported():
    missed = crs.check_pattern(r"^\d{4}$", ["ab12"])
    matched = crs.check_pattern(r"^\d+$", [], ["123"])

    assert (missed["status"], missed["reason"]) == (
        "sample_failed",
        "positive_sample_failed:ab12",
    )
    assert matched["reason"] == "negative_sample_matched:123"


def test_think_blocks_are_stripped_before_compiling():
    result = crs.check_pattern(THINK_OPEN + "reasoning" + THINK_CLOSE + r"^[a-z]+$")

    assert result["status"] == "valid"
    assert result["think_stripped"] is True
    assert result["pattern"] == r"^[a-z]+$"


def test_a_think_only_answer_is_invalid():
    result = crs.check_pattern(THINK_OPEN + "never finished")

    assert result["status"] == "invalid"
    assert result["reason"] == "empty_response"


def test_mock_fixtures_cover_every_status():
    summary = crs.analyze_cases(crs.MOCK_CASES)

    for status in ("valid", "invalid", "unsafe", "sample_failed"):
        assert summary[status] >= 1
    assert summary["think_stripped"] == 1
    assert {"nested_quantifier", "quantified_alternation"} <= set(summary["risk_codes"])


def test_fail_on_unsafe_sets_the_exit_code(tmp_path):
    output = tmp_path / "out"

    assert crs.main(["--mock", "--output-dir", str(output)]) == 0
    assert crs.main(["--mock", "--output-dir", str(output), "--fail-on-unsafe"]) == 1


def test_dry_run_writes_nothing(tmp_path, capsys):
    output = tmp_path / "out"

    assert crs.main(["--mock", "--dry-run", "--output-dir", str(output)]) == 0

    assert not output.exists()
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert crs.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / crs.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["rows"] == len(crs.MOCK_CASES)
    assert payload["results"][0]["status"] == "valid"


def test_input_file_rows_with_samples(tmp_path):
    path = write_jsonl(
        tmp_path / "patterns.jsonl",
        [
            {"response": r"^\d{4}$", "positive": ["2026"], "negative": ["x"]},
            {"regex": "(a+)+"},
        ],
    )
    output = tmp_path / "out"

    assert crs.main(["--input-path", str(path), "--output-dir", str(output)]) == 0

    payload = json.loads((output / crs.REPORT_NAME).read_text(encoding="utf-8"))
    assert [item["status"] for item in payload["results"]] == ["valid", "unsafe"]
    assert [item["line"] for item in payload["results"]] == [1, 2]


def test_malformed_jsonl_reports_the_line(tmp_path, capsys):
    path = write_jsonl(tmp_path / "patterns.jsonl", [{"pattern": "^a$"}, "not json"])

    code = crs.main(["--input-path", str(path), "--dry-run"])

    assert code == 1
    assert ":2: invalid JSON" in capsys.readouterr().err


def test_rows_without_a_pattern_are_a_clean_error(tmp_path, capsys):
    path = write_jsonl(tmp_path / "patterns.jsonl", [{"prompt": "no pattern here"}])

    code = crs.main(["--input-path", str(path), "--dry-run"])

    assert code == 1
    assert "no pattern in one of" in capsys.readouterr().err
