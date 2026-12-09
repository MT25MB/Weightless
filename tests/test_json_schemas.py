"""Offline tests for the JSON schema conformance harness."""

from __future__ import annotations

import json

import pytest

from scripts import test_json_schemas as tjs

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)

SCHEMA = {
    "type": "dict",
    "properties": {
        "event": "str",
        "count": "int",
        "meta": {
            "type": "dict",
            "properties": {
                "ip": "str",
                "tags": {"type": "list", "items": "str"},
            },
        },
    },
    "allow_extra": False,
}
VALID = {
    "event": "login",
    "count": 2,
    "meta": {"ip": "10.0.0.5", "tags": ["a", "b"]},
}


def codes(problems: list[dict]) -> list[tuple[str, str]]:
    return [(problem["path"], problem["code"]) for problem in problems]


def test_valid_payload_has_no_problems():
    assert tjs.validate_payload(VALID, SCHEMA) == []


def test_missing_wrong_type_and_extra_keys():
    bad = {"event": 1, "meta": {"ip": "x", "tags": [], "extra": True}, "surprise": 1}

    problems = tjs.validate_payload(bad, SCHEMA)

    assert ("$.event", "wrong_type") in codes(problems)
    assert ("$.count", "missing_key") in codes(problems)
    assert ("$.meta.extra", "extra_key") in codes(problems)
    assert ("$.surprise", "extra_key") in codes(problems)


def test_nested_list_items_are_checked_with_indexed_paths():
    bad = {**VALID, "meta": {"ip": "x", "tags": ["ok", 7]}}

    problems = tjs.validate_payload(bad, SCHEMA)

    assert codes(problems) == [("$.meta.tags[1]", "wrong_type")]


def test_bool_is_not_an_int():
    assert tjs.validate_payload(True, "int")
    assert tjs.validate_payload(True, "bool") == []
    assert tjs.validate_payload(3, "float") == []


def test_schema_shape_is_validated():
    with pytest.raises(ValueError, match="unknown type"):
        tjs.validate_schema_node({"type": "dict", "properties": {"a": "sting"}})
    with pytest.raises(ValueError, match="required keys not in properties"):
        tjs.validate_schema_node({"type": "dict", "properties": {"a": "str"}, "required": ["b"]})


def test_think_blocks_are_stripped_before_parsing():
    raw = THINK_OPEN + "reasoning" + THINK_CLOSE + json.dumps(VALID)

    result = tjs.analyze_response(raw, SCHEMA)

    assert result["status"] == "compliant"
    assert result["think_stripped"] is True
    assert result["stripped"] == json.dumps(VALID)


def test_malformed_is_distinct_from_schema_violation():
    invalid = tjs.analyze_response('{"event": "login",', SCHEMA)
    duplicate = tjs.analyze_response('{"event": "a", "event": "b"}', SCHEMA)
    array = tjs.analyze_response('["x"]', SCHEMA)
    wrong = tjs.analyze_response('{"event": "login"}', SCHEMA)

    assert (invalid["status"], invalid["reason"]) == ("malformed", "invalid_json")
    assert (duplicate["status"], duplicate["reason"]) == ("malformed", "duplicate_key:event")
    assert array["status"] == "schema_violation"
    assert wrong["status"] == "schema_violation"


def test_think_only_response_is_malformed():
    result = tjs.analyze_response(THINK_OPEN + "no answer", SCHEMA)

    assert result["status"] == "malformed"
    assert result["reason"] == "empty_response"


def test_mock_fixtures_cover_every_status():
    summary = tjs.analyze_cases(tjs.MOCK_ROWS, tjs.MOCK_SCHEMA)

    assert summary["compliant"] >= 2
    assert summary["schema_violations"] >= 1
    assert summary["malformed"] >= 1
    assert summary["think_stripped"] >= 1
    assert {"missing_key", "wrong_type", "extra_key"} <= set(summary["issue_codes"])


def test_dry_run_writes_nothing(tmp_path, capsys):
    out = tmp_path / "out"

    assert tjs.main(["--mock", "--dry-run", "--output-dir", str(out)]) == 0

    assert not out.exists()
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    out = tmp_path / "out"

    assert tjs.main(["--mock", "--output-dir", str(out)]) == 0

    payload = json.loads((out / tjs.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["rows"] == len(tjs.MOCK_ROWS)


def test_input_and_schema_files_are_used(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"response": json.dumps(VALID)}) + "\n", encoding="utf-8")
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps(SCHEMA), encoding="utf-8")
    out = tmp_path / "out"

    assert tjs.main(
        ["--input-path", str(rows), "--schema-path", str(schema), "--output-dir", str(out)]
    ) == 0

    payload = json.loads((out / tjs.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["compliant"] == 1
    assert payload["mock"] is False


def test_a_broken_schema_file_is_a_clean_error(tmp_path, capsys):
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"type": "dict", "properties": {"a": "nope"}}), encoding="utf-8")

    code = tjs.main(["--mock", "--schema-path", str(schema), "--dry-run"])

    assert code == 1
    assert "unknown type" in capsys.readouterr().err
