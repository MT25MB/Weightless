#!/usr/bin/env python3
"""Stress-test json_formatter outputs and fixtures against a strict schema.

Each payload is think-stripped first, then parsed as strict JSON (no NaN or
duplicate keys), then checked against a recursive schema. Results are
classified as compliant, schema_violation (valid JSON, wrong shape) or
malformed (unparseable), so the two failure families stay distinct.

A schema is either a type name ("str", "int", "float", "bool", "list",
"dict", "null") or a node:
    {"type": "dict", "properties": {"key": <node>}, "required": [...],
     "allow_extra": false}
    {"type": "list", "items": <node>, "min_items": 0}
Simple maps are object nodes where every key is required and extras are
rejected.

Usage:
    python scripts/test_json_schemas.py --input-path batch.jsonl --schema-path schema.json
    python scripts/test_json_schemas.py --mock
    python scripts/test_json_schemas.py --mock --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.generate_data import strip_think_tags
from weightless.guardrails import (
    JSON_TYPES,
    DuplicateKey,
    reject_constant,
    unique_object,
)

DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\json-schemas")
REPORT_NAME = "json-schema-report.json"
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT

MOCK_SCHEMA: dict = {
    "type": "dict",
    "properties": {
        "event": "str",
        "user": "str",
        "ip": "str",
        "timestamp": "str",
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
MOCK_ROWS: list[dict] = [
    # compliant
    {"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t", "count": 2,
     "meta": {"ip": "10.0.0.5", "tags": ["x", "y"]}},
    # think block around an otherwise valid payload
    {"source": "teacher", "response": THINK + '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t", "count": 1, "meta": {"ip": "1.2.3.4", "tags": []}}'},
    # schema violations
    {"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t", "count": 2},
    {"event": 1, "user": "a", "ip": "10.0.0.5", "timestamp": "t", "count": 2,
     "meta": {"ip": "10.0.0.5", "tags": ["x"]}},
    {"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t", "count": 2,
     "meta": {"ip": "10.0.0.5", "tags": ["x"]}, "surprise": True},
    {"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t", "count": 2,
     "meta": {"ip": 5, "tags": ["x"]}},
    {"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t", "count": 2,
     "meta": {"ip": "10.0.0.5", "tags": ["x", 7]}},
    # malformed
    {"response": '{"event": "login",'},
    {"response": '["login", "a"]'},
    {"response": '{"event": "login", "event": "logout"}'},
    {"response": THINK + "only reasoning"},
]


def json_type_name(value: object) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return "null"


def type_matches(value: object, expected: str) -> bool:
    declared = JSON_TYPES.get(expected)
    if declared is None or not isinstance(value, declared):
        return False
    return expected == "bool" or not isinstance(value, bool)


def validate_schema_node(node: object, path: str = "$") -> None:
    """Reject unknown types or malformed nodes up front."""
    if isinstance(node, str):
        if node not in JSON_TYPES:
            raise ValueError(f"{path}: unknown type {node!r}")
        return
    if not isinstance(node, dict) or node.get("type") not in {"dict", "list"}:
        raise ValueError(f"{path}: expected a type name or a dict/list node")
    if node["type"] == "dict":
        properties = node.get("properties") or {}
        if not isinstance(properties, dict):
            raise ValueError(f"{path}: properties must be an object")
        for key, child in properties.items():
            validate_schema_node(child, f"{path}.{key}")
        unknown = set(node.get("required", properties)) - set(properties)
        if unknown:
            raise ValueError(f"{path}: required keys not in properties: {sorted(unknown)}")
    elif "items" in node:
        validate_schema_node(node["items"], f"{path}[]")


def issue(path: str, code: str, message: str) -> dict:
    return {"path": path, "code": code, "message": message}


def validate_payload(payload: object, schema: object, path: str = "$") -> list[dict]:
    """All schema problems, each with its JSON path and a stable code."""
    if isinstance(schema, str):
        if type_matches(payload, schema):
            return []
        return [
            issue(path, "wrong_type", f"expected {schema}, got {json_type_name(payload)}")
        ]
    assert isinstance(schema, dict)
    if schema["type"] == "dict":
        if not isinstance(payload, dict):
            return [
                issue(path, "wrong_type", f"expected dict, got {json_type_name(payload)}")
            ]
        problems: list[dict] = []
        properties = schema.get("properties") or {}
        for key in schema.get("required", list(properties)):
            if key not in payload:
                problems.append(issue(f"{path}.{key}", "missing_key", "required key is absent"))
        for key, value in payload.items():
            if key in properties:
                problems.extend(validate_payload(value, properties[key], f"{path}.{key}"))
            elif not schema.get("allow_extra", False):
                problems.append(issue(f"{path}.{key}", "extra_key", "not declared in the schema"))
        return problems
    if not isinstance(payload, list):
        return [issue(path, "wrong_type", f"expected list, got {json_type_name(payload)}")]
    problems = []
    minimum = int(schema.get("min_items", 0))
    if len(payload) < minimum:
        problems.append(issue(path, "too_few_items", f"expected at least {minimum} items"))
    if "items" in schema:
        for index, item in enumerate(payload):
            problems.extend(validate_payload(item, schema["items"], f"{path}[{index}]"))
    return problems


def analyze_response(raw: str, schema: object) -> dict:
    """Think-strip, parse strictly, then classify against the schema."""
    stripped = strip_think_tags(raw)
    think_stripped = stripped != raw
    base = {"think_stripped": think_stripped, "stripped": stripped}
    if not stripped.strip():
        return {**base, "status": "malformed", "reason": "empty_response", "issues": []}
    try:
        payload = json.loads(
            stripped, parse_constant=reject_constant, object_pairs_hook=unique_object
        )
    except DuplicateKey as exc:
        return {**base, "status": "malformed", "reason": f"duplicate_key:{exc.key}", "issues": []}
    except ValueError:
        return {**base, "status": "malformed", "reason": "invalid_json", "issues": []}
    problems = validate_payload(payload, schema)
    return {
        **base,
        "status": "schema_violation" if problems else "compliant",
        "reason": None,
        "issues": problems,
    }


def read_cases(path: Path) -> list[dict]:
    """Rows from JSONL or JSON; a row with a response string is tested as text."""
    if path.suffix.casefold() == ".jsonl":
        rows = []
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, RecursionError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc!s}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
        return rows
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    items: list[object]
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        items = payload["rows"]
    elif isinstance(payload, dict) and isinstance(payload.get("payloads"), list):
        items = payload["payloads"]
    elif isinstance(payload, list):
        items = payload
    else:
        items = [payload]
    cases: list[dict] = []
    for item in items:
        cases.append(item if isinstance(item, dict) else {"payload": item})
    return cases

def case_text(row: dict) -> str:
    response = row.get("response")
    return response if isinstance(response, str) else json.dumps(row)


def analyze_cases(rows: list[dict], schema: object) -> dict:
    results = []
    for index, row in enumerate(rows, start=1):
        result = analyze_response(case_text(row), schema)
        results.append({"row": index, **result})
    codes: dict[str, int] = {}
    for result in results:
        for problem in result["issues"]:
            codes[problem["code"]] = codes.get(problem["code"], 0) + 1
    return {
        "rows": len(results),
        "compliant": sum(1 for result in results if result["status"] == "compliant"),
        "schema_violations": sum(
            1 for result in results if result["status"] == "schema_violation"
        ),
        "malformed": sum(1 for result in results if result["status"] == "malformed"),
        "think_stripped": sum(1 for result in results if result["think_stripped"]),
        "issue_codes": dict(sorted(codes.items())),
        "results": results,
    }


def load_schema(path: Path) -> object:
    schema = json.loads(path.read_text(encoding="utf-8-sig"))
    validate_schema_node(schema)
    return schema


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stress-test JSON outputs against a strict recursive schema."
    )
    parser.add_argument("--input-path", type=Path, help="JSONL rows or a JSON payload file")
    parser.add_argument("--schema-path", type=Path, help="JSON schema node file")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="use built-in fixtures")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.input_path is None and not args.mock:
        parser.error("--input-path is required unless --mock is set")
    if args.schema_path is None and not args.mock:
        parser.error("--schema-path is required unless --mock is set")
    try:
        schema = (
            load_schema(args.schema_path)
            if args.schema_path is not None
            else MOCK_SCHEMA
        )
        validate_schema_node(schema)
        rows = (
            read_cases(args.input_path)
            if args.input_path is not None
            else list(MOCK_ROWS)
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = {
        "input": str(args.input_path) if args.input_path else "mock fixtures",
        "schema": str(args.schema_path) if args.schema_path else "mock schema",
        "mock": args.mock,
        **analyze_cases(rows, schema),
    }
    for result in summary["results"]:
        marker = {"compliant": "PASS", "schema_violation": "SCHEMA", "malformed": "BAD"}[
            result["status"]
        ]
        codes = ", ".join(problem["code"] for problem in result["issues"])
        print(
            f"{marker:<6} row {result['row']:>2} {result['status']:<16} "
            f"{result['reason'] or codes or ''}"
        )
    print(
        f"{summary['rows']} rows: {summary['compliant']} compliant, "
        f"{summary['schema_violations']} schema violation(s), "
        f"{summary['malformed']} malformed; codes: {summary['issue_codes']}"
    )
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
