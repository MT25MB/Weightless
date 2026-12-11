"""Console entrypoint: weightless --task ... --quant ... --prompt ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from weightless.guardrails import JSON_TYPES, TASKS, GuardrailError
from weightless.router import QUANTS, WeightlessRouter
from weightless.task_schema import DEFAULT_TASK_CONFIG_PATH, load_task_config

MOCK_RESPONSES = {
    "cli_helper": "find . -type f",
    "json_formatter": (
        '{"event": "mock", "user": "mock", "ip": "127.0.0.1", '
        '"timestamp": "1970-01-01T00:00:00Z"}'
    ),
    "regex_builder": r"^[a-z]+$",
}


def mock_generator(task: str, quant: str, prompt: str) -> str:
    """Offline deterministic stand-in for a served model."""
    return MOCK_RESPONSES[task]


def validate_schema(parser: argparse.ArgumentParser, schema: dict) -> dict[str, str]:
    """Reject unknown declared types instead of silently skipping them."""
    unknown = {
        key: value for key, value in schema.items() if value not in JSON_TYPES
    }
    if unknown:
        parser.error(
            f"unknown schema type(s) {unknown}; expected one of {sorted(JSON_TYPES)}"
        )
    return schema


def task_limits(task: str):
    """The shipped task config's deterministic rules, when the file exists.

    An installed wheel may not carry configs/; the runtime then keeps its
    shape and safety checks without the config-driven caps.
    """
    path = DEFAULT_TASK_CONFIG_PATH.parent / f"{task}.yaml"
    if not path.is_file():
        return None
    return load_task_config(path).validation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weightless",
        description="Run the distilled Weightless student with deterministic guardrails.",
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--quant", default="Q4_K_M", choices=QUANTS)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model", help="served Ollama model name")
    parser.add_argument("--schema", help='JSON schema as {"key": "type"}')
    parser.add_argument(
        "--schema-file",
        type=Path,
        help="read the schema JSON from a file (PowerShell 5.1-safe)",
    )
    parser.add_argument(
        "--positive", action="append", default=[], help="string the regex must match"
    )
    parser.add_argument(
        "--negative", action="append", default=[], help="string the regex must not match"
    )
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument(
        "--mock", action="store_true", help="offline deterministic generator"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_attempts < 1:
        parser.error("--max-attempts must be >= 1")
    schema = None
    if args.schema and args.schema_file is not None:
        parser.error("use --schema or --schema-file, not both")
    if args.schema_file is not None:
        try:
            schema = json.loads(args.schema_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            parser.error(f"--schema-file is not readable JSON: {exc}")
        if not isinstance(schema, dict):
            parser.error("--schema must be a JSON object of key -> type")
    elif args.schema:
        try:
            schema = json.loads(args.schema)
        except ValueError as exc:
            parser.error(f"--schema is not valid JSON: {exc}")
        if not isinstance(schema, dict):
            parser.error("--schema must be a JSON object of key -> type")
    limits = task_limits(args.task)
    schema_from_config = False
    if schema is None and limits is not None and limits.key_types:
        schema = dict(limits.key_types)
        schema_from_config = True
    if schema is not None:
        schema = validate_schema(parser, schema)
    positive = args.positive or (
        [case.input for case in limits.test_cases if case.match] if limits else []
    )
    negative = args.negative or (
        [case.input for case in limits.test_cases if not case.match] if limits else []
    )
    router = WeightlessRouter(generator=mock_generator if args.mock else None)
    if args.model:
        router.served_model = args.model
    try:
        answer = router.generate(
            args.task,
            args.prompt,
            args.quant,
            schema=schema,
            positive=positive,
            negative=negative,
            max_chars=limits.max_chars if limits else None,
            allow_extra_keys=(
                limits.allow_extra_keys if limits and schema_from_config else True
            ),
            max_attempts=args.max_attempts,
        )
    except (GuardrailError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
