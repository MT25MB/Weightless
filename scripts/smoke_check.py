#!/usr/bin/env python3
"""Repeatable runtime smoke check for the Weightless guardrails.

Runs offline against deterministic fixtures: think-tag stripping, the shell
allow-list (including mkdir), strict JSON schema checks and regex compilation.
With --artifacts it also prints the local GGUF inventory (read-only).

Usage:
    python scripts/smoke_check.py
    python scripts/smoke_check.py --artifacts D:/Weightless/v0.1.0/artifacts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import RowValidator
from scripts.generate_data import build_request, strip_think_tags
from weightless.task_schema import load_task_config, load_teacher_config

TASKS_DIR = REPO_ROOT / "configs" / "tasks"
TASKS = ("cli_helper", "json_formatter", "regex_builder")
GOOD_RESPONSES = {
    "cli_helper": "mkdir -p /tmp/build && find /tmp/build -type f -name '*.log'",
    "json_formatter": (
        '{"event": "login", "user": "alice", "ip": "10.0.0.5", '
        '"timestamp": "2026-12-05T14:32:00Z"}'
    ),
    "regex_builder": r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$",
}
BAD_RESPONSES = {
    "cli_helper": ("rm -rf /", "blocked_substring"),
    "json_formatter": ('{"event": "login"}', "missing_key"),
    "regex_builder": ("[unclosed", "invalid_regex"),
}


def check(label: str, ok: bool, detail: str = "") -> dict:
    return {"label": label, "ok": ok, "detail": detail}


def run_smoke() -> list[dict]:
    """Run the offline guardrail checks and return one result per check."""
    checks: list[dict] = []
    for name in TASKS:
        config = load_task_config(TASKS_DIR / f"{name}.yaml")
        validator = RowValidator(config, dedupe=False)
        row = {
            "prompt": "smoke",
            "response": GOOD_RESPONSES[name],
            "task_id": config.task_id,
            "teacher_model": "smoke",
        }
        reason = validator.validate(row)
        checks.append(check(f"{name}: good output accepted", reason is None, reason or ""))
        bad_response, expected = BAD_RESPONSES[name]
        reason = validator.validate({**row, "response": bad_response})
        checks.append(
            check(
                f"{name}: bad output rejected",
                reason is not None and reason.startswith(expected),
                reason or "accepted",
            )
        )

    open_tag = chr(60) + "think" + chr(62)
    close_tag = chr(60) + "/think" + chr(62)
    stripped = strip_think_tags(open_tag + "plan" + close_tag + "df -h")
    checks.append(check("closed think block stripped", stripped == "df -h", stripped))
    stripped = strip_think_tags("answer " + open_tag + "unclosed")
    checks.append(check("unclosed think block stripped", stripped == "answer", stripped))

    teacher = load_teacher_config()
    _, payload = build_request(
        teacher.endpoint,
        teacher.model,
        "smoke",
        teacher.seed,
        num_ctx=teacher.num_ctx,
        temperature=teacher.temperature,
        top_p=teacher.top_p,
        top_k=teacher.top_k,
        presence_penalty=teacher.presence_penalty,
        max_tokens=teacher.max_tokens,
        enable_thinking=teacher.enable_thinking,
    )
    options = payload["options"]
    checks.append(
        check(
            "teacher request uses num_ctx 2048",
            options["num_ctx"] == 2048,
            str(options["num_ctx"]),
        )
    )
    checks.append(
        check(
            "teacher request disables thinking",
            payload.get("think") is False,
            str(payload.get("think")),
        )
    )
    return checks


def artifact_inventory(directory: Path) -> list[dict]:
    """List quantized GGUFs under a directory with their sizes."""
    if not directory.is_dir():
        return []
    inventory = []
    for path in sorted(directory.rglob("*.gguf")):
        lowered = path.name.casefold()
        if "f16" in lowered:
            continue
        quant = (
            "q8_0"
            if "q8_0" in lowered
            else "q4_k_m"
            if "q4_k_m" in lowered
            else "unknown"
        )
        inventory.append(
            {"path": str(path), "bytes": path.stat().st_size, "quant": quant}
        )
    return inventory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline guardrail smoke check.")
    parser.add_argument(
        "--artifacts",
        type=Path,
        help="also report the GGUF inventory under this directory",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    checks = run_smoke()
    for item in checks:
        status = "PASS" if item["ok"] else "FAIL"
        detail = f"  ({item['detail']})" if item["detail"] else ""
        print(f"{status}  {item['label']}{detail}")
    if args.artifacts is not None:
        inventory = artifact_inventory(args.artifacts)
        print(f"artifacts under {args.artifacts}: {len(inventory)}")
        for item in inventory:
            print(
                f"  {item['quant']:<8} {item['bytes'] / 1024**2:8.1f} MiB  {item['path']}"
            )
    failures = sum(1 for item in checks if not item["ok"])
    print(f"smoke: {len(checks) - failures} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
