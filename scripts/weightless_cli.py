#!/usr/bin/env python3
"""Dry-run-first subcommand CLI for the Weightless release workflow.

Every subcommand prints the resolved stores and the exact command it would
run; nothing executes until --execute is passed. Even with --execute the
commands target D: reports only - artifacts/benchmarks/ and
docs/data/benchmarks.js are never written by this tool.

Subcommands: preflight, eval-paired, compare, sync-check, manifest.

Usage:
    python scripts/weightless_cli.py sync-check
    python scripts/weightless_cli.py eval-paired
    python scripts/weightless_cli.py compare --base a.json --candidate b.json
    python scripts/weightless_cli.py manifest --execute
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from weightless.storage import drive_problems
from weightless.task_schema import load_teacher_config

DEFAULT_HOME = r"D:\Weightless\v0.1.0"
DEFAULT_OLLAMA_MODELS = r"D:\OllamaModels"
NUM_CTX = 2048
PYTHON = sys.executable
TASK_CONFIG = REPO_ROOT / "configs" / "tasks" / "shell_pipeline.yaml"
HELDOUT_ROWS = REPO_ROOT / "tests" / "fixtures" / "heldout" / "shell_pipeline.jsonl"
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "compare"
THRESHOLDS = [
    "--fail-on-regression",
    "--max-wrapper-leak-delta", "0",
    "--max-schema-syntax-error-delta", "0",
    "--max-policy-violation-delta", "0",
    "--max-semantic-miss-delta", "0",
]
SUBCOMMANDS = (
    "preflight", "eval-paired", "compare", "compare-fixtures", "sync-check", "manifest"
)


def powershell() -> str:
    """The PowerShell executable available on this platform."""
    for name in ("powershell", "pwsh"):
        found = shutil.which(name)
        if found:
            return found
    return "powershell"


def resolved_context() -> dict:
    """The stores and model settings every subcommand resolves first."""
    return {
        "weightless_home": str(Path(os.environ.get("WEIGHTLESS_HOME") or DEFAULT_HOME)),
        "ollama_models": str(
            Path(os.environ.get("OLLAMA_MODELS") or DEFAULT_OLLAMA_MODELS)
        ),
        "teacher_model": load_teacher_config().model,
        "num_ctx": NUM_CTX,
    }


def command_for(name: str, args: argparse.Namespace, context: dict) -> list[list[str]]:
    """The exact command list a subcommand would run, one entry per step."""
    home = Path(context["weightless_home"])
    if name == "preflight":
        return [
            [
                powershell(),
                "-NoProfile",
                "-ExecutionPolicy", "Bypass",
                "-File", str(REPO_ROOT / "scripts" / "preflight_weightless.ps1"),
                "-RequireOllamaRunning",
            ]
        ]
    if name == "eval-paired":
        commands = []
        for quant, model in (("q4_k_m", "weightless-v6-q4"), ("q8_0", "weightless-v6-q8")):
            commands.append(
                [
                    PYTHON, str(REPO_ROOT / "scripts" / "eval_model.py"),
                    "--task-config", str(TASK_CONFIG),
                    "--adversarial-data", str(HELDOUT_ROWS),
                    "--student-model", model,
                    "--adversarial-out-json",
                    str(home / "reports" / f"paired-shell-heldout-{quant}.json"),
                ]
            )
        return commands
    if name == "compare":
        return [
            [
                PYTHON, str(REPO_ROOT / "scripts" / "compare_runs.py"),
                "--base", args.base,
                "--candidate", args.candidate,
            ]
        ]
    if name == "compare-fixtures":
        return [
            [
                PYTHON, str(REPO_ROOT / "scripts" / "compare_runs.py"),
                "--base", str(FIXTURE_DIR / "base.json"),
                "--candidate", str(FIXTURE_DIR / fixture),
                *THRESHOLDS,
            ]
            for fixture in ("candidate.json", "regressed.json")
        ]
    if name == "sync-check":
        return [[PYTHON, str(REPO_ROOT / "scripts" / "sync_site.py"), "--check"]]
    if name == "manifest":
        return [
            [
                PYTHON, str(REPO_ROOT / "scripts" / "build_release_manifest.py"),
                "--artifact-dir", str(home / "artifacts" / "student-multi-v6"),
                "--benchmark-dir", str(REPO_ROOT / "artifacts" / "benchmarks"),
                "--out", str(home / "reports" / "release-manifest.json"),
            ]
        ]
    raise ValueError(f"unknown subcommand: {name}")


def run_compare_fixtures(commands: list[list[str]]) -> int:
    """The passing pair must exit 0; the regressed pair must exit non-zero."""
    passing, regressed = commands
    first = subprocess.run(passing, check=False)
    if first.returncode != 0:
        print(
            f"unexpected exit {first.returncode} on the passing fixture pair",
            file=sys.stderr,
        )
        return 1
    second = subprocess.run(regressed, check=False)
    if second.returncode == 0:
        print("the regressed fixture pair did not breach its thresholds", file=sys.stderr)
        return 1
    print(
        f"compare fixtures ok: passing pair exit 0, regressed pair exit {second.returncode}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Dry-run Weightless release commands: print resolved paths and the "
            "exact command; run it only with --execute."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("preflight", "preflight the stores and the local teacher"),
        ("eval-paired", "evaluate q4_k_m and q8_0 on the held-out split"),
        ("compare", "compare two benchmark snapshots"),
        ("compare-fixtures", "compare the passing and regressed fixture pairs"),
        ("sync-check", "validate the site data without writing it"),
        ("manifest", "build the release manifest"),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument(
            "--execute",
            action="store_true",
            help="actually run the command (default: print it only)",
        )
        if name == "compare":
            sub.add_argument("--base", required=True)
            sub.add_argument("--candidate", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        context = resolved_context()
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    problems = drive_problems(Path(context["weightless_home"])) + drive_problems(
        Path(context["ollama_models"])
    )
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2
    commands = command_for(args.command, args, context)
    if args.command == "compare-fixtures":
        context["fixtures"] = str(FIXTURE_DIR)
        context["passing_pair"] = (
            f"{FIXTURE_DIR / 'base.json'} vs {FIXTURE_DIR / 'candidate.json'}"
        )
        context["regressed_pair"] = (
            f"{FIXTURE_DIR / 'base.json'} vs {FIXTURE_DIR / 'regressed.json'}"
        )
    print("resolved:")
    for key, value in context.items():
        print(f"  {key}: {value}")
    for command in commands:
        print("command: " + " ".join(command))
    if not args.execute:
        print("executed: no (dry run; pass --execute to run)")
        return 0
    if args.command == "compare-fixtures":
        return run_compare_fixtures(commands)
    for command in commands:
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
