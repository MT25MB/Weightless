"""Documented CLI examples must match the real argparse parsers."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"


def documented_commands(text: str) -> list[str]:
    """Join PowerShell examples, including backtick continuations."""
    commands: list[str] = []
    current = ""
    for block in re.findall(r"```powershell\n(.*?)```", text, re.DOTALL):
        for line in block.splitlines():
            stripped = line.strip()
            if current:
                current += " " + stripped.rstrip("`").strip()
                if not stripped.endswith("`"):
                    commands.append(current)
                    current = ""
            elif stripped.startswith("python "):
                current = stripped
                if not stripped.endswith("`"):
                    commands.append(current)
                    current = ""
    if current:
        commands.append(current)
    return commands


def parser_for(script: str):
    module = (
        importlib.import_module("runtime.runner")
        if script.startswith("runtime/")
        else importlib.import_module(f"scripts.{Path(script).stem}")
    )
    return module.build_parser()


def unknown_flags(command: str) -> list[str]:
    match = re.search(r"(scripts[\\/][\w_]+\.py|runtime[\\/][\w_]+\.py)", command)
    if not match:
        return []
    parser = parser_for(match.group(1).replace("\\", "/"))
    valid = {option for action in parser._actions for option in action.option_strings}
    return sorted(
        {
            flag
            for flag in re.findall(r"(--[A-Za-z][\w-]+)", command)
            if flag not in valid
        }
    )


def test_readme_commands_use_real_flags():
    commands = documented_commands(README.read_text(encoding="utf-8"))

    assert commands
    stale = {command: unknown_flags(command) for command in commands}
    assert not {command: flags for command, flags in stale.items() if flags}


def test_readme_config_paths_exist():
    referenced = sorted(
        set(
            re.findall(
                r"configs/[A-Za-z0-9_./-]+\.ya?ml",
                README.read_text(encoding="utf-8"),
            )
        )
    )

    assert referenced
    assert [path for path in referenced if not (REPO_ROOT / path).is_file()] == []
