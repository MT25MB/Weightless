#!/usr/bin/env python3
"""Normalize JSONL split files before training.

Strips think blocks from responses, canonicalizes prompts, drops empty rows,
and deduplicates within each file and across files. Optionally writes the
normalized copies to an output directory (never in place).

Usage:
    python scripts/normalize_splits.py --input-path train.jsonl --input-path val.jsonl
    python scripts/normalize_splits.py --input-path train.jsonl --output-dir normalized
    python scripts/normalize_splits.py --input-path train.jsonl --input-path val.jsonl --fail-on-overlap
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

from scripts.filter_data import normalize_prompt
from scripts.generate_data import strip_think_tags


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise TypeError(f"{path}: every line must be a JSON object")
        rows.append(row)
    return rows


def canonical_text(text: str) -> str:
    """Canonical line endings (\n) with trailing whitespace removed."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def normalize_row(row: dict) -> dict | None:
    """Canonical prompt, think-free response; None when either is empty."""
    prompt = normalize_prompt(canonical_text(str(row.get("prompt", ""))))
    response = strip_think_tags(canonical_text(str(row.get("response", ""))))
    if not prompt or not response:
        return None
    return {**row, "prompt": prompt, "response": response}


def row_key(row: dict) -> tuple[str, str]:
    return (str(row.get("task_id", "")), row["prompt"])


def normalize_rows(rows: list[dict]) -> tuple[list[dict], dict]:
    kept: list[dict] = []
    seen: set[tuple[str, str]] = set()
    dropped_empty = dropped_duplicate = 0
    for row in rows:
        normalized = normalize_row(row)
        if normalized is None:
            dropped_empty += 1
            continue
        key = row_key(normalized)
        if key in seen:
            dropped_duplicate += 1
            continue
        seen.add(key)
        kept.append(normalized)
    stats = {
        "rows": len(rows),
        "kept": len(kept),
        "dropped_empty": dropped_empty,
        "dropped_duplicate": dropped_duplicate,
    }
    return kept, stats


def cross_split_overlap(splits: dict[str, list[dict]]) -> list[dict]:
    """Prompt keys shared between any two splits, normalized on the fly."""
    keys = {
        name: {
            (str(row.get("task_id", "")), normalize_prompt(str(row.get("prompt", ""))))
            for row in rows
            if normalize_prompt(str(row.get("prompt", "")))
        }
        for name, rows in splits.items()
    }
    overlaps = []
    names = sorted(keys)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            shared = sorted(keys[left] & keys[right])
            for task_id, prompt in shared:
                overlaps.append({"splits": [left, right], "task_id": task_id, "prompt": prompt})
    return overlaps


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize JSONL split files.")
    parser.add_argument("--input-path", required=True, action="append", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--fail-on-overlap", action="store_true", help="exit 1 when splits share prompts"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for path in args.input_path:
        if not path.is_file():
            parser.error(f"input not found: {path}")

    normalized: dict[str, list[dict]] = {}
    files: dict[str, dict] = {}
    for path in args.input_path:
        try:
            rows, stats = normalize_rows(read_jsonl(path))
        except (OSError, ValueError) as exc:
            print(f"error: {path}: {exc}", file=sys.stderr)
            return 1
        normalized[path.name] = rows
        files[str(path)] = stats
    overlaps = cross_split_overlap(normalized)
    summary = {"files": files, "overlaps": overlaps}

    if args.dry_run:
        print(json.dumps(summary, indent=2))
        print("[dry-run] no files written")
        return 0
    if args.output_dir is not None:
        for name, rows in normalized.items():
            write_jsonl(args.output_dir / name, rows)
        summary["output_dir"] = str(args.output_dir)
    print(json.dumps(summary, indent=2))
    if args.fail_on_overlap and overlaps:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
