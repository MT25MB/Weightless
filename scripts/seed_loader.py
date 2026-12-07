#!/usr/bin/env python3
"""Load external seed prompts and normalize them into Weightless task rows.

Local JSONL/JSON/CSV files need only the standard library. Parquet and
Hugging Face datasets are optional and imported only when requested, so the
default path and the tests never touch the network.

Usage:
    python scripts/seed_loader.py --source seeds.jsonl --task cli_helper \
        --out D:/Weightless/v0.1.0/data/seeds/cli_helper.jsonl
    python scripts/seed_loader.py --hf-dataset nvidia/OpenCodeInstruct \
        --hf-split train --cache-dir D:/Weightless/v0.1.0/cache/huggingface \
        --task cli_helper --limit 500 --license Apache-2.0 \
        --out D:/Weightless/v0.1.0/data/seeds/cli_helper.jsonl
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import normalize_prompt

TASKS = ("cli_helper", "json_formatter", "regex_builder")
PROMPT_FIELDS = ("prompt", "instruction", "question", "text")
SEED_FIELDS = ("prompt", "task", "source", "license")


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return name in sys.modules


def read_local(path: Path) -> list[dict]:
    """Read records from JSONL, JSON, CSV or Parquet."""
    suffix = path.suffix.casefold()
    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict):
            for key in ("data", "rows", "records"):
                if isinstance(payload.get(key), list):
                    return [item for item in payload[key] if isinstance(item, dict)]
            return [payload]
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        raise TypeError(f"expected a JSON object or array in {path}")
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix == ".parquet":
        if not module_available("pyarrow"):
            raise ValueError(
                f"reading Parquet seeds needs pyarrow: pip install pyarrow ({path})"
            )
        from pyarrow import parquet

        return parquet.read_table(path).to_pylist()
    raise ValueError(f"unsupported seed source {path}; use JSONL, JSON, CSV or Parquet")


def fetch_hf_dataset(
    name: str,
    split: str = "train",
    config: str | None = None,
    cache_dir: Path | None = None,
) -> list[dict]:
    """Load one Hugging Face dataset split, caching under cache_dir when given."""
    if not module_available("datasets"):
        raise ValueError("Hugging Face seeds need: pip install datasets")
    from datasets import load_dataset

    dataset = load_dataset(
        name,
        config,
        split=split,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    return [dict(row) for row in dataset]


def extract_prompt(record: dict) -> str | None:
    """Pick the instruction-like text from a record, keeping an Alpaca-style input."""
    for field in PROMPT_FIELDS:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        prompt = value.strip()
        if field == "instruction":
            extra = record.get("input")
            if isinstance(extra, str) and extra.strip():
                prompt = f"{prompt}\n{extra.strip()}"
        return prompt
    value = record.get("input")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def normalize_records(
    records: list[dict],
    *,
    task: str,
    source: str,
    license: str | None = None,
    limit: int | None = None,
    dedupe: bool = True,
) -> tuple[list[dict], int]:
    """Map records to seed rows, returning (rows, skipped)."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {list(TASKS)}")
    rows: list[dict] = []
    seen: set[str] = set()
    skipped = 0
    for record in records:
        if not isinstance(record, dict):
            skipped += 1
            continue
        prompt = extract_prompt(record)
        if prompt is None:
            skipped += 1
            continue
        key = normalize_prompt(prompt)
        if dedupe and key in seen:
            skipped += 1
            continue
        seen.add(key)
        row = {"prompt": prompt, "task": task, "source": source}
        if license:
            row["license"] = license
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    return rows, skipped


def dedupe_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop repeated prompts across sources, keeping the first occurrence."""
    unique: list[dict] = []
    seen: set[str] = set()
    dropped = 0
    for row in rows:
        key = normalize_prompt(row["prompt"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        unique.append(row)
    return unique, dropped


def load_seed_rows(paths: list[Path]) -> list[dict]:
    """Read normalized seed rows (prompt plus optional provenance) for generation."""
    rows: list[dict] = []
    for path in paths:
        for record in read_local(path):
            if not isinstance(record, dict):
                continue
            prompt = record.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                continue
            rows.append(
                {
                    field: record[field]
                    for field in SEED_FIELDS
                    if isinstance(record.get(field), str) and record[field]
                }
                | {"prompt": prompt}
            )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Normalize external seed prompts into Weightless task rows."
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        type=Path,
        help="local JSONL/JSON/CSV/Parquet file (repeatable)",
    )
    parser.add_argument("--hf-dataset", help="Hugging Face dataset name to load")
    parser.add_argument("--hf-config", help="Hugging Face dataset configuration")
    parser.add_argument("--hf-split", default="train")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Hugging Face cache directory; keep it on the SSD",
    )
    parser.add_argument("--task", choices=TASKS, default="cli_helper")
    parser.add_argument("--out", required=True, type=Path, help="normalized JSONL")
    parser.add_argument("--limit", type=int, help="maximum rows to keep")
    parser.add_argument("--license", help="license recorded on every normalized row")
    parser.add_argument("--no-dedupe", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if not args.source and not args.hf_dataset:
        parser.error("provide --source and/or --hf-dataset")

    collected: list[tuple[list[dict], str]] = []
    try:
        for path in args.source:
            if not path.is_file():
                parser.error(f"seed source not found: {path}")
            collected.append((read_local(path), str(path)))
        if args.hf_dataset:
            collected.append(
                (
                    fetch_hf_dataset(
                        args.hf_dataset, args.hf_split, args.hf_config, args.cache_dir
                    ),
                    f"hf:{args.hf_dataset}/{args.hf_split}",
                )
            )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    skipped = 0
    for records, source in collected:
        normalized, misses = normalize_records(
            records,
            task=args.task,
            source=source,
            license=args.license,
            dedupe=not args.no_dedupe,
        )
        rows.extend(normalized)
        skipped += misses
    if not args.no_dedupe:
        rows, dropped = dedupe_rows(rows)
        skipped += dropped
    if args.limit is not None:
        rows = rows[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"task={args.task} sources={len(collected)} normalized={len(rows)} "
        f"skipped={skipped} out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
