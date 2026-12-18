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
import random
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
# Dataset-specific field mappings, confirmed against pulled samples.
SOURCE_ADAPTERS = {
    "westenfelder/NL2SH-ALFA": {"prompt": "nl", "response": "bash"},
    "AnishJoshi/nl2bash-custom": {"prompt": "nl_command", "response": "bash_code"},
    "argilla/Synth-APIGen-v0.1": {"prompt": "query", "response": "answers"},
    "ise-uiuc/Magicoder-OSS-Instruct-75K": {"prompt": "problem", "response": "solution"},
    "ise-uiuc/Magicoder-Evol-Instruct-110K": {
        "prompt": "instruction",
        "response": "response",
    },
    "glaiveai/glaive-code-assistant-v2": {"prompt": "question", "response": "answer"},
    "aelhalili/bash-commands-dataset": {"prompt": "prompt", "response": "response"},
}


def adapter_for(name: str | None) -> dict:
    """Field mapping for a known source, or an empty mapping."""
    if not name:
        return {}
    return SOURCE_ADAPTERS.get(name, {})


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
        for number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, RecursionError) as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            # Only object rows are usable downstream (extract_prompt uses .get).
            if isinstance(row, dict):
                rows.append(row)
        return rows
    if suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"{path}: invalid JSON: {exc}") from exc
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


def extract_prompt(record: dict, field: str | None = None) -> str | None:
    """Pick the instruction-like text from a record, keeping an Alpaca-style input.

    An explicit field wins. Conversational datasets (OpenHermes, FineTome,
    Hermes) are supported by taking the first human turn.
    """
    if field is not None:
        value = record.get(field)
        return value.strip() if isinstance(value, str) and value.strip() else None
    for name in PROMPT_FIELDS:
        value = record.get(name)
        if not isinstance(value, str) or not value.strip():
            continue
        prompt = value.strip()
        if name == "instruction":
            extra = record.get("input")
            if isinstance(extra, str) and extra.strip():
                prompt = f"{prompt}\n{extra.strip()}"
        return prompt
    value = record.get("input")
    if isinstance(value, str) and value.strip():
        return value.strip()
    for name in ("conversations", "conversation", "messages"):
        turns = record.get(name)
        if not isinstance(turns, list):
            continue
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            role = turn.get("from") or turn.get("role")
            content = turn.get("value") or turn.get("content")
            if (
                role in {"human", "user"}
                and isinstance(content, str)
                and content.strip()
            ):
                return content.strip()
    return None


def extract_response(record: dict, field: str | None = None) -> str | None:
    """Read a paired answer from a record when a response field is configured."""
    if field is None:
        return None
    value = record.get(field)
    return value.strip() if isinstance(value, str) and value.strip() else None


def normalize_records(
    records: list[dict],
    *,
    task: str,
    source: str,
    license: str | None = None,
    limit: int | None = None,
    dedupe: bool = True,
    prompt_field: str | None = None,
    response_field: str | None = None,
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
        prompt = extract_prompt(record, prompt_field)
        if prompt is None:
            skipped += 1
            continue
        key = normalize_prompt(prompt)
        if dedupe and key in seen:
            skipped += 1
            continue
        seen.add(key)
        row = {"prompt": prompt, "task": task, "source": source}
        response = extract_response(record, response_field)
        if response is not None:
            row["response"] = response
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


def parse_source_spec(spec: str, default_task: str) -> tuple[str, str]:
    """Split an optional TASK= prefix from a source path or dataset name."""
    prefix, separator, rest = spec.partition("=")
    if separator and prefix in TASKS and rest:
        return prefix, rest
    return default_task, spec


def balance_rows(rows: list[dict]) -> list[dict]:
    """Interleave tasks so each is represented as evenly as the data allows."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["task"], []).append(row)
    order = [task for task in TASKS if task in groups]
    balanced: list[dict] = []
    index = 0
    while any(index < len(groups[task]) for task in order):
        for task in order:
            if index < len(groups[task]):
                balanced.append(groups[task][index])
        index += 1
    return balanced


def split_train_eval(
    rows: list[dict], eval_ratio: float, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """Shuffle deterministically and hold out a share for evaluation."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    if eval_ratio <= 0 or len(shuffled) < 2:
        return shuffled, []
    eval_count = max(1, round(len(shuffled) * eval_ratio))
    eval_count = min(eval_count, len(shuffled) - 1)
    return shuffled[eval_count:], shuffled[:eval_count]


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
        metavar="[TASK=]PATH",
        help="local JSONL/JSON/CSV/Parquet file, repeatable, optional task prefix",
    )
    parser.add_argument(
        "--hf-dataset",
        action="append",
        default=[],
        metavar="[TASK=]NAME",
        help="Hugging Face dataset name, repeatable, optional task prefix",
    )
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
    parser.add_argument(
        "--prompt-field", help="record field holding the prompt (overrides detection)"
    )
    parser.add_argument(
        "--response-field", help="record field holding a paired answer, if any"
    )
    parser.add_argument("--no-dedupe", action="store_true")
    parser.add_argument(
        "--balance", action="store_true", help="interleave tasks so each is even"
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.0,
        help="held-out share for evaluation (0 disables)",
    )
    parser.add_argument("--eval-out", type=Path, help="JSONL for held-out rows")
    parser.add_argument("--seed", type=int, default=42, help="held-out shuffle seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if not 0 <= args.eval_ratio < 1:
        parser.error("--eval-ratio must be in [0, 1)")
    if args.eval_ratio > 0 and args.eval_out is None:
        parser.error("--eval-out is required with --eval-ratio")
    if not args.source and not args.hf_dataset:
        parser.error("provide --source and/or --hf-dataset")

    collected: list[tuple[list[dict], str, str, str | None, str | None]] = []
    try:
        for spec in args.source:
            task, raw_path = parse_source_spec(spec, args.task)
            path = Path(raw_path)
            if not path.is_file():
                parser.error(f"seed source not found: {path}")
            collected.append(
                (read_local(path), str(path), task, args.prompt_field, args.response_field)
            )
        for spec in args.hf_dataset:
            task, name = parse_source_spec(spec, args.task)
            adapter = adapter_for(name)
            collected.append(
                (
                    fetch_hf_dataset(
                        name, args.hf_split, args.hf_config, args.cache_dir
                    ),
                    f"hf:{name}/{args.hf_split}",
                    task,
                    args.prompt_field or adapter.get("prompt"),
                    args.response_field or adapter.get("response"),
                )
            )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    skipped = 0
    for records, source, task, prompt_field, response_field in collected:
        normalized, misses = normalize_records(
            records,
            task=task,
            source=source,
            license=args.license,
            dedupe=False,
            prompt_field=prompt_field,
            response_field=response_field,
        )
        rows.extend(normalized)
        skipped += misses
        print(
            f"source={source} task={task} records={len(records)} "
            f"normalized={len(normalized)}"
        )
    if not args.no_dedupe:
        rows, dropped = dedupe_rows(rows)
        skipped += dropped
    if args.balance:
        rows = balance_rows(rows)
    if args.limit is not None:
        rows = rows[: args.limit]

    held_out: list[dict] = []
    if args.eval_ratio > 0:
        rows, held_out = split_train_eval(rows, args.eval_ratio, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if held_out and args.eval_out is not None:
        args.eval_out.parent.mkdir(parents=True, exist_ok=True)
        with args.eval_out.open("w", encoding="utf-8", newline="\n") as handle:
            for row in held_out:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"sources={len(collected)} normalized={len(rows)} held_out={len(held_out)} "
        f"skipped={skipped} out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
