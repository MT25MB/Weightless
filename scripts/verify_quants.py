#!/usr/bin/env python3
"""Verify quantized GGUFs and dataset splits under a Weightless root.

Checks that Q8_0 and Q4_K_M artifacts exist and are non-empty for all three
tasks, optionally writes a SHA-256 manifest, and computes exact prompt and
target overlap across the train/val/eval splits. Exits non-zero on a missing
artifact or any cross-split leakage.

Usage:
    python scripts/verify_quants.py --dry-run
    python scripts/verify_quants.py --write-manifest
    python scripts/verify_quants.py --root D:/Weightless/v0.1.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import normalize_prompt
from scripts.generate_data import strip_think_tags
from weightless.router import QUANTS, WeightlessRouter

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_ROOT = Path(r"D:\Weightless\v0.1.0")
DEFAULT_SPLITS = {
    "train": Path(r"D:\Weightless\v0.1.0\data\dataset-v6\train.jsonl"),
    "val": Path(r"D:\Weightless\v0.1.0\data\dataset-v6\val.jsonl"),
    "eval": Path(r"D:\Weightless\v0.1.0\data\seeds\eval.jsonl"),
}
CHUNK = 1024 * 1024


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def clean(text: object) -> str:
    return normalize_prompt(strip_think_tags(text)) if isinstance(text, str) else ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_splits(splits: dict[str, list[dict]]) -> dict:
    """Exact prompt and target overlap for every pair of splits."""
    normalized = {
        name: {
            "prompt": {
                clean(row.get("prompt")) for row in rows if isinstance(row, dict)
            }
            - {""},
            "target": {
                clean(row.get("response")) for row in rows if isinstance(row, dict)
            }
            - {""},
        }
        for name, rows in splits.items()
    }
    report: dict[str, dict] = {}
    names = list(normalized)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            report[f"{first} & {second}"] = {
                "prompt": len(normalized[first]["prompt"] & normalized[second]["prompt"]),
                "target": len(normalized[first]["target"] & normalized[second]["target"]),
            }
    return report


def verify(
    root: Path,
    splits: dict[str, Path],
    *,
    write_manifest: bool = False,
) -> dict:
    """Check artifacts and split isolation; return the report payload."""
    router = WeightlessRouter(home=root)
    artifacts: dict[str, dict] = {}
    missing: list[str] = []
    for task in TASKS:
        for quant in QUANTS:
            key = f"{task}:{quant}"
            try:
                path = router.model_path(task, quant)
            except (FileNotFoundError, ValueError):
                missing.append(key)
                continue
            size = path.stat().st_size
            entry: dict = {"path": str(path), "bytes": size}
            if size == 0:
                missing.append(key)
            if write_manifest:
                entry["sha256"] = sha256_file(path)
            artifacts[key] = entry

    loaded = {
        name: read_jsonl(path) for name, path in splits.items() if path.is_file()
    }
    overlap = verify_splits(loaded) if len(loaded) >= 2 else {}
    leaked = {
        pair: values
        for pair, values in overlap.items()
        if values["prompt"] or values["target"]
    }
    return {
        "ok": not missing and not leaked,
        "root": str(root),
        "artifacts": artifacts,
        "missing": missing,
        "splits": {name: len(rows) for name, rows in loaded.items()},
        "overlap": overlap,
        "leaked": leaked,
    }


def write_manifest(root: Path, payload: dict) -> Path:
    release = root / "release"
    release.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = release / f"quant-manifest-{stamp}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify quantized GGUFs and split isolation."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    for name, path in DEFAULT_SPLITS.items():
        parser.add_argument(f"--{name}", type=Path, default=path)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock", action="store_true", help="offline synthetic report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mock:
        payload = {
            "ok": True,
            "mock": True,
            "artifacts": {
                f"{task}:{quant}": {"path": f"mock://{task}/{quant}.gguf", "bytes": 1024}
                for task in TASKS
                for quant in QUANTS
            },
            "missing": [],
            "overlap": {},
            "leaked": {},
        }
        print(json.dumps(payload, indent=2))
        return 0
    splits = {"train": args.train, "val": args.val, "eval": args.eval}
    if args.dry_run:
        print("[dry-run] read-only checks, no manifest written")
    payload = verify(
        args.root,
        splits,
        write_manifest=args.write_manifest and not args.dry_run,
    )
    if args.write_manifest and not args.dry_run:
        payload["manifest"] = str(write_manifest(args.root, payload))
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
