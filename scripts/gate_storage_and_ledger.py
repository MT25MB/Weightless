#!/usr/bin/env python3
"""Storage hygiene plus benchmark ledger gate.

Sections:

* gitignore - the repository's .gitignore must actually declare the weight
              and cache patterns (*.gguf, *.safetensors, *.bin, *.pt,
              artifacts/, runs/), not merely happen to ignore files today.
* git       - no weight file is tracked or staged.
* workspace - heavy files in the checkout must be gitignored (a D:-only
              policy), otherwise they are one `git add .` from being staged.
* ledger    - benchmark reports and the site payload keep explicit
              mock/measured labels and unmeasured rows stay number-free.

``--mock`` checks an in-memory .gitignore fixture and skips the git checks
with explicit labels. The report goes under D:\\Weightless\\v0.1.0 by default
or wherever --output-dir points.

Usage:
    python scripts/gate_storage_and_ledger.py --dry-run
    python scripts/gate_storage_and_ledger.py
    python scripts/gate_storage_and_ledger.py --mock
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

from scripts.check_push_readiness import check_git, check_workspace
from scripts.verify_release_parity import check_benchmarks

DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\storage-ledger")
REPORT_NAME = "storage-ledger.json"
REQUIRED_PATTERNS = ("*.gguf", "*.safetensors", "*.bin", "*.pt", "artifacts/", "runs/")
FIXTURE_GITIGNORE = "\n".join(REQUIRED_PATTERNS) + "\n"


def gitignore_problems(text: str, required=REQUIRED_PATTERNS) -> list[str]:
    lines = {line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")}
    return [f"missing .gitignore pattern: {pattern}" for pattern in required if pattern not in lines]


def check_gitignore(path: Path | None, *, mock: bool) -> dict:
    if mock:
        text = FIXTURE_GITIGNORE
        source = "mock fixture"
    elif path is not None and path.is_file():
        text = path.read_text(encoding="utf-8-sig")
        source = str(path)
    else:
        return {"ok": False, "source": str(path), "problems": [f".gitignore not found: {path}"]}
    problems = gitignore_problems(text)
    return {"ok": not problems, "source": source, "problems": problems}


def build_gate(
    repo_root: Path, benchmarks_dir: Path, site_data: Path, *, mock: bool
) -> dict:
    gitignore = check_gitignore(repo_root / ".gitignore", mock=mock)
    if mock:
        git = {"ok": True, "skipped": "mock", "files": []}
        workspace = {"ok": True, "blocking": [], "ignored": [], "label": "unmeasured: git checks skipped in mock mode"}
    else:
        git = check_git(repo_root)
        workspace = check_workspace(repo_root)
    ledger = check_benchmarks(benchmarks_dir, site_data, mock=mock)
    ok = gitignore["ok"] and git["ok"] and workspace["ok"] and ledger["ok"]
    return {
        "schema_version": 1,
        "generated_by": "scripts/gate_storage_and_ledger.py",
        "mock": mock,
        "repo_root": str(repo_root),
        "gitignore": gitignore,
        "git": git,
        "workspace": workspace,
        "ledger": ledger,
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Storage hygiene and benchmark ledger gate."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--benchmarks-dir", type=Path, default=REPO_ROOT / "artifacts" / "benchmarks"
    )
    parser.add_argument(
        "--site-data", type=Path, default=REPO_ROOT / "docs" / "data" / "benchmarks.json"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no git needed")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run:
        print("[dry-run] no checks run, no files written")
        print(f"gitignore: required patterns {list(REQUIRED_PATTERNS)} in {args.repo_root / '.gitignore'}")
        print(f"git/workspace: no tracked or unignored heavy files under {args.repo_root}")
        print(f"ledger: label and placeholder audit of {args.benchmarks_dir} and {args.site_data}")
        return 0

    gate = build_gate(args.repo_root, args.benchmarks_dir, args.site_data, mock=args.mock)
    gitignore = gate["gitignore"]
    print(
        f"gitignore    {gitignore['source']}: {len(gitignore['problems'])} problem(s)"
    )
    for problem in gitignore["problems"]:
        print(f"MISSING {problem}")
    git = gate["git"]
    print(
        f"git          {len(git.get('files') or [])} tracked heavy file(s)"
        + (f" [{git.get('skipped')}]" if git.get("skipped") else "")
    )
    workspace = gate["workspace"]
    print(
        f"workspace    {len(workspace.get('ignored') or [])} gitignored, "
        f"{len(workspace.get('blocking') or [])} blocking"
        + (f" [{workspace.get('label')}]" if workspace.get("label") else "")
    )
    ledger = gate["ledger"]
    print(
        f"ledger       {ledger['reports']} report(s), "
        f"{len(ledger['warnings'])} warning(s), {len(ledger['problems'])} problem(s)"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    print("storage and ledger verified" if gate["ok"] else "storage and ledger FAILED")
    return 0 if gate["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
