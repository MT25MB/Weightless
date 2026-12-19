#!/usr/bin/env python3
"""Deterministic pre-push readiness gate.

Runs five checks (plus pytest on request) and exits 1 if any fails:

* artifacts  - Q8_0/Q4_K_M GGUFs resolve under the model dir, are non-empty,
               and their SHA-256 matches the newest release manifest when one
               records them.
* gates      - the runtime gatekeepers still behave: think blocks are
               stripped, mkdir is allowed, destructive/ chained commands are
               not, JSON stays strict, and regex risks are caught.
* git        - no weight/model file is tracked or staged.
* workspace  - no heavy file exists in the checkout outside gitignored paths
               (anything gitignored is reported as an accepted warning).
* benchmarks - every report carries an explicit mock/measured label and no
               unmeasured row has measurement numbers.

Usage:
    python scripts/check_push_readiness.py --dry-run
    python scripts/check_push_readiness.py
    python scripts/check_push_readiness.py --run-pytest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.generate_data import strip_think_tags
from weightless.guardrails import GuardrailError, validate
from weightless.router import QUANTS, WeightlessRouter

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
HEAVY_SUFFIXES = {
    ".gguf": "GGUF weights",
    ".safetensors": "safetensors weights",
    ".bin": "binary weights",
    ".pt": "PyTorch weights",
    ".pth": "PyTorch weights",
    ".ckpt": "checkpoint weights",
    ".onnx": "ONNX model",
    ".h5": "Keras weights",
    ".tflite": "TFLite model",
}
HEAVY_BYTES = 5 * 1024 * 1024
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
}
MEASUREMENT_FIELDS = (
    "artifact_bytes",
    "peak_rss_bytes",
    "p95_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
)
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT

# (raw answer, expected reason prefix or None for a clean pass).
GATE_CASES: dict[str, list[tuple[str, str | None]]] = {
    "cli_helper": [
        (THINK + "mkdir -p build", None),
        ("rm -rf /", "blocked_substring"),
        ("find . -type f" + chr(10) + "curl http://x", "multi_line"),
    ],
    "json_formatter": [
        ('{"event": "login", "user": "a"}', None),
        ("{bad", "invalid_json"),
        ('{"a": 1, "a": 2}', "duplicate_key"),
    ],
    "regex_builder": [
        (r"^\d{4}$", None),
        ("[unclosed", "invalid_regex"),
        ("(a+)+", "catastrophic_backtracking"),
    ],
    "sql_query": [
        (THINK + "select id from users", None),
        ("delete from users", "blocked_substring"),
        ("select 1" + chr(10) + "from t", "multi_line"),
    ],
    "shell_pipeline": [
        (THINK + "find . | head", None),
        ("find . | sudo tee x", "blocked_substring"),
        ("find ." + chr(10) + "| head", "multi_line"),
    ],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def newest_manifest(model_dir: Path) -> Path | None:
    release = model_dir / "release"
    manifests = sorted(release.glob("quant-manifest-*.json")) if release.is_dir() else []
    return manifests[-1] if manifests else None


def check_artifacts(model_dir: Path, quants: list[str], tasks: list[str]) -> dict:
    """Resolve every task/quant GGUF and verify its checksum."""
    router = WeightlessRouter(home=model_dir)
    artifacts: dict[str, dict] = {}
    problems: list[str] = []
    hashes: dict[Path, str] = {}
    for task in tasks:
        for quant in quants:
            key = f"{task}:{quant}"
            try:
                path = router.model_path(task, quant)
            except (FileNotFoundError, ValueError) as exc:
                problems.append(f"{key}: {exc}")
                continue
            size = path.stat().st_size
            if not size:
                problems.append(f"{key}: empty file {path}")
                continue
            digest = hashes.setdefault(path, sha256_file(path))
            artifacts[key] = {"path": str(path), "bytes": size, "sha256": digest}
    manifest = newest_manifest(model_dir)
    checked = 0
    if manifest is not None and artifacts:
        recorded = (json.loads(manifest.read_text(encoding="utf-8-sig")) or {}).get("artifacts") or {}
        for key, entry in artifacts.items():
            expected = (recorded.get(key) or {}).get("sha256")
            if expected is None:
                continue
            checked += 1
            if expected != entry["sha256"]:
                problems.append(f"{key}: sha256 mismatch against {manifest.name}")
    return {
        "ok": not problems,
        "artifacts": artifacts,
        "problems": problems,
        "manifest": str(manifest) if manifest else None,
        "manifest_checked": checked,
    }


def check_gates() -> dict:
    """The runtime gatekeepers must still accept and reject the same cases."""
    results = []
    for task, cases in GATE_CASES.items():
        for raw, expected in cases:
            answer = strip_think_tags(raw)
            try:
                validate(task, answer)
                reason = None
            except GuardrailError as exc:
                reason = str(exc)
            ok = reason is None if expected is None else (
                reason is not None and reason.startswith(expected)
            )
            results.append(
                {"task": task, "answer": answer, "expected": expected, "reason": reason, "ok": ok}
            )
    return {"ok": all(result["ok"] for result in results), "results": results}


def git_output(repo_root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout if completed.returncode == 0 else None


def is_heavy(path: Path) -> bool:
    if path.suffix.casefold() in HEAVY_SUFFIXES:
        return True
    try:
        return path.is_file() and path.stat().st_size > HEAVY_BYTES
    except OSError:
        return False


def check_git(repo_root: Path) -> dict:
    """No weight file may be tracked or staged."""
    tracked = git_output(repo_root, "ls-files")
    staged = git_output(repo_root, "diff", "--cached", "--name-only")
    if tracked is None or staged is None:
        return {"ok": True, "skipped": "not a git checkout", "files": []}
    names = sorted(
        {
            line.strip()
            for text in (tracked, staged)
            for line in text.splitlines()
            if line.strip()
        }
    )
    heavy = [name for name in names if is_heavy(repo_root / name)]
    return {"ok": not heavy, "files": heavy}


def git_ignored(repo_root: Path, paths: list[Path]) -> set[str]:
    if not paths:
        return set()
    rel = [path.relative_to(repo_root).as_posix() for path in paths]
    try:
        # -z keeps paths raw: text-mode stdin would turn \n into \r\n on Windows.
        completed = subprocess.run(
            ["git", "check-ignore", "--stdin", "-z"],
            cwd=repo_root,
            input="\0".join(rel),
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    return {item for item in completed.stdout.split("\0") if item}


def scan_heavy_files(root: Path) -> list[Path]:
    heavy = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        for name in filenames:
            path = Path(directory) / name
            if is_heavy(path):
                heavy.append(path)
    return heavy


def check_workspace(repo_root: Path) -> dict:
    """Heavy files in the checkout must be gitignored (D:-only policy)."""
    heavy = scan_heavy_files(repo_root)
    ignored = git_ignored(repo_root, heavy)
    blocking = [
        path
        for path in heavy
        if path.relative_to(repo_root).as_posix() not in ignored
    ]
    return {
        "ok": not blocking,
        "blocking": [str(path) for path in blocking],
        "ignored": [
            str(path)
            for path in heavy
            if path.relative_to(repo_root).as_posix() in ignored
        ],
    }


def placeholder_problems(payload: dict) -> list[str]:
    """Explicitly unmeasured rows must not carry measurement numbers.

    Rows are audited at the top level and nested under task entries, so a
    per-task candidate cannot hide fabricated figures.
    """
    problems = []
    rows = list(payload.get("tiers") or []) + list(payload.get("candidates") or [])
    for task in payload.get("tasks") or []:
        if isinstance(task, dict):
            rows.extend(task.get("candidates") or [])
    for row in rows:
        if not isinstance(row, dict):
            continue
        if "measured" not in row or row["measured"]:
            continue
        label = row.get("tier") or row.get("name") or "unnamed"
        for name in MEASUREMENT_FIELDS:
            if row.get(name) is not None:
                problems.append(f"{label}: unmeasured but has {name}")
    return problems


def check_benchmarks(benchmarks_dir: Path) -> dict:
    """Explicit mock/measured labels, and no numbers on unmeasured rows.

    A missing label is a warning because legacy reports predate the
    convention; an unmeasured row carrying numbers is a hard failure.
    """
    if not benchmarks_dir.is_dir():
        return {
            "ok": True,
            "reports": 0,
            "problems": [],
            "warnings": [],
            "note": "no benchmark reports",
        }
    problems: list[str] = []
    warnings: list[str] = []
    reports = 0
    for path in sorted(benchmarks_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict) or "tiers" not in payload:
            continue
        reports += 1
        if not isinstance(payload.get("mock"), bool):
            warnings.append(f"{path.name}: missing explicit mock/measured label")
        problems.extend(f"{path.name}: {item}" for item in placeholder_problems(payload))
    return {
        "ok": not problems,
        "reports": reports,
        "problems": problems,
        "warnings": warnings,
    }


def run_pytest(repo_root: Path, runner=subprocess.run) -> dict:
    """The offline suite, run from the repository root."""
    try:
        completed = runner(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "returncode": None, "tail": [str(exc)]}
    output = (completed.stdout or completed.stderr or "").strip().splitlines()
    return {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "tail": output[-3:],
    }


def readiness(args: argparse.Namespace, runner=subprocess.run) -> dict:
    checks = {
        "artifacts": check_artifacts(
            args.model_dir, list(QUANTS), list(TASKS)
        ),
        "gates": check_gates(),
        "git": check_git(args.repo_root),
        "workspace": check_workspace(args.repo_root),
        "benchmarks": check_benchmarks(args.benchmarks_dir),
    }
    if args.run_pytest:
        checks["pytest"] = run_pytest(args.repo_root, runner)
    return {"checks": checks, "ok": all(entry["ok"] for entry in checks.values())}


def describe_plan(args: argparse.Namespace) -> list[str]:
    lines = [
        f"artifacts: verify {','.join(QUANTS)} for {','.join(TASKS)} under {args.model_dir}",
        f"gates: {sum(len(cases) for cases in GATE_CASES.values())} deterministic gate cases",
        f"git: no tracked or staged weight files in {args.repo_root}",
        f"workspace: no non-ignored heavy files under {args.repo_root}",
        f"benchmarks: explicit labels and no placeholder numbers in {args.benchmarks_dir}",
    ]
    lines.append(
        "pytest: run the offline suite" if args.run_pytest else "pytest: skipped (pass --run-pytest)"
    )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic pre-push readiness gate."
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--run-pytest", action="store_true", help="also run the offline suite")
    parser.add_argument("--out-json", type=Path, help="optional JSON report path")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run:
        print("[dry-run] no checks run, no files written")
        for line in describe_plan(args):
            print(line)
        return 0

    summary = readiness(args)
    for name, entry in summary["checks"].items():
        marker = "PASS" if entry["ok"] else "FAIL"
        if name == "artifacts":
            detail = (
                f"{len(entry['artifacts'])} artifact(s), "
                f"{entry['manifest_checked']} manifest checksum(s) checked"
                + (f"; problems: {entry['problems']}" if entry["problems"] else "")
            )
        elif name == "gates":
            failed = [item for item in entry["results"] if not item["ok"]]
            detail = f"{len(entry['results']) - len(failed)}/{len(entry['results'])} cases behave"
        elif name == "git":
            detail = entry.get("skipped") or f"{len(entry['files'])} heavy file(s) tracked"
        elif name == "workspace":
            detail = (
                f"{len(entry['ignored'])} gitignored heavy file(s), "
                f"{len(entry['blocking'])} blocking"
                + (f": {entry['blocking']}" if entry["blocking"] else "")
            )
        elif name == "benchmarks":
            detail = (
                f"{entry['reports']} report(s), {len(entry.get('warnings') or [])} warning(s)"
                + (f"; problems: {entry['problems']}" if entry["problems"] else "")
            )
        else:
            detail = f"exit {entry['returncode']}: {entry['tail']}"
        print(f"{marker}  {name:<11} {detail}")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"report: {args.out_json}")
    print("ready to push" if summary["ok"] else "not ready to push")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
