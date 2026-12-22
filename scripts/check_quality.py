#!/usr/bin/env python3
"""Release quality gate for Weightless.

Runs pytest, verifies every referenced YAML config and relative link in the
docs, and checks that no model binaries or __pycache__ clutter are tracked by
git or left in release folders.

Severities:
    error    always fails (exit 1): broken references, invalid YAML, tracked
             model binaries or tracked __pycache__, failing pytest
    warning  fails only with --strict (exit 1): binaries or __pycache__ left in
             release folders such as artifacts/, runs/, dist/

Usage:
    python scripts/check_quality.py
    python scripts/check_quality.py --skip-tests --strict
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import yaml

DOC_FILES = ("README.md", "MODEL_CARD.md")
SITE_GLOBS = ("docs/**/*.html",)
MODEL_BINARY_SUFFIXES = {
    ".gguf",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".h5",
    ".tflite",
}
RELEASE_FOLDERS = ("dist", "build", "artifacts", "runs", "reports", "data")
YAML_REF_RE = re.compile(r"configs/[A-Za-z0-9_./-]+\.ya?ml")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
MD_DEFINITION_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
EXTERNAL_RE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)
# An absolute Windows C: path in an operational file routes storage to C:.
STORAGE_DRIVE_RE = re.compile(r"(?<![A-Za-z])[Cc]:[\\/]")
# A pending ledger row may only carry these besides null metrics.
PENDING_EXEMPT_FIELDS = {"tier", "description", "measured", "budgets"}
REQUIRED_PENDING_TIERS = ("tier1_constrained_cpu", "tier2_extreme_edge")
FAILURE_BUCKETS = ("wrapper_leak", "schema_syntax_error", "policy_violation", "semantic_miss")
MERGED_SNAPSHOT = Path("artifacts") / "benchmarks" / "tier0-paired-merged.json"


@dataclass(frozen=True)
class Finding:
    check: str  # pytest, yaml, link, artifact, pycache
    severity: str  # error, warning, ok
    path: str
    message: str

    def line(self) -> str:
        return f"[{self.severity}] {self.check} {self.path}: {self.message}"


class _SiteLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if identifier := values.get("id"):
            self.ids.add(identifier)
        for attribute in ("href", "src"):
            if reference := values.get(attribute):
                self.refs.append(reference)


def is_external(target: str) -> bool:
    return bool(EXTERNAL_RE.match(target))


def resolve_target(base_file: Path, target: str) -> tuple[Path, str | None]:
    """Resolve a relative link against its file, returning (path, fragment)."""
    path_part, _, fragment = target.partition("#")
    path_part = path_part.split("?", 1)[0]
    if not path_part:
        return base_file, fragment or None
    return (base_file.parent / path_part).resolve(), fragment or None


def collect_doc_files(repo_root: Path) -> list[Path]:
    files = [repo_root / name for name in DOC_FILES if (repo_root / name).is_file()]
    for pattern in SITE_GLOBS:
        files.extend(sorted(repo_root.glob(pattern)))
    return files


def check_markdown_links(path: Path) -> list[Finding]:
    text = path.read_text(encoding="utf-8-sig")
    targets = [match.group(1) for match in MD_LINK_RE.finditer(text)]
    targets += [match.group(1) for match in MD_DEFINITION_RE.finditer(text)]
    findings: list[Finding] = []
    for target in targets:
        if is_external(target):
            continue
        resolved, _ = resolve_target(path, target)
        if not resolved.exists():
            findings.append(
                Finding("link", "error", str(path), f"broken relative link: {target}")
            )
    return findings


def check_site_links(path: Path) -> list[Finding]:
    parser = _SiteLinks()
    parser.feed(path.read_text(encoding="utf-8-sig"))
    findings: list[Finding] = []
    for ref in parser.refs:
        if is_external(ref):
            continue
        if ref.startswith("#"):
            if ref[1:] and ref[1:] not in parser.ids:
                findings.append(
                    Finding("link", "error", str(path), f"missing anchor: {ref}")
                )
            continue
        resolved, _ = resolve_target(path, ref)
        if not resolved.exists():
            findings.append(
                Finding("link", "error", str(path), f"missing asset: {ref}")
            )
    return findings


MEASUREMENT_FIELDS = (
    "artifact_bytes",
    "peak_rss_bytes",
    "p95_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
)


def check_benchmark_labels(path: Path, payload: dict) -> list[Finding]:
    """Sample and smoke payloads must never look like measured runs."""
    findings: list[Finding] = []
    status = payload.get("status")
    if status not in {"sample", "mock", "smoke", "synced"}:
        return [
            Finding("labels", "error", str(path), f"unknown benchmark status: {status!r}")
        ]
    note = str(payload.get("note", "")).casefold()
    if status == "sample" and "pending" not in note:
        findings.append(
            Finding("labels", "error", str(path), "sample data must say its figures are pending")
        )
    if status in {"smoke", "mock"} and "not model measurements" not in note:
        findings.append(
            Finding(
                "labels",
                "error",
                str(path),
                f"{status} data must say it is not a model measurement",
            )
        )

    entries = [
        *payload.get("tiers", []),
        *payload.get("artifacts", []),
        *payload.get("candidates", []),
    ]
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("tier") or entry.get("name") or "unnamed"
        measured = entry.get("measured")
        if not isinstance(measured, bool):
            findings.append(
                Finding("labels", "error", str(path), f"{name}: missing measured flag")
            )
            continue
        if status == "sample":
            if measured:
                findings.append(
                    Finding("labels", "error", str(path), f"{name}: sample entry marked measured")
                )
            for field_name in MEASUREMENT_FIELDS:
                if entry.get(field_name) is not None:
                    findings.append(
                        Finding(
                            "labels",
                            "error",
                            str(path),
                            f"{name}: sample entry has {field_name}",
                        )
                    )
        elif status == "synced" and not measured:
            # In a mixed payload a placeholder must stay empty. Mock and smoke
            # payloads are exempt: every number there is already labelled mock.
            for field_name in MEASUREMENT_FIELDS:
                if entry.get(field_name) is not None:
                    findings.append(
                        Finding(
                            "labels",
                            "error",
                            str(path),
                            f"{name}: unmeasured entry has {field_name}",
                        )
                    )
        if status in {"smoke", "mock"} and measured:
            findings.append(
                Finding("labels", "error", str(path), f"{name}: {status} entry marked measured")
            )
    return findings


def load_js_payload(path: Path) -> dict | None:
    """The JSON object assigned in a benchmarks.js export, or None."""
    try:
        text = path.read_text(encoding="utf-8-sig")
        return json.loads(text[text.index("{") : text.rindex("}") + 1])
    except (OSError, ValueError):
        return None


def pending_problems(path: Path, rows: list[dict]) -> list[Finding]:
    """Every required pending row exists, is unmeasured, and carries null metrics."""
    findings: list[Finding] = []
    by_name = {
        row.get("tier") or row.get("name"): row
        for row in rows
        if isinstance(row, dict)
    }
    for name in REQUIRED_PENDING_TIERS:
        row = by_name.get(name)
        if row is None:
            findings.append(
                Finding("ledger", "error", str(path), f"{name}: pending row disappeared")
            )
            continue
        if row.get("measured") is not False:
            findings.append(
                Finding("ledger", "error", str(path), f"{name}: no longer explicitly unmeasured")
            )
        for field_name, value in row.items():
            if field_name in PENDING_EXEMPT_FIELDS:
                continue
            if value is not None:
                findings.append(
                    Finding(
                        "ledger",
                        "error",
                        str(path),
                        f"{name}: {field_name} coerced to {value!r} (must stay pending)",
                    )
                )
    return findings


def check_pending_coercion(repo_root: Path) -> list[Finding]:
    """An unrun row stays a row with null metrics: never 0, NaN or an estimate.

    benchmarks.js is covered through its equality with benchmarks.json
    (checked in check_site_assets) plus the bucket parity check.
    """
    findings: list[Finding] = []
    json_path = repo_root / "docs" / "data" / "benchmarks.json"
    if json_path.is_file():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = None  # already reported by check_site_assets
        if isinstance(payload, dict):
            findings.extend(pending_problems(json_path, payload.get("tiers") or []))
    snapshot = repo_root / MERGED_SNAPSHOT
    if snapshot.is_file():
        try:
            merged = json.loads(snapshot.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            findings.append(Finding("ledger", "error", str(snapshot), "invalid JSON snapshot"))
            return findings
        pending = merged.get("pending_tiers")
        if not isinstance(pending, dict):
            findings.append(Finding("ledger", "error", str(snapshot), "pending_tiers missing"))
        else:
            findings.extend(pending_problems(snapshot, list(pending.values())))
        for task, candidates in (merged.get("tasks") or {}).items():
            if not isinstance(candidates, dict):
                continue
            for name, candidate in candidates.items():
                if not isinstance(candidate, dict):
                    continue
                buckets = candidate.get("failure_buckets") or {}
                for bucket, count in buckets.items():
                    if bucket not in FAILURE_BUCKETS:
                        findings.append(
                            Finding("ledger", "error", str(snapshot), f"{task}/{name}: unknown bucket {bucket}")
                        )
                    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                        findings.append(
                            Finding("ledger", "error", str(snapshot), f"{task}/{name}: {bucket}={count!r} is not a non-negative integer")
                        )
                total = sum(
                    value
                    for value in buckets.values()
                    if isinstance(value, int) and not isinstance(value, bool)
                )
                failed = candidate.get("failed") or 0
                if total != failed:
                    findings.append(
                        Finding("ledger", "error", str(snapshot), f"{task}/{name}: buckets sum to {total}, failed is {failed}")
                    )
                for field_name, value in candidate.items():
                    if isinstance(value, float) and math.isnan(value):
                        findings.append(
                            Finding("ledger", "error", str(snapshot), f"{task}/{name}: {field_name} is NaN")
                        )
    return findings


def check_bucket_parity(repo_root: Path) -> list[Finding]:
    """Any bucket count published in the ledger must exist verbatim in the snapshot."""
    findings: list[Finding] = []
    js_path = repo_root / "docs" / "data" / "benchmarks.js"
    if not js_path.is_file():
        return findings
    payload = load_js_payload(js_path)
    if not isinstance(payload, dict):
        return findings  # already reported by check_site_assets
    published = [
        candidate
        for candidate in payload.get("candidates") or []
        if isinstance(candidate, dict) and candidate.get("failure_buckets") is not None
    ]
    if not published:
        return findings
    snapshot = repo_root / MERGED_SNAPSHOT
    if not snapshot.is_file():
        findings.append(
            Finding("ledger", "error", str(js_path), "failure_buckets published but no consolidated snapshot to verify them")
        )
        return findings
    try:
        merged = json.loads(snapshot.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return findings  # reported by check_pending_coercion
    recorded = [
        candidate.get("failure_buckets")
        for candidates in (merged.get("tasks") or {}).values()
        if isinstance(candidates, dict)
        for candidate in candidates.values()
        if isinstance(candidate, dict)
    ]
    for candidate in published:
        name = candidate.get("name")
        buckets = candidate.get("failure_buckets")
        for bucket, count in (buckets or {}).items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                findings.append(
                    Finding("ledger", "error", str(js_path), f"{name}: {bucket}={count!r} is not a non-negative integer")
                )
        if buckets not in recorded:
            findings.append(
                Finding("ledger", "error", str(js_path), f"{name}: failure_buckets {buckets} have no exact match in the snapshot")
            )
    return findings


def check_site_assets(repo_root: Path) -> list[Finding]:
    """HTML/SVG/JSON assets exist, parse, and are referenced by the site."""
    findings: list[Finding] = []
    site_dir = repo_root / "docs"
    if not site_dir.is_dir():
        return findings

    referenced: set[Path] = set()
    for page in sorted(site_dir.rglob("*.html")):
        parser = _SiteLinks()
        parser.feed(page.read_text(encoding="utf-8-sig"))
        for ref in parser.refs:
            if is_external(ref) or ref.startswith("#"):
                continue
            path_part = ref.split("?", 1)[0].split("#", 1)[0]
            if path_part:
                referenced.add((page.parent / path_part).resolve())

    for path in sorted(site_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            findings.append(Finding("site", "error", str(path), "invalid JSON asset"))
            continue
        sibling_js = path.with_suffix(".js")
        if path.resolve() not in referenced and sibling_js.resolve() not in referenced:
            findings.append(
                Finding("site", "error", str(path), "JSON asset is not referenced by the site")
            )
        if path.name == "benchmarks.json" and isinstance(payload, dict):
            findings.extend(check_benchmark_labels(path, payload))

    data_dir = site_dir / "data"
    for path in sorted(data_dir.glob("*.js")) if data_dir.is_dir() else []:
        text = path.read_text(encoding="utf-8-sig")
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            continue
        try:
            json.loads(text[start : end + 1])
        except (json.JSONDecodeError, RecursionError):
            findings.append(
                Finding("site", "error", str(path), "data payload is not valid JSON")
            )

    json_path = data_dir / "benchmarks.json"
    js_path = data_dir / "benchmarks.js"
    if json_path.is_file() and js_path.is_file():
        try:
            json_payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
            js_text = js_path.read_text(encoding="utf-8-sig")
            js_payload = json.loads(js_text[js_text.index("{") : js_text.rindex("}") + 1])
        except (json.JSONDecodeError, ValueError):
            pass
        else:
            if js_payload != json_payload:
                findings.append(
                    Finding(
                        "site",
                        "error",
                        str(js_path),
                        "JS payload does not match benchmarks.json",
                    )
                )
    return findings


def check_yaml_configs(repo_root: Path, doc_files: list[Path]) -> list[Finding]:
    findings: list[Finding] = []
    configs_dir = repo_root / "configs"
    if configs_dir.is_dir():
        for config_file in sorted(configs_dir.rglob("*.y*ml")):
            try:
                data = yaml.safe_load(config_file.read_text(encoding="utf-8-sig"))
            except yaml.YAMLError as exc:
                findings.append(Finding("yaml", "error", str(config_file), f"invalid YAML: {exc}"))
                continue
            if not isinstance(data, dict):
                findings.append(
                    Finding("yaml", "error", str(config_file), "expected a mapping")
                )

    referenced: dict[str, Path] = {}
    for doc in doc_files:
        for ref in YAML_REF_RE.findall(doc.read_text(encoding="utf-8-sig")):
            referenced.setdefault(ref, doc)
    for ref, doc in sorted(referenced.items()):
        if not (repo_root / ref).is_file():
            findings.append(
                Finding("yaml", "error", str(doc), f"referenced YAML config missing: {ref}")
            )
    return findings


def check_storage_paths(repo_root: Path) -> list[Finding]:
    """Committed operational files must not route storage to C:."""
    findings: list[Finding] = []
    configs_dir = repo_root / "configs"
    candidates = (
        sorted(configs_dir.rglob("*.y*ml")) if configs_dir.is_dir() else []
    )
    env_template = repo_root / ".env.example"
    if env_template.is_file():
        candidates.append(env_template)
    for path in candidates:
        text = path.read_text(encoding="utf-8-sig")
        for number, line in enumerate(text.splitlines(), 1):
            # Comments may discuss C:; only live values are routed anywhere.
            if STORAGE_DRIVE_RE.search(line.split("#", 1)[0]):
                findings.append(
                    Finding(
                        "storage",
                        "error",
                        f"{path}:{number}",
                        "C: path in a committed config (the storage policy is D:)",
                    )
                )
    return findings


def git_tracked_files(repo_root: Path) -> list[str] | None:
    try:
        result = subprocess.run(
            ["git", "ls-files"], cwd=repo_root, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line for line in result.stdout.splitlines() if line.strip()]


def check_artifacts(
    repo_root: Path,
    tracked: list[str] | None,
    release_folders: tuple[str, ...] = RELEASE_FOLDERS,
) -> list[Finding]:
    findings: list[Finding] = []
    if tracked is not None:
        for relative in tracked:
            parts = Path(relative).parts
            if Path(relative).suffix.lower() in MODEL_BINARY_SUFFIXES:
                findings.append(
                    Finding("artifact", "error", relative, "model binary is tracked by git")
                )
            if "__pycache__" in parts:
                findings.append(
                    Finding("pycache", "error", relative, "__pycache__ is tracked by git")
                )

    for folder in release_folders:
        base = repo_root / folder
        if not base.is_dir():
            continue
        for item in base.rglob("*"):
            relative = str(item.relative_to(repo_root))
            if item.is_file() and item.suffix.lower() in MODEL_BINARY_SUFFIXES:
                findings.append(
                    Finding("artifact", "warning", relative, "model binary left in a release folder")
                )
            elif item.is_dir() and item.name == "__pycache__":
                findings.append(
                    Finding("pycache", "warning", relative, "__pycache__ left in a release folder")
                )
    return findings


def run_pytest(repo_root: Path, runner=subprocess.run) -> Finding:
    result = runner([sys.executable, "-m", "pytest"], cwd=repo_root)
    code = getattr(result, "returncode", 1)
    if code != 0:
        return Finding("pytest", "error", "tests/", f"pytest failed with exit code {code}")
    return Finding("pytest", "ok", "tests/", "pytest passed")


def run_checks(
    repo_root: Path = REPO_ROOT,
    run_tests: bool = True,
    pytest_runner=subprocess.run,
    tracked_files: list[str] | None = None,
    release_folders: tuple[str, ...] = RELEASE_FOLDERS,
) -> list[Finding]:
    findings: list[Finding] = []
    doc_files = collect_doc_files(repo_root)
    findings.extend(check_yaml_configs(repo_root, doc_files))
    findings.extend(check_storage_paths(repo_root))
    for doc in doc_files:
        if doc.suffix.lower() == ".md":
            findings.extend(check_markdown_links(doc))
        elif doc.suffix.lower() in {".html", ".htm"}:
            findings.extend(check_site_links(doc))
    findings.extend(check_site_assets(repo_root))
    findings.extend(check_pending_coercion(repo_root))
    findings.extend(check_bucket_parity(repo_root))

    tracked = tracked_files if tracked_files is not None else git_tracked_files(repo_root)
    findings.extend(check_artifacts(repo_root, tracked, release_folders))

    if run_tests:
        findings.append(run_pytest(repo_root, pytest_runner))
    return findings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Release quality gate: pytest, references, and artifact hygiene.",
        epilog="Exit code: 1 on any error, or on a warning with --strict.",
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--skip-tests", action="store_true", help="skip the pytest stage")
    parser.add_argument("--strict", action="store_true", help="treat warnings as failures")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.repo_root.is_dir():
        parser.error(f"repo root not found: {args.repo_root}")

    findings = run_checks(args.repo_root.resolve(), run_tests=not args.skip_tests)
    for finding in findings:
        print(finding.line())
    errors = sum(1 for finding in findings if finding.severity == "error")
    warnings = sum(1 for finding in findings if finding.severity == "warning")
    print(f"checks: {errors} error(s), {warnings} warning(s)")
    if errors or (warnings and args.strict):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
