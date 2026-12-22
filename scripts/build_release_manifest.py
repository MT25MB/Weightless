#!/usr/bin/env python3
"""Build a release manifest for an exported Weightless artifact.

Records the model identity, teacher and base student, quantization format,
task configs, and SHA-256 checksums of metadata/manifests. Measured benchmark
entries are listed with the quant they used, and heavy weights can be hashed
on request (--hash-weights) without ever being copied. The manifest repeats
that weights stay out of Git unless explicitly released.

Usage:
    python scripts/build_release_manifest.py --artifact-dir artifacts/student-q4 \
        --model-id weightless-0.5b-q4_k_m --out release-manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from weightless.task_schema import (
    load_student_registry,
    load_task_config,
    load_teacher_config,
)

SCHEMA_VERSION = 1
TASK_CONFIG_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_BENCHMARK_DIR = REPO_ROOT / "artifacts" / "benchmarks"
WEIGHTS_REMINDER = (
    "Heavy local weights and GGUF files stay out of Git unless explicitly "
    "released. This manifest covers metadata and manifests only; publish "
    "weights separately with their own checksums."
)

# Suffix -> reason. Anything here is recorded as excluded, never hashed.
EXCLUDED_SUFFIXES = {
    ".gguf": "GGUF weights",
    ".safetensors": "safetensors weights",
    ".bin": "binary weights",
    ".pt": "PyTorch weights",
    ".pth": "PyTorch weights",
    ".ckpt": "checkpoint weights",
    ".onnx": "ONNX model",
    ".h5": "Keras weights",
    ".tflite": "TFLite model",
    ".zip": "archive",
    ".tar": "archive",
    ".gz": "archive",
    ".7z": "archive",
}

# Tracked or staged weight files make the manifest refuse to build: a release
# must never be prepared beside weights committed to Git.
WEIGHT_PATH_RE = re.compile(r"\.(gguf|safetensors|bin|pt)$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(repo_root: Path, arguments: list[str]) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def tracked_weight_paths(
    repo_root: Path,
    git: Callable[[Path, list[str]], str] = git_output,
) -> list[str]:
    """Tracked or staged paths with a weight suffix; any hit is a hard error."""
    try:
        names = git(repo_root, ["ls-files"]).splitlines()
        names += git(repo_root, ["diff", "--cached", "--name-only"]).splitlines()
    except (OSError, subprocess.CalledProcessError):
        # Not a Git checkout (or Git is unavailable): nothing to police here.
        return []
    return sorted({name for name in names if WEIGHT_PATH_RE.search(name)})


def display_path(path: Path) -> str:
    """Show repo-relative paths when possible, absolute paths otherwise."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def classify_file(path: Path) -> str | None:
    """Return an exclusion reason for weights/archives, or None to hash it."""
    name = path.name.casefold()
    if name.endswith(".tar.gz"):
        return "archive"
    return EXCLUDED_SUFFIXES.get(path.suffix.casefold())


def read_export_manifest(artifact_dir: Path) -> dict:
    """Read export_quant.py's manifest.json when the artifact has one."""
    path = artifact_dir / "manifest.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError:
        # JSONDecodeError and UnicodeDecodeError both mean an unusable manifest.
        return {}
    return payload if isinstance(payload, dict) else {}


def collect_weights(artifact_dir: Path) -> list[dict]:
    """Checksums and sizes of heavy weight files, only on explicit request."""
    entries = []
    for path in sorted(artifact_dir.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        reason = classify_file(path)
        if reason is None:
            continue
        entries.append(
            {
                "path": display_path(path),
                "reason": reason,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return entries


def benchmark_quant(model_path: str) -> str | None:
    """The quantization label a benchmark's model path names, if any."""
    lowered = model_path.casefold()
    for label in ("q8_0", "q4_k_m", "q4_k_s", "q5_k_m", "f16"):
        if label in lowered:
            return label
    return None


def collect_benchmarks(report_dir: Path, quant: str | None = None) -> list[dict]:
    """Measured (non-mock) benchmark entries, flagged when they match the artifact."""
    if not report_dir.is_dir():
        return []
    wanted = (quant or "").casefold() or None
    entries = []
    for path in sorted(report_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (
            isinstance(payload, dict)
            and isinstance(payload.get("tiers"), list)
            and payload["tiers"]
            and isinstance(payload["tiers"][0], dict)
            and payload.get("mock") is False
        ):
            continue
        tier = payload["tiers"][0]
        model = str(payload.get("model_path", ""))
        entry_quant = benchmark_quant(model)
        entries.append(
            {
                "report": display_path(path),
                "model_path": model,
                "quant": entry_quant,
                "matches_artifact": wanted is not None and entry_quant == wanted,
                "tier": tier.get("tier"),
                "p95_latency_ms": tier.get("p95_latency_ms"),
                "tokens_per_second": tier.get("tokens_per_second"),
                "peak_rss_bytes": tier.get("peak_rss_bytes"),
            }
        )
    return entries


def collect_checksums(
    root: Path, *, skip: set[Path] | None = None
) -> tuple[list[dict], list[dict]]:
    """Hash every non-weight file under root; list the excluded ones."""
    skip = skip or set()
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    checksums: list[dict] = []
    excluded: list[dict] = []
    for path in files:
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if path.resolve() in skip:
            continue
        reason = classify_file(path)
        if reason is not None:
            excluded.append({"path": display_path(path), "reason": reason})
            continue
        checksums.append(
            {
                "path": display_path(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return checksums, excluded


def resolve_task_configs(task_configs: list[Path] | None) -> list[Path]:
    if task_configs:
        return list(task_configs)
    return sorted(TASK_CONFIG_DIR.glob("*.yaml"))


def build_manifest(
    artifact_dir: Path,
    *,
    model_id: str | None = None,
    teacher: str | None = None,
    base_model: str | None = None,
    quant_type: str | None = None,
    task_configs: list[Path] | None = None,
    out_path: Path | None = None,
    benchmark_dir: Path | None = None,
    hash_weights: bool = False,
) -> dict:
    """Assemble the release manifest without writing it."""
    if not artifact_dir.exists():
        raise FileNotFoundError(f"artifact not found: {artifact_dir}")
    weight_paths = tracked_weight_paths(REPO_ROOT)
    if weight_paths:
        raise ValueError(
            "tracked or staged weight files are not allowed in the repository: "
            + ", ".join(weight_paths)
        )

    export_manifest = read_export_manifest(artifact_dir)
    registry = load_student_registry()
    default_student = registry.students[registry.default].model_id
    quantization = quant_type or export_manifest.get("quant_type") or "none"
    identifier = model_id or f"weightless-{artifact_dir.name}"

    tasks: list[dict] = []
    for path in resolve_task_configs(task_configs):
        if not path.is_file():
            raise FileNotFoundError(f"task config not found: {path}")
        config = load_task_config(path)
        tasks.append(
            {
                "task_id": config.task_id,
                "path": display_path(path),
                "sha256": sha256_file(path),
            }
        )

    skip: set[Path] = set()
    if out_path is not None and out_path.exists():
        skip.add(out_path.resolve())
    checksums, excluded = collect_checksums(artifact_dir, skip=skip)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "scripts/build_release_manifest.py",
        "model_id": identifier,
        "teacher_model": teacher or load_teacher_config().model,
        "base_student_model": (
            base_model or export_manifest.get("base_model") or default_student
        ),
        "quantization_format": quantization,
        "task_configs": tasks,
        "artifact_dir": display_path(artifact_dir),
        "checksums": checksums,
        "excluded_files": excluded,
        "weights": collect_weights(artifact_dir) if hash_weights else [],
        "benchmarks": collect_benchmarks(
            benchmark_dir or DEFAULT_BENCHMARK_DIR, quantization
        ),
        "weights_reminder": WEIGHTS_REMINDER,
    }


def write_manifest(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record identity, formats and metadata checksums for a release."
    )
    parser.add_argument(
        "--artifact-dir", required=True, type=Path, help="exported artifact directory"
    )
    parser.add_argument("--model-id", help="release model identifier")
    parser.add_argument(
        "--teacher", help="teacher model id (default: configs/teacher.yaml)"
    )
    parser.add_argument(
        "--base-model",
        help="base student model (default: export manifest or configs/student.yaml)",
    )
    parser.add_argument(
        "--quant-type", help="quantization format (default: from the export manifest)"
    )
    parser.add_argument(
        "--task-config",
        action="append",
        default=[],
        type=Path,
        help="task config used to build the release, repeatable (default: all in configs/tasks)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("release-manifest.json"), help="manifest path"
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="measured benchmark reports to list in the manifest",
    )
    parser.add_argument(
        "--hash-weights",
        action="store_true",
        help="also record GGUF/weight checksums and sizes (slow; never copies them)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the manifest without writing it"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(
            args.artifact_dir,
            model_id=args.model_id,
            teacher=args.teacher,
            base_model=args.base_model,
            quant_type=args.quant_type,
            task_configs=args.task_config,
            out_path=args.out,
            benchmark_dir=args.benchmark_dir,
            hash_weights=args.hash_weights,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("[dry-run] no manifest written")
        print(json.dumps(manifest, indent=2))
        return 0

    write_manifest(manifest, args.out)
    print(
        f"manifest: {args.out} "
        f"({len(manifest['checksums'])} checksum(s), "
        f"{len(manifest['excluded_files'])} excluded)"
    )
    print(manifest["weights_reminder"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
