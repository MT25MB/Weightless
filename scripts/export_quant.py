#!/usr/bin/env python3
"""Package a checkpoint, prepare (or execute) quantization, and record metadata.

Quantization tools are external and optional: by default the export writes a
`quantize_plan.json` describing the exact command to run. Use --execute to run
it on a machine that has the tool installed. --dry-run writes nothing.

Usage:
    python scripts/export_quant.py --checkpoint runs/student-v1 \
        --out-dir artifacts/student-q4 --quant-type q4_k_m --dry-run
"""

from __future__ import annotations

import argparse
import json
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

SCHEMA_VERSION = 2
WEIGHTLESS_PREFIX = "weightless-"
QUANT_COMMANDS = {
    "none": None,
    "q4_k_m": ["llama-quantize", "{input}", "{output}", "Q4_K_M"],
    "q4_k_s": ["llama-quantize", "{input}", "{output}", "Q4_K_S"],
    "q8_0": ["llama-quantize", "{input}", "{output}", "Q8_0"],
    "iq4_xs": ["llama-quantize", "{input}", "{output}", "IQ4_XS"],
    "iq2_m": ["llama-quantize", "{input}", "{output}", "IQ2_M"],
    "f16": ["llama-quantize", "{input}", "{output}", "F16"],
    "int8": [
        "ct2-transformers-converter",
        "--model", "{input}",
        "--output_dir", "{output}",
        "--quantization", "int8",
    ],
    "gguf": None,   # conversion via llama.cpp, or safetensors fallback
    "onnx": None,   # conversion via optimum-cli, or safetensors fallback
}
GGUF_QUANT_PROFILES = {"q4_k_m", "q4_k_s", "q8_0", "iq4_xs", "iq2_m", "f16"}
GGUF_FAMILY = GGUF_QUANT_PROFILES | {"gguf"}
QUANT_PROFILE_NAMES = {
    name: template[-1] for name, template in QUANT_COMMANDS.items() if template
}


class ExportError(RuntimeError):
    """Raised when an export or quantization step fails."""


def list_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(item for item in path.rglob("*") if item.is_file())


def artifact_size(path: Path) -> int:
    return sum(item.stat().st_size for item in list_files(path))


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TiB"


def weightless_model_name(base: str, quant_type: str) -> str:
    """Generate a ``weightless-`` prefixed GGUF export identifier.

    Format: ``weightless-{base}-{quant_type}.gguf`` where ``base`` is the
    sanitized checkpoint/model name and ``quant_type`` is the quantization
    profile (e.g. ``q4_k_m``, ``q8_0``).
    """
    safe_base = "".join(c if c.isalnum() or c in "-_" else "-" for c in base)
    safe_base = safe_base.strip("-") or "model"
    return f"{WEIGHTLESS_PREFIX}{safe_base}-{quant_type}.gguf"


def validate_weightless_name(name: str) -> str | None:
    """Validate that an export/model identifier starts with ``weightless-``.

    Returns None when the name is compliant, or a problem description when it
    is not.
    """
    if not isinstance(name, str) or not name:
        return "export name is empty"
    if not name.startswith(WEIGHTLESS_PREFIX):
        return (
            f"export name {name!r} does not start with the "
            f"'{WEIGHTLESS_PREFIX}' prefix"
        )
    # The part after the prefix must be non-empty and not just a quant suffix.
    remainder = name[len(WEIGHTLESS_PREFIX):]
    if not remainder or remainder.startswith("-") or remainder.endswith("-"):
        return f"export name {name!r} has an empty base after the prefix"
    return None


def generate_modelfile_draft(
    model_name: str,
    gguf_path: Path,
    quant_type: str,
    *,
    temperature: float = 0.0,
    num_ctx: int = 2048,
) -> str:
    """Generate an Ollama Modelfile draft for a ``weightless-`` prefixed model.

    The Modelfile references a local GGUF and declares the model family so it
    can be served via Ollama's ``/api/generate`` endpoint.
    """
    problem = validate_weightless_name(model_name)
    if problem is not None:
        raise ValueError(f"invalid model name for Modelfile: {problem}")
    return "\n".join(
        [
            f"FROM {gguf_path}",
            f"PARAMETER temperature {temperature}",
            f"PARAMETER num_ctx {num_ctx}",
            'TEMPLATE "{{ .Prompt }}"',
            f'SYSTEM "You are {model_name}, a quantized Weightless student model ({quant_type})."',
            "",
        ]
    )


def build_quantization_command(quant_type: str, source: Path, target: Path) -> list[str] | None:
    template = QUANT_COMMANDS[quant_type]
    if template is None:
        return None
    return [part.format(input=str(source), output=str(target)) for part in template]


def is_adapter(checkpoint: Path) -> bool:
    return checkpoint.is_dir() and (checkpoint / "adapter_config.json").is_file()


def find_llama_cpp_tools(llama_cpp_dir: Path | None = None) -> tuple[Path | None, str | None]:
    """Locate convert_hf_to_gguf.py and llama-quantize (script dir, PATH or env)."""
    candidates = []
    if llama_cpp_dir is not None:
        candidates.append(Path(llama_cpp_dir))
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([REPO_ROOT / "llama.cpp", REPO_ROOT.parent / "llama.cpp"])

    converter = None
    for directory in candidates:
        for relative in ("convert_hf_to_gguf.py", "llama.cpp/convert_hf_to_gguf.py"):
            candidate = directory / relative
            if candidate.is_file():
                converter = candidate
                break
        if converter is not None:
            break

    quantizer = shutil.which("llama-quantize")
    if quantizer is None:
        for directory in candidates:
            for name in ("llama-quantize.exe", "llama-quantize"):
                candidate = directory / name
                if candidate.is_file():
                    quantizer = str(candidate)
                    break
            if quantizer is not None:
                break
    return converter, quantizer


def merge_adapter(checkpoint: Path, base_model: str, merged_dir: Path) -> Path:
    """Merge a PEFT LoRA adapter into its base model and save a full HF model."""
    try:
        import torch  # noqa: F401  (required by transformers/peft)
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ExportError(
            "adapter merging needs: pip install torch transformers peft accelerate"
        ) from exc

    base = AutoModelForCausalLM.from_pretrained(base_model)
    merged = PeftModel.from_pretrained(base, str(checkpoint)).merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.save_pretrained(merged_dir)
    return merged_dir


def describe_source(checkpoint: Path, primary: Path, *, adapter_merged: bool = False) -> str:
    if adapter_merged:
        return "merged_adapter"
    if is_adapter(checkpoint):
        return "adapter"
    if primary.suffix.lower() == ".gguf":
        return "gguf"
    return "hf_checkpoint"


def plan_export(
    checkpoint: Path,
    out_dir: Path,
    quant_type: str,
    *,
    primary: Path,
    source_kind: str,
    adapter_merged: bool,
    merged_dir: Path,
    llama_cpp_dir: Path | None = None,
) -> dict:
    """Decide how a checkpoint is converted or quantized without running anything."""
    source_label = checkpoint.stem if checkpoint.is_file() else checkpoint.resolve().name
    preparation_commands: list[list[str]] = []
    export_format = "source_copy"
    converter: Path | None = None
    quantizer: str | None = None
    command: list[str] | None = None
    quantized_target: Path | None = None
    notes: list[str] = []
    profile = QUANT_PROFILE_NAMES.get(quant_type)

    if quant_type in GGUF_FAMILY:
        if source_kind == "adapter":
            notes.append("adapter checkpoints need --base-model to export GGUF")
        converter, quantizer = find_llama_cpp_tools(llama_cpp_dir)
        source_is_gguf = primary.suffix.lower() == ".gguf"
        gguf_input = primary if source_is_gguf else out_dir / weightless_model_name(source_label, "f16")
        if not source_is_gguf:
            hf_source = merged_dir if adapter_merged else checkpoint
            preparation_commands.append(
                [
                    sys.executable,
                    str(converter or "convert_hf_to_gguf.py"),
                    str(hf_source),
                    "--outfile",
                    str(gguf_input),
                ]
            )
        export_format = (
            "gguf" if source_is_gguf or converter is not None else "safetensors_fallback"
        )
        if quant_type == "gguf":
            quantized_target = gguf_input
        else:
            quantized_target = out_dir / weightless_model_name(source_label, quant_type)
            command = [
                quantizer or "llama-quantize",
                str(gguf_input),
                str(quantized_target),
                profile or quant_type.upper(),
            ]
            if quant_type.startswith("iq"):
                notes.append("IQ profiles quantize better with an --imatrix file")
    elif quant_type == "onnx":
        command = [
            "optimum-cli", "export", "onnx",
            "--model", str(merged_dir if adapter_merged else checkpoint),
            str(out_dir / "onnx"),
        ]
        quantized_target = out_dir / "onnx"
        export_format = "onnx"
    elif quant_type != "none":
        quantized_target = out_dir / weightless_model_name(primary.stem, quant_type)
        command = build_quantization_command(quant_type, primary, quantized_target)

    return {
        "source_label": source_label,
        "export_format": export_format,
        "converter": converter,
        "quantizer": quantizer,
        "command": command,
        "quantized_target": quantized_target,
        "preparation_commands": preparation_commands,
        "notes": notes,
        "profile": profile,
    }


def export_artifact(
    checkpoint: Path,
    out_dir: Path,
    quant_type: str = "none",
    *,
    execute: bool = False,
    base_model: str | None = None,
    merge: bool = False,
    llama_cpp_dir: Path | None = None,
) -> dict:
    """Copy artifacts into out_dir, record metadata, and prepare quantization."""
    if not checkpoint.exists():
        raise ExportError(f"checkpoint not found: {checkpoint}")
    if quant_type not in QUANT_COMMANDS:
        raise ExportError(f"unsupported quant type: {quant_type}")

    files = list_files(checkpoint)
    if not files:
        raise ExportError(f"checkpoint has no files: {checkpoint}")
    source_bytes = sum(item.stat().st_size for item in files)

    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_merged = False
    merged_dir = out_dir / "merged"
    if base_model and (merge or is_adapter(checkpoint)):
        merged_dir = merge_adapter(checkpoint, base_model, merged_dir)
        adapter_merged = True
        packaged = []
        for item in list_files(merged_dir):
            target = out_dir / item.relative_to(merged_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            packaged.append(target)
        weights = [p for p in packaged if p.suffix in {".safetensors", ".bin"}]
        if weights:
            primary = weights[0]
        elif packaged:
            primary = packaged[0]
        else:
            raise ExportError(f"merged model produced no files in {merged_dir}")
        exported = packaged
    else:
        exported = []
        for item in files:
            relative = item.relative_to(checkpoint) if checkpoint.is_dir() else item.name
            target = out_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            exported.append(target)
        primary = out_dir / (
            files[0].relative_to(checkpoint) if checkpoint.is_dir() else files[0].name
        )

    source_kind = describe_source(checkpoint, primary, adapter_merged=adapter_merged)
    plan = plan_export(
        checkpoint,
        out_dir,
        quant_type,
        primary=primary,
        source_kind=source_kind,
        adapter_merged=adapter_merged,
        merged_dir=merged_dir,
        llama_cpp_dir=llama_cpp_dir,
    )
    preparation_commands = plan["preparation_commands"]
    export_format = plan["export_format"]
    converter = plan["converter"]
    quantizer = plan["quantizer"]
    command = plan["command"]
    quantized_target = plan["quantized_target"]
    notes = plan["notes"]
    profile = plan["profile"]
    if execute and source_kind == "adapter" and quant_type in GGUF_FAMILY:
        raise ExportError("adapter checkpoints need --base-model to export GGUF")

    status = "not_applied"
    if execute and (command is not None or preparation_commands):
        try:
            for preparation in preparation_commands:
                subprocess.run(preparation, check=True)
            if command is not None:
                subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ExportError(f"quantization failed: {exc}") from exc
        status = "executed"
    elif command is not None or preparation_commands:
        status = "prepared"

    output_bytes: int | None = None
    if status == "executed" and quantized_target is not None and quantized_target.exists():
        output_bytes = artifact_size(quantized_target)

    # The artifact is every exported file, not just the first one.
    artifact_total = sum(item.stat().st_size for item in exported)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "export_status": status,
        "dry_run": False,
        "source_checkpoint": str(checkpoint),
        "source_bytes": source_bytes,
        "source_bytes_human": human_size(source_bytes),
        "source_file_count": len(files),
        "source_model": {
            "path": str(checkpoint),
            "kind": source_kind,
            "file_count": len(files),
            "bytes": source_bytes,
            "bytes_human": human_size(source_bytes),
            "base_model": base_model,
        },
        "output_dir": str(out_dir),
        "artifact": str(primary),
        "artifact_bytes": artifact_total,
        "artifact_bytes_human": human_size(artifact_total),
        "quant_type": quant_type,
        "quant_profile": profile,
        "quantization_status": status,
        "quantization_command": command,
        "quantized_artifact": str(quantized_target) if quantized_target else None,
        "output_file_size": output_bytes,
        "output_file_size_human": (
            human_size(output_bytes) if output_bytes is not None else None
        ),
        "adapter_merged": adapter_merged,
        "base_model": base_model,
        "export_format": export_format,
        "llama_cpp_tools": {
            "converter": str(converter) if converter else None,
            "quantizer": quantizer,
        },
        "preparation_commands": preparation_commands,
        "notes": notes,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    if command is not None:
        plan = {
            "quant_type": quant_type,
            "status": status,
            "command": command,
            "input": str(primary),
            "output": str(quantized_target),
            "preparation_commands": preparation_commands,
        }
        (out_dir / "quantize_plan.json").write_text(
            json.dumps(plan, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def export_variants(
    checkpoint: Path,
    out_dir: Path,
    quant_types: list[str],
    *,
    execute: bool = False,
    base_model: str | None = None,
    merge: bool = False,
    llama_cpp_dir: Path | None = None,
) -> dict:
    """Export several quantization profiles and record them in one manifest."""
    if not quant_types:
        raise ExportError("no quantization variants requested")
    if len(set(quant_types)) != len(quant_types):
        raise ExportError(f"duplicate quantization variants requested: {quant_types}")
    variants: list[dict] = []
    for quant_type in quant_types:
        if quant_type not in QUANT_COMMANDS:
            raise ExportError(f"unsupported quant type: {quant_type}")
        variant_dir = out_dir / quant_type
        manifest = export_artifact(
            checkpoint,
            variant_dir,
            quant_type,
            execute=execute,
            base_model=base_model,
            merge=merge,
            llama_cpp_dir=llama_cpp_dir,
        )
        variants.append(
            {
                "quant_type": quant_type,
                "quant_profile": manifest["quant_profile"],
                "out_dir": str(variant_dir),
                "manifest": str(variant_dir / "manifest.json"),
                "export_status": manifest["export_status"],
                "quantization_status": manifest["quantization_status"],
                "artifact_bytes": manifest["artifact_bytes"],
                "artifact_bytes_human": manifest["artifact_bytes_human"],
                "output_file_size": manifest["output_file_size"],
                "output_file_size_human": manifest["output_file_size_human"],
                "export_format": manifest["export_format"],
            }
        )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "scripts/export_quant.py",
        "checkpoint": str(checkpoint),
        "base_model": base_model,
        "variants": variants,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "variants.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Package and prepare quantization of a checkpoint.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="model checkpoint file or directory")
    parser.add_argument("--out-dir", required=True, type=Path, help="artifact output directory")
    parser.add_argument("--quant-type", default="none", choices=sorted(QUANT_COMMANDS))
    parser.add_argument(
        "--variants",
        nargs="+",
        action="extend",
        default=[],
        choices=sorted(QUANT_COMMANDS),
        metavar="QUANT",
        help="export several quantization profiles into <out-dir>/<quant>/",
    )
    parser.add_argument("--base-model", help="base model for merging a PEFT LoRA adapter")
    parser.add_argument("--merge", action="store_true", help="merge adapter into base before export")
    parser.add_argument("--llama-cpp-dir", type=Path, help="directory containing llama.cpp tools")
    parser.add_argument("--execute", action="store_true", help="run the quantization command")
    parser.add_argument("--dry-run", action="store_true", help="print metadata and plan without writing")
    parser.add_argument(
        "--allow-c-drive",
        action="store_true",
        help="permit a C: output path (offline tests only; the storage policy is D:-only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.checkpoint.exists():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if args.dry_run and args.execute:
        parser.error("--dry-run cannot be combined with --execute")
    path_problems = drive_problems(args.out_dir)
    if path_problems and not args.allow_c_drive:
        if args.dry_run:
            print(
                f"dry-run: {path_problems[0]} allowed (nothing is written)",
                file=sys.stderr,
            )
        else:
            parser.error(
                "; ".join(path_problems)
                + " (heavy artifacts belong on D:\\Weightless\\v0.1.0)"
            )

    if args.variants:
        if args.dry_run:
            print("[dry-run] no files written")
            for quant_type in args.variants:
                print(f"variant: {quant_type} -> {args.out_dir / quant_type}")
            return 0
        try:
            payload = export_variants(
                args.checkpoint,
                args.out_dir,
                args.variants,
                execute=args.execute,
                base_model=args.base_model,
                merge=args.merge,
                llama_cpp_dir=args.llama_cpp_dir,
            )
        except ExportError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"variants: {args.out_dir / 'variants.json'}")
        for variant in payload["variants"]:
            print(
                f"  {variant['quant_type']}: "
                f"status={variant['quantization_status']} "
                f"artifact={variant['out_dir']}"
            )
        return 0

    files = list_files(args.checkpoint)
    if not files:
        print(f"error: checkpoint has no files: {args.checkpoint}", file=sys.stderr)
        return 1
    size = sum(item.stat().st_size for item in files)
    if args.dry_run:
        planned_merge = bool(args.base_model) and (
            args.merge or is_adapter(args.checkpoint)
        )
        merged_dir = args.out_dir / "merged"
        if planned_merge:
            primary = merged_dir / "model.safetensors"
        else:
            relative = (
                files[0].relative_to(args.checkpoint)
                if args.checkpoint.is_dir()
                else files[0].name
            )
            primary = args.out_dir / relative
        source_kind = describe_source(
            args.checkpoint, primary, adapter_merged=planned_merge
        )
        try:
            plan = plan_export(
                args.checkpoint,
                args.out_dir,
                args.quant_type,
                primary=primary,
                source_kind=source_kind,
                adapter_merged=planned_merge,
                merged_dir=merged_dir,
                llama_cpp_dir=args.llama_cpp_dir,
            )
        except ExportError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        preview = {
            "export_status": "dry_run",
            "dry_run": True,
            "checkpoint": str(args.checkpoint),
            "source_model": {
                "path": str(args.checkpoint),
                "kind": source_kind,
                "file_count": len(files),
                "bytes": size,
                "bytes_human": human_size(size),
                "base_model": args.base_model,
            },
            "out_dir": str(args.out_dir),
            "quant_type": args.quant_type,
            "quant_profile": plan["profile"],
            "export_format": plan["export_format"],
            "llama_cpp_tools": {
                "converter": str(plan["converter"]) if plan["converter"] else None,
                "quantizer": plan["quantizer"],
            },
            "preparation_commands": plan["preparation_commands"],
            "quantization_command": plan["command"],
            "quantized_artifact": (
                str(plan["quantized_target"]) if plan["quantized_target"] else None
            ),
            "notes": plan["notes"],
            "would_write": False,
        }
        print("[dry-run] no files written")
        print(json.dumps(preview, indent=2))
        return 0

    try:
        manifest = export_artifact(
            args.checkpoint,
            args.out_dir,
            args.quant_type,
            execute=args.execute,
            base_model=args.base_model,
            merge=args.merge,
            llama_cpp_dir=args.llama_cpp_dir,
        )
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"export: format={manifest['export_format']} quant={manifest['quant_type']} "
        f"status={manifest['quantization_status']} artifact={manifest['artifact']}"
    )
    if manifest["export_format"] == "safetensors_fallback":
        print("note: llama.cpp tools not found; wrote safetensors and a quantization plan")
    elif manifest["export_format"] == "gguf_source_required":
        print("note: GGUF export needs a merged HF model; pass --base-model with --merge")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
