"""Offline tests for the release manifest generator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import build_release_manifest as rm
from weightless.task_schema import load_student_registry, load_teacher_config


def write_task_config(path: Path, task_id: str = "mock_task_v1") -> Path:
    path.write_text(
        f"task_id: {task_id}\n"
        "name: Mock task\n"
        "description: A mock task for manifest tests.\n"
        "teacher_prompt_template: |\n"
        "  Output one command for: {prompt}\n"
        "seed_prompts:\n"
        "  - list files\n"
        "validation:\n"
        "  single_line: true\n"
        "  max_chars: 200\n"
        "  forbid_backticks: true\n"
        "  allowed_first_tokens: [find]\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def artifact(tmp_path: Path) -> Path:
    root = tmp_path / "student-q4"
    (root / "nested").mkdir(parents=True)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "quant_type": "q4_k_m",
                "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            }
        ),
        encoding="utf-8",
    )
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "nested" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "model.gguf").write_bytes(b"w" * 128)
    (root / "adapter.safetensors").write_bytes(b"w" * 64)
    (root / "checkpoint.pt").write_bytes(b"w" * 32)
    return root


def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"weightless")

    assert rm.sha256_file(path) == hashlib.sha256(b"weightless").hexdigest()


def test_classify_file_excludes_weights_and_archives(tmp_path):
    assert rm.classify_file(tmp_path / "model.gguf") == "GGUF weights"
    assert rm.classify_file(tmp_path / "model.safetensors") == "safetensors weights"
    assert rm.classify_file(tmp_path / "bundle.tar.gz") == "archive"
    assert rm.classify_file(tmp_path / "manifest.json") is None


def test_collect_checksums_hashes_metadata_only(artifact):
    checksums, excluded = rm.collect_checksums(artifact)

    hashed = {item["path"] for item in checksums}
    assert any(path.endswith("manifest.json") for path in hashed)
    assert any(path.endswith("tokenizer_config.json") for path in hashed)
    assert not any(path.endswith((".gguf", ".safetensors", ".pt")) for path in hashed)
    assert {item["reason"] for item in excluded} == {
        "GGUF weights",
        "safetensors weights",
        "PyTorch weights",
    }
    assert all(len(item["sha256"]) == 64 for item in checksums)


def test_build_manifest_records_identity_and_tasks(tmp_path, artifact):
    task = write_task_config(tmp_path / "task.yaml")

    manifest = rm.build_manifest(
        artifact,
        model_id="weightless-test",
        teacher="qwen3.8:27b",
        quant_type="q4_k_m",
        task_configs=[task],
        out_path=tmp_path / "release.json",
    )

    assert manifest["model_id"] == "weightless-test"
    assert manifest["teacher_model"] == "qwen3.8:27b"
    assert manifest["base_student_model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert manifest["quantization_format"] == "q4_k_m"
    assert manifest["task_configs"][0]["task_id"] == "mock_task_v1"
    assert len(manifest["task_configs"][0]["sha256"]) == 64
    assert "stay out of Git" in manifest["weights_reminder"]


def test_build_manifest_defaults_from_configs(tmp_path):
    empty = tmp_path / "artifact"
    empty.mkdir()
    (empty / "README.md").write_text("hi", encoding="utf-8")
    task = write_task_config(tmp_path / "task.yaml")

    manifest = rm.build_manifest(empty, task_configs=[task])

    registry = load_student_registry()
    assert manifest["model_id"] == "weightless-artifact"
    assert manifest["teacher_model"] == load_teacher_config().model
    assert manifest["base_student_model"] == registry.students[registry.default].model_id
    assert manifest["quantization_format"] == "none"


def test_build_manifest_skips_its_own_existing_output(tmp_path, artifact):
    task = write_task_config(tmp_path / "task.yaml")
    out = artifact / "release-manifest.json"
    out.write_text("{}", encoding="utf-8")

    manifest = rm.build_manifest(artifact, task_configs=[task], out_path=out)

    assert not any(
        item["path"].endswith("release-manifest.json")
        for item in manifest["checksums"]
    )


def test_checksums_are_stable(tmp_path, artifact):
    task = write_task_config(tmp_path / "task.yaml")

    first = rm.build_manifest(artifact, task_configs=[task])
    second = rm.build_manifest(artifact, task_configs=[task])

    assert first["checksums"] == second["checksums"]
    assert first["excluded_files"] == second["excluded_files"]


def test_cli_writes_manifest_and_prints_reminder(tmp_path, artifact, capsys):
    task = write_task_config(tmp_path / "task.yaml")
    out = tmp_path / "release" / "manifest.json"

    code = rm.main(
        [
            "--artifact-dir", str(artifact),
            "--model-id", "weightless-test",
            "--task-config", str(task),
            "--out", str(out),
        ]
    )

    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["model_id"] == "weightless-test"
    assert payload["quantization_format"] == "q4_k_m"
    assert payload["excluded_files"]
    assert "stay out of Git" in capsys.readouterr().out


def test_cli_dry_run_writes_nothing(tmp_path, artifact, capsys):
    task = write_task_config(tmp_path / "task.yaml")
    out = tmp_path / "manifest.json"

    code = rm.main(
        ["--artifact-dir", str(artifact), "--task-config", str(task),
         "--out", str(out), "--dry-run"]
    )

    assert code == 0
    assert not out.exists()
    printed = capsys.readouterr().out
    assert "[dry-run]" in printed
    assert '"model_id"' in printed


def test_cli_reports_missing_artifact(tmp_path, capsys):
    code = rm.main(
        ["--artifact-dir", str(tmp_path / "missing"), "--out", str(tmp_path / "m.json")]
    )

    assert code == 1
    assert "artifact not found" in capsys.readouterr().err
