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


def test_display_path_is_repo_relative_inside_and_verbatim_outside(tmp_path):
    inside = rm.REPO_ROOT / "docs" / "data" / "benchmarks.json"
    assert rm.display_path(inside) == "docs/data/benchmarks.json"

    dotted = rm.REPO_ROOT / "docs" / ".." / "docs" / "data" / "benchmarks.json"
    assert rm.display_path(dotted) == "docs/data/benchmarks.json"

    outside = tmp_path / "reports" / "release-manifest.json"
    assert rm.display_path(outside) == str(outside)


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


def benchmark_payload(model_path: str, mock: bool = False) -> dict:
    return {
        "mock": mock,
        "model_path": model_path,
        "tiers": [
            {
                "tier": "tier0_local_rig",
                "p95_latency_ms": 776.5,
                "tokens_per_second": 58.6,
                "peak_rss_bytes": 206 * 1024**2,
            }
        ],
    }


def test_benchmarks_are_listed_and_matched_by_quant(tmp_path, artifact):
    bench = tmp_path / "benchmarks"
    bench.mkdir()
    (bench / "q4.json").write_text(
        json.dumps(benchmark_payload("D:/Weightless/v0.1.0/student-q4_k_m.gguf")),
        encoding="utf-8",
    )
    (bench / "q8.json").write_text(
        json.dumps(benchmark_payload("student-q8_0.gguf")), encoding="utf-8"
    )
    (bench / "mock.json").write_text(
        json.dumps(benchmark_payload("student-q4_k_m.gguf", mock=True)), encoding="utf-8"
    )
    task = write_task_config(tmp_path / "task.yaml")

    manifest = rm.build_manifest(artifact, task_configs=[task], benchmark_dir=bench)

    benchmarks = manifest["benchmarks"]
    assert len(benchmarks) == 2  # the mock report is skipped
    by_quant = {entry["quant"]: entry for entry in benchmarks}
    assert by_quant["q4_k_m"]["matches_artifact"] is True
    assert by_quant["q8_0"]["matches_artifact"] is False
    assert by_quant["q4_k_m"]["tier"] == "tier0_local_rig"


def test_weights_are_only_hashed_on_request(tmp_path, artifact):
    task = write_task_config(tmp_path / "task.yaml")

    default = rm.build_manifest(artifact, task_configs=[task])
    hashed = rm.build_manifest(artifact, task_configs=[task], hash_weights=True)

    assert default["weights"] == []
    by_name = {Path(entry["path"]).name: entry for entry in hashed["weights"]}
    assert by_name["model.gguf"]["bytes"] == 128
    assert by_name["model.gguf"]["sha256"] == hashlib.sha256(b"w" * 128).hexdigest()
    assert "adapter.safetensors" in by_name


def test_manifest_serialization_is_deterministic(tmp_path, artifact):
    task = write_task_config(tmp_path / "task.yaml")
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "b.json").write_text(
        json.dumps(
            {
                "mock": False,
                "model_path": "student-q4_k_m.gguf",
                "tiers": [{"tier": "t", "p95_latency_ms": 1.0}],
            }
        ),
        encoding="utf-8",
    )

    first = rm.build_manifest(artifact, task_configs=[task], benchmark_dir=bench)
    second = rm.build_manifest(artifact, task_configs=[task], benchmark_dir=bench)

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_uppercase_weight_suffixes_are_excluded(tmp_path):
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "MODEL.GGUF").write_bytes(b"w")
    (root / "config.json").write_text("{}", encoding="utf-8")

    checksums, excluded = rm.collect_checksums(root)

    assert [Path(item["path"]).name for item in excluded] == ["MODEL.GGUF"]
    assert [Path(item["path"]).name for item in checksums] == ["config.json"]


def test_pycache_is_skipped(tmp_path):
    root = tmp_path / "artifact"
    (root / "__pycache__").mkdir(parents=True)
    (root / "__pycache__" / "x.pyc").write_bytes(b"x")
    (root / "a.json").write_text("{}", encoding="utf-8")

    checksums, excluded = rm.collect_checksums(root)

    assert [Path(item["path"]).name for item in checksums] == ["a.json"]
    assert excluded == []


def test_benchmark_quant_reads_the_model_path():
    assert rm.benchmark_quant("x/student-Q4_K_M.gguf") == "q4_k_m"
    assert rm.benchmark_quant("qwen2.5:7b") is None


def test_collect_weights_hashes_only_weight_files(artifact):
    weights = rm.collect_weights(artifact)

    assert {Path(item["path"]).name for item in weights} == {
        "model.gguf",
        "adapter.safetensors",
        "checkpoint.pt",
    }
    assert all(len(item["sha256"]) == 64 for item in weights)
    assert all(item["bytes"] > 0 and item["reason"] for item in weights)


def test_hash_weights_is_opt_in_and_still_excluded(tmp_path, artifact):
    task = write_task_config(tmp_path / "task.yaml")

    default = rm.build_manifest(artifact, task_configs=[task])
    requested = rm.build_manifest(artifact, task_configs=[task], hash_weights=True)

    assert default["weights"] == []
    assert len(requested["weights"]) == 3
    assert {item["path"] for item in requested["weights"]} == {
        item["path"] for item in requested["excluded_files"]
    }


def test_collect_benchmarks_keeps_measured_reports_and_matches_quant(tmp_path):
    (tmp_path / "bench.json").write_text(
        json.dumps(
            {
                "mock": False,
                "model_path": "student-q4_k_m.gguf",
                "tiers": [
                    {"tier": "tier0_local_rig", "p95_latency_ms": 5.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "mock.json").write_text(
        json.dumps({"mock": True, "tiers": [{"tier": "t"}]}), encoding="utf-8"
    )

    matched = rm.collect_benchmarks(tmp_path, "q4_k_m")
    unmatched = rm.collect_benchmarks(tmp_path, None)

    assert len(matched) == 1
    assert matched[0]["matches_artifact"] is True
    assert matched[0]["tier"] == "tier0_local_rig"
    assert matched[0]["p95_latency_ms"] == 5.0
    assert unmatched[0]["matches_artifact"] is False


def test_read_export_manifest_handles_missing_corrupt_and_non_object(tmp_path):
    assert rm.read_export_manifest(tmp_path) == {}

    path = tmp_path / "manifest.json"
    path.write_text("{not json", encoding="utf-8")
    assert rm.read_export_manifest(tmp_path) == {}

    path.write_text("[1, 2]", encoding="utf-8")
    assert rm.read_export_manifest(tmp_path) == {}

    path.write_text('{"base_model": "org/model"}', encoding="utf-8")
    assert rm.read_export_manifest(tmp_path) == {"base_model": "org/model"}


@pytest.mark.parametrize("label", ["q8_0", "q4_k_m", "q4_k_s", "q5_k_m", "f16"])
def test_benchmark_quant_recognizes_every_label(label):
    assert rm.benchmark_quant(f"D:\\x\\student.{label}.gguf") == label


def test_benchmark_quant_returns_none_for_an_unlabelled_path():
    assert rm.benchmark_quant(r"D:\x\student.gguf") is None


def test_read_export_manifest_ignores_undecodable_bytes(tmp_path):
    (tmp_path / "manifest.json").write_bytes(b"\xff\xfe\x00bad")

    assert rm.read_export_manifest(tmp_path) == {}


def test_collect_benchmarks_fails_closed_on_ambiguous_reports(tmp_path):
    cases = {
        "no_mock_flag.json": {"tiers": [{"tier": "t"}]},
        "empty_tiers.json": {"mock": False, "tiers": []},
        "tier_not_object.json": {"mock": False, "tiers": ["t"]},
        "not_object.json": [1, 2],
    }
    for name, payload in cases.items():
        (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "corrupt.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "ok.json").write_text(
        json.dumps({"mock": False, "tiers": [{"tier": "t"}], "model_path": "m.gguf"}),
        encoding="utf-8",
    )

    entries = rm.collect_benchmarks(tmp_path)

    assert [Path(entry["report"]).name for entry in entries] == ["ok.json"]


def test_collect_benchmarks_without_a_report_dir(tmp_path):
    assert rm.collect_benchmarks(tmp_path / "missing") == []


def test_tracked_weight_paths_are_refused(tmp_path):
    def fake_git(repo_root, arguments):
        if arguments == ["ls-files"]:
            return "README.md\nartifacts/student-q4/model.gguf\n"
        return ""

    assert rm.tracked_weight_paths(tmp_path, git=fake_git) == [
        "artifacts/student-q4/model.gguf"
    ]


def test_staged_weight_paths_are_refused(tmp_path):
    def fake_git(repo_root, arguments):
        if arguments[:2] == ["diff", "--cached"]:
            return "runs/adapter.safetensors\nnotes.txt\n"
        return ""

    assert rm.tracked_weight_paths(tmp_path, git=fake_git) == [
        "runs/adapter.safetensors"
    ]


def test_a_clean_repository_has_no_weight_paths():
    assert rm.tracked_weight_paths(rm.REPO_ROOT) == []


def test_the_manifest_refuses_to_build_beside_tracked_weights(monkeypatch, artifact):
    monkeypatch.setattr(rm, "tracked_weight_paths", lambda repo_root: ["x/model.pt"])

    with pytest.raises(ValueError, match="weight files are not allowed"):
        rm.build_manifest(artifact)


def test_weight_suffixes_are_excluded_from_checksums(tmp_path):
    (tmp_path / "ledger.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.gguf").write_bytes(b"x" * 16)
    (tmp_path / "adapter.safetensors").write_bytes(b"x" * 16)
    (tmp_path / "weights.pt").write_bytes(b"x" * 16)
    (tmp_path / "blob.bin").write_bytes(b"x" * 16)

    checksums, excluded = rm.collect_checksums(tmp_path)

    assert [Path(entry["path"]).name for entry in checksums] == ["ledger.json"]
    assert sorted(Path(entry["path"]).name for entry in excluded) == [
        "adapter.safetensors",
        "blob.bin",
        "model.gguf",
        "weights.pt",
    ]
