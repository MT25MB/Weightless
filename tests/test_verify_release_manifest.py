"""Offline tests for the release manifest verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import verify_release_manifest as vrm

REPO_ROOT = Path(__file__).resolve().parents[1]


def fixture(variant: str = "q4_k_m") -> dict:
    return json.loads(json.dumps(vrm.FIXTURE_MANIFESTS[variant]))


def test_a_fixture_manifest_verifies():
    result = vrm.verify_manifest(fixture(), None, "q4_k_m")

    assert result["ok"] is True
    assert result["problems"] == []
    assert result["checksums"] == 1
    assert result["excluded_weights"] == 1
    assert result["weights_hashed"] == 0


def test_missing_identity_fields_are_flagged():
    manifest = fixture()
    del manifest["teacher_model"]
    manifest["model_id"] = "  "

    problems = vrm.identity_problems(manifest)

    assert "missing teacher_model" in problems
    assert "missing model_id" in problems


def test_the_generator_must_be_the_release_manifest_script():
    manifest = fixture()
    manifest["generated_by"] = "something else"

    assert any("generated_by" in problem for problem in vrm.identity_problems(manifest))


def test_a_hashed_weight_is_a_problem():
    manifest = fixture()
    manifest["checksums"].append({"path": "model.gguf", "sha256": "b" * 64, "bytes": 10})

    result = vrm.verify_manifest(manifest, None, "q4_k_m")

    assert result["ok"] is False
    assert any("weight file was hashed" in problem for problem in result["problems"])


def test_a_manifest_without_excluded_weights_is_a_problem():
    manifest = fixture()
    manifest["excluded_files"] = []

    result = vrm.verify_manifest(manifest, None, "q4_k_m")

    assert result["problems"] == ["no weight files are listed as excluded"]


def test_a_variant_mismatch_is_flagged():
    result = vrm.verify_manifest(fixture("q4_k_m"), None, "q8_0")

    assert result["ok"] is False
    assert any("is not q8_0" in problem for problem in result["problems"])


def test_metadata_checksums_reproduce_against_real_files(tmp_path):
    target = tmp_path / "config.json"
    target.write_text("{}", encoding="utf-8")
    manifest = fixture()
    manifest["checksums"] = [
        {"path": "config.json", "sha256": hashlib.sha256(b"{}").hexdigest(), "bytes": 2}
    ]

    assert vrm.verify_manifest(manifest, tmp_path, "q4_k_m")["ok"] is True

    manifest["checksums"][0]["sha256"] = "0" * 64
    result = vrm.verify_manifest(manifest, tmp_path, "q4_k_m")
    assert any("does not reproduce" in problem for problem in result["problems"])


def test_collect_mock_verifies_both_variants():
    results = vrm.collect(Path("unused"), ["q4_k_m", "q8_0"], mock=True)

    assert set(results) == {"q4_k_m", "q8_0"}
    assert all(entry["ok"] for entry in results.values())
    assert all(entry["source"] == "mock fixture" for entry in results.values())


def test_collect_verifies_real_artifacts():
    base = Path(r"D:\Weightless\v0.1.0\artifacts\student-cli")
    if not base.is_dir():
        pytest.skip("local artifacts are not present")

    results = vrm.collect(Path(r"D:\Weightless\v0.1.0\artifacts\student-cli"), ["q4_k_m", "q8_0"], mock=False)

    assert all(entry["ok"] for entry in results.values()), {
        variant: entry["problems"] for variant, entry in results.items()
    }
    assert all(entry["weights_hashed"] == 0 for entry in results.values())


def test_a_missing_artifact_directory_is_reported(tmp_path):
    results = vrm.collect(tmp_path / "empty", ["q4_k_m"], mock=False)

    assert results["q4_k_m"]["ok"] is False
    assert results["q4_k_m"]["problems"][0].startswith("no manifest-bearing artifact directory")


def test_c_drive_output_is_rejected_outside_mock(tmp_path, capsys):
    with pytest.raises(SystemExit):
        vrm.main(["--output-dir", r"C:\temp\reports"])


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = vrm.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_mock_main_writes_the_report(tmp_path):
    output = tmp_path / "out"

    code = vrm.main(["--mock", "--output-dir", str(output)])

    assert code == 0
    payload = json.loads((output / vrm.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["summary"] == {"variants": 2, "ok": 2, "problems": 0}


def test_unknown_variant_is_rejected():
    with pytest.raises(SystemExit):
        vrm.main(["--mock", "--variants", "q2_k"])
