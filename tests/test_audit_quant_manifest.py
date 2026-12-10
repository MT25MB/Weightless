"""Offline tests for the quantization manifest auditor."""

from __future__ import annotations

import json

import pytest

from scripts import audit_quant_manifest as aqm
from scripts.export_quant import human_size


def test_human_sizes_must_match_their_bytes():
    assert aqm.human_problems(2048, human_size(2048)) == []
    assert aqm.human_problems(2048, "999 MiB") == [
        f"'999 MiB' does not match 2048 bytes ({human_size(2048)})"
    ]
    assert aqm.human_problems(None, None) == []


def test_fixture_variants_audit_cleanly_with_a_label_for_the_planned_one():
    result = aqm.audit_variants(aqm.FIXTURE_VARIANTS, ["q8_0", "q4_k_m"])

    assert result["ok"] is True
    assert result["labels"] == [
        {"row": "variant:q4_k_m", "label": "unmeasured: q4_k_m quantization is planned"}
    ]


def test_a_missing_variant_is_labelled():
    result = aqm.audit_variants(aqm.FIXTURE_VARIANTS, ["q8_0", "q4_k_s"])

    assert result["labels"] == [
        {"row": "variant:q4_k_s", "label": "unmeasured: q4_k_s is not in variants.json"}
    ]


def test_a_planned_variant_with_a_size_is_a_fabricated_number():
    payload = json.loads(json.dumps(aqm.FIXTURE_VARIANTS))
    payload["variants"][1]["output_file_size"] = 123

    result = aqm.audit_variants(payload, ["q4_k_m"])

    assert result["ok"] is False
    assert "planned but output_file_size is recorded" in result["problems"][0]


def test_an_unknown_status_is_a_problem():
    payload = json.loads(json.dumps(aqm.FIXTURE_VARIANTS))
    payload["variants"][0]["quantization_status"] = "maybe"

    result = aqm.audit_variants(payload, ["q8_0"])

    assert any("unknown quantization_status" in problem for problem in result["problems"])


def test_a_human_size_mismatch_is_a_problem():
    payload = json.loads(json.dumps(aqm.FIXTURE_VARIANTS))
    payload["variants"][0]["artifact_bytes_human"] = "1 B"

    result = aqm.audit_variants(payload, ["q8_0"])

    assert any("does not match" in problem for problem in result["problems"])


def test_plans_are_audited_per_variant():
    assert aqm.audit_plan(aqm.FIXTURE_PLAN, "q4_k_m")["ok"] is True
    assert aqm.audit_plan(aqm.FIXTURE_PLAN, "q8_0")["problems"] == [
        "quant_type 'q4_k_m' does not match q8_0"
    ]


def test_a_planned_plan_with_an_output_size_is_a_problem():
    payload = {**aqm.FIXTURE_PLAN, "output_file_size": 10}

    assert aqm.audit_plan(payload, "q4_k_m")["problems"] == [
        "planned plan records an output size"
    ]


def test_parity_fixture_is_consistent():
    result = aqm.audit_parity(aqm.FIXTURE_PARITY)

    assert result["ok"] is True
    assert result["entries"] == 1


def test_parity_rate_mismatch_is_caught():
    payload = json.loads(json.dumps(aqm.FIXTURE_PARITY))
    payload["parity"][0]["agreement_rate"] = 1.0

    result = aqm.audit_parity(payload)

    assert any("agreement_rate" in problem for problem in result["problems"])


def test_parity_counts_outside_the_total_are_caught():
    payload = json.loads(json.dumps(aqm.FIXTURE_PARITY))
    payload["parity"][0]["agreement"] = 99

    result = aqm.audit_parity(payload)

    assert any("outside [0, 6]" in problem for problem in result["problems"])


def test_parity_reference_must_be_a_candidate():
    payload = json.loads(json.dumps(aqm.FIXTURE_PARITY))
    payload["parity_reference"] = "ghost"

    result = aqm.audit_parity(payload)

    assert any("is not a candidate" in problem for problem in result["problems"])


def test_a_manifest_lists_weights_as_excluded_not_hashed():
    result = aqm.audit_manifest(aqm.FIXTURE_MANIFEST, None)

    assert result["ok"] is True
    assert result["excluded_weights"] == 2
    assert result["weights_hashed"] == 0


def test_hashing_a_weight_into_the_checksums_is_a_problem():
    payload = json.loads(json.dumps(aqm.FIXTURE_MANIFEST))
    payload["checksums"].append({"path": "model.gguf", "sha256": "b" * 64, "bytes": 10})

    result = aqm.audit_manifest(payload, None)

    assert any("weight file was hashed" in problem for problem in result["problems"])


def test_a_manifest_without_excluded_weights_is_a_problem():
    payload = {**aqm.FIXTURE_MANIFEST, "excluded_files": []}

    result = aqm.audit_manifest(payload, None)

    assert result["problems"] == ["no weight files are listed as excluded"]


def test_checksums_reproduce_against_the_real_files(tmp_path):
    target = tmp_path / "config.json"
    target.write_text("{}", encoding="utf-8")
    manifest = {
        "checksums": [
            {"path": "config.json", "sha256": aqm.sha256_file(target), "bytes": 2}
        ],
        "excluded_files": [{"path": "model.gguf", "reason": "GGUF weights"}],
    }

    assert aqm.audit_manifest(manifest, tmp_path)["ok"] is True

    manifest["checksums"][0]["sha256"] = "0" * 64
    assert any("does not reproduce" in problem for problem in aqm.audit_manifest(manifest, tmp_path)["problems"])


def test_mock_mode_needs_no_files(tmp_path, capsys):
    code = aqm.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    out = capsys.readouterr().out
    assert "quant manifest audit clean" in out
    assert "[dry-run]" in out


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = aqm.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert aqm.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / aqm.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload) >= {"variants", "plans", "parity", "manifest", "benchmarks", "git", "gates"}


def test_unknown_variant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        aqm.main(["--mock", "--variants", "q2_k"])
    with pytest.raises(SystemExit):
        aqm.main(["--mock", "--tasks", "nope"])

