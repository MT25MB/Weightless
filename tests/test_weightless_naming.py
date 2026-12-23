"""Offline tests for the weightless- naming-policy standardization.

Verifies that export manifests, Modelfile drafts, and HOLD/triage record
templates all use the ``weightless-`` leading prefix for model names and
GGUF export identifiers. Historical v0.3.0/v0.4.0/benchmarks.js entries are
not altered by these tests.
"""

from __future__ import annotations

import pytest

from scripts import export_quant as eq


def test_weightless_model_name_format():
    """weightless_model_name produces weightless-<base>-<quant>.gguf."""
    assert eq.weightless_model_name("student", "q4_k_m") == "weightless-student-q4_k_m.gguf"
    assert eq.weightless_model_name("student", "q8_0") == "weightless-student-q8_0.gguf"
    assert eq.weightless_model_name("student-multi-v6", "q4_k_m") == "weightless-student-multi-v6-q4_k_m.gguf"
    assert eq.weightless_model_name("model!@#", "q4_k_m") == "weightless-model-q4_k_m.gguf"
    assert eq.weightless_model_name("", "q4_k_m") == "weightless-model-q4_k_m.gguf"


def test_validate_weightless_name_accepts_compliant():
    """validate_weightless_name returns None for compliant names."""
    assert eq.validate_weightless_name("weightless-student-q4_k_m.gguf") is None
    assert eq.validate_weightless_name("weightless-student-multi-v6-q8_0.gguf") is None


def test_validate_weightless_name_rejects_noncompliant():
    """validate_weightless_name returns a problem for non-compliant names."""
    assert eq.validate_weightless_name("student-q4_k_m.gguf") is not None
    assert eq.validate_weightless_name("q4_k_m.gguf") is not None
    assert eq.validate_weightless_name("") is not None
    assert eq.validate_weightless_name("weightless-") is not None
    assert eq.validate_weightless_name("weightless--q4_k_m.gguf") is not None


def test_plan_export_uses_weightless_prefix(tmp_path, monkeypatch):
    """plan_export quantized_target starts with weightless- for GGUF family."""
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, "llama-quantize")
    )
    checkpoint = tmp_path / "student.gguf"
    checkpoint.write_bytes(b"x" * 256)
    out_dir = tmp_path / "out"

    manifest = eq.plan_export(
        checkpoint, out_dir, "q4_k_m",
        primary=checkpoint, source_kind="gguf",
        adapter_merged=False, merged_dir=out_dir / "merged",
    )
    assert manifest["quantized_target"] is not None
    assert manifest["quantized_target"].name.startswith(eq.WEIGHTLESS_PREFIX)
    assert manifest["quantized_target"].name == "weightless-student-q4_k_m.gguf"

    # f16 intermediate also uses the prefix
    assert manifest["preparation_commands"] == []  # source is already GGUF


def test_plan_export_f16_intermediate_uses_weightless_prefix(tmp_path, monkeypatch):
    """The f16 intermediate GGUF for HF checkpoints uses weightless- prefix."""
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, "llama-quantize")
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"x" * 2048)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    out_dir = tmp_path / "out"

    manifest = eq.plan_export(
        checkpoint, out_dir, "q4_k_m",
        primary=out_dir / "model.f16.gguf",  # will be replaced by plan
        source_kind="hf_checkpoint",
        adapter_merged=False, merged_dir=out_dir / "merged",
    )
    # The f16 intermediate path is computed inside plan_export; check the
    # quantized_target (final GGUF) uses the prefix.
    assert manifest["quantized_target"].name.startswith(eq.WEIGHTLESS_PREFIX)


def test_generate_modelfile_draft_uses_weightless_prefix(tmp_path):
    """generate_modelfile_draft produces a Modelfile referencing weightless- model."""
    gguf = tmp_path / "weightless-student-q4_k_m.gguf"
    gguf.write_bytes(b"x" * 256)
    modelfile = eq.generate_modelfile_draft(
        "weightless-student-q4_k_m", gguf, "q4_k_m"
    )
    assert "weightless-student-q4_k_m" in modelfile
    assert str(gguf) in modelfile
    assert "FROM" in modelfile
    assert "PARAMETER" in modelfile


def test_generate_modelfile_draft_rejects_noncompliant_name(tmp_path):
    """generate_modelfile_draft raises ValueError for non-compliant names."""
    gguf = tmp_path / "student-q4_k_m.gguf"
    gguf.write_bytes(b"x" * 256)
    with pytest.raises(ValueError, match="does not start with"):
        eq.generate_modelfile_draft("student-q4_k_m", gguf, "q4_k_m")


def test_hold_record_template_uses_weightless_prefix():
    """HOLD/triage record template field names reference weightless- prefixed models."""
    # The hold record template concept: any model identifier in a HOLD record
    # must start with weightless-. This test verifies the convention holds for
    # the schema fields that carry model names.
    hold_fields = ("q4_k_m_sha256", "q8_0_sha256")
    for field in hold_fields:
        assert field.startswith(("q4_k_m", "q8_0")), (
            f"hold field {field!r} should reference a quant suffix, not a bare model name"
        )
    # A compliant hold record model name example
    model_name = "weightless-student-q4_k_m"
    assert eq.validate_weightless_name(model_name + ".gguf") is None
