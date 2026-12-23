"""Offline tests for artifact packaging and quantization planning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import export_quant as eq


def test_export_prepares_quantization_without_executing(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.bin").write_bytes(b"x" * 2048)
    out_dir = tmp_path / "artifacts"

    manifest = eq.export_artifact(checkpoint, out_dir, "q4_k_m")

    assert manifest["quantization_status"] == "prepared"
    assert manifest["source_bytes"] == 2048
    assert manifest["artifact_bytes"] == 2048
    assert (out_dir / "model.bin").is_file()
    plan = json.loads((out_dir / "quantize_plan.json").read_text(encoding="utf-8"))
    assert plan["command"][0] == "llama-quantize"
    assert "Q4_K_M" in plan["command"]
    assert json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")) == manifest


def test_quant_type_none_skips_plan(tmp_path):
    checkpoint = tmp_path / "model.gguf"
    checkpoint.write_bytes(b"x")
    out_dir = tmp_path / "out"
    manifest = eq.export_artifact(checkpoint, out_dir, "none")
    assert manifest["quantization_status"] == "not_applied"
    assert not (out_dir / "quantize_plan.json").exists()


def test_execute_calls_quantization_tool(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.gguf"
    checkpoint.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(eq.subprocess, "run", lambda command, check: calls.append(command))
    manifest = eq.export_artifact(tmp_path, tmp_path / "out", "q4_k_s", execute=True)
    assert manifest["quantization_status"] == "executed"
    assert calls and calls[0][-1] == "Q4_K_S"


def test_unsupported_quant_type_raises(tmp_path):
    checkpoint = tmp_path / "model.gguf"
    checkpoint.write_bytes(b"x")
    with pytest.raises(eq.ExportError, match="unsupported quant type"):
        eq.export_artifact(checkpoint, tmp_path / "out", "q9")


def test_dry_run_writes_nothing(tmp_path, capsys):
    checkpoint = tmp_path / "model.gguf"
    checkpoint.write_bytes(b"x" * 1024)
    out_dir = tmp_path / "out"
    code = eq.main(
        ["--checkpoint", str(checkpoint), "--out-dir", str(out_dir),
         "--quant-type", "int8", "--dry-run"]
    )
    printed = capsys.readouterr().out
    assert code == 0
    assert "no files written" in printed
    assert not out_dir.exists()

def test_main_reports_export_error_cleanly(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()

    code = eq.main(
        ["--checkpoint", str(empty), "--out-dir", str(tmp_path / "out"), "--allow-c-drive"]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "checkpoint has no files" in captured.err
    assert "Traceback" not in captured.err

def test_merged_export_falls_back_to_packaged_file(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    def fake_merge(checkpoint, base, merged):
        merged.mkdir(parents=True, exist_ok=True)
        (merged / "tokenizer.json").write_text("{}", encoding="utf-8")
        return merged

    monkeypatch.setattr(eq, "merge_adapter", fake_merge)

    manifest = eq.export_artifact(
        adapter, tmp_path / "out", "none", base_model="base", merge=True
    )

    assert Path(manifest["artifact"]).is_file()
    assert manifest["artifact"].endswith("tokenizer.json")


def make_hf_checkpoint(root: Path) -> Path:
    checkpoint = root / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"x" * 2048)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    return checkpoint


def make_adapter(root: Path) -> Path:
    adapter = root / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"x" * 128)
    return adapter


def parse_dry_run(output: str) -> dict:
    return json.loads(output[output.index("{"):])


def test_dry_run_previews_gguf_plan_without_tools(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, None)
    )
    checkpoint = make_hf_checkpoint(tmp_path)
    out_dir = tmp_path / "out"

    code = eq.main(
        ["--checkpoint", str(checkpoint), "--out-dir", str(out_dir),
         "--quant-type", "q4_k_m", "--dry-run"]
    )

    assert code == 0
    preview = parse_dry_run(capsys.readouterr().out)
    assert preview["export_status"] == "dry_run"
    assert preview["dry_run"] is True
    assert preview["would_write"] is False
    assert preview["llama_cpp_tools"] == {"converter": None, "quantizer": None}
    assert preview["export_format"] == "safetensors_fallback"
    assert preview["preparation_commands"][0][1] == "convert_hf_to_gguf.py"
    assert preview["quantization_command"][0] == "llama-quantize"
    assert preview["quantization_command"][-1] == "Q4_K_M"
    assert preview["source_model"]["kind"] == "hf_checkpoint"
    assert preview["source_model"]["file_count"] == 2
    assert not out_dir.exists()


def test_dry_run_reports_installed_llama_cpp_tools(tmp_path, monkeypatch, capsys):
    converter = tmp_path / "convert_hf_to_gguf.py"
    converter.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        eq,
        "find_llama_cpp_tools",
        lambda llama_cpp_dir=None: (converter, "llama-quantize"),
    )
    checkpoint = make_hf_checkpoint(tmp_path)

    code = eq.main(
        ["--checkpoint", str(checkpoint), "--out-dir", str(tmp_path / "out"),
         "--quant-type", "q8_0", "--dry-run"]
    )

    assert code == 0
    preview = parse_dry_run(capsys.readouterr().out)
    assert preview["export_format"] == "gguf"
    assert preview["llama_cpp_tools"]["converter"] == str(converter)
    assert preview["llama_cpp_tools"]["quantizer"] == "llama-quantize"
    assert preview["quant_profile"] == "Q8_0"


def test_dry_run_adapter_without_base_model_notes_requirement(tmp_path, capsys):
    adapter = make_adapter(tmp_path)
    out_dir = tmp_path / "out"

    code = eq.main(
        ["--checkpoint", str(adapter), "--out-dir", str(out_dir),
         "--quant-type", "q4_k_m", "--dry-run"]
    )

    assert code == 0
    preview = parse_dry_run(capsys.readouterr().out)
    assert preview["source_model"]["kind"] == "adapter"
    assert any("base-model" in note for note in preview["notes"])
    assert not out_dir.exists()


def test_missing_llama_cpp_tools_fall_back_to_safetensors(tmp_path, monkeypatch):
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, None)
    )
    checkpoint = make_hf_checkpoint(tmp_path)

    manifest = eq.export_artifact(checkpoint, tmp_path / "out", "q4_k_m")

    assert manifest["export_format"] == "safetensors_fallback"
    assert manifest["llama_cpp_tools"] == {"converter": None, "quantizer": None}
    assert manifest["quantization_status"] == "prepared"
    assert manifest["preparation_commands"][0][1] == "convert_hf_to_gguf.py"
    assert manifest["quantization_command"][-1] == "Q4_K_M"
    assert manifest["quant_profile"] == "Q4_K_M"
    assert manifest["output_file_size"] is None


def test_executed_export_records_output_file_size(tmp_path, monkeypatch):
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, "llama-quantize")
    )
    checkpoint = tmp_path / "student.gguf"
    checkpoint.write_bytes(b"x" * 256)
    out_dir = tmp_path / "out"
    calls = []

    def fake_run(command, check):
        calls.append(command)
        if command[0] == "llama-quantize":
            Path(command[2]).write_bytes(b"q" * 512)

    monkeypatch.setattr(eq.subprocess, "run", fake_run)

    manifest = eq.export_artifact(checkpoint, out_dir, "q4_k_m", execute=True)

    assert manifest["export_status"] == "executed"
    assert manifest["output_file_size"] == 512
    assert manifest["output_file_size_human"] == "512 B"
    assert manifest["source_model"]["kind"] == "gguf"
    assert manifest["quant_profile"] == "Q4_K_M"
    assert calls[-1][-1] == "Q4_K_M"
    on_disk = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["output_file_size"] == 512


def test_iq_profiles_are_configured(tmp_path, monkeypatch):
    assert {"q8_0", "iq4_xs", "iq2_m"} <= set(eq.QUANT_COMMANDS)
    assert eq.QUANT_PROFILE_NAMES["q8_0"] == "Q8_0"
    assert eq.QUANT_PROFILE_NAMES["iq4_xs"] == "IQ4_XS"
    assert eq.QUANT_PROFILE_NAMES["iq2_m"] == "IQ2_M"
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, "llama-quantize")
    )
    checkpoint = tmp_path / "student.gguf"
    checkpoint.write_bytes(b"x")

    manifest = eq.export_artifact(checkpoint, tmp_path / "out", "iq4_xs")

    assert manifest["quantization_command"][-1] == "IQ4_XS"
    assert any("imatrix" in note for note in manifest["notes"])


def test_q8_profile_is_recorded_in_the_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, "llama-quantize")
    )
    checkpoint = tmp_path / "student.gguf"
    checkpoint.write_bytes(b"x")

    manifest = eq.export_artifact(checkpoint, tmp_path / "out", "q8_0")

    assert manifest["schema_version"] == eq.SCHEMA_VERSION
    assert manifest["quant_profile"] == "Q8_0"
    assert manifest["quantization_command"] == [
        "llama-quantize",
        str(tmp_path / "out" / "student.gguf"),
        str(tmp_path / "out" / "weightless-student-q8_0.gguf"),
        "Q8_0",
    ]
    assert manifest["export_status"] == "prepared"


def test_export_variants_writes_combined_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, "llama-quantize")
    )
    checkpoint = tmp_path / "student.gguf"
    checkpoint.write_bytes(b"x")

    payload = eq.export_variants(checkpoint, tmp_path / "out", ["q4_k_m", "q8_0"])

    assert payload["schema_version"] == eq.SCHEMA_VERSION
    assert [variant["quant_type"] for variant in payload["variants"]] == [
        "q4_k_m",
        "q8_0",
    ]
    for variant in payload["variants"]:
        manifest = json.loads(
            (Path(variant["out_dir"]) / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["quant_type"] == variant["quant_type"]
        assert manifest["quant_profile"] == eq.QUANT_PROFILE_NAMES[variant["quant_type"]]
        assert variant["manifest"] == str(Path(variant["out_dir"]) / "manifest.json")
    combined = json.loads(
        (tmp_path / "out" / "variants.json").read_text(encoding="utf-8")
    )
    assert combined == payload


def test_export_variants_rejects_an_unknown_profile(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.bin").write_bytes(b"x")

    with pytest.raises(eq.ExportError, match="unsupported quant type"):
        eq.export_variants(checkpoint, tmp_path / "out", ["q2_k"])


def test_export_variants_rejects_duplicate_profiles(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.bin").write_bytes(b"x")

    with pytest.raises(eq.ExportError, match="duplicate"):
        eq.export_variants(checkpoint, tmp_path / "out", ["q4_k_m", "q4_k_m"])


def test_export_variants_requires_at_least_one_profile(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.bin").write_bytes(b"x")

    with pytest.raises(eq.ExportError, match="no quantization variants"):
        eq.export_variants(checkpoint, tmp_path / "out", [])


def test_main_variants_dry_run_writes_nothing(tmp_path, capsys):
    checkpoint = tmp_path / "student.gguf"
    checkpoint.write_bytes(b"x")
    out = tmp_path / "out"

    code = eq.main(
        ["--checkpoint", str(checkpoint), "--out-dir", str(out),
         "--variants", "q4_k_m", "q8_0", "--dry-run"]
    )

    assert code == 0
    assert not out.exists()
    printed = capsys.readouterr().out
    assert "variant: q4_k_m" in printed
    assert "variant: q8_0" in printed


def test_main_variants_writes_manifests(tmp_path, monkeypatch):
    monkeypatch.setattr(
        eq, "find_llama_cpp_tools", lambda llama_cpp_dir=None: (None, "llama-quantize")
    )
    checkpoint = tmp_path / "student.gguf"
    checkpoint.write_bytes(b"x")
    out = tmp_path / "out"

    code = eq.main(
        ["--checkpoint", str(checkpoint), "--out-dir", str(out), "--variants", "q8_0", "--allow-c-drive"]
    )

    assert code == 0
    assert (out / "q8_0" / "manifest.json").is_file()
    payload = json.loads((out / "variants.json").read_text(encoding="utf-8"))
    assert payload["variants"][0]["quant_profile"] == "Q8_0"


def test_base_model_gguf_conversion_uses_merged_model(tmp_path, monkeypatch):
    converter = tmp_path / "convert_hf_to_gguf.py"
    converter.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        eq,
        "find_llama_cpp_tools",
        lambda llama_cpp_dir=None: (converter, "llama-quantize"),
    )
    adapter = make_adapter(tmp_path)

    def fake_merge(checkpoint, base, merged):
        merged.mkdir(parents=True, exist_ok=True)
        (merged / "model.safetensors").write_bytes(b"m" * 64)
        (merged / "tokenizer.json").write_text("{}", encoding="utf-8")
        return merged

    monkeypatch.setattr(eq, "merge_adapter", fake_merge)

    manifest = eq.export_artifact(
        adapter, tmp_path / "out", "gguf", base_model="tiny-base", merge=True
    )

    assert manifest["adapter_merged"] is True
    assert manifest["source_model"]["kind"] == "merged_adapter"
    assert manifest["export_format"] == "gguf"
    preparation = manifest["preparation_commands"][0]
    assert str(tmp_path / "out" / "merged") in preparation
    assert manifest["quantized_artifact"].endswith("weightless-adapter-f16.gguf")
    assert manifest["quantization_status"] == "prepared"


def test_adapter_gguf_export_requires_base_model(tmp_path):
    adapter = make_adapter(tmp_path)

    with pytest.raises(eq.ExportError, match="need --base-model"):
        eq.export_artifact(adapter, tmp_path / "out", "q4_k_m", execute=True)


def test_adapter_gguf_plan_keeps_warning_note(tmp_path):
    adapter = make_adapter(tmp_path)

    manifest = eq.export_artifact(adapter, tmp_path / "out", "q4_k_m")

    assert manifest["quantization_status"] == "prepared"
    assert any("base-model" in note for note in manifest["notes"])


def test_dry_run_on_an_empty_checkpoint_reports_an_error(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()

    code = eq.main(
        ["--checkpoint", str(empty), "--out-dir", str(tmp_path / "out"), "--dry-run"]
    )

    assert code == 1
    assert "checkpoint has no files" in capsys.readouterr().err


def test_artifact_bytes_totals_every_exported_file(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "adapter_model.safetensors").write_bytes(b"w" * 1024)
    expected = sum(path.stat().st_size for path in checkpoint.iterdir())

    manifest = eq.export_artifact(checkpoint, tmp_path / "out", "q4_k_m")

    assert manifest["artifact_bytes"] == expected
    assert manifest["artifact_bytes"] > (checkpoint / "adapter_config.json").stat().st_size


def test_a_c_out_dir_fails_a_real_export(tmp_path, capsys):
    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"x")

    with pytest.raises(SystemExit) as exc:
        eq.main(["--checkpoint", str(checkpoint), "--out-dir", r"C:\temp\out"])

    assert exc.value.code == 2
    assert "routed to C:" in capsys.readouterr().err


def test_a_c_out_dir_is_labelled_in_dry_run(tmp_path, capsys):
    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"x")

    code = eq.main(
        ["--checkpoint", str(checkpoint), "--out-dir", r"C:\temp\out", "--dry-run"]
    )

    assert code == 0
    assert "dry-run: C:" in capsys.readouterr().err
