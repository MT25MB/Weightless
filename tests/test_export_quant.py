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

    code = eq.main(["--checkpoint", str(empty), "--out-dir", str(tmp_path / "out")])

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
