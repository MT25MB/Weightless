"""Offline tests for the runtime smoke check."""

from __future__ import annotations

from scripts import smoke_check as sc


def test_smoke_checks_all_pass():
    checks = sc.run_smoke()

    assert len(checks) == 10
    assert all(check["ok"] for check in checks), [
        check for check in checks if not check["ok"]
    ]


def test_artifact_inventory_records_quants(tmp_path):
    (tmp_path / "student.f16.gguf").write_bytes(b"x")
    (tmp_path / "student.q4_k_m.gguf").write_bytes(b"x" * 20)
    (tmp_path / "student.q8_0.gguf").write_bytes(b"x" * 10)

    inventory = sc.artifact_inventory(tmp_path)

    assert [item["quant"] for item in inventory] == ["q4_k_m", "q8_0"]
    assert [item["bytes"] for item in inventory] == [20, 10]


def test_artifact_inventory_handles_missing_directory(tmp_path):
    assert sc.artifact_inventory(tmp_path / "missing") == []


def test_main_reports_and_exits_zero(capsys):
    assert sc.main([]) == 0

    printed = capsys.readouterr().out
    assert "10 passed, 0 failed" in printed
    assert "PASS  cli_helper: good output accepted" in printed


def test_main_reports_artifacts(tmp_path, capsys):
    (tmp_path / "model.q4_k_m.gguf").write_bytes(b"x")

    assert sc.main(["--artifacts", str(tmp_path)]) == 0

    printed = capsys.readouterr().out
    assert "artifacts under" in printed
    assert "q4_k_m" in printed
