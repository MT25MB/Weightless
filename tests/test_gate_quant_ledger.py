"""Offline tests for the deep-diff quant ledger gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_quant_ledger as gql


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in ("q8_0", "q4_k_m"):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def test_identical_documents_have_no_diff():
    document = {"a": 1, "b": [1, 2], "c": {"d": "x"}}

    assert gql.deep_diff(document, json.loads(json.dumps(document))) == []


def test_changed_added_and_removed_values():
    diffs = gql.deep_diff({"a": 1, "b": 2}, {"a": 2, "c": 3})

    by_path = {diff["path"]: diff["kind"] for diff in diffs}
    assert by_path == {
        "$.a": "changed",
        "$.b": "removed",
        "$.c": "added",
    }


def test_type_changes_are_distinct_from_value_changes():
    assert gql.deep_diff({"v": True}, {"v": 1})[0]["kind"] == "type_changed"
    assert gql.deep_diff({"v": {"x": 1}}, {"v": [1]})[0]["kind"] == "type_changed"


def test_list_length_and_item_changes():
    diffs = gql.deep_diff([1, 2, 3], [1, 9])

    assert {"path": "$", "kind": "length_changed", "before": 3, "after": 2} in diffs
    assert any(diff["path"] == "$[1]" and diff["kind"] == "changed" for diff in diffs)


def test_gate_flip_is_evidence_loss():
    diff = {"path": "$.gates.cli_helper.ok", "kind": "changed", "before": True, "after": False}

    result = gql.classify_diffs([diff])

    assert result["ok"] is False
    assert result["problems"] == ["$.gates.cli_helper.ok: gate flipped to failing"]


def test_verified_artifact_disappearing_is_evidence_loss():
    diff = {"path": "$.artifacts.cli_helper:Q8_0.status", "kind": "changed", "before": "verified", "after": "missing"}

    result = gql.classify_diffs([diff])

    assert result["problems"] == ["$.artifacts.cli_helper:Q8_0.status: artifact evidence changed"]


def test_removed_verified_artifact_is_evidence_loss():
    diff = {"path": "$.artifacts.cli_helper:Q8_0", "kind": "removed", "before": {"status": "verified", "bytes": 1}}

    assert gql.classify_diffs([diff])["ok"] is False


def test_new_artifact_rows_are_informational():
    diff = {"path": "$.artifacts.regex_builder:Q4_K_M", "kind": "added", "after": "..."}

    result = gql.classify_diffs([diff])

    assert result["ok"] is True
    assert result["informational"] == ["$.artifacts.regex_builder:Q4_K_M: added"]


def test_shrinking_measured_benchmarks_is_evidence_loss():
    diff = {"path": "$.benchmarks.measured", "kind": "length_changed", "before": 2, "after": 1}

    result = gql.classify_diffs([diff])

    assert result["problems"] == ["$.benchmarks.measured: measured benchmark evidence length_changed"]


def test_real_run_writes_and_then_self_diffs_clean(tmp_path, capsys):
    model_dir = make_model_dir(tmp_path / "models")
    output = tmp_path / "out"
    args = [
        "--model-dir", str(model_dir), "--benchmarks-dir", str(tmp_path / "none"),
        "--quants", "Q8_0", "--tasks", "cli_helper", "--output-dir", str(output),
    ]

    assert gql.main(args) == 0
    assert (output / gql.LEDGER_NAME).is_file()

    assert gql.main(args) == 0
    out = capsys.readouterr().out
    assert "deep diff: 0 difference(s) {}" in out


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gql.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_mock_run_is_ok(tmp_path):
    assert gql.main(["--mock", "--output-dir", str(tmp_path)]) == 0
    payload = json.loads((tmp_path / gql.LEDGER_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gql.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gql.main(["--mock", "--tasks", "nope"])
