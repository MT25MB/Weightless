"""Offline tests for the quant/split verifier."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import verify_quants as vq


def make_root(tmp_path: Path) -> Path:
    for quant in ("q8_0", "q4_k_m"):
        directory = tmp_path / "artifacts" / "student-multi-v6" / quant
        directory.mkdir(parents=True)
        (directory / f"student-multi-v6.{quant}.gguf").write_bytes(b"GGUF")
        (directory / "student-multi-v6.f16.gguf").write_bytes(b"GGUF")
    return tmp_path


def write_split(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return path


def row(prompt: str, response: str) -> dict:
    return {"prompt": prompt, "response": response}


def test_verify_reports_artifacts_and_clean_splits(tmp_path):
    root = make_root(tmp_path)
    splits = {
        "train": write_split(tmp_path / "train.jsonl", [row("a", "find .")]),
        "val": write_split(tmp_path / "val.jsonl", [row("b", "wc -l x")]),
    }

    payload = vq.verify(root, splits)

    assert payload["ok"] is True
    assert payload["missing"] == []
    assert len(payload["artifacts"]) == 6
    assert payload["overlap"]["train & val"] == {"prompt": 0, "target": 0}


def test_missing_artifact_fails(tmp_path):
    root = make_root(tmp_path)
    (root / "artifacts" / "student-multi-v6" / "q8_0" / "student-multi-v6.q8_0.gguf").unlink()

    payload = vq.verify(root, {})

    assert payload["ok"] is False
    assert "cli_helper:Q8_0" in payload["missing"]


def test_non_object_rows_are_ignored_in_split_verification():
    splits = {
        "train": [{"prompt": "p", "response": "find ."}, 42, [1, 2]],
        "val": [{"prompt": "q", "response": "ls"}],
    }

    report = vq.verify_splits(splits)

    assert report["train & val"] == {"prompt": 0, "target": 0}


def test_prompt_and_target_leakage_are_detected(tmp_path):
    root = make_root(tmp_path)
    splits = {
        "train": write_split(
            tmp_path / "train.jsonl", [row("same prompt", "find .")]
        ),
        "val": write_split(
            tmp_path / "val.jsonl", [row("SAME  PROMPT", "wc -l x")]
        ),
        "eval": write_split(
            tmp_path / "eval.jsonl", [row("other", "find .")]
        ),
    }

    payload = vq.verify(root, splits)

    assert payload["ok"] is False
    assert payload["overlap"]["train & val"]["prompt"] == 1
    assert payload["overlap"]["train & eval"]["target"] == 1


def test_manifest_records_sha256(tmp_path):
    root = make_root(tmp_path)

    payload = vq.verify(root, {}, write_manifest=True)
    path = vq.write_manifest(root, payload)

    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert len(manifest["artifacts"]) == 6
    assert all(len(item["sha256"]) == 64 for item in manifest["artifacts"].values())


def test_main_exit_codes(tmp_path, capsys):
    root = make_root(tmp_path)
    train = write_split(tmp_path / "train.jsonl", [row("a", "find .")])
    val = write_split(tmp_path / "val.jsonl", [row("b", "wc -l x")])
    args = [
        "--root", str(root),
        "--train", str(train),
        "--val", str(val),
        "--eval", str(tmp_path / "missing.jsonl"),
    ]

    assert vq.main(args) == 0

    write_split(val, [row("a", "wc -l x")])
    assert vq.main(args) == 1
    capsys.readouterr()


def test_dry_run_writes_no_manifest(tmp_path, capsys):
    root = make_root(tmp_path)

    assert vq.main(["--root", str(root), "--dry-run"]) == 0

    assert not (root / "release").exists()
    assert "no manifest written" in capsys.readouterr().out


def test_mock_is_offline_and_labelled(capsys):
    assert vq.main(["--mock"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert len(payload["artifacts"]) == 6
