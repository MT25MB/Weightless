"""Offline tests for the read-only distillation dataset audit."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import audit_distill_dataset as ad

REPO_ROOT = Path(__file__).resolve().parents[1]


def pair(**overrides) -> dict:
    base = {
        "task": "shell_pipeline_v1",
        "prompt": "list logs",
        "chosen": "find . -name '*.log' | head",
        "rejected": "To list the logs, run this:",
        "failure_bucket": "wrapper_leak",
    }
    base.update(overrides)
    return base


def write(path: Path, *rows: dict) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_a_clean_dataset_passes(tmp_path):
    path = write(
        tmp_path / "pairs.jsonl",
        pair(),
        pair(task="cli_helper_v1", prompt="disk usage", failure_bucket="semantic_miss"),
    )

    report = ad.audit(path)

    assert report["ok"] is True
    assert report["rows"] == 2
    assert report["tasks"] == {"shell_pipeline_v1": 1, "cli_helper_v1": 1}
    assert report["failure_buckets"] == {"wrapper_leak": 1, "semantic_miss": 1}


def test_schema_errors_fail(tmp_path):
    path = write(tmp_path / "pairs.jsonl", pair(chosen=""))

    assert ad.main(["--data", str(path)]) == 1
    report = ad.audit(path)
    assert any("chosen must be a non-empty string" in item for item in report["schema_errors"])


def test_unstripped_wrappers_fail(tmp_path):
    think = chr(60) + "think" + chr(62) + "plan" + chr(60) + "/think" + chr(62)
    path = write(
        tmp_path / "pairs.jsonl",
        pair(chosen=think + "find . | head"),
        pair(prompt="other", chosen="`find . | head`"),
    )

    report = ad.audit(path)

    assert report["ok"] is False
    assert len(report["wrapper_leaks"]) == 2


def test_truncation_and_duplicates_are_flagged_but_not_fatal(tmp_path):
    long_answer = " ".join(["word"] * ad.NUM_CTX)
    path = write(
        tmp_path / "pairs.jsonl",
        pair(prompt="same prompt", chosen=long_answer),
        pair(prompt="same prompt"),
    )

    report = ad.audit(path)

    assert report["ok"] is True
    assert len(report["truncation_flags"]) == 1
    assert any("duplicate prompt" in item for item in report["duplicate_flags"])


def test_the_audit_is_read_only(tmp_path):
    path = write(tmp_path / "pairs.jsonl", pair())
    before = path.read_bytes()

    ad.main(["--data", str(path)])

    assert path.read_bytes() == before
