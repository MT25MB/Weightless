"""Offline tests for corpus deduplication and formatting quality."""

from __future__ import annotations

import json

from scripts import dedup_corpus as dc
from weightless.task_schema import load_task_config

CONFIG = load_task_config()


def make_row(prompt: str, response: str = "find . -type f") -> dict:
    return {
        "task_id": CONFIG.task_id,
        "teacher_model": "t",
        "prompt": prompt,
        "response": response,
    }


def test_exact_and_normalized_duplicates_are_removed():
    rows = [
        make_row("List files"),
        make_row("list   FILES"),
        make_row("Count lines", "wc -l app.log"),
    ]

    result = dc.dedup_rows(rows, CONFIG)

    assert len(result["kept"]) == 2
    assert result["duplicates"] == {"duplicate_prompt": 1}


def test_duplicate_targets_are_removed():
    rows = [make_row("one", "find . -type f"), make_row("two", "find  .  -type f")]

    result = dc.dedup_rows(rows, CONFIG)

    assert len(result["kept"]) == 1
    assert result["duplicates"] == {"duplicate_target": 1}


def test_think_blocks_are_stripped_before_comparison():
    open_tag, close_tag = chr(60) + "think" + chr(62), chr(60) + "/think" + chr(62)
    rows = [
        make_row("List files"),
        make_row("List files", open_tag + "reasoning" + close_tag + "find . -type f"),
    ]

    result = dc.dedup_rows(rows, CONFIG)

    assert len(result["kept"]) == 1
    assert result["duplicates"] == {"duplicate_prompt": 1}


def test_rows_overlapping_val_or_eval_are_quarantined():
    protected = {
        CONFIG.task_id: {
            "prompt": {dc.clean("shared prompt")},
            "target": {dc.clean("wc -l app.log")},
        }
    }
    rows = [
        make_row("shared prompt"),
        make_row("unique prompt", "wc -l app.log"),
        make_row("fresh prompt"),
    ]

    result = dc.dedup_rows(rows, CONFIG, protected)

    assert [row["prompt"] for row in result["kept"]] == ["fresh prompt"]
    assert all(row["quarantine_reason"] == "split_overlap" for row in result["quarantined"])
    assert len(result["quarantined"]) == 2


def test_formatting_quality_rewards_clean_examples():
    good = dc.formatting_quality(make_row("list files"), CONFIG)
    bad = dc.formatting_quality(
        make_row("list files", "```bash\nTo list files, you can run:\nfind .\n```"), CONFIG
    )

    assert good["score"] == 1.0
    assert good["components"]["verifier"] == 0.5
    assert bad["score"] < good["score"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    source = tmp_path / "in"
    source.mkdir()
    (source / "cli_helper.jsonl").write_text(
        json.dumps(make_row("list files")) + "\n", encoding="utf-8"
    )
    out = tmp_path / "out"

    code = dc.main(
        [
            "--tasks", "cli_helper",
            "--input-dir", str(source),
            "--output-dir", str(out),
            "--val", str(tmp_path / "missing.jsonl"),
            "--eval", str(tmp_path / "missing.jsonl"),
            "--dry-run",
        ]
    )

    assert code == 0
    assert not out.exists()
    assert "no files written" in capsys.readouterr().out


def test_main_writes_deduped_and_quarantined_files(tmp_path):
    source = tmp_path / "in"
    source.mkdir()
    rows = [
        make_row("list files"),
        make_row("list files"),
        make_row("other", "wc -l app.log"),
    ]
    (source / "cli_helper.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    protected = tmp_path / "val.jsonl"
    protected.write_text(
        json.dumps(make_row("other", "du -sh .")) + "\n", encoding="utf-8"
    )
    out = tmp_path / "out"

    assert (
        dc.main(
            [
                "--tasks", "cli_helper",
                "--input-dir", str(source),
                "--output-dir", str(out),
                "--val", str(protected),
                "--eval", str(tmp_path / "missing.jsonl"),
            ]
        )
        == 0
    )

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["cli_helper"]["input"] == 3
    assert summary["cli_helper"]["kept"] == 1
    assert summary["cli_helper"]["quarantined"] == 1
    assert (out / "cli_helper.quarantined.jsonl").is_file()


def test_non_object_rows_are_skipped_in_protected_sets(tmp_path):
    path = tmp_path / "val.jsonl"
    path.write_text(
        '{"prompt": "p", "response": "find .", "task_id": "cli_helper_v1"}\n'
        "42\n[1, 2]\n",
        encoding="utf-8",
    )

    protected = dc.protected_sets([path])

    assert protected["cli_helper_v1"]["prompt"]
    assert protected["cli_helper_v1"]["target"]
