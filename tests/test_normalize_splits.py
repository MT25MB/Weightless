"""Offline tests for split normalization and cross-split overlap."""

from __future__ import annotations

import json

from scripts import normalize_splits as ns

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def row(prompt: str, response: str, task_id: str = "cli_helper_v1") -> dict:
    return {"task_id": task_id, "prompt": prompt, "response": response, "teacher_model": "t"}


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_rows_are_normalized_and_deduplicated():
    rows = [
        row("Find  Logs", "find . -name '*.log'"),
        row("find logs", "find . -name '*.log'"),
        row("with think", THINK_OPEN + "plan" + THINK_CLOSE + "mkdir -p build"),
        row("empty answer", ""),
        row("only think", THINK_OPEN + "never finished"),
    ]

    kept, stats = ns.normalize_rows(rows)

    assert stats == {"rows": 5, "kept": 2, "dropped_empty": 2, "dropped_duplicate": 1}
    assert kept[0]["prompt"] == "find logs"
    assert kept[1]["response"] == "mkdir -p build"


def test_variant_suffixes_collapse_to_one_key():
    kept, stats = ns.normalize_rows([row("list files [variant 2]", "ls"), row("list files", "ls")])

    assert stats["dropped_duplicate"] == 1
    assert len(kept) == 1


def test_cross_split_overlap_is_reported_per_pair():
    splits = {
        "train.jsonl": [row("shared", "a"), row("train only", "b")],
        "val.jsonl": [row("shared", "c")],
        "eval.jsonl": [row("SHARED", "d")],
    }

    overlaps = ns.cross_split_overlap(splits)

    pairs = {tuple(item["splits"]) for item in overlaps}
    assert pairs == {("eval.jsonl", "train.jsonl"), ("eval.jsonl", "val.jsonl"), ("train.jsonl", "val.jsonl")}
    assert all(item["prompt"] == "shared" for item in overlaps)


def test_output_dir_gets_normalized_copies_not_originals(tmp_path):
    source = write_jsonl(tmp_path / "train.jsonl", [row("A  B", THINK_OPEN + "x" + THINK_CLOSE + "ls")])
    out = tmp_path / "out"

    assert ns.main(["--input-path", str(source), "--output-dir", str(out)]) == 0

    written = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert written[0]["prompt"] == "a b"
    assert written[0]["response"] == "ls"
    original = json.loads(source.read_text(encoding="utf-8").splitlines()[0])
    assert original["prompt"] == "A  B"


def test_fail_on_overlap_sets_the_exit_code(tmp_path, capsys):
    train = write_jsonl(tmp_path / "train.jsonl", [row("same", "a")])
    val = write_jsonl(tmp_path / "val.jsonl", [row("same", "b")])

    args = ["--input-path", str(train), "--input-path", str(val)]
    assert ns.main(args) == 0
    assert ns.main(args + ["--fail-on-overlap"]) == 1

    assert "overlaps" in capsys.readouterr().out


def test_dry_run_writes_nothing_and_never_fails(tmp_path, capsys):
    train = write_jsonl(tmp_path / "train.jsonl", [row("same", "a")])
    val = write_jsonl(tmp_path / "val.jsonl", [row("same", "b")])
    out = tmp_path / "out"

    code = ns.main(
        [
            "--input-path", str(train),
            "--input-path", str(val),
            "--output-dir", str(out),
            "--fail-on-overlap",
            "--dry-run",
        ]
    )

    assert code == 0
    assert not out.exists()
    assert "[dry-run]" in capsys.readouterr().out


def test_line_endings_and_trailing_whitespace_are_canonicalized():
    row = {"task_id": "cli_helper_v1", "prompt": "List  Files\r\n", "response": "ls   \r\n"}

    normalized = ns.normalize_row(row)

    assert normalized["prompt"] == "list files"
    assert normalized["response"] == "ls"
    assert "\r" not in normalized["response"]


def test_main_reports_malformed_jsonl_without_traceback(tmp_path, capsys):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json\n", encoding="utf-8")

    assert ns.main(["--input-path", str(path)]) == 1

    err = capsys.readouterr().err
    assert "bad.jsonl" in err
    assert "Traceback" not in err


def test_main_reports_undecodable_file_without_traceback(tmp_path, capsys):
    path = tmp_path / "bin.jsonl"
    path.write_bytes(b"\x80\x81\n")

    assert ns.main(["--input-path", str(path)]) == 1

    err = capsys.readouterr().err
    assert "bin.jsonl" in err
    assert "Traceback" not in err
