"""Offline tests for the contamination audit and its quarantine output."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from scripts import audit_contamination as ac

REPO_ROOT = Path(__file__).resolve().parents[1]
QUARANTINE = REPO_ROOT / "local_outputs" / "test_quarantine.jsonl"
REFERENCE = REPO_ROOT / "local_outputs" / "test_reference.jsonl"
# The guard rejects absolute C: paths; the CLI is given the repo-relative form.
# Use forward slashes so these resolve on both Windows and POSIX runners.
OUTPUT_ARG = (Path("local_outputs") / "test_quarantine.jsonl").as_posix()
REFERENCE_ARG = (Path("local_outputs") / "test_reference.jsonl").as_posix()


@pytest.fixture(autouse=True)
def clean_quarantine():
    yield
    QUARANTINE.unlink(missing_ok=True)
    REFERENCE.unlink(missing_ok=True)


def write_jsonl(tmp_path: Path, name: str, rows: list[dict]) -> Path:
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def quarantine_entries() -> list[dict]:
    if not QUARANTINE.is_file():
        return []
    return [json.loads(line) for line in QUARANTINE.read_text(encoding="utf-8").splitlines()]


def run(tmp_path: Path, rows: list[dict], *extra: str, reference: list[dict] | None = None) -> int:
    path = write_jsonl(tmp_path, "rows.jsonl", rows)
    arguments = ["--inputs", str(path), "--output", OUTPUT_ARG, *extra]
    if reference is not None:
        REFERENCE.write_text(
            "\n".join(json.dumps(row) for row in reference) + "\n", encoding="utf-8"
        )
        arguments += ["--reference-corpus", REFERENCE_ARG]
    return ac.main(arguments)


def test_exact_duplicates_are_quarantined(tmp_path):
    rows = [{"prompt": "find logs"}, {"prompt": "  FIND   logs "}]

    assert run(tmp_path, rows, "--max-quarantine-share", "1") == 0
    entries = quarantine_entries()

    assert len(entries) == 1
    assert entries[0]["reason"] == "exact_duplicate"
    assert entries[0]["failure_bucket"] == "schema_syntax_error"
    assert entries[0]["similarity"] == 1.0


def test_near_duplicates_are_quarantined(tmp_path):
    rows = [
        {"prompt": "find all log files modified today under var log and sort by size descending"},
        {"prompt": "find all log files modified today under var log and sort by size ascending"},
    ]

    assert run(tmp_path, rows, "--ngram-size", "4", "--jaccard-threshold", "0.5", "--max-quarantine-share", "1") == 0
    entries = quarantine_entries()

    assert len(entries) == 1
    assert entries[0]["reason"] == "near_duplicate"
    assert entries[0]["failure_bucket"] == "semantic_miss"
    assert entries[0]["similarity"] >= 0.5


def test_reference_overlap_is_flagged(tmp_path):
    rows = [{"prompt": "count config files under etc"}]
    reference = [{"prompt": "count config files under etc"}]

    assert run(tmp_path, rows, "--ngram-size", "3", "--max-quarantine-share", "1", reference=reference) == 0
    entries = quarantine_entries()

    assert len(entries) == 1
    assert entries[0]["reason"] == "reference_overlap"
    assert entries[0]["failure_bucket"] == "policy_violation"
    assert entries[0]["matched_id"] == "reference:0"
    assert entries[0]["matched_ref_id"] == "reference:0"
    assert entries[0]["match_scope"] == "reference_corpus"
    assert entries[0]["overlap_type"] == "exact"


def test_structural_assertion_overlap_is_flagged(tmp_path):
    rows = [{"response": "def add(a, b):\n    assert add(1, 2) == 3\n    return a + b"}]
    reference = [{"response": "assert add(1, 2) == 3"}]

    assert run(tmp_path, rows, "--ngram-size", "3", "--max-quarantine-share", "1", reference=reference) == 0
    entries = quarantine_entries()

    assert len(entries) == 1
    assert entries[0]["overlap_type"] == "structural_assertion"
    assert entries[0]["match_scope"] == "reference_corpus"
    assert entries[0]["matched_ref_id"] == "reference:0"


@pytest.mark.parametrize(
    "reference_path",
    [r"C:\temp\ref.jsonl", r"artifacts\benchmarks\ref.jsonl", r"docs\data\benchmarks.js"],
)
def test_forbidden_reference_paths_are_rejected(tmp_path, reference_path):
    path = write_jsonl(tmp_path, "rows.jsonl", [{"prompt": "x"}])

    assert (
        ac.main(
            ["--inputs", str(path), "--output", OUTPUT_ARG,
             "--reference-corpus", reference_path]
        )
        == 2
    )


def test_a_missing_reference_corpus_fails(tmp_path):
    path = write_jsonl(tmp_path, "rows.jsonl", [{"prompt": "x"}])

    assert (
        ac.main(
            ["--inputs", str(path), "--output", OUTPUT_ARG,
             "--reference-corpus", (Path("local_outputs") / "missing_reference.jsonl").as_posix()]
        )
        == 1
    )


def test_a_malformed_reference_corpus_fails(tmp_path):
    path = write_jsonl(tmp_path, "rows.jsonl", [{"prompt": "x"}])
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE.write_text("{not json", encoding="utf-8")

    assert (
        ac.main(["--inputs", str(path), "--output", OUTPUT_ARG, "--reference-corpus", REFERENCE_ARG])
        == 1
    )


def test_a_reference_without_text_fails(tmp_path):
    path = write_jsonl(tmp_path, "rows.jsonl", [{"prompt": "x"}])
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE.write_text(json.dumps({"note": "no text"}) + "\n", encoding="utf-8")

    assert (
        ac.main(
            ["--inputs", str(path), "--output", OUTPUT_ARG,
             "--reference-corpus", REFERENCE_ARG]
        )
        == 1
    )


def test_a_reference_ceiling_breach_exits_non_zero(tmp_path):
    rows = [
        {"prompt": "count config files under etc"},
        {"prompt": "unrelated thing entirely"},
    ]
    reference = [{"prompt": "count config files under etc"}]

    assert (
        run(tmp_path, rows, "--ngram-size", "3", "--max-quarantine-share", "0", reference=reference)
        == 1
    )


def test_wrapper_residue_is_quarantined(tmp_path):
    rows = [{"prompt": "`find . -name '*.log'`"}]

    assert run(tmp_path, rows, "--max-quarantine-share", "1") == 0
    entries = quarantine_entries()

    assert len(entries) == 1
    assert entries[0]["failure_bucket"] == "wrapper_leak"


def test_a_ceiling_breach_exits_non_zero(tmp_path):
    rows = [{"prompt": "find logs"}, {"prompt": "find logs"}]

    assert run(tmp_path, rows, "--max-quarantine-share", "0") == 1


@pytest.mark.parametrize(
    "output",
    [r"C:\temp\q.jsonl", r"artifacts\benchmarks\q.jsonl", r"docs\data\benchmarks.js"],
)
def test_path_escapes_are_rejected(tmp_path, output):
    path = write_jsonl(tmp_path, "rows.jsonl", [{"prompt": "x"}])

    assert ac.main(["--inputs", str(path), "--output", output]) == 2


def test_the_quarantine_path_is_gitignored():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    import subprocess

    completed = subprocess.run(
        ["git", "check-ignore", "-q", "local_outputs/quarantine.jsonl"],
        cwd=REPO_ROOT,
        check=False,
    )

    assert completed.returncode == 0


def test_no_weight_files_are_tracked():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    import re
    import subprocess

    listed = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    ).stdout

    assert [line for line in listed.splitlines() if re.search(r"\.(gguf|safetensors|bin|pt)$", line)] == []


def test_the_ledger_is_not_mutated(tmp_path):
    watched = [
        REPO_ROOT / "docs" / "data" / "benchmarks.json",
        REPO_ROOT / "docs" / "data" / "benchmarks.js",
    ]
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in watched]

    run(tmp_path, [{"prompt": "find logs"}, {"prompt": "find logs"}], "--max-quarantine-share", "1")

    after = [hashlib.sha256(path.read_bytes()).hexdigest() for path in watched]
    assert after == before
