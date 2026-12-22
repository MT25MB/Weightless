"""Hard input contracts for the distillation / ORPO builders.

Encoding contract: all readers use ``utf-8-sig`` (a BOM is stripped, not a
failure). Malformed rows are tagged deterministically and quarantined, never
silently dropped, and path escapes are rejected before any write.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import audit_contamination as ac
from scripts import audit_distill_dataset as ad
from scripts import build_orpo_triplets as bo

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ARG = r"local_outputs\test_contract_quarantine.jsonl"
QUARANTINE = REPO_ROOT / "local_outputs" / "test_contract_quarantine.jsonl"
THINK_CLOSE = chr(60) + "/think" + chr(62)


@pytest.fixture(autouse=True)
def clean_output():
    yield
    QUARANTINE.unlink(missing_ok=True)


def write(path: Path, *lines: str) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


FUZZED_LINES = [
    (
        '\ufeff{"prompt": "bom row", "chosen": "find . | head", "rejected": "x", '
        '"failure_bucket": "wrapper_leak", "task": "shell_pipeline_v1"}'
    ),  # BOM tolerated at file start
    "{not json",  # unparsable -> schema_syntax_error
    "[]",  # not an object -> schema_syntax_error
    '{"prompt": 123}',  # wrong type -> schema_syntax_error
    "",  # blank -> skipped
    (
        '{"prompt": "unclosed", "chosen": "```bash\\nfind .", "rejected": "y", '
        '"failure_bucket": "schema_syntax_error", "task": "shell_pipeline_v1"}'
    ),  # unclosed fence
]


def test_fuzzed_inputs_never_crash_and_tag_deterministically(tmp_path):
    path = write(tmp_path / "fuzz.jsonl", *FUZZED_LINES)

    first = ad.audit(path)
    second = ad.audit(path)

    assert first == second
    # Three lines parse as objects: the BOM row, the wrong-type row, the unclosed row.
    assert first["rows"] == 3
    assert all(isinstance(item, str) for item in first["schema_errors"])
    assert any("not an object" in item for item in first["schema_errors"])
    assert any("prompt must be a non-empty string" in item for item in first["schema_errors"])


def test_wrapper_and_truncated_rows_are_quarantined_not_kept(tmp_path):
    path = write(
        tmp_path / "rows.jsonl",
        json.dumps(
            {"task": "shell_pipeline_v1", "prompt": "a", "rejected": "x",
             "chosen": THINK_CLOSE + "find . | head", "failure_bucket": "wrapper_leak"}
        ),
        json.dumps(
            {"task": "shell_pipeline_v1", "prompt": "b", "rejected": "x",
             "chosen": " ".join(["word"] * bo.NUM_CTX), "failure_bucket": "schema_syntax_error"}
        ),
    )

    result = bo.select(bo.load_pairs([path]))

    assert result["triplets"] == []
    assert result["stats"]["dropped_wrapper_residue"] == 1
    assert result["stats"]["dropped_truncation"] == 1


@pytest.mark.parametrize(
    "target",
    [r"C:\temp\q.jsonl", r"artifacts\benchmarks\q.jsonl", r"docs\data\benchmarks.js"],
)
def test_path_escapes_are_rejected(tmp_path, target):
    path = write(tmp_path / "rows.jsonl", '{"prompt": "x"}')

    assert ac.main(["--inputs", str(path), "--output", target]) == 2


def test_exit_codes_are_deterministic(tmp_path):
    clean = write(tmp_path / "clean.jsonl", '{"prompt": "find logs"}')
    assert ac.main(["--inputs", str(clean), "--output", OUTPUT_ARG]) == 0
    QUARANTINE.unlink(missing_ok=True)

    duplicated = write(
        tmp_path / "dup.jsonl", '{"prompt": "find logs"}', '{"prompt": "find logs"}'
    )
    assert (
        ac.main(
            ["--inputs", str(duplicated), "--output", OUTPUT_ARG, "--max-quarantine-share", "0"]
        )
        == 1
    )
    QUARANTINE.unlink(missing_ok=True)

    malformed = write(tmp_path / "bad.jsonl", "{not json")
    assert ac.main(["--inputs", str(malformed), "--output", OUTPUT_ARG]) == 1
