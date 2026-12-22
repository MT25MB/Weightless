"""Deterministic synthetic contamination fixtures for audit_contamination.

The generator writes strictly under the gitignored local_outputs\fixtures\
(the CLI rejects absolute C: paths, and the repo checkout is on C:).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from scripts import audit_contamination as ac

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "local_outputs" / "fixtures"
CORPUS = FIXTURES / "ref_corpus.jsonl"
CANDIDATES = FIXTURES / "candidates.jsonl"
QUARANTINE = FIXTURES / "quarantine.jsonl"


@pytest.fixture(autouse=True)
def clean_fixtures():
    yield
    for path in (CORPUS, CANDIDATES, QUARANTINE):
        path.unlink(missing_ok=True)


def write_fixture(seed: int = 42) -> tuple[Path, Path]:
    """Synthetic reference corpus plus near-duplicate, wrapper-leak and clean rows."""
    rng = random.Random(seed)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    references = [
        {"prompt": "count the config files under /etc", "response": "find /etc -type f | wc -l"},
        {"prompt": "show the nginx processes running now", "response": "ps aux | grep [n]ginx"},
        {"prompt": "disk usage of the home directory", "response": "du -sh /home"},
    ]
    rng.shuffle(references)
    CORPUS.write_text(
        "\n".join(json.dumps(row) for row in references) + "\n", encoding="utf-8"
    )
    candidates = [
        {"prompt": "count the config files under /etc please", "response": "find /etc -type f | wc -l"},
        {"prompt": "format the event", "response": chr(60) + "/think" + chr(62) + "`event=login`"},
        {"prompt": "unrelated weather question", "response": "curl wttr.in"},
    ]
    CANDIDATES.write_text(
        "\n".join(json.dumps(row) for row in candidates) + "\n", encoding="utf-8"
    )
    return CORPUS, CANDIDATES


def read_quarantine() -> list[dict]:
    if not QUARANTINE.is_file():
        return []
    return [
        json.loads(line)
        for line in QUARANTINE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_real_overlap_is_quarantined_while_clean_rows_pass():
    _, candidates = write_fixture()

    code = ac.main(
        [
            "--inputs", str(candidates),
            "--reference-corpus", r"local_outputs\fixtures\ref_corpus.jsonl",
            "--ngram-size", "3",
            "--jaccard-threshold", "0.5",
            "--max-quarantine-share", "1",
            "--output", r"local_outputs\fixtures\quarantine.jsonl",
        ]
    )

    entries = read_quarantine()
    quarantined = {entry["row"]["prompt"] for entry in entries}
    assert code == 0
    assert "count the config files under /etc please" in quarantined
    assert "format the event" in quarantined
    assert "unrelated weather question" not in quarantined
    assert any(entry["match_scope"] == "reference_corpus" for entry in entries)
    assert any(entry["failure_bucket"] == "wrapper_leak" for entry in entries)


def test_the_fixture_is_deterministic():
    first_corpus, _ = write_fixture()
    first = first_corpus.read_text(encoding="utf-8")
    write_fixture()

    assert CORPUS.read_text(encoding="utf-8") == first
