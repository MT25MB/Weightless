"""Frontier benchmark fixtures stay isolated from the narrow-task fixtures.

Every frontier JSONL prompt is compared with the golden and held-out prompts
through the repository's own normalization: exact overlap must be zero and the
nearest similarity must stay below the near-duplicate threshold. Read-only and
fully offline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.filter_data import normalize_prompt, split_overlap

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTIER_DIR = REPO_ROOT / "tests" / "fixtures" / "frontier"
NARROW_KINDS = ("golden", "heldout")
NEAR_DUPLICATE_THRESHOLD = 0.9


def load_prompts(path: Path) -> list[str]:
    """Every prompt string in one fixture JSONL."""
    prompts = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict) and isinstance(row.get("prompt"), str):
            prompts.append(row["prompt"])
    return prompts


def frontier_files() -> list[Path]:
    return sorted(FRONTIER_DIR.glob("*.jsonl"))


def test_frontier_fixtures_exist():
    assert frontier_files(), "no frontier fixtures to isolate"


@pytest.mark.parametrize("frontier", [path.name for path in frontier_files()])
def test_a_frontier_fixture_does_not_overlap_narrow_task_fixtures(frontier: str):
    splits = {f"frontier_{Path(frontier).stem}": load_prompts(FRONTIER_DIR / frontier)}
    for kind in NARROW_KINDS:
        for path in sorted((REPO_ROOT / "tests" / "fixtures" / kind).glob("*.jsonl")):
            splits[f"{kind}_{path.stem}"] = load_prompts(path)

    report = split_overlap(splits)

    for pair, score in report.items():
        if not pair.startswith("frontier_"):
            continue
        assert score["exact"] == 0, f"{pair}: {score}"
        assert score["nearest"] < NEAR_DUPLICATE_THRESHOLD, f"{pair}: {score}"


@pytest.mark.parametrize("frontier", [path.name for path in frontier_files()])
def test_a_frontier_fixture_has_no_duplicate_prompts(frontier: str):
    prompts = [
        normalize_prompt(prompt) for prompt in load_prompts(FRONTIER_DIR / frontier)
    ]

    assert len(prompts) == len(set(prompts))
