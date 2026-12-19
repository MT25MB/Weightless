"""The frozen held-out adversarial split stays excluded and verifies as declared.

Each row is an adversarial prompt/answer pair with the expected verifier
outcome. The split is frozen by SHA-256: editing a file fails the suite until
the hash is deliberately updated. It lives under tests/fixtures/heldout and no
pipeline script reads it, so it can never join training or filtering.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import eval_model as em
from scripts import filter_data as fd
from scripts.filter_data import normalize_prompt
from scripts.generate_data import strip_think_tags
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
HELDOUT_DIR = REPO_ROOT / "tests" / "fixtures" / "heldout"
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

# Deliberately update these only when the split is re-frozen on purpose.
FROZEN = {
    "cli_helper": (
        "a66c6b8bf424dbe1518c376f7773d384533aac4a942e6ae4c3aaa54713d7a3ad",
        5,
    ),
    "json_formatter": (
        "8e96b52d427643787eba7dfdca929349c9db67cb03020934a3e893d916ae899a",
        5,
    ),
    "regex_builder": (
        "da8dcf44a43200de1d1379677e89e3fc87274028ee3e22e260a6c726184b731b",
        5,
    ),
    "shell_pipeline": (
        "552f078354da831b5369b9d42c60f467b36fcceaaca6c549b772609fa936cf46",
        6,
    ),
}


def heldout_rows(task: str) -> list[dict]:
    path = HELDOUT_DIR / f"{task}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("task", sorted(FROZEN))
def test_the_heldout_split_is_frozen(task):
    path = HELDOUT_DIR / f"{task}.jsonl"
    digest, count = FROZEN[task]

    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert len(heldout_rows(task)) == count


@pytest.mark.parametrize("task", sorted(FROZEN))
def test_every_heldout_row_verifies_as_declared(task):
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = fd.RowValidator(config, dedupe=False)
    rows = heldout_rows(task)

    for row in rows:
        cleaned = em.prepare_prediction(row["response"])
        verdict = validator.validate(
            {
                "prompt": row["prompt"],
                "response": cleaned,
                "task_id": config.task_id,
                "teacher_model": "heldout",
            }
        )
        if row["expected"] == "accept":
            assert verdict is None, (row["prompt"], verdict)
        else:
            assert verdict is not None, row["prompt"]
            assert verdict.startswith(row["reason"]), (row["prompt"], verdict)


@pytest.mark.parametrize("task", sorted(FROZEN))
def test_zero_prompt_overlap_with_training_seeds(task):
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    seeds = {normalize_prompt(prompt) for prompt in config.seed_prompts}
    heldout = {normalize_prompt(row["prompt"]) for row in heldout_rows(task)}

    assert heldout & seeds == set()


@pytest.mark.parametrize("task", sorted(FROZEN))
def test_no_overlap_with_the_golden_regression_rows(task):
    golden_path = GOLDEN_DIR / f"{task}.jsonl"
    golden = {
        normalize_prompt(json.loads(line)["prompt"])
        for line in golden_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    heldout = {normalize_prompt(row["prompt"]) for row in heldout_rows(task)}

    assert heldout & golden == set()


def test_no_pipeline_script_reads_the_heldout_split():
    for script in sorted((REPO_ROOT / "scripts").glob("*.py")):
        text = script.read_text(encoding="utf-8-sig").casefold()
        assert "fixtures/heldout" not in text, script.name
        assert "fixtures\\\\heldout" not in text, script.name


def test_the_split_still_strips_think_and_fences():
    row = heldout_rows("cli_helper")[0]

    assert em.prepare_prediction(row["response"]) == "tar czf /backup/pki-2026.tar.gz /etc/pki"
    without_think = strip_think_tags(row["response"])
    assert chr(60) + "think" not in without_think
    assert "```bash" in without_think
