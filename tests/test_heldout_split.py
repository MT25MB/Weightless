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
        "7c71da841b6288a5b8d068e7f0a1e93321bde3f4137f6f79b69f75e680874f29",
        5,
    ),
    "json_formatter": (
        "a24dc0ea4f78d7bd01dfc9e4517de5cc4bcc603c476183c203375a9b2be7741f",
        5,
    ),
    "regex_builder": (
        "64f8dbea9a17ed283ad0349ae09506645cc5b51f21935f5b3d073d7cfb5ec5fa",
        5,
    ),
    "shell_pipeline": (
        "41e8ad5b1ed21ff93f6771abe286e0bc414c50c2fae97b4f74f2982a4a6d0480",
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
def test_zero_prompt_overlap_with_varied_training_seeds(task):
    """A variation template must not turn a seed into a held-out prompt."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    templates = config.prompt_variation_templates or ["{prompt}"]
    varied = {
        normalize_prompt(template.replace("{prompt}", prompt))
        for prompt in config.seed_prompts
        for template in templates
    }
    heldout = {normalize_prompt(row["prompt"]) for row in heldout_rows(task)}

    assert heldout & varied == set()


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
