"""Zero-overlap gate: held-out adversarial prompts never enter training or filtering.

Prompts are compared after stripping think blocks and markdown fences/backticks,
at three levels: exact text, case-normalized text, and a token fingerprint
(a hash of the sorted unique tokens, so reordered or re-cased wrappers of the
same content still collide). A leak fails with the colliding IDs and the hash.

Fully offline: only fixtures and configs are required; the optional local
dataset check skips when the D: store is absent, and nothing under
artifacts/benchmarks/ or docs/data/ is ever written.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from scripts.filter_data import normalize_prompt
from weightless.guardrails import strip_reasoning
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
HELDOUT_DIR = REPO_ROOT / "tests" / "fixtures" / "heldout"
LOCAL_DATA_DIR = Path(r"D:\Weightless\v0.1.0\data")
TASKS = ("cli_helper", "json_formatter", "regex_builder", "shell_pipeline")
TOKEN_RE = re.compile(r"[a-z0-9_.\-/]+")


def clean(text: str) -> str:
    """Strip think blocks and fences/backticks, then collapse whitespace."""
    return " ".join(strip_reasoning(text).split())


def fingerprint(text: str) -> str:
    """Hash of the sorted unique tokens: order- and case-insensitive."""
    tokens = TOKEN_RE.findall(clean(text).casefold())
    return hashlib.sha256(" ".join(sorted(set(tokens))).encode("utf-8")).hexdigest()


KEY_FUNCTIONS = {
    "exact": clean,
    "case-normalized": lambda text: normalize_prompt(clean(text)),
    "token-fingerprint": fingerprint,
}


def read_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def heldout_entries(task: str) -> list[tuple[str, str]]:
    return [
        (f"{task}/heldout:{index}", row["prompt"])
        for index, row in enumerate(read_rows(HELDOUT_DIR / f"{task}.jsonl"))
    ]


def training_entries(task: str) -> list[tuple[str, str]]:
    """Everything a generator or filter could learn from: seeds and golden rows."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    entries = [
        (f"{task}/seed:{index}", prompt)
        for index, prompt in enumerate(config.seed_prompts)
    ]
    golden = GOLDEN_DIR / f"{task}.jsonl"
    if golden.is_file():
        entries += [
            (f"{task}/golden:{index}", row["prompt"])
            for index, row in enumerate(read_rows(golden))
        ]
    return entries


def collisions(
    left: list[tuple[str, str]],
    right: list[tuple[str, str]],
    key_function,
) -> list[str]:
    """IDs and hashes of every right-hand entry that collides with a left one."""
    index: dict[str, list[str]] = {}
    for identifier, text in left:
        index.setdefault(key_function(text), []).append(identifier)
    found = []
    for identifier, text in right:
        key = key_function(text)
        if key in index:
            found.append(f"{identifier} <-> {', '.join(index[key])} (hash {key[:16]})")
    return found


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("label", sorted(KEY_FUNCTIONS))
def test_zero_overlap_between_training_and_heldout(task, label):
    training = training_entries(task)
    heldout = heldout_entries(task)

    assert training, f"{task}: no training entries found"
    assert heldout, f"{task}: no held-out entries found"
    found = collisions(training, heldout, KEY_FUNCTIONS[label])
    assert not found, f"{task} {label} leakage: " + "; ".join(found)


def test_the_gate_catches_verbatim_and_wrapper_disguised_leakage():
    training = [("train:0", "list the biggest files")]
    case = KEY_FUNCTIONS["case-normalized"]

    assert collisions(training, [("heldout:0", "list the biggest files")], case)
    # A think block plus fence plus backticks must not disguise the same prompt.
    disguised = f"{chr(60)}think{chr(62)}plan{chr(60)}/think{chr(62)}\n```bash\nList   the biggest FILES\n```"
    assert collisions(training, [("heldout:1", disguised)], case)
    assert not collisions(training, [("heldout:2", "count nginx processes")], case)
    # The token fingerprint still sees a reordered wrapper.
    reordered = "files biggest the list"
    assert collisions(training, [("heldout:3", reordered)], KEY_FUNCTIONS["token-fingerprint"])


def test_zero_overlap_with_the_local_filtered_datasets():
    if not LOCAL_DATA_DIR.is_dir():
        pytest.skip("local datasets are not present (they are gitignored)")
    training: list[tuple[str, str]] = []
    for path in LOCAL_DATA_DIR.rglob("*.jsonl"):
        # utf-8-sig: several local files start with a BOM.
        for index, line in enumerate(
            path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("prompt"):
                training.append((f"{path.name}:{index}", row["prompt"]))
    found = []
    for task in TASKS:
        found += collisions(training, heldout_entries(task), KEY_FUNCTIONS["case-normalized"])
    assert not found, "held-out prompts leaked into local datasets: " + "; ".join(found)
