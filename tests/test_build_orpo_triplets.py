"""Offline tests for the ORPO triplet builder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import build_orpo_triplets as bo

REPO_ROOT = Path(__file__).resolve().parents[1]
THINK_CLOSE = chr(60) + "/think" + chr(62)


def pair(
    prompt: str = "list logs",
    bucket: str = "semantic_miss",
    task: str = "shell_pipeline_v1",
    chosen: str = "find . -name '*.log' | head",
    rejected: str = "To list the logs, run:",
) -> dict:
    return {
        "task": task,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "failure_bucket": bucket,
    }


def write_pairs(path: Path, *rows: dict) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_emitted_schema_is_strict(tmp_path):
    path = write_pairs(
        tmp_path / "pairs.jsonl",
        pair(),
        pair(
            prompt="disk usage",
            task="cli_helper_v1",
            chosen="df -h",
            rejected="use du -sh",
            bucket="schema_syntax_error",
        ),
    )

    result = bo.select(bo.load_pairs([path]))

    assert len(result["triplets"]) == 2
    for row in result["triplets"]:
        assert set(row) == set(bo.PAIR_FIELDS)
        assert bo.triplet_problems(row) == []


def test_near_duplicate_prompts_are_deduplicated(tmp_path):
    path = write_pairs(
        tmp_path / "pairs.jsonl",
        pair(prompt="List the log files now"),
        pair(prompt="list the log files NOW"),
    )

    result = bo.select(bo.load_pairs([path]))

    assert len(result["triplets"]) == 1
    assert result["stats"]["dropped_duplicate"] == 1


def test_the_bucket_cap_keeps_semantic_rows():
    rows = [
        pair(prompt=f"policy {index}", bucket="policy_violation") for index in range(6)
    ] + [pair(prompt=f"semantic {index}", bucket="semantic_miss") for index in range(2)]

    result = bo.select(rows, bucket_cap_share=0.5)

    # cap = ceil(0.5 * 8) = 4: policy is capped, every semantic row survives.
    assert result["bucket_counts"]["semantic_miss"] == 2
    assert result["bucket_counts"]["policy_violation"] == 4
    assert result["stats"]["dropped_bucket_cap"] == 2


def test_zero_num_ctx_truncation_leakage():
    rows = [
        pair(prompt="long", chosen=" ".join(["word"] * bo.NUM_CTX)),
        pair(prompt="short"),
    ]

    result = bo.select(rows)

    assert result["stats"]["dropped_truncation"] == 1
    for row in result["triplets"]:
        assert bo.estimate_tokens(row["chosen"]) < bo.NUM_CTX
        assert bo.estimate_tokens(row["rejected"]) < bo.NUM_CTX


def test_wrapper_residue_is_dropped():
    result = bo.select([pair(chosen=THINK_CLOSE + "find . | head")])

    assert result["triplets"] == []
    assert result["stats"]["dropped_wrapper_residue"] == 1


def test_prompt_echoes_are_stripped():
    result = bo.select(
        [pair(prompt="list logs", chosen="list logs: find . -name '*.log' | head")]
    )

    assert result["triplets"][0]["chosen"] == "find . -name '*.log' | head"


def test_near_limit_rows_are_flagged_but_kept():
    near = " ".join(["word"] * (bo.NUM_CTX - 100))

    result = bo.select([pair(chosen=near)])

    assert result["stats"]["near_limit_flag"] == 1
    assert len(result["triplets"]) == 1


def test_non_canonical_buckets_are_rejected():
    result = bo.select([pair(bucket="made_up_bucket")])

    assert result["triplets"] == []
    assert result["stats"]["dropped_schema"] == 1


def test_dry_run_writes_nothing_and_execute_writes(tmp_path):
    path = write_pairs(tmp_path / "pairs.jsonl", pair())
    out = tmp_path / "orpo_triplets.jsonl"

    assert bo.main(["--pairs", str(path), "--out", str(out), "--allow-c-drive"]) == 0
    assert not out.exists()

    assert (
        bo.main(["--pairs", str(path), "--out", str(out), "--execute", "--allow-c-drive"])
        == 0
    )
    assert out.is_file()
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["task"] == "shell_pipeline_v1"


def test_the_ledger_is_never_mutated(tmp_path):
    ledger = REPO_ROOT / "docs" / "data" / "benchmarks.json"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    path = write_pairs(tmp_path / "pairs.jsonl", pair())

    bo.main(
        ["--pairs", str(path), "--out", str(tmp_path / "t.jsonl"), "--execute", "--allow-c-drive"]
    )

    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == before
