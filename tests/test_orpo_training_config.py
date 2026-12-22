"""The ORPO/QLoRA training config honors the num_ctx ceiling and local-output policy."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "training" / "orpo_qlora_v0_4.json"
GITIGNORE = REPO_ROOT / ".gitignore"
BUCKETS = {"wrapper_leak", "schema_syntax_error", "policy_violation", "semantic_miss"}


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_the_config_has_every_section():
    assert set(config()) >= {
        "schema_version",
        "name",
        "input",
        "sequence",
        "masking",
        "qlora",
        "orpo",
        "optim",
        "determinism",
        "output",
        "invariants",
    }


def test_the_sequence_length_guard_fits_num_ctx():
    sequence = config()["sequence"]

    assert sequence["num_ctx"] == 2048
    assert sequence["max_seq_len"] <= sequence["num_ctx"] - 2 * sequence["answer_budget"]


def test_bucket_coverage_matches_the_taxonomy():
    assert set(config()["input"]["failure_buckets"]) == BUCKETS


def test_outputs_stay_under_local_outputs():
    payload = config()

    assert payload["input"]["triplets"].startswith("local_outputs/")
    assert payload["output"]["root"].startswith("local_outputs/runs/")
    for path in payload["output"]["exports"].values():
        assert not path.startswith("artifacts/")


def test_invariants_forbid_weights_and_mutation():
    invariants = config()["invariants"]

    assert invariants["weights_in_git"] is False
    assert invariants["writes_to_c_drive"] is False
    assert invariants["mutates_benchmarks"] is False
    assert invariants["mutates_site_data"] is False
    assert invariants["pending_rows"] == "immutable"


def test_gitignore_covers_local_outputs_and_weight_extensions():
    lines = {line.strip() for line in GITIGNORE.read_text(encoding="utf-8").splitlines()}

    assert "local_outputs/" in lines
    for suffix in ("*.gguf", "*.safetensors", "*.bin", "*.pt"):
        assert suffix in lines


def test_the_config_carries_no_c_drive_path():
    assert "C:" not in CONFIG.read_text(encoding="utf-8")


def test_the_defaults_are_deterministic():
    payload = config()

    assert payload["determinism"]["seed"] == 42
    assert payload["determinism"]["checkpoint_every_steps"] >= 1
    assert payload["optim"]["grad_accum"] >= 1
    assert payload["orpo"]["beta"] == 0.1
