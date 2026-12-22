"""Offline tests for the read-only training config validator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import validate_training_config as vc

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_CONFIG = REPO_ROOT / "configs" / "training" / "orpo_qlora_v0_4.json"


def real_config() -> dict:
    return json.loads(REAL_CONFIG.read_text(encoding="utf-8"))


def write(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_the_repo_config_is_valid_in_both_formats(capsys):
    assert vc.main([str(REAL_CONFIG)]) == 0
    assert "valid" in capsys.readouterr().out

    assert vc.main([str(REAL_CONFIG), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["problems"] == []


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda payload: payload.pop("masking"), "missing required section: masking"),
        (lambda payload: payload["sequence"].update(max_seq_len=2048), "num_ctx ceiling"),
        (
            lambda payload: payload["input"]["failure_buckets"].__setitem__(0, "made_up"),
            "failure_buckets",
        ),
        (lambda payload: payload["output"].update(root=r"C:\temp\runs"), "routes to C:"),
        (
            lambda payload: payload["output"].update(root="artifacts/benchmarks/runs"),
            "ledger",
        ),
        (
            lambda payload: payload["output"]["exports"].update(
                q4_k_m="local_outputs/runs/x/student.gguf"
            ),
            "weight file",
        ),
        (lambda payload: payload["optim"].update(learning_rate=0), "learning_rate"),
        (
            lambda payload: payload["invariants"].update(pending_rows="mutable"),
            "pending_rows",
        ),
    ],
)
def test_invalid_configs_fail_cleanly(tmp_path, capsys, mutate, needle):
    payload = real_config()
    mutate(payload)
    path = write(tmp_path / "config.json", payload)

    assert vc.main([str(path)]) == 1
    assert needle in capsys.readouterr().out


def test_missing_and_malformed_files_fail(tmp_path, capsys):
    assert vc.main([str(tmp_path / "missing.json")]) == 1
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")

    assert vc.main([str(bad)]) == 1
    assert "error:" in capsys.readouterr().err


def test_validation_never_mutates_the_ledger_or_artifacts(capsys):
    watched = [
        REPO_ROOT / "docs" / "data" / "benchmarks.json",
        REPO_ROOT / "docs" / "data" / "benchmarks.js",
        REPO_ROOT / "artifacts" / "benchmarks",
    ]

    def digest() -> list[str]:
        entries = []
        for path in watched:
            if path.is_file():
                entries.append(hashlib.sha256(path.read_bytes()).hexdigest())
            elif path.is_dir():
                names = "".join(sorted(item.name for item in path.rglob("*")))
                entries.append(hashlib.sha256(names.encode("utf-8")).hexdigest())
        return entries

    before = digest()

    assert vc.main([str(REAL_CONFIG)]) == 0
    capsys.readouterr()

    assert digest() == before
