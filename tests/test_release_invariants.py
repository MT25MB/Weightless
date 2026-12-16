"""Cross-cutting release invariants: weight exclusions and ledger honesty.

These lock the end state rather than one script: no weight file is tracked,
every weight suffix the manifest can meet is excluded from hashing, the
published site payload never carries a number on an unmeasured row, and the
published JS embeds exactly the checked-in JSON payload.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import build_release_manifest as brm
from weightless.storage import drive_problems

REPO_ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_JSON = REPO_ROOT / "docs" / "data" / "benchmarks.json"
PAYLOAD_JS = REPO_ROOT / "docs" / "data" / "benchmarks.js"
WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx")

METRIC_FIELDS = (
    "artifact_bytes",
    "peak_rss_bytes",
    "test_rows",
    "p95_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
    "exact_match_rate",
    "format_valid_rate",
    "safety_compliance_rate",
    "mean_latency_ms",
)


def test_no_weight_file_is_tracked():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    weights = [name for name in tracked if Path(name).suffix.casefold() in WEIGHT_SUFFIXES]

    assert weights == []


@pytest.mark.parametrize("suffix", WEIGHT_SUFFIXES)
def test_manifest_never_hashes_weight_suffixes(suffix):
    assert brm.classify_file(Path("model" + suffix)) is not None


def test_manifest_exclusion_covers_every_gitignored_weight_pattern():
    patterns = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    for suffix in WEIGHT_SUFFIXES:
        assert f"*{suffix}" in patterns
        assert brm.classify_file(Path("weights" + suffix)) is not None


@pytest.mark.parametrize(
    "pattern",
    [
        "runs/",
        "artifacts/",
        "reports/",
        "data/",
        ".hf_cache/",
        "hf-cache/",
        "*.checkpoint.json",
    ],
)
def test_gitignore_covers_large_run_and_cache_outputs(pattern):
    patterns = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert pattern in patterns


@pytest.mark.parametrize(
    "relative",
    [
        "weights/model.gguf",
        "weights/model.safetensors",
        "weights/model.bin",
        "weights/adapter.pt",
        "weights/adapter.pth",
        "weights/checkpoint.ckpt",
        "runs/run-1/adapter_model.safetensors",
        "artifacts/benchmarks/report.json",
        "reports/release-manifest.json",
        "data/raw/cli_helper.jsonl",
        ".hf_cache/blob",
        "hf-cache/blob",
        "runs/train.checkpoint.json",
    ],
)
def test_git_really_ignores_heavy_paths(relative):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")

    result = subprocess.run(
        ["git", "check-ignore", "-q", relative],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
    )

    assert result.returncode == 0, f"{relative} is not ignored"


def test_site_payload_unmeasured_rows_carry_no_numbers():
    payload = json.loads(PAYLOAD_JSON.read_text(encoding="utf-8"))
    rows = list(payload["tiers"]) + list(payload["candidates"])
    unmeasured = [row for row in rows if not row["measured"]]

    assert unmeasured, "the ledger must keep explicitly pending rows"
    for row in unmeasured:
        names = [row.get("tier") or row.get("name")]
        for field in METRIC_FIELDS:
            if field in row:
                assert row[field] is None, f"{names} has a fabricated {field}"


def test_every_configured_tier_appears_in_the_payload():
    from weightless.task_schema import load_targets_config

    payload = json.loads(PAYLOAD_JSON.read_text(encoding="utf-8"))
    published = {row["tier"] for row in payload["tiers"]}
    configured = set(load_targets_config().tiers)

    assert configured <= published, f"missing from the payload: {sorted(configured - published)}"


def test_site_payload_measured_rows_have_a_verdict():
    payload = json.loads(PAYLOAD_JSON.read_text(encoding="utf-8"))
    rows = list(payload["tiers"]) + list(payload["candidates"])

    for row in rows:
        if row["measured"]:
            assert row.get("p95_latency_ms") is not None
            if "passed" in row:
                assert isinstance(row["passed"], bool)


def test_published_js_embeds_the_checked_in_payload():
    text = PAYLOAD_JS.read_text(encoding="utf-8")
    start = text.index("{")
    end = text.rindex("}") + 1

    assert json.loads(text[start:end]) == json.loads(PAYLOAD_JSON.read_text(encoding="utf-8"))


def test_storage_policy_rejects_c_drive():
    assert drive_problems(Path(r"C:\Users\someone\.ollama\models"))
    assert drive_problems(Path(r"D:\OllamaModels")) == []


def test_no_script_routes_storage_to_c():
    c_paths = set()
    for path in sorted((REPO_ROOT / "scripts").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and re.match(r"^[Cc]:[\\/]", node.value)
            ):
                c_paths.add((path.name, node.value))

    # The only allowed C: literal is the llama.cpp server executable, a tool
    # binary - never a weights, dataset or checkpoint destination.
    assert c_paths == {("profile_quants.py", r"C:\tools\llama.cpp\llama-server.exe")}


def _code_c_literals(root: Path) -> set[tuple[str, str]]:
    """C: path literals outside docstrings, which may legitimately discuss paths."""
    found: set[tuple[str, str]] = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                first = node.body[0] if node.body else None
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    docstrings.add(id(first.value))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and re.match(r"^[Cc]:[\\/]", node.value)
            ):
                found.add((path.name, node.value))
    return found


def test_the_core_package_has_no_c_drive_code_literals():
    assert _code_c_literals(REPO_ROOT / "src") == set()
    assert _code_c_literals(REPO_ROOT / "runtime") == set()



def test_published_tier_verdicts_match_their_gates():
    payload = json.loads(PAYLOAD_JSON.read_text(encoding="utf-8"))

    for row in payload["tiers"]:
        if row["measured"]:
            assert row["gates"], row["tier"]
            assert row["passed"] == all(row["gates"].values()), row["tier"]
        else:
            assert row["gates"] is None, row["tier"]
