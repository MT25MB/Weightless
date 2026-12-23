"""The frontier harness stays honest: no execution, exact math, named rates."""

from __future__ import annotations

import ast
from pathlib import Path

from scripts import eval_frontier as ef

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mbpp_is_a_stub_with_a_structural_rate_name():
    entry = ef.pending_benchmark("mbpp_v1")

    assert entry["measured"] is False
    assert entry["rate_name"] == "structural_pass_rate"
    assert entry["comparison"] == "ast_only"
    assert entry["functional_pass_rate"] is None
    assert entry["execution"] == "not_allowed"
    assert "mbpp_v1" in ef.STUBS
    assert "mbpp_v1" not in ef.ADAPTERS


def test_gsm8k_declares_exact_rational_comparison():
    entry = ef.pending_benchmark("gsm8k_v1")

    assert entry["measured"] is False
    assert entry["rate_name"] == "exact_match"
    assert entry["comparison"] == "exact_rational"
    assert entry["float_tolerance"] is False
    assert "gsm8k_v1" in ef.STUBS
    assert "gsm8k_v1" not in ef.ADAPTERS


def test_the_frontier_adapter_never_executes_or_imports_candidate_code():
    source = (REPO_ROOT / "scripts" / "eval_frontier.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not called & {"exec", "eval", "compile", "__import__"}

    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported |= {
        node.module or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert "importlib" not in imported
    assert "subprocess" not in imported
