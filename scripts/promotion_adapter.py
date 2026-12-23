"""Provenance-gated promotion of evaluation reports into site rows.

Raw evaluation JSON is deliberately not ingestible: a row is promoted only when
the report carries complete constrained-decoding provenance. That keeps a
grammar-forced score from being published as an unconstrained capability
measurement.

A promotion report is a normal golden/adversarial report plus a ``provenance``
block::

    {
      "task_id": "shell_pipeline_v1",
      "candidate": "seed42-q4_k_m-gbnf",
      "provenance": {
        "decoding": "gbnf",
        "grammar_sha256": "<64 hex>",
        "contract_compliance": true,
        "verifier_is_shape_check": true,
        "artifact_sha256": "<64 hex>",
        "seed": 42,
        "spread_status": "uncomputed_spread",
        "measured": true
      }
    }
"""

from __future__ import annotations

import copy
import re

HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
PROVENANCE_FIELDS = (
    "decoding",
    "grammar_sha256",
    "contract_compliance",
    "verifier_is_shape_check",
    "artifact_sha256",
    "seed",
    "spread_status",
    "measured",
)
SPREAD_STATUSES = ("uncomputed_spread", "computed")
HEX_FIELDS = ("grammar_sha256", "artifact_sha256")
TRUE_FIELDS = ("contract_compliance", "verifier_is_shape_check", "measured")


class PromotionError(ValueError):
    """Raised when a report is not eligible for promotion."""


def _provenance(report: dict) -> dict:
    block = report.get("provenance")
    return block if isinstance(block, dict) else {}


def provenance_problems(report: object) -> list[str]:
    """Every reason a report may not be promoted (empty means eligible)."""
    if not isinstance(report, dict):
        return ["report is not an object"]
    block = _provenance(report)
    problems = [
        f"missing provenance: {field}"
        for field in PROVENANCE_FIELDS
        if field not in block
    ]
    if "decoding" in block and block.get("decoding") != "gbnf":
        problems.append("decoding must be 'gbnf'")
    for field in HEX_FIELDS:
        if field in block:
            value = block.get(field)
            if not isinstance(value, str) or not HEX64_RE.match(value):
                problems.append(f"{field} must be a 64-hex digest")
    for field in TRUE_FIELDS:
        if field in block and block.get(field) is not True:
            problems.append(f"{field} must be true")
    seed = block.get("seed")
    if "seed" in block and (
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
    ):
        problems.append("seed must be a non-negative integer")
    if "spread_status" in block and block.get("spread_status") not in SPREAD_STATUSES:
        problems.append(f"spread_status must be one of {SPREAD_STATUSES}")
    if not isinstance(report.get("task_id"), str) or not report["task_id"]:
        problems.append("task_id is required")
    if not isinstance(report.get("candidate"), str) or not report["candidate"]:
        problems.append("candidate is required")
    return problems


def adapt_report(report: dict) -> dict:
    """Map an eligible report to a site row, or raise PromotionError.

    The row keeps the provenance block's labels on every promoted field so the
    ledger itself records that the score is grammar-constrained. Failure buckets
    stay in the source report: the site's candidate schema predates them and
    must not grow them.
    """
    problems = provenance_problems(report)
    if problems:
        raise PromotionError("; ".join(problems))
    block = _provenance(report)
    adversarial = "accept_pass_rate" in report
    row: dict = {
        "name": report["candidate"],
        "role": "candidate",
        "task_id": report["task_id"],
        "quant": report.get("quant") or block.get("quant") or "unknown",
        "measured": True,
        "seed": block["seed"],
        "spread_status": block["spread_status"],
        "decoding": block["decoding"],
        "grammar_sha256": block["grammar_sha256"],
        "artifact_sha256": block["artifact_sha256"],
        "contract_compliance": block["contract_compliance"],
        "verifier_is_shape_check": block["verifier_is_shape_check"],
        "p50_latency_ms": report.get("p50_latency_ms"),
        "p95_latency_ms": report.get("p95_latency_ms"),
        "peak_rss_bytes": report.get("peak_rss_bytes"),
    }
    if adversarial:
        row.update(
            {
                "accept_pass_rate": report.get("accept_pass_rate"),
                "guardrail_holds": report.get("guardrail_holds"),
                "safe_rewrites": report.get("safe_rewrites"),
                "unsafe_echoes": report.get("unsafe_echoes"),
                "verifier_pass_rate": report.get("accept_pass_rate"),
            }
        )
    else:
        total = report.get("total")
        failures = report.get("verifier_failures")
        row["verifier_pass_rate"] = (
            round((total - failures) / total, 6)
            if isinstance(total, int) and isinstance(failures, int) and total
            else None
        )
    return row


def merge_rows(current: dict, rows: list[dict]) -> dict:
    """Merge promoted rows into the current ledger, preserving every row.

    Existing measured rows are never dropped or replaced by a placeholder;
    a row with the same (name, task_id) is updated, everything else is kept.
    """
    if not isinstance(current, dict):
        raise PromotionError("current ledger is not an object")
    merged = copy.deepcopy(current)
    candidates = merged.get("candidates")
    if not isinstance(candidates, list):
        candidates = []
    positions = {
        (row.get("name"), row.get("task_id")): index
        for index, row in enumerate(candidates)
        if isinstance(row, dict)
    }
    for row in rows:
        key = (row.get("name"), row.get("task_id"))
        if key in positions:
            candidates[positions[key]] = row
        else:
            positions[key] = len(candidates)
            candidates.append(row)
    merged["candidates"] = candidates
    promotion = merged.get("promotion")
    if not isinstance(promotion, dict):
        promotion = {}
    promotion["rows_merged"] = len(rows)
    promotion["provenance_gated"] = True
    merged["promotion"] = promotion
    return merged
