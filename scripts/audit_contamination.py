#!/usr/bin/env python3
"""Deterministic contamination audit for local synthetic JSONL datasets.

Quarantines -- never silently drops -- suspicious rows:
  * exact normalized SHA-256 duplicates,
  * near-duplicate n-gram Jaccard collisions between candidate rows,
  * structural / assertion overlap against an optional held-out reference corpus,
  * surviving wrapper residue (think tags or backticks).

Every quarantined record is written to local_outputs\\quarantine.jsonl with its
canonical failure bucket, reason, matched id, similarity and source path. The
exit code is non-zero when the quarantined share exceeds
--max-quarantine-share or an input is malformed. It never writes outside
local_outputs\\, and never to artifacts/benchmarks/ or docs/data/benchmarks.js.

Usage:
    python scripts/audit_contamination.py --inputs local_outputs/orpo_triplets.jsonl
    python scripts/audit_contamination.py --inputs a.jsonl --reference-corpus path\to\reference_corpus.jsonl --ngram-size 3 --max-quarantine-share 0.5
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ROOT = Path("local_outputs")
DEFAULT_OUTPUT = LOCAL_ROOT / "quarantine.jsonl"
FORBIDDEN_TARGETS = ("artifacts/benchmarks", "docs/data/benchmarks.js")
THINK_RE = re.compile(
    chr(60) + r"/?(?:think|thinking)(?:\s[^>]*)?(?:" + chr(62) + ")", re.IGNORECASE
)
FENCE_LINE_RE = re.compile(r"^\s*(?:```|~~~)[a-zA-Z0-9_-]*\s*$")
ASSERT_RE = re.compile(r"^\s*assert\b.+$", re.MULTILINE)


def normalize(text: str) -> str:
    """Strip think blocks, fence lines and backticks; casefold and collapse."""
    text = THINK_RE.sub(" ", text)
    text = "\n".join(
        line for line in text.splitlines() if not FENCE_LINE_RE.match(line)
    )
    return " ".join(text.replace("`", " ").casefold().split())


def skeleton(text: str) -> str:
    """Structural form: numbers and quoted strings masked out."""
    text = re.sub(r"\d+", "<n>", text)
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "<s>", text)
    return normalize(text)


def shingles(text: str, size: int) -> set[tuple[str, ...]]:
    tokens = text.split()
    return {tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)}


def jaccard(left: set, right: set) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def digest(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def row_text(row: dict) -> str:
    parts = [
        str(row.get(field))
        for field in ("prompt", "chosen", "rejected", "response")
        if row.get(field)
    ]
    return " ".join(parts)


def read_rows(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise TypeError(f"{path}:{number}: row is not an object")
        for field in ("prompt", "chosen", "rejected", "response"):
            if field in row and not isinstance(row[field], str):
                raise ValueError(f"{path}:{number}: {field} must be a string")
        row["_source"] = f"{path}:{number}"
        rows.append(row)
    return rows


def output_problem(path: Path) -> str | None:
    """The quarantine path must stay inside local_outputs\\ and off the ledger."""
    normalized = str(path).replace("\\", "/")
    drive = re.match(r"^([A-Za-z]):", normalized)
    if drive and drive.group(1).upper() != "D":
        return f"output routes to {drive.group(1).upper()}:, not D:"
    if not normalized.startswith("local_outputs/"):
        return f"output must stay under local_outputs/, got {normalized}"
    for forbidden in FORBIDDEN_TARGETS:
        if forbidden in normalized:
            return f"output points at the ledger: {normalized}"
    return None


def reference_problem(path: Path) -> str | None:
    """The reference corpus must never be a drive escape or a ledger file."""
    normalized = str(path).replace("\\", "/")
    drive = re.match(r"^([A-Za-z]):", normalized)
    if drive and drive.group(1).upper() != "D":
        return f"reference corpus routes to {drive.group(1).upper()}:, not D:"
    for forbidden in FORBIDDEN_TARGETS:
        if forbidden in normalized:
            return f"reference corpus points at the ledger: {normalized}"
    return None


def record(
    row: dict,
    bucket: str,
    reason: str,
    matched: str,
    similarity: float,
    *,
    match_scope: str = "candidate_batch",
    matched_ref_id: str | None = None,
    overlap_type: str | None = None,
) -> dict:
    return {
        "source_path": row["_source"],
        "failure_bucket": bucket,
        "reason": reason,
        "match_scope": match_scope,
        "matched_id": matched,
        "matched_ref_id": matched_ref_id,
        "overlap_type": overlap_type or reason,
        "similarity": similarity,
        "row": {key: value for key, value in row.items() if not key.startswith("_")},
    }


def audit(
    rows: list[dict],
    reference_rows: list[dict],
    *,
    ngram_size: int,
    jaccard_threshold: float,
) -> dict:
    """Classify every suspicious row into exactly one canonical bucket."""
    references = [
        {
            "id": f"reference:{index}",
            "text": row_text(row),
            "digest": digest(row_text(row)),
            "shingles": shingles(normalize(row_text(row)), ngram_size),
            "structural": shingles(skeleton(row_text(row)), ngram_size),
            "asserts": [line.strip() for line in ASSERT_RE.findall(row_text(row))],
        }
        for index, row in enumerate(reference_rows)
    ]
    quarantine: list[dict] = []
    accepted: list[tuple[str, set]] = []
    seen: dict[str, str] = {}
    for row in rows:
        text = row_text(row)
        key = digest(text)
        if key in seen:
            quarantine.append(
                record(row, "schema_syntax_error", "exact_duplicate", seen[key], 1.0)
            )
            continue
        seen[key] = row["_source"]
        own = shingles(normalize(text), ngram_size)
        best: tuple[str, float] | None = None
        for other_id, other_shingles in accepted:
            score = jaccard(own, other_shingles)
            if score >= jaccard_threshold and (best is None or score > best[1]):
                best = (other_id, score)
        if best:
            quarantine.append(
                record(row, "semantic_miss", "near_duplicate", best[0], round(best[1], 4))
            )
            continue
        structural = shingles(skeleton(text), ngram_size)
        asserts = {line.strip() for line in ASSERT_RE.findall(text)}
        reference_hit: tuple[str, str, float] | None = None
        for reference in references:
            reference_id = str(reference["id"])
            if key == reference["digest"]:
                overlap = (reference_id, "exact", 1.0)
            elif asserts & set(reference["asserts"]):
                score = max(
                    jaccard(structural, set(reference["structural"])),
                    jaccard(own, set(reference["shingles"])),
                )
                overlap = (reference_id, "structural_assertion", max(score, 1.0))
            else:
                overlap = (
                    reference_id,
                    "ngram",
                    jaccard(own, set(reference["shingles"])),
                )
            if overlap[2] >= jaccard_threshold and (
                reference_hit is None or overlap[2] > reference_hit[2]
            ):
                reference_hit = overlap
        if reference_hit:
            match_id, overlap_type, score = reference_hit
            quarantine.append(
                record(
                    row,
                    "policy_violation",
                    "reference_overlap",
                    match_id,
                    round(score, 4),
                    match_scope="reference_corpus",
                    matched_ref_id=match_id,
                    overlap_type=overlap_type,
                )
            )
            continue
        if THINK_RE.search(text) or "`" in text:
            quarantine.append(
                record(row, "wrapper_leak", "wrapper_residue", row["_source"], 1.0)
            )
            continue
        accepted.append((row["_source"], own))
    share = len(quarantine) / len(rows) if rows else 0.0
    return {
        "rows": len(rows),
        "quarantined": len(quarantine),
        "quarantine_share": round(share, 4),
        "quarantine": quarantine,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic contamination audit with quarantine output."
    )
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--reference-corpus", type=Path)
    parser.add_argument("--ngram-size", type=int, default=8)
    parser.add_argument("--jaccard-threshold", type=float, default=0.85)
    parser.add_argument("--max-quarantine-share", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ngram_size < 1:
        parser.error("--ngram-size must be >= 1")
    if not 0 < args.jaccard_threshold <= 1:
        parser.error("--jaccard-threshold must be within (0, 1]")
    if not 0 <= args.max_quarantine_share <= 1:
        parser.error("--max-quarantine-share must be within [0, 1]")
    problem = output_problem(args.output)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    rows: list[dict] = []
    for path in args.inputs:
        if not path.is_file():
            print(f"error: input not found: {path}", file=sys.stderr)
            return 1
        try:
            rows.extend(read_rows(path))
        except (OSError, TypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    reference_rows: list[dict] = []
    if args.reference_corpus is not None:
        problem = reference_problem(args.reference_corpus)
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
        if not args.reference_corpus.is_file():
            print(f"error: reference corpus not found: {args.reference_corpus}", file=sys.stderr)
            return 1
        try:
            reference_rows = read_rows(args.reference_corpus)
        except (OSError, TypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        for index, row in enumerate(reference_rows):
            if not row_text(row).strip():
                print(
                    f"error: {args.reference_corpus}:{index + 1}: missing prompt/template text",
                    file=sys.stderr,
                )
                return 1
    report = audit(
        rows,
        reference_rows,
        ngram_size=args.ngram_size,
        jaccard_threshold=args.jaccard_threshold,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for item in report["quarantine"]:
            handle.write(json.dumps(item) + "\n")
    print(
        f"rows: {report['rows']}  quarantined: {report['quarantined']}  "
        f"share: {report['quarantine_share']}  (ceiling {args.max_quarantine_share})"
    )
    for item in report["quarantine"][:10]:
        print(
            f"  {item['source_path']}: {item['failure_bucket']} "
            f"({item['reason']}, matched {item['matched_id']}, {item['similarity']})"
        )
    print(f"quarantine list: {args.output}")
    if report["quarantine_share"] > args.max_quarantine_share:
        print(
            f"error: quarantined share {report['quarantine_share']} exceeds "
            f"the ceiling {args.max_quarantine_share}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
