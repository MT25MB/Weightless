"""README and site data must agree on the measured figures."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.json"
MEASUREMENT_FIELDS = (
    "artifact_bytes",
    "peak_rss_bytes",
    "p95_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
)


def site_payload() -> dict:
    return json.loads(SITE_DATA.read_text(encoding="utf-8"))


def test_readme_measured_line_matches_site_data():
    match = re.search(
        r"p95 ([\d.]+) ms, ([\d.]+) tokens per second and (\d+) MiB",
        README.read_text(encoding="utf-8"),
    )
    assert match is not None, "README no longer quotes the measured line"

    p95, tokens_per_second, rss_mib = match.groups()
    tier = site_payload()["tiers"][0]
    assert tier["measured"] is True
    # README rounds the figures, so allow one tenth of a millisecond.
    assert abs(float(p95) - tier["p95_latency_ms"]) <= 0.1
    assert float(tokens_per_second) == round(tier["tokens_per_second"], 1)
    assert int(rss_mib) == round(tier["peak_rss_bytes"] / 1024**2)


def test_unmeasured_rows_stay_placeholders():
    payload = site_payload()
    for row in payload["tiers"] + payload["candidates"]:
        if row["measured"]:
            continue
        label = row.get("tier") or row.get("name")
        for field in MEASUREMENT_FIELDS:
            assert row.get(field) is None, f"{label}: unmeasured but has {field}"
