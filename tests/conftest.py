"""Shared fixtures for the offline suite."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def block_external_network(monkeypatch):
    """Prove the suite is offline: any non-loopback connect fails loudly."""
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else ""
        if host not in LOOPBACK_HOSTS:
            raise OSError(f"external network blocked in tests: {address!r}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)


@pytest.fixture
def local_reports() -> Path:
    """The local benchmark reports.

    They are gitignored working-tree data, so a fresh clone (CI) has none:
    tests that need real reports skip instead of failing.
    """
    if not BENCHMARKS_DIR.is_dir() or not any(BENCHMARKS_DIR.rglob("*.json")):
        pytest.skip("local benchmark reports are not present (they are gitignored)")
    return BENCHMARKS_DIR
