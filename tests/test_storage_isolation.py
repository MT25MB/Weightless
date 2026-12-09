"""Heavy assets must resolve off the repository or stay out of Git."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import generate_data as gd
from weightless.task_schema import load_teacher_config

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".bin", ".pt")


def test_teacher_storage_paths_resolve_predictably():
    teacher = load_teacher_config()
    for configured in (
        teacher.storage.datasets_dir,
        teacher.storage.checkpoints_dir,
        teacher.storage.artifacts_dir,
    ):
        resolved = gd.resolve_storage_path(configured)
        assert resolved.is_absolute()
        if not configured.is_absolute():
            assert resolved == REPO_ROOT / configured


def test_absolute_path_is_preserved(tmp_path):
    target = (tmp_path / "checkpoints").resolve()

    assert gd.resolve_storage_path(target) == target


def test_drive_path_follows_platform_semantics():
    target = Path(r"D:\Weightless\v0.1.0\checkpoints")
    resolved = gd.resolve_storage_path(target)

    if target.is_absolute():  # Windows: a real drive path
        assert resolved == target
    else:  # POSIX: it is just a relative name
        assert resolved == REPO_ROOT / target


def test_relative_path_anchors_at_the_repo_root():
    assert gd.resolve_storage_path(Path("data")) == REPO_ROOT / "data"


@pytest.mark.parametrize("suffix", WEIGHT_SUFFIXES)
def test_gitignore_covers_weight_files(suffix):
    patterns = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert f"*{suffix}" in patterns
