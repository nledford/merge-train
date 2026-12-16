"""Shared fixtures for the merge_train tests."""

import sys
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _train_log_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeps tests' progress lines out of the real `state/train.log`."""
    if "merge_train.train" in sys.modules:
        monkeypatch.setattr(sys.modules["merge_train.train"], "TRAIN_LOG", tmp_path / "train.log")
