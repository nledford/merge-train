"""Shared fixtures for the merge_train tests.

The train reads merge-train.toml when it is imported, so the configuration is
chosen here, before any test module imports it: tests/merge-train.toml, or the
file `MERGE_TRAIN_TEST_CONFIG` names (to run the suite against a project's own
configuration). The user's TRAIN_CONFIG and TRAIN_STATE_DIR never leak in.
"""

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest


def _suite_config() -> str:
    """tests/merge-train.toml, copied into an empty folder of its own that
    is its root (removed at exit): the root must exist, and no git command
    run there finds a repository, nor does state written there outlive the run."""
    root = Path(tempfile.mkdtemp(prefix="merge-train-tests-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    copy = root / "merge-train.toml"
    copy.write_text((Path(__file__).parent / "merge-train.toml").read_text())
    return str(copy)


os.environ["TRAIN_CONFIG"] = os.environ.get("MERGE_TRAIN_TEST_CONFIG") or _suite_config()
os.environ.pop("TRAIN_STATE_DIR", None)

# A test's own identity for the commits it makes, whatever the machine's git config.
GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


@pytest.fixture(autouse=True)
def _clean_git_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No inherited GIT_* variable reaches a test's git: run from a git hook,
    GIT_DIR and GIT_INDEX_FILE would point every throwaway repository's
    commands at the real one. Each test also runs in its own folder, with git
    kept from looking above it: a git call that lost its `cwd` (a mutant
    under mutmut, which runs inside this checkout) then finds no repository,
    where `git clean -fdx` once emptied mutmut's own folder."""
    for key in [key for key in os.environ if key.startswith("GIT_")]:
        monkeypatch.delenv(key)
    for key, value in GIT_IDENTITY.items():
        monkeypatch.setenv(key, value)
    # Nor the shell's gh settings: the train must set the pager and the repository itself.
    for key in ("GH_PAGER", "PAGER", "GH_REPO"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _train_log_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeps tests' progress lines out of the configured `state/train.log`."""
    if "merge_train.train" in sys.modules:
        monkeypatch.setattr(sys.modules["merge_train.train"], "TRAIN_LOG", tmp_path / "train.log")
