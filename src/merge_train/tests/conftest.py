"""Shared fixtures for the merge_train tests.

The train reads merge-train.toml when it is imported, so the configuration is
chosen here, before any test module imports it: tests/merge-train.toml, or the
file `MERGE_TRAIN_TEST_CONFIG` names (to run the suite against a project's own
configuration). The user's TRAIN_CONFIG and TRAIN_STATE_DIR never leak in.

Whichever file it is, its values are checked but its folders are never
used: each test moves the configured root, worktrees and state dir into a
folder of its own (`_configured_folders_in_tmp`), since a project's root is
a real checkout and a git call there would act on it.
"""

import atexit
import dataclasses
import importlib
import os
import pkgutil
import shutil
import tempfile
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from types import ModuleType

import pytest

import merge_train
from merge_train import config


def _suite_config() -> str:
    """tests/merge-train.toml, copied into an empty folder of its own that
    is its root (removed at exit): the root must exist, and no git command
    run there finds a repository, nor does state written there outlive the run."""
    root = Path(tempfile.mkdtemp(prefix="merge-train-tests-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    copy = root / "merge-train.toml"
    copy.write_text((Path(__file__).parent / "merge-train.toml").read_text())
    return str(copy)


# Absolute, read once: each test changes into a folder of its own.
_CHOSEN = os.environ.get("MERGE_TRAIN_TEST_CONFIG")
os.environ["TRAIN_CONFIG"] = str(Path(_CHOSEN).expanduser().resolve()) if _CHOSEN else _suite_config()
os.environ.pop("TRAIN_STATE_DIR", None)

# Opts in to the tests marked `isolation`: the Justfile's `test` and
# `test-integration` set it (CI runs those); the shipped self-test and
# mutmut's runs don't, and skip them.
ISOLATION = "MERGE_TRAIN_ISOLATION"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", f"isolation: runs the whole suite again, nested; only with {ISOLATION}=1")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """The `isolation` tests double the suite's time, so they run only when asked."""
    if os.environ.get(ISOLATION) == "1":
        return
    skip = pytest.mark.skip(reason=f"runs the whole suite again; set {ISOLATION}=1 (`just test` does)")
    for item in items:
        if item.get_closest_marker("isolation"):
            item.add_marker(skip)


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
def _fresh_admitted_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """The train's record of the head a landing holds and of merges with no
    answer is per process, as one train is: each test starts with none."""
    from merge_train import train

    monkeypatch.setattr(train, "_held", train.Held(None))
    monkeypatch.setattr(train, "_unknown_merges", set())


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


# What the suite's own gh says: any gh call no test fakes fails with it.
GH_BLOCKED = "gh is blocked in the merge_train tests: fake this call (patch train, or put a stub gh first on PATH)"


@pytest.fixture(autouse=True)
def _no_real_gh(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """A gh first on PATH that always fails, and gh's config folder empty:
    a call whose patch no longer reaches the code (a moved function, a new
    call path) would otherwise run the real gh with the developer's
    credentials against the configured repository. A test's own stub gh,
    put on PATH by the test, still comes before this one."""
    stub_dir = tmp_path_factory.mktemp("no-gh")
    stub = stub_dir / "gh"
    stub.write_text(f"#!/bin/sh\necho '{GH_BLOCKED}' >&2\nexit 1\n")
    stub.chmod(0o755)
    config_dir = tmp_path_factory.mktemp("gh-config")
    monkeypatch.setenv("PATH", f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("GH_CONFIG_DIR", str(config_dir))
    for key in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN", "GH_HOST"):
        monkeypatch.delenv(key, raising=False)


@cache
def _configured() -> config.Config:
    """The suite's configuration as its file has it."""
    return _LOAD()


_LOAD = config.load
_PACKAGE = Path(merge_train.__file__).resolve().parent


@pytest.fixture(autouse=True)
def _configured_folders_in_tmp(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """The configured root, worktrees and state dir, moved into a folder of
    this test's own, whatever file the suite reads: every package constant
    under them (`train.ROOT`, `BATCH_WT`, `verify.OUT`...) and every
    configuration loaded from that file. A git call that falls back to the
    train's checkout then finds no repository, and state lands in the test's
    folder; with a project's own file (`MERGE_TRAIN_TEST_CONFIG`), the drop
    test once deleted a branch of that project."""
    configured = _configured()
    fresh = tmp_path_factory.mktemp("configured")
    root = fresh / "root"
    root.mkdir()

    def place(folder: Path, name: str) -> Path:
        # Under the root, a folder keeps its place in the fresh root.
        return root / folder.relative_to(configured.root) if folder.is_relative_to(configured.root) else fresh / name

    moves = sorted(
        [
            (configured.root, root),
            (configured.worktrees, place(configured.worktrees, "worktrees")),
            (configured.state_dir, place(configured.state_dir, "state")),
        ],
        key=lambda move: len(move[0].parts),
        reverse=True,
    )

    def moved(path: Path) -> Path:
        for old, new in moves:
            if path.is_relative_to(old):
                return new / path.relative_to(old)
        return path

    def rerooted(loaded: config.Config) -> config.Config:
        return dataclasses.replace(
            loaded,
            root=moved(loaded.root),
            worktrees=moved(loaded.worktrees),
            state_dir=moved(loaded.state_dir),
            second_brief=loaded.second_brief and moved(loaded.second_brief),
        )

    def load(env: Mapping[str, str] | None = None, cwd: Path | None = None) -> config.Config:
        loaded = _LOAD(env, cwd)
        return rerooted(loaded) if loaded.source == configured.source else loaded

    monkeypatch.setattr(config, "load", load)
    for module in _package_modules():
        for name, value in vars(module).items():
            # The package's own files stay put, should the root hold them.
            if isinstance(value, Path) and not value.is_relative_to(_PACKAGE) and moved(value) != value:
                monkeypatch.setattr(module, name, moved(value))
            elif isinstance(value, config.Config) and value.source == configured.source:
                monkeypatch.setattr(module, name, rerooted(value))


@pytest.fixture
def package_modules() -> list[ModuleType]:
    """The modules whose folders `_configured_folders_in_tmp` moves."""
    return _package_modules()


def _package_modules() -> list[ModuleType]:
    """Every module of the package but its tests and entry point, imported."""
    return [
        importlib.import_module(f"merge_train.{info.name}")
        for info in pkgutil.iter_modules(merge_train.__path__)
        if info.name not in {"tests", "__main__"}
    ]


@pytest.fixture
def configured() -> config.Config:
    """The suite's configuration with the folders its file names, for a test
    that reads, and never writes, a project's own files there; every other
    test sees fresh ones."""
    return _configured()
