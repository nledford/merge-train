"""The suite never acts on the configured checkout. Run with
`MERGE_TRAIN_TEST_CONFIG` naming a project's own merge-train.toml, its root
is a real repository; a test whose git falls back to the train's checkout
(`train.git`'s default folder) once ran `git push origin --delete` there."""

from __future__ import annotations

import dataclasses
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import FunctionType, ModuleType

import pytest

from merge_train import config, train
from merge_train.config import Config

TESTS = Path(__file__).resolve().parents[1]
PACKAGE = Path(train.__file__).resolve().parent
# Set in the suite this test runs, which must not run it again inside itself.
INNER = "MERGE_TRAIN_ISOLATION_INNER"


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(("git", *args), cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def snapshot(folder: Path) -> dict[str, tuple[str, int, int]]:
    """Every file and folder under `folder`, `folder` included, with its
    kind, size and modification time: a folder made, removed or written in
    shows as a change."""
    return {
        str(path.relative_to(folder)): (
            "dir" if path.is_dir() else "file",
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in (folder, *folder.rglob("*"))
    }


@pytest.mark.isolation
def test_the_suite_leaves_the_configured_checkout_alone(tmp_path: Path) -> None:
    """The whole suite, run against a configuration whose root is a real
    checkout with an origin holding `train/x` (the branch the drop test
    deletes), changes no file of either: the branch survives, no fetch or
    push lands, and no state is written there."""
    if os.environ.get(INNER):
        pytest.skip(f"the suite run by this test ({INNER} is set)")
    origin, checkout = tmp_path / "origin.git", tmp_path / "checkout"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(checkout))
    (checkout / "f.txt").write_text("one\n")
    git(checkout, "add", "-A")
    git(checkout, "commit", "-q", "-m", "base")
    git(checkout, "push", "-q", "origin", "HEAD:refs/heads/main", "HEAD:refs/heads/train/x")
    # The root named through a link, the state dir outside it: the train's
    # worktrees (resolved by the configuration) then lie outside the root as
    # written, and both folders must move on their own, not with the root.
    link, state = tmp_path / "link", tmp_path / "state"
    link.symlink_to(checkout, target_is_directory=True)
    state.mkdir()
    suite_config = (TESTS / "merge-train.toml").read_text()
    for line in ('root = "."', 'state_dir = ".worktrees/scratch"'):
        assert line in suite_config
    toml = tmp_path / "merge-train.toml"
    toml.write_text(
        suite_config.replace('root = "."', f"root = {str(link)!r}").replace(
            'state_dir = ".worktrees/scratch"', f"state_dir = {str(state)!r}"
        )
    )
    before = snapshot(origin), snapshot(checkout), snapshot(state)

    done = subprocess.run(
        (
            *(sys.executable, "-m", "pytest", "-q", "-x", "-rs", "-p", "no:cacheprovider", str(TESTS)),
            *("--basetemp", str(tmp_path / "inner")),
        ),
        # The configuration named relative to the folder pytest starts in,
        # which each test then leaves for a folder of its own.
        cwd=tmp_path,
        env={**os.environ, "MERGE_TRAIN_TEST_CONFIG": toml.name, INNER: "1"},
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=600,
        check=False,
    )

    assert git(origin, "for-each-ref", "--format=%(refname)", "refs/heads/train/x") == "refs/heads/train/x"
    assert (snapshot(origin), snapshot(checkout), snapshot(state)) == before
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    # The nested suite read this configuration: the docs check looked for
    # Ladderback's docs in its root, and found none.
    assert f"no Ladderback checkout at {link}: " in done.stdout, done.stdout[-4000:]


def held(value: object, where: str, package: frozenset[str], seen: set[int]) -> Iterator[tuple[str, str]]:
    """Every string and path `value` holds, with where: inside containers,
    dataclasses and compiled patterns, and, for the package's own functions
    and classes, in default arguments and class attributes. A configuration's
    `source` (its file, which the suite only reads) is left out."""
    if isinstance(value, str | Path):
        yield where, str(value)
        return
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, re.Pattern):
        yield where, str(value.pattern)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from held(key, f"{where} key {key!r}", package, seen)
            yield from held(item, f"{where}[{key!r}]", package, seen)
    elif isinstance(value, tuple | list | set | frozenset):
        for index, item in enumerate(value):
            yield from held(item, f"{where}[{index}]", package, seen)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            if not (isinstance(value, Config) and field.name == "source"):
                yield from held(getattr(value, field.name), f"{where}.{field.name}", package, seen)
    elif isinstance(value, staticmethod | classmethod):
        yield from held(value.__func__, where, package, seen)
    elif isinstance(value, property):
        for accessor in (value.fget, value.fset, value.fdel):
            yield from held(accessor, where, package, seen)
    elif isinstance(value, FunctionType) and value.__module__ in package:
        yield from held(value.__defaults__ or (), f"{where} defaults", package, seen)
        yield from held(value.__kwdefaults__ or {}, f"{where} keyword defaults", package, seen)
    elif isinstance(value, type) and value.__module__ in package:
        for name, item in vars(value).items():
            yield from held(item, f"{where}.{name}", package, seen)


def test_no_folder_the_package_uses_is_a_configured_one(configured: Config, package_modules: list[ModuleType]) -> None:
    """No module of the package holds a configured folder (root, worktrees
    or state dir, as written or resolved), as a path or inside a string: not
    in a constant, a container, a configuration, a default argument or a
    class attribute; nor does a configuration loaded from the suite's file,
    the command line's included. The root the train sees exists, so a git
    call there fails as git does, finding no repository."""
    package = frozenset(module.__name__ for module in package_modules)
    seen: set[int] = set()
    found = [
        found
        for module in package_modules
        for name, value in vars(module).items()
        for found in held(value, f"{module.__name__}.{name}", package, seen)
    ]
    found += held(config.load(), "config.load()", package, seen)
    named = {
        str(folder)
        for path in (configured.root, configured.worktrees, configured.state_dir)
        for folder in (path, path.resolve())
    }
    reached = [where for where, text in found if str(PACKAGE) not in text and any(folder in text for folder in named)]
    assert len(found) > 100, "the walk found too little to judge"
    assert reached == []
    assert train.ROOT.is_dir()
