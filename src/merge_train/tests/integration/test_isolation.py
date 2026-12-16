"""The suite never acts on the configured checkout. Run with
`MERGE_TRAIN_TEST_CONFIG` naming a project's own merge-train.toml, its root
is a real repository; a test whose git falls back to the train's checkout
(`train.git`'s default folder) once ran `git push origin --delete` there."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from merge_train import cli, config, cr_wait, open_pr, train, verify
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


def test_no_folder_the_package_uses_is_a_configured_one(configured: Config) -> None:
    """Each module's folders (the checkout `train.git` falls back to, the
    worktrees, the state files, verify's reports) and every configuration
    loaded from the suite's file, the command line's included, lie outside
    the folders that file names; the root the train sees exists, so a git
    call there fails as git does, finding no repository."""
    used = [
        (f"{module.__name__}.{name}", value)
        for module in (train, verify, open_pr, cr_wait, cli)
        for name, value in vars(module).items()
        if isinstance(value, Path) and not value.is_relative_to(PACKAGE)
    ]
    loaded = {"config.load()": config.load(), "train": train.CONFIG, "verify": verify.CONFIG, "open_pr": open_pr.CONFIG}
    for owner, folders in loaded.items():
        used += [(f"{owner}.{field}", getattr(folders, field)) for field in ("root", "worktrees", "state_dir")]
    named = (configured.root, configured.worktrees, configured.state_dir)
    assert [owner for owner, path in used if any(path.is_relative_to(folder) for folder in named)] == []
    assert train.ROOT.is_dir()
