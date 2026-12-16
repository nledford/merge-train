"""The suite never acts on the configured checkout. Run with
`MERGE_TRAIN_TEST_CONFIG` naming a project's own merge-train.toml, its root
is a real repository; a test whose git falls back to the train's checkout
(`train.git`'s default folder) once ran `git push origin --delete` there."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
SELF = "test_the_suite_leaves_the_configured_checkout_alone"


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(("git", *args), cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    """Every file under `folder`, with its size and modification time."""
    return {
        str(path.relative_to(folder)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_the_suite_leaves_the_configured_checkout_alone(tmp_path: Path) -> None:
    """The whole suite, run against a configuration whose root is a real
    checkout with an origin holding `train/x` (the branch the drop test
    deletes), changes no file of either: the branch survives, no fetch or
    push lands, and no state is written there."""
    origin, checkout = tmp_path / "origin.git", tmp_path / "checkout"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(checkout))
    (checkout / "f.txt").write_text("one\n")
    git(checkout, "add", "-A")
    git(checkout, "commit", "-q", "-m", "base")
    git(checkout, "push", "-q", "origin", "HEAD:refs/heads/main", "HEAD:refs/heads/train/x")
    suite_config = (TESTS / "merge-train.toml").read_text()
    assert 'root = "."' in suite_config
    toml = tmp_path / "merge-train.toml"
    toml.write_text(suite_config.replace('root = "."', f"root = {str(checkout)!r}"))
    before = snapshot(origin), snapshot(checkout)

    done = subprocess.run(
        (
            *(sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(TESTS)),
            # Not this test: it would run the suite again, inside itself.
            *("--basetemp", str(tmp_path / "inner"), "-k", f"not {SELF}"),
        ),
        cwd=tmp_path,
        env={**os.environ, "MERGE_TRAIN_TEST_CONFIG": str(toml)},
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=600,
        check=False,
    )

    assert git(origin, "for-each-ref", "--format=%(refname)", "refs/heads/train/x") == "refs/heads/train/x"
    assert (snapshot(origin), snapshot(checkout)) == before
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
