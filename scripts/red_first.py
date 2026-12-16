"""The red-first check: `just red-first [base]`.

A pull request that changes behavior starts with a `test:` commit whose tests
fail at run time: they specify the missing behavior before any code for it.
This checks the branch's first commit after BASE (default origin/main): its
subject is `test:` or `test(scope):`, and, checked out alone in a throwaway
worktree, each test file it adds or changes fails under pytest with a failing
test (pytest's exit 1). A changed `.feature` file runs its folder's steps.

A file whose tests pass prints `GREEN` (it specifies nothing new); one that
doesn't import or collects nothing prints `GREEN` too, since an import error
or a missing test isn't a failing test. Each red file prints `red`.

Exit 0 when every file is red, 1 otherwise, 2 on bad arguments.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TEST_SUBJECT = re.compile(r"test(\([^)]*\))?!?: \S")
TESTS = "src/merge_train/tests/"
# pytest's exit codes: 0 passed, 1 a test failed, 2 interrupted (an import or
# collection error), 5 no test collected.
FAILED = 1


def git(*args: str, cwd: Path | None = None) -> str:
    done = subprocess.run(("git", *args), cwd=cwd, capture_output=True, text=True, check=False)
    if done.returncode:
        raise SystemExit(f"red-first: `git {' '.join(args[:2])}` failed: {done.stderr.strip()[-300:]}")
    return done.stdout


def targets(paths: list[str]) -> list[str]:
    """The pytest targets for a commit's changed paths: each test module, and
    the folder of each feature file (its steps live beside it)."""
    found: dict[str, None] = {}
    for path in paths:
        if not path.startswith(TESTS):
            continue
        name = Path(path).name
        if name.startswith("test_") and name.endswith(".py"):
            found[path] = None
        elif name.endswith(".feature"):
            found[str(Path(path).parent)] = None
    return list(found)


def verdict(code: int) -> str:
    if code == FAILED:
        return "red"
    reason = {0: "its tests pass", 5: "no test collected"}.get(
        code, f"pytest exit {code}: an error, not a failing test"
    )
    return f"GREEN ({reason})"


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        print(__doc__, file=sys.stderr)
        return 2
    base = argv[0] if argv else "origin/main"
    commits = git("rev-list", "--reverse", f"{base}..HEAD").split()
    if not commits:
        print(f"red-first: no commits after {base}")
        return 1
    first = commits[0]
    subject = git("log", "-1", "--format=%s", first).strip()
    if not TEST_SUBJECT.match(subject):
        print(f"red-first: the first commit, {first[:9]} {subject!r}, isn't a test: commit")
        return 1
    changed = git("diff-tree", "--no-commit-id", "--name-only", "-r", "--diff-filter=AM", first).split()
    chosen = targets(changed)
    if not chosen:
        print(f"red-first: {first[:9]} {subject!r} adds or changes no test under {TESTS}")
        return 1
    scratch = Path(tempfile.mkdtemp(prefix="red-first-"))
    tree = scratch / "tree"
    git("worktree", "add", "-q", "--detach", str(tree), first)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "TRAIN_"))}
    # The `isolation` tests too: a first commit that changes one is judged on it.
    env |= {"PYTHONPATH": str(tree / "src"), "PYTHONDONTWRITEBYTECODE": "1", "MERGE_TRAIN_ISOLATION": "1"}
    try:
        results = []
        for target in chosen:
            done = subprocess.run(
                (sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", target),
                cwd=tree,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            results.append(verdict(done.returncode))
            print(f"{results[-1]} {target}")
    finally:
        subprocess.run(("git", "worktree", "remove", "--force", str(tree)), capture_output=True, check=False)
        shutil.rmtree(scratch, ignore_errors=True)
    return 0 if all(result == "red" for result in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
