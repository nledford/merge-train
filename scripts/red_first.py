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

Then every later commit whose subject is `feat:` or `fix:` (any scope, `!`
allowed) and that changes a file under src/merge_train/ outside its tests/
must come right after a `test:` commit whose changed tests are red, judged
the same way. Each such commit prints `red`, `GREEN`, or `MISSING` (no
`test:` commit right before it). A commit listed in red-first-exempt.txt
(`<full sha> <reason>` per line) at the merge base with BASE prints `exempt`
and is skipped. One listed only in the branch's own file is skipped too, but
prints `EXEMPTED ON THIS BRANCH: <sha> <subject> — a maintainer must
approve` (the workflow copies those lines to its run summary): a branch can
exempt its own commits, and the maintainer's review of the pull request is
the control for the exemptions it adds.

Exit 0 when every check is red, 1 otherwise, 2 on bad arguments.
"""

from __future__ import annotations

import itertools
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TEST_SUBJECT = re.compile(r"test(\([^)]*\))?!?: \S")
TESTS = "src/merge_train/tests/"
CODE = "src/merge_train/"
BEHAVIOR_SUBJECT = re.compile(r"(feat|fix)(\([^)]*\))?!?: \S")
EXEMPT = "red-first-exempt.txt"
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


def changed_files(commit: str) -> list[str]:
    return git("diff-tree", "--no-commit-id", "--name-only", "-r", "--no-renames", commit).split()


def red_at(commit: str, chosen: list[str]) -> bool:
    """Whether each target fails (pytest exit 1) with COMMIT checked out alone
    in a throwaway worktree; prints each target's verdict."""
    scratch = Path(tempfile.mkdtemp(prefix="red-first-"))
    tree = scratch / "tree"
    git("worktree", "add", "-q", "--detach", str(tree), commit)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "TRAIN_"))}
    # The `isolation` tests too: a commit that changes one is judged on it.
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
            print(f"  {results[-1]} {target}")
    finally:
        subprocess.run(("git", "worktree", "remove", "--force", str(tree)), capture_output=True, check=False)
        shutil.rmtree(scratch, ignore_errors=True)
    return all(result == "red" for result in results)


def tested(commit: str) -> list[str]:
    added = git("diff-tree", "--no-commit-id", "--name-only", "-r", "--diff-filter=AM", commit).split()
    return targets(added)


def changes_code(commit: str) -> bool:
    return any(path.startswith(CODE) and not path.startswith(TESTS) for path in changed_files(commit))


def exemptions(text: str) -> set[str]:
    """The SHAs an EXEMPT file's text lists; an entry with no reason is an error."""
    found = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sha, _, reason = line.partition(" ")
        if not reason.strip():
            raise SystemExit(f"red-first: {EXEMPT} entry {sha} has no reason")
        found.add(sha)
    return found


def base_exemptions(base: str) -> set[str]:
    """The exemptions in EXEMPT at the merge base with `base`; none when it had no such file."""
    since = git("merge-base", base, "HEAD").strip()
    shown = subprocess.run(("git", "show", f"{since}:{EXEMPT}"), capture_output=True, text=True, check=False)
    return exemptions(shown.stdout) if shown.returncode == 0 else set()


def branch_exemptions() -> set[str]:
    """The exemptions in the checked-out tree's EXEMPT."""
    path = Path(git("rev-parse", "--show-toplevel").strip()) / EXEMPT
    return exemptions(path.read_text()) if path.exists() else set()


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        print(__doc__, file=sys.stderr)
        return 2
    base = argv[0] if argv else "origin/main"
    commits = git("rev-list", "--reverse", f"{base}..HEAD").split()
    if not commits:
        print(f"red-first: no commits after {base}")
        return 1
    subjects = {c: git("log", "-1", "--format=%s", c).strip() for c in commits}
    first = commits[0]
    subject = subjects[first]
    if not TEST_SUBJECT.match(subject):
        print(f"red-first: the first commit, {first[:9]} {subject!r}, isn't a test: commit")
        return 1
    chosen = tested(first)
    if not chosen:
        print(f"red-first: {first[:9]} {subject!r} adds or changes no test under {TESTS}")
        return 1
    print(f"first commit {first[:9]} {subject}")
    reds = {first: red_at(first, chosen)}
    ok = reds[first]
    exempt = base_exemptions(base)
    added = branch_exemptions() - exempt
    for before, commit in itertools.pairwise(commits):
        subject = subjects[commit]
        if not BEHAVIOR_SUBJECT.match(subject) or not changes_code(commit):
            continue
        line = f"{commit[:9]} {subject}"
        if commit in exempt:
            print(f"exempt {line}")
            continue
        if commit in added:
            print(f"EXEMPTED ON THIS BRANCH: {commit} {subject} — a maintainer must approve")
            continue
        if not TEST_SUBJECT.match(subjects[before]):
            print(f"MISSING {line} (no test: commit right before it)")
            ok = False
            continue
        if before not in reds:
            reds[before] = bool(tested(before)) and red_at(before, tested(before))
        print(f"{'red' if reds[before] else 'GREEN'} {line} (after {before[:9]} {subjects[before]})")
        ok = ok and reds[before]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
