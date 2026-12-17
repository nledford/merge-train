"""The red-first check's per-commit rule (scripts/red_first.py): which later
`feat:`/`fix:` commits pass, fail, or are skipped."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import red_first

RED = "def test_x():\n    assert False\n"
PASSING = "def test_x():\n    assert True\n"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway repo with a base commit tagged `base` and a red first commit."""
    for key in [key for key in os.environ if key.startswith("GIT_")]:
        monkeypatch.delenv(key)
    for key, value in {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path.parent),
    }.items():
        monkeypatch.setenv(key, value)
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    run("init", "-q", "-b", "main")
    commit("chore: base", {"README": "x\n"})
    run("tag", "base")
    commit("test: first", {"src/merge_train/tests/test_first.py": RED})
    return root


def run(*args: str) -> str:
    return subprocess.run(("git", *args), capture_output=True, text=True, check=True).stdout


def commit(subject: str, files: dict[str, str]) -> str:
    for name, text in files.items():
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text(text)
    run("add", "-A")
    run("commit", "-q", "-m", subject)
    return run("rev-parse", "HEAD").strip()


def check(capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = red_first.main(["base"])
    return code, capsys.readouterr().out


def test_a_fix_after_a_red_test_commit_passes(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    commit("feat: first", {"src/merge_train/a.py": "A = 1\n"})
    commit("test(a): b", {"src/merge_train/tests/test_b.py": RED})
    commit("fix(a)!: b", {"src/merge_train/a.py": "A = 2\n"})
    code, out = check(capsys)
    assert code == 0
    assert "red" in out.splitlines()[-1]
    assert "fix(a)!: b" in out.splitlines()[-1]


def test_a_fix_with_no_test_commit_before_it_fails(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    commit("feat: first", {"src/merge_train/a.py": "A = 1\n"})
    commit("fix: b", {"src/merge_train/a.py": "A = 2\n"})
    code, out = check(capsys)
    assert code == 1
    assert out.splitlines()[-1].startswith("MISSING ")


def test_a_fix_after_a_green_test_commit_fails(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    commit("test: b", {"src/merge_train/tests/test_b.py": PASSING})
    commit("fix: b", {"src/merge_train/a.py": "A = 2\n"})
    code, out = check(capsys)
    assert code == 1
    assert out.splitlines()[-1].startswith("GREEN ")


def test_a_fix_touching_only_tests_or_docs_is_not_checked(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    commit("fix: tests", {"src/merge_train/tests/helper.py": "X = 1\n"})
    commit("fix: docs", {"README": "y\n"})
    code, out = check(capsys)
    assert code == 0
    assert "fix:" not in out


def test_a_commit_exempt_at_the_merge_base_is_skipped(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sha = commit("fix: b", {"src/merge_train/a.py": "A = 2\n"})
    # main lists the commit, and the branch merges main.
    run("checkout", "-q", "-b", "upstream", "base")
    commit("chore: exempt b", {"red-first-exempt.txt": f"# why\n\n{sha} predates the rule\n"})
    run("tag", "-f", "base")
    run("checkout", "-q", "main")
    run("merge", "-q", "--no-edit", "upstream")
    code, out = check(capsys)
    assert code == 0
    assert out.splitlines()[-1] == f"exempt {sha[:9]} fix: b"
    assert "EXEMPTED ON THIS BRANCH" not in out


def test_a_commit_exempt_only_on_the_branch_is_flagged_for_a_maintainer(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sha = commit("fix: b", {"src/merge_train/a.py": "A = 2\n"})
    commit("chore: exempt b", {"red-first-exempt.txt": f"{sha} predates the rule\n"})
    code, out = check(capsys)
    assert code == 0
    assert out.splitlines()[-1] == f"EXEMPTED ON THIS BRANCH: {sha} fix: b — a maintainer must approve"


def test_other_commit_types_are_not_checked(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    commit("chore: a", {"src/merge_train/a.py": "A = 1\n"})
    commit("docs: a", {"src/merge_train/a.py": "A = 2\n"})
    commit("refactor: a", {"src/merge_train/a.py": "A = 3\n"})
    code, out = check(capsys)
    assert code == 0
    assert "MISSING" not in out
