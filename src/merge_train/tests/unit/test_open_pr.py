"""open_pr.py's slot check and its steps, with git, just and gh faked: `uv run --with pytest pytest tests`."""

import subprocess
from pathlib import Path

import pytest

from merge_train import open_pr


def pr(number: int, *labels: str) -> dict:
    return {
        "number": number,
        "title": f"feat: change {number}",
        "isDraft": True,
        "baseRefName": "main",
        "headRefName": f"feat/{number}",
        "labels": [{"name": label} for label in labels],
    }


class Faked:
    """Every subprocess open_pr.py starts, answered from `push_output`; the
    open PRs from `prs`; the head commit from `subject`."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.wt = tmp_path / "q-x"
        self.wt.mkdir()
        self.body = tmp_path / "body.md"
        self.body.write_text("body")
        self.prs: list[dict] | None = []
        self.push_output = ""
        self.calls: list[tuple[str, ...]] = []
        self.said: list[str] = []
        monkeypatch.setattr(open_pr, "open_prs", lambda: self.prs)
        monkeypatch.setattr(open_pr, "git", self.git)
        monkeypatch.setattr(open_pr, "say", self.said.append)
        monkeypatch.setattr(open_pr.subprocess, "run", self.run)

    def git(self, _wt: Path, *args: str) -> str:
        return "feat: open it" if args[0] == "log" else "feat/x"

    def run(self, args, **_) -> subprocess.CompletedProcess:
        self.calls.append(tuple(args))
        out = self.push_output if "push" in args else "https://github.com/nledford/Ladderback/pull/9"
        return subprocess.CompletedProcess(args, 0, out, "")

    def main(self, *extra: str) -> int:
        return open_pr.main(["--worktree", str(self.wt), "--body-file", str(self.body), *extra])


@pytest.fixture
def faked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Faked:
    return Faked(tmp_path, monkeypatch)


def test_no_free_slot_refuses_naming_the_counted_prs_and_runs_nothing(faked: Faked) -> None:
    faked.prs = [pr(1), pr(2), pr(3, "behaviour"), pr(4), pr(5, "parked")]
    assert faked.main() == 2
    assert faked.calls == []
    assert len(faked.said) == 1
    assert all(f"#{n} feat: change {n}" in faked.said[0] for n in (1, 2, 3, 4))
    assert "#5" not in faked.said[0]


def test_a_second_parked_group_is_refused(faked: Faked) -> None:
    faked.prs = [pr(5, "parked")]
    assert faked.main("--label", "parked") == 2
    assert faked.calls == []


def test_unlisted_open_prs_open_nothing(faked: Faked) -> None:
    faked.prs = None
    assert faked.main() == 1
    assert faked.calls == []


def test_a_free_slot_checks_the_title_pushes_then_opens_a_draft(faked: Faked) -> None:
    faked.prs = [pr(1), pr(2), pr(3), pr(5, "parked")]
    assert faked.main("--milestone", "0.9.0", "--label", "behaviour", "--label", "security") == 0
    assert faked.calls == [
        ("just", "check-pr-title", "feat: open it"),
        ("git", "-C", str(faked.wt), "push", "-u", "origin", "HEAD"),
        (
            "gh", "pr", "create", "--repo", "nledford/Ladderback", "--draft", "--title", "feat: open it", "--body-file", str(faked.body.resolve()),
            "--milestone", "0.9.0", "--label", "behaviour", "--label", "security",
        ),
    ]  # fmt: skip


def test_a_bypassed_push_opens_no_pr(faked: Faked) -> None:
    faked.push_output = "remote: Bypassed rule violations for refs/heads/feat/x"
    assert faked.main() == 1
    assert not any(call[:3] == ("gh", "pr", "create") for call in faked.calls)


def test_a_stacked_pr_opens_against_its_base(faked: Faked) -> None:
    faked.prs = [pr(1)]
    assert faked.main("--base", "feat/below") == 0
    assert faked.calls[-1][-2:] == ("--base", "feat/below")


def test_a_given_title_is_checked_and_used(faked: Faked) -> None:
    faked.prs = [pr(1)]
    assert faked.main("--title", "feat: given") == 0
    assert faked.calls[0] == ("just", "check-pr-title", "feat: given")
    assert "feat: given" in faked.calls[-1]


def test_a_title_named_in_the_body_wins_over_the_head_commit(faked: Faked) -> None:
    faked.prs = [pr(1)]
    faked.body.write_text("<!-- Title: fix: from the body -->\n\nCloses #1\n")
    assert faked.main() == 0
    assert faked.calls[0] == ("just", "check-pr-title", "fix: from the body")
    assert "fix: from the body" in faked.calls[-1]


def test_a_heading_title_wins_and_is_left_out_of_the_posted_body(faked: Faked) -> None:
    faked.prs = [pr(1)]
    faked.body.write_text("# feat: from the heading\n\nCloses #1\n## What changes\n")
    assert faked.main() == 0
    assert faked.calls[0] == ("just", "check-pr-title", "feat: from the heading")
    create = faked.calls[-1]
    assert create[create.index("--title") + 1] == "feat: from the heading"
    posted = Path(create[create.index("--body-file") + 1]).read_text()
    assert posted == "Closes #1\n## What changes\n"


def test_a_worktree_name_is_under_the_worktrees_folder_and_a_path_is_kept() -> None:
    assert open_pr.worktree("q-a") == open_pr.WORKTREES / "q-a"
    assert open_pr.worktree("/elsewhere/q-a") == Path("/elsewhere/q-a")


def test_the_pr_about_to_open_is_counted_as_a_draft_on_the_base_branch() -> None:
    assert open_pr.new_pr("feat: a", "body", "feat/a", ["parked"]) == {
        "number": 0,
        "title": "feat: a",
        "body": "body",
        "isDraft": True,
        "baseRefName": open_pr.MAIN,
        "headRefName": "feat/a",
        "labels": [{"name": "parked"}],
    }
