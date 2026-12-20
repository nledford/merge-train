"""The train's git paths against real git: a bare origin, the train's clone of
it with a worktree per PR, and GitHub faked in process (train_fakes), which
merges into the origin as GitHub's squash merge does. No network: `gh` on
PATH is a stub that fails, and every gh command the train runs is answered
by the fake."""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from train_fakes import FakeGitHub, FakePR, green_run, job, passed_checks

from merge_train import train
from merge_train.train import GitHubBatch, Member, Receipt, Stop, land, land_batch

DISARM = ("gh", "pr", "merge", "7", "--disable-auto")


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(("git", *args), cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


class World:
    """origin.git, the train's checkout `root` and the fake GitHub, all under one test's folder."""

    def __init__(self, base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.base, self.origin, self.root = base, base / "origin.git", base / "root"
        git(base, "init", "-q", "--bare", "-b", "main", str(self.origin))
        git(base, "clone", "-q", str(self.origin), str(self.root))
        (self.root / "f.txt").write_text("one\ntwo\n")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "base")
        git(self.root, "push", "-q", "origin", "HEAD:refs/heads/main")
        stub = base / "bin" / "gh"
        stub.parent.mkdir()
        stub.write_text("#!/bin/sh\necho 'gh stub: the fake GitHub answers gh in tests' >&2\nexit 1\n")
        stub.chmod(0o755)
        monkeypatch.setenv("PATH", f"{stub.parent}:{train.os.environ['PATH']}")
        state = base / "state"
        for name, value in {
            "ROOT": self.root,
            "WORKTREES": self.root / ".worktrees",
            "SCRATCH": state,
            "HEAVY_LOCK": state / "heavy.lock",
            "TRAIN_LOCK": state / "train.lock",
            "TRAIN_LOG": state / "train.log",
            "BUNDLES": base / "bundles",
            "BATCH_WT": self.root / ".worktrees" / "train-batch",
            "OPTIONAL_FAILURES": state / "main-optional-failures.log",
            "BUSY": "",
        }.items():
            monkeypatch.setattr(train, name, value)
        self.gate(monkeypatch, ("true",))
        self.gh = FakeGitHub(monkeypatch, origin=self.origin, work=base / "github", state=state)

    def gate(
        self, monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...], changed_paths: tuple[str, ...] = ()
    ) -> None:
        """The local gate the train runs, with no docs gates, no target folder,
        and the changed-paths command given (none: no lanes)."""
        config = dataclasses.replace(
            train.CONFIG, quick_gate=command, changed_paths=changed_paths, target_env="", docs_gates=()
        )
        monkeypatch.setattr(train, "CONFIG", config)
        monkeypatch.setattr(train, "DOCS_CHECKS", ())

    def pr(self, number: int, name: str, path: str, text: str, draft: bool = True) -> Path:
        """A worktree `name` on branch feat/<name> from origin/main, one commit, pushed, its PR open."""
        wt = self.root / ".worktrees" / name
        git(self.root, "fetch", "-q", "origin")
        git(self.root, "worktree", "add", "-q", "-b", f"feat/{name}", str(wt), "origin/main")
        (wt / path).write_text(text)
        git(wt, "add", "-A")
        git(wt, "commit", "-q", "-m", f"change {path}")
        git(wt, "push", "-q", "-u", "origin", f"feat/{name}")
        self.gh.open_pr(number, f"feat/{name}", title=f"feat: change {path}", draft=draft)
        return wt

    def member(self, number: int) -> Member:
        pr = self.gh.prs[number]
        return Member(number, pr.title, self.gh.origin_tip(pr.branch), pr.branch)

    def main(self) -> str:
        return self.gh.origin_tip("main")

    def log(self, since: str) -> list[str]:
        return git(self.origin, "log", "--format=%s", f"{since}..main").splitlines()

    def files(self, commit: str) -> list[str]:
        return git(self.origin, "ls-tree", "--name-only", commit).splitlines()


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch)


# --- one PR at a time ----------------------------------------------------------


def test_a_pr_behind_main_is_rebased_pushed_merged_and_checked_against_mains_tree(world: World) -> None:
    wt = world.pr(7, "a", "a.txt", "A\n")
    moved = world.gh.push_to("main", "m.txt", "M\n", "someone else's change")
    land("a", ask_coderabbit=False)
    merged = world.main()
    assert git(world.origin, "rev-parse", f"{merged}^") == moved
    assert world.log(moved) == ["feat: change a.txt (#7)"]
    assert world.files(merged) == ["a.txt", "f.txt", "m.txt"]
    assert "#7 merged; main holds the tested tree" in "\n".join(world.gh.said)
    tested = world.gh.prs[7].head
    ready = ("gh", "pr", "ready", "7")
    auto = ("gh", "pr", "merge", "7", "--auto", "--squash", "--match-head-commit", tested)
    assert world.gh.calls.index(ready) < world.gh.calls.index(auto)
    assert DISARM not in world.gh.calls
    assert not wt.exists()
    assert (world.base / "bundles" / "feat_a.bundle").is_file()
    assert "feat/a" not in git(world.origin, "branch", "--format=%(refname:short)").split()


def test_a_failed_read_of_the_branchs_pr_is_read_again_and_the_pr_lands(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.failing["branch"] = 1
    land("a", ask_coderabbit=False)
    assert world.gh.prs[7].state == "MERGED"
    assert "couldn't read the open PR for feat/a; retrying" in world.gh.said


@pytest.mark.parametrize(
    ("read", "said"),
    [
        ("branch", "couldn't read the open PR for feat/a for 15 min; nothing was pushed or armed"),
        ("rules", "couldn't read main's rules for 15 min"),
    ],
    ids=["branch", "rules"],
)
def test_a_read_that_keeps_failing_stops_the_train_with_nothing_armed(world: World, read: str, said: str) -> None:
    """A failed read of the branch's PR is no "no open PR", and one of main's
    rules no "require the configured checks": each stops the train, naming
    the read, before the PR is marked ready or its merge armed. The stop says
    only what is true of a single PR's landing (nothing of a batch's red)."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    head = git(wt, "rev-parse", "HEAD")
    world.gh.failing[read] = 10**6
    with pytest.raises(Stop) as stopped:
        land("a", ask_coderabbit=False)
    assert str(stopped.value) == said
    assert not any(call[1:3] in {("pr", "ready"), ("pr", "merge")} for call in world.gh.calls)
    assert train._armed == set()
    assert world.gh.prs[7].state == "OPEN"
    assert world.gh.origin_tip("feat/a") == head


def test_a_failed_read_before_the_merge_is_armed_never_skips_review_findings(world: World) -> None:
    wt = world.pr(7, "a", "a.txt", "A\n")
    tested = git(wt, "rev-parse", "HEAD")
    world.gh.prs[7].reviews.append(
        {"author": {"login": "reviewer"}, "state": "CHANGES_REQUESTED", "body": "", "commit": {"oid": tested}}
    )
    world.gh.failing["state"] = 1
    with pytest.raises(Stop) as stopped:
        land("a", ask_coderabbit=False)
    assert str(stopped.value) == f"#7: CodeRabbit left findings on {tested[:9]}; auto-merge not turned on"
    assert "couldn't read #7; retrying" in world.gh.said
    assert not any(call[1:3] == ("pr", "merge") for call in world.gh.calls)
    assert world.gh.prs[7].state == "OPEN"


def test_a_read_before_the_merge_is_armed_that_keeps_failing_stops_with_nothing_armed(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.failing["state"] = 10**6
    with pytest.raises(Stop) as stopped:
        land("a", ask_coderabbit=False)
    assert str(stopped.value) == "couldn't read #7 for 15 min; auto-merge not turned on"
    assert not any(call[1:3] == ("pr", "merge") for call in world.gh.calls)
    assert train._armed == set()


def test_a_head_pushed_after_the_tested_one_is_never_armed(world: World) -> None:
    """Someone pushes to the branch after the train's push and before it
    arms the merge: GitHub refuses to arm any head but the tested one."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    tested = git(wt, "rev-parse", "HEAD")
    pushed: list[str] = []

    def push_once(gh: FakeGitHub, number: int) -> None:
        if not pushed:
            pushed.append(gh.push_to("feat/a", "late.txt", "untested\n", "a late change"))

    world.gh.on_read = push_once
    with pytest.raises(Stop) as stopped:
        land("a", ask_coderabbit=False)
    assert str(stopped.value) == (
        "`gh pr merge` failed: GraphQL: Head branch was modified. Review and try the merge again."
    )
    assert pushed and pushed[0] != tested
    assert (world.gh.prs[7].state, world.gh.prs[7].auto_merge) == ("OPEN", False)


def test_a_merged_pr_that_cant_be_read_again_stops_saying_it_merged_with_nothing_armed(world: World) -> None:
    """The merge happened: a read of the merged PR that keeps failing stops
    the train saying so, and leaves no armed merge for the cleanup to warn of."""
    world.pr(7, "a", "a.txt", "A\n")

    def fail_once_merged(gh: FakeGitHub, number: int) -> None:
        if gh.prs[number].state == "MERGED":
            gh.failing["state"] = 10**6

    world.gh.on_read = fail_once_merged
    with pytest.raises(Stop) as stopped:
        land("a", ask_coderabbit=False)
    assert str(stopped.value) == "#7 merged, but main couldn't be read to check it: couldn't read #7 for 15 min"
    assert world.gh.prs[7].state == "MERGED"
    assert train._armed == set()
    train.disarm_left()
    assert not any("WARNING" in line for line in world.gh.said), world.gh.said
    assert DISARM not in world.gh.calls


def test_a_failed_read_of_the_merged_pr_is_read_again_not_called_a_different_tree(world: World) -> None:
    wt = world.pr(7, "a", "a.txt", "A\n")
    tripped: list[int] = []

    def fail_once_merged(gh: FakeGitHub, number: int) -> None:
        if gh.prs[number].state == "MERGED" and not tripped:
            tripped.append(number)
            gh.failing["state"] = 1

    world.gh.on_read = fail_once_merged
    land("a", ask_coderabbit=False)
    assert tripped == [7]
    assert "couldn't read #7; retrying" in world.gh.said
    assert "#7 merged; main holds the tested tree" in world.gh.said
    assert not wt.exists()


def test_a_branch_whose_pr_is_closed_has_no_open_pr(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.prs[7].state = "CLOSED"
    with pytest.raises(Stop) as stopped:
        land("a", ask_coderabbit=False)
    assert str(stopped.value) == "a: no open PR for feat/a"


def test_a_rebase_conflict_stops_with_the_branch_left_as_it_was(world: World) -> None:
    wt = world.pr(7, "a", "f.txt", "uno\ntwo\n")
    head = git(wt, "rev-parse", "HEAD")
    world.gh.push_to("main", "f.txt", "eins\ntwo\n", "a conflicting change")
    with pytest.raises(Stop, match="#7: rebase conflict"):
        land("a", ask_coderabbit=False)
    assert git(wt, "rev-parse", "HEAD") == head
    assert git(wt, "status", "--porcelain") == ""
    assert world.gh.origin_tip("feat/a") == head
    assert not any(call[1:3] == ("pr", "merge") for call in world.gh.calls)


def test_a_push_to_the_branch_during_the_gate_is_refused_by_the_lease(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.push_to("main", "m.txt", "M\n", "main moves, so the train must push")
    race = "git commit -q --allow-empty -m race && git push -q --force origin HEAD:refs/heads/feat/a && git reset -q --hard HEAD~1"
    world.gate(monkeypatch, ("sh", "-c", race))
    with pytest.raises(Stop, match="#7: push failed or bypassed a rule; not marking ready"):
        land("a", ask_coderabbit=False)
    assert git(world.origin, "log", "-1", "--format=%s", "feat/a") == "race"
    assert not any(call[1:3] in {("pr", "ready"), ("pr", "merge")} for call in world.gh.calls)


def test_a_merge_whose_tree_differs_from_the_tested_one_stops_before_cleanup(world: World) -> None:
    wt = world.pr(7, "a", "a.txt", "A\n")
    world.gh.tamper.add(7)
    with pytest.raises(Stop, match="#7 merged, but main's tree differs from the tested one"):
        land("a", ask_coderabbit=False)
    assert wt.exists()
    assert "feat/a" in git(world.origin, "branch", "--format=%(refname:short)").split()


def test_a_docs_only_change_runs_the_quick_gate_when_no_docs_gate_is_configured(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.pr(7, "a", "a.md", "docs\n")
    world.gate(monkeypatch, ("false",), changed_paths=("sh", "-c", "echo docs-only=true"))
    with pytest.raises(Stop, match="#7 quick-ci failed"):
        land("a", ask_coderabbit=False)
    assert not any(call[1:3] == ("pr", "ready") for call in world.gh.calls)


@pytest.mark.parametrize(("lane", "ran"), [("docs-only=true", "sh -c pwd"), ("docs-only=false", "quick-ci")])
def test_a_docs_only_change_runs_the_docs_gate_and_any_other_the_quick_gate(
    world: World, monkeypatch: pytest.MonkeyPatch, lane: str, ran: str
) -> None:
    """The lanes command compares main with the rebased head, in the PR's
    worktree, and the docs gate runs only for a docs-only change."""
    wt = world.pr(7, "a", "a.md", "docs\n")
    lanes = f'test "$1" = origin/main && test "$2" = HEAD && test -d .git -o -f .git && echo {lane}'
    world.gate(monkeypatch, ("false",), changed_paths=("sh", "-c", lanes, "sh"))
    monkeypatch.setattr(train, "DOCS_CHECKS", (("sh", "-c", "pwd -P > docs-ran; false"),))
    with pytest.raises(Stop, match=f"#7 {ran}"):
        land("a", ask_coderabbit=False)
    assert ((wt / "docs-ran").is_file(), ran) in {(True, "sh -c pwd"), (False, "quick-ci")}


def test_a_rebase_onto_main_keeps_git_quiet_and_unattended(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """The rebase's output is captured (the train's log reads only its own lines)."""
    world.pr(7, "a", "a.md", "a\n")
    world.gh.push_to("main", "m.txt", "m\n", "main moves")
    seen: list[dict] = []
    real = train.subprocess.run

    def spy(args, **kwargs):
        if tuple(args[:2]) == ("git", "rebase"):
            seen.append(kwargs)
        return real(args, **kwargs)

    monkeypatch.setattr(train.subprocess, "run", spy)
    land("a", ask_coderabbit=False)
    assert seen and all(k.get("capture_output") is True and k.get("check") is False for k in seen)


# --- a merge the train armed and left ------------------------------------------


def after_arming(world: World, act: Callable[[FakeGitHub, FakePR], None]) -> None:
    """`act` at each read of #7 once its auto-merge is on: the train's wait."""

    def read(gh: FakeGitHub, number: int) -> None:
        if number == 7 and gh.prs[7].auto_merge:
            act(gh, gh.prs[7])

    world.gh.on_read = read


def fail_a_required_check(gh: FakeGitHub, pr: FakePR) -> None:
    pr.checks = [{**c, "conclusion": "FAILURE"} if c["name"] == CHECK else c for c in passed_checks(7)]


def pending_checks() -> list[dict]:
    return [{**c, "conclusion": None} if c["name"] == CHECK else c for c in passed_checks(7)]


def close(gh: FakeGitHub, pr: FakePR) -> None:
    """GitHub turns a PR's auto-merge off as it closes it."""
    pr.state, pr.auto_merge = "CLOSED", False


def request_changes(gh: FakeGitHub, pr: FakePR) -> None:
    """While a required check still runs, so GitHub hasn't merged it yet."""
    pr.checks = pending_checks()
    commit = {"oid": gh.head(pr)}
    for who in ("alice", "bob"):
        pr.reviews.append(
            {"id": who, "author": {"login": who}, "state": "CHANGES_REQUESTED", "body": "", "commit": commit}
        )


def fail_to_read(gh: FakeGitHub, pr: FakePR) -> None:
    raise RuntimeError("the fake network went away")


def interrupt(gh: FakeGitHub, pr: FakePR) -> None:
    raise KeyboardInterrupt


CHECK = min(train.REQUIRED_FALLBACK)


def stopped_with(world: World, text: str) -> bool:
    return f"STOP: {text}" in "\n".join(world.gh.said)


def disarmed(world: World) -> bool:
    return world.gh.calls.count(DISARM) == 1 and not world.gh.prs[7].auto_merge


@pytest.mark.parametrize(
    ("act", "stop", "said"),
    [
        (fail_a_required_check, "#7: failed checks", "#7: auto-merge turned off"),
        (close, "#7: closed without merging", None),
        (request_changes, "#7: review findings from alice, bob on the tested head", "#7: auto-merge turned off"),
    ],
)
def test_a_train_that_stops_in_its_merge_wait_turns_off_the_auto_merge_it_armed(
    world: World, act: Callable[[FakeGitHub, FakePR], None], stop: str, said: str | None
) -> None:
    """An armed merge outlives the train: left on, it would land beside the
    next train's merges, on a base neither tested. A closed PR's is already
    off, and the train says nothing of it."""
    world.pr(7, "a", "a.txt", "A\n")
    after_arming(world, act)
    assert train.main(["a"]) == 1
    assert stopped_with(world, stop), world.gh.said
    assert disarmed(world)
    assert [line for line in world.gh.said if "auto-merge" in line and "on at" not in line] == ([said] if said else [])


@pytest.mark.parametrize(("act", "error"), [(fail_to_read, RuntimeError), (interrupt, KeyboardInterrupt)])
def test_a_train_that_raises_in_its_merge_wait_turns_off_the_auto_merge_it_armed(
    world: World, act: Callable[[FakeGitHub, FakePR], None], error: type[BaseException]
) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    after_arming(world, act)
    with pytest.raises(error):
        train.main(["a"])
    assert disarmed(world)


TITLE = "Pull request title"  # another workflow's check: never a dropped shard


def check_run(order: int, conclusion: str | None) -> dict:
    return {"databaseId": 155291025755 + order, "name": TITLE, "conclusion": conclusion}


def commit_status(order: int, conclusion: str | None) -> dict:
    return {"createdAt": f"2026-12-19T13:5{order}:00Z", "context": TITLE, "state": conclusion or "PENDING"}


@pytest.mark.parametrize("entry", [check_run, commit_status])
def test_the_merge_wait_judges_a_check_by_its_newest_run(
    world: World, entry: Callable[[int, str | None], dict]
) -> None:
    """Ladderback #2532: the title check failed, the title was edited, and its
    rerun on the same head ran and passed; the older failure stays in the
    rollup. The train waits for the rerun and merges, as GitHub does."""
    reads = 0

    def rerun_the_title_check(gh: FakeGitHub, pr: FakePR) -> None:
        nonlocal reads
        reads += 1
        newer, older = entry(5, None if reads == 1 else "SUCCESS"), entry(1, "FAILURE")
        pr.checks = [*(c for c in passed_checks(7) if c["name"] != TITLE), newer, older]

    world.pr(7, "a", "a.txt", "A\n")
    after_arming(world, rerun_the_title_check)
    assert train.main(["a"]) == 0, world.gh.said
    assert world.gh.prs[7].state == "MERGED"
    assert reads >= 2


def test_a_train_whose_merge_wait_runs_out_turns_off_the_auto_merge_it_armed(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.prs[7].checks = pending_checks()
    assert train.main(["a"]) == 1
    assert stopped_with(world, "#7: not merged after 2 h")
    assert disarmed(world)


def test_a_train_that_stops_after_a_merge_leaves_the_merged_pr_alone(world: World) -> None:
    """Only a merge the train armed and hasn't seen land is turned off."""
    world.pr(7, "a", "a.txt", "A\n")
    assert train.main(["a", "missing"]) == 1
    assert stopped_with(world, "missing: no worktree")
    assert world.gh.prs[7].state == "MERGED"
    assert DISARM not in world.gh.calls


def test_a_train_ended_by_sigterm_turns_off_the_auto_merge_it_armed(world: World) -> None:
    """SIGTERM (a supervisor's stop, `kill`) raises in the train, so its
    cleanup runs; after the train, the handler before it is back."""

    def no_handler(signum: int, frame: object) -> None:
        raise AssertionError("the train installed no SIGTERM handler")

    world.pr(7, "a", "a.txt", "A\n")
    after_arming(world, lambda gh, pr: os.kill(os.getpid(), signal.SIGTERM))
    before = signal.signal(signal.SIGTERM, no_handler)
    try:
        with pytest.raises(SystemExit) as ended:
            train.main(["a"])
        assert signal.getsignal(signal.SIGTERM) is no_handler
    finally:
        signal.signal(signal.SIGTERM, before)
    assert ended.value.code == 128 + signal.SIGTERM
    assert disarmed(world)


@pytest.mark.parametrize(
    ("unreadable", "still"), [(False, "is still on"), (True, "may still be on")], ids=["read", "unread"]
)
def test_a_disarm_github_refuses_is_said_loudly_and_the_stop_still_stands(
    world: World, unreadable: bool, still: str
) -> None:
    """The train reads the PR again before it warns; a PR it can't read may
    still be armed."""
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.disarm_fails.add(7)
    if unreadable:
        world.gh.unreadable.add(7)
    after_arming(world, fail_a_required_check)
    assert train.main(["a"]) == 1
    assert stopped_with(world, "#7: failed checks")
    assert world.gh.calls.count(DISARM) == 1
    assert world.gh.prs[7].auto_merge
    assert "#7: auto-merge turned off" not in world.gh.said
    (warning,) = [line for line in world.gh.said if line.startswith("WARNING")]
    assert warning == (
        f"WARNING: #7's auto-merge {still}: `gh pr merge` failed: GraphQL: Something went wrong; "
        "turn it off with `gh pr merge 7 --disable-auto`, or the next train refuses to start"
    )


def test_a_pr_that_merges_as_the_train_stops_gets_no_warning(world: World) -> None:
    """The stop races GitHub's merge: the turn-off fails on a merged PR,
    whose auto-merge is gone with it."""

    def merge_now(gh: FakeGitHub, number: int) -> None:
        gh.prs[number].state, gh.prs[number].auto_merge = "MERGED", False

    world.pr(7, "a", "a.txt", "A\n")
    world.gh.on_disarm = merge_now
    after_arming(world, fail_a_required_check)
    assert train.main(["a"]) == 1
    assert world.gh.calls.count(DISARM) == 1
    assert not any(line.startswith("WARNING") or "auto-merge turned off" in line for line in world.gh.said)


def test_a_merge_armed_by_a_call_that_then_fails_is_turned_off(world: World) -> None:
    """GitHub armed the merge, and the train's call still failed with a non-zero exit."""
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "error"
    assert train.main(["a"]) == 1
    assert disarmed(world)
    assert "#7: auto-merge turned off" in world.gh.said


NO_ANSWER = f"#7: `gh pr merge --auto` gave no answer in {train.GH_TIMEOUT_S:g} s"


def test_a_merge_armed_by_a_call_with_no_answer_is_waited_for_and_lands(world: World) -> None:
    """The PR, read again after the call gave no answer, has its merge armed:
    the train waits for the merge as if the call had answered."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "timeout"
    assert train.main(["a"]) == 0
    assert world.gh.prs[7].state == "MERGED"
    assert f"{NO_ANSWER}; GitHub armed its merge, so the train waits for it" in world.gh.said
    assert "#7 merged; main holds the tested tree" in world.gh.said
    assert DISARM not in world.gh.calls
    assert not wt.exists()


def test_a_pr_merged_by_a_call_with_no_answer_goes_on_once_mains_tree_is_checked(world: World) -> None:
    """Ladderback #2531, 2026-12-19: GitHub merged the PR at once and the
    call gave no answer in time; the train goes on as for any merge."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "timeout-merged"
    assert train.main(["a"]) == 0
    assert f"{NO_ANSWER}; GitHub had already merged it" in world.gh.said
    assert "#7 merged; main holds the tested tree" in world.gh.said
    assert DISARM not in world.gh.calls
    assert not wt.exists()


def test_a_pr_merged_by_a_call_with_no_answer_still_has_mains_tree_checked(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "timeout-merged"
    world.gh.tamper.add(7)
    assert train.main(["a"]) == 1
    assert stopped_with(world, "#7 merged, but main's tree differs from the tested one; check before the next")


def test_a_pr_neither_merged_nor_armed_after_a_call_with_no_answer_stops_naming_the_read(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "timeout-unarmed"
    assert train.main(["a"]) == 1
    assert stopped_with(world, f"{NO_ANSWER}, and #7, read again, is neither merged nor armed")
    assert (world.gh.prs[7].state, world.gh.prs[7].auto_merge) == ("OPEN", False)


def test_a_failed_read_after_a_call_with_no_answer_is_read_again(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "timeout"
    world.gh.failing["view"] = 1
    assert train.main(["a"]) == 0
    assert "couldn't read #7's merge; retrying" in world.gh.said
    assert world.gh.prs[7].state == "MERGED"


def test_a_read_after_a_call_with_no_answer_that_keeps_failing_stops_naming_it(world: World) -> None:
    """The merge may be armed: the stop names the read, and the train turns
    the merge off on its way out."""
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "timeout"
    world.gh.failing["view"] = 10**6
    assert train.main(["a"]) == 1
    assert f"STOP: {NO_ANSWER}, and couldn't read #7's merge for 15 min" in world.gh.said
    assert DISARM in world.gh.calls


def stacked_title_check(world: World, newer: str | None, older: str) -> None:
    """PR 7, counted in a stack, whose required `Pull request title` ran twice
    in Ladderback #2467's shape: the newer run (the higher id) started first."""
    world.gh.arm_fails[7] = "stack"
    runs = [
        {"id": "t2", "databaseId": 2, "name": "Pull request title", "conclusion": newer, "startedAt": "16:39:08"},
        {"id": "t1", "databaseId": 1, "name": "Pull request title", "conclusion": older, "startedAt": "16:39:13"},
    ]
    world.gh.prs[7].checks = [c for c in passed_checks(7) if c["name"] != "Pull request title"] + runs


@pytest.mark.parametrize("newer", ["SUCCESS", "SKIPPED", "NEUTRAL"])
def test_a_stacked_pr_merges_by_hand_once_each_required_checks_newest_run_passed(world: World, newer: str) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    stacked_title_check(world, newer, "FAILURE")
    assert train.main(["a"]) == 0
    assert world.gh.prs[7].state == "MERGED"
    assert any(line.startswith("#7 checks passed; merge asked") for line in world.gh.said)


def test_a_stacked_pr_isnt_merged_by_hand_while_a_required_checks_newest_run_is_pending(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    stacked_title_check(world, None, "SUCCESS")
    assert train.main(["a"]) == 1
    assert world.gh.prs[7].state == "OPEN"
    assert not any(line.startswith("#7 checks passed; merge asked") for line in world.gh.said)


def test_turning_off_a_merge_github_never_armed_is_harmless(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "refused"
    assert train.main(["a"]) == 1
    assert stopped_with(world, "`gh pr merge` failed: HTTP 502: Bad Gateway")
    assert not world.gh.prs[7].auto_merge
    assert not any(line.startswith("WARNING") or "auto-merge turned off" in line for line in world.gh.said)


def test_a_prs_worktree_is_found_when_the_root_is_reached_through_a_symlink(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git lists worktrees by their real path; a configured root that goes
    through a symlink (macOS's /tmp, a linked checkout) must still find them."""
    link = world.base / "link"
    link.symlink_to(world.root)
    monkeypatch.setattr(train, "ROOT", link)
    monkeypatch.setattr(train, "WORKTREES", link / ".worktrees")
    world.pr(7, "a", "a.txt", "A\n")
    assert train.worktree_for("feat/a") == "a"
    assert train.worktree_for("feat/missing") is None


# --- batches -------------------------------------------------------------------


def batch(world: World, numbers: list[int]) -> tuple[Receipt, GitHubBatch]:
    receipt = Receipt(world.base / "receipt.json", {})
    ops = GitHubBatch(dry_run=False)
    try:
        land_batch([world.member(n) for n in numbers], [], ops, receipt)
    finally:
        ops.close(receipt)
    return receipt, ops


UNREADABLE = {"failed": [], "unfinished": ["(jobs unreadable)"]}
NOTHING_RED = "; nothing was counted as red"


def unreadable_after_merges(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every read of a run's jobs fails from the first merge on."""
    merge = GitHubBatch.merge

    def merge_then_fail(ops: GitHubBatch, member: Member) -> str:
        world.gh.failing["jobs"] = 10**6
        return merge(ops, member)

    monkeypatch.setattr(GitHubBatch, "merge", merge_then_fail)


def test_a_landed_batch_whose_optional_jobs_cant_be_read_is_landed_and_the_singles_go_on(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The optional jobs, read after the merges, decide nothing: a read of
    them that keeps failing is the receipt's "(jobs unreadable)", no stop."""
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    world.pr(3, "c", "c.txt", "C\n", draft=False)
    unreadable_after_merges(world, monkeypatch)
    receipt = Receipt(world.base / "receipt.json", {})
    ops = GitHubBatch(dry_run=False)
    try:
        land_batch([world.member(1), world.member(2)], [world.member(3)], ops, receipt)
    finally:
        ops.close(receipt)
    data = json.loads(receipt.path.read_text())
    assert data["outcome"] == "landed"
    assert data["optional"] == {"run_id": 100, **UNREADABLE}
    assert [world.gh.prs[n].state for n in (1, 2, 3)] == ["MERGED"] * 3


def test_a_bisect_whose_optional_jobs_cant_be_read_still_names_the_culprit(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)

    def first_run_red(gh: FakeGitHub, run: dict) -> None:
        if run["databaseId"] == 100:
            run["conclusion"] = "failure"
            run["jobs"] = green_run(job("Check (ubuntu-latest)", conclusion="failure"))

    world.gh.on_dispatch = first_run_red
    unreadable_after_merges(world, monkeypatch)
    with pytest.raises(Stop, match=r"^#2 fails, alone or with #1, which passed alone and merged"):
        batch(world, [1, 2])
    assert world.gh.prs[1].state == "MERGED"
    data = json.loads((world.base / "receipt.json").read_text())
    assert (data["outcome"], data["optional"]) == ("red", {"run_id": 101, **UNREADABLE})


def test_a_batch_runs_jobs_read_that_keeps_failing_stops_saying_nothing_was_counted_as_red(world: World) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    world.gh.failing["jobs"] = 10**6
    with pytest.raises(Stop) as stop:
        batch(world, [1, 2])
    assert str(stop.value) == f"couldn't read the jobs of run 100 for 15 min{NOTHING_RED}"
    assert world.gh.prs[1].state == world.gh.prs[2].state == "OPEN"


def test_a_dry_run_batch_receipt_compares_each_pr_in_the_order_asked_for(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--batch --dry-run` end to end: #3 conflicts with main, so it lands
    singly and says why; #1 and #2 are the batch; nothing is pushed."""
    state = world.base / "state"
    monkeypatch.setattr(train, "WATCH_STATE", state / "seen-reviews.json")
    monkeypatch.setattr(train, "RECEIPTS", state / "receipts")
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    world.pr(3, "c", "f.txt", "three\n", draft=False)
    world.gh.push_to("main", "f.txt", "main's\n", "main changes f.txt")
    base = world.main()
    train.run_batch([3, 1, 2], dry_run=True, argv=["--batch", "--dry-run", "3", "1", "2"])
    (path,) = (state / "receipts").iterdir()
    data = json.loads(path.read_text())
    assert [(row["pr"], row["batch"], row["why"]) for row in data["comparison"]["prs"]] == [
        (3, "land-singly", "conflicts with main"),
        (1, "batch", None),
        (2, "batch", None),
    ]
    assert (data["batch"], data["single"], data["outcome"]) == ([1, 2], [3], "dry-run")
    assert world.main() == base


def test_a_batch_reads_the_reviews_the_train_has_said(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """A review the train said (WATCH_STATE) doesn't refuse its PR; one it
    hasn't does."""
    state = world.base / "state"
    state.mkdir()
    (state / "seen-reviews.json").write_text(json.dumps({"seen": ["R1"]}))
    monkeypatch.setattr(train, "WATCH_STATE", state / "seen-reviews.json")
    monkeypatch.setattr(train, "RECEIPTS", state / "receipts")
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    review = {"author": {"login": "nledford"}, "state": "COMMENTED", "body": "", "commit": {}}
    world.gh.prs[1].reviews.append({"id": "R1", **review})
    train.run_batch([1, 2], dry_run=True, argv=["--batch", "--dry-run", "1", "2"])
    world.gh.prs[2].reviews.append({"id": "R2", **review})
    with pytest.raises(Stop, match="#2 unread review by nledford"):
        train.run_batch([1, 2], dry_run=True, argv=["--batch", "--dry-run", "1", "2"])


def test_a_batch_that_stops_says_so_in_its_receipt(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    state = world.base / "state"
    monkeypatch.setattr(train, "WATCH_STATE", state / "seen-reviews.json")
    monkeypatch.setattr(train, "RECEIPTS", state / "receipts")
    world.gate(monkeypatch, ("false",))
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    with pytest.raises(Stop) as stopped:
        train.run_batch([1, 2], dry_run=True, argv=["--batch", "--dry-run", "1", "2"])
    (path,) = (state / "receipts").iterdir()
    data = json.loads(path.read_text())
    assert (data["outcome"], data["stop"]) == ("stopped", str(stopped.value))


def test_a_batch_interrupted_after_its_run_still_records_the_runs_cost(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupt isn't a Stop, so nothing ends the run on the way out but
    `close`, which cancels it and still puts its runner time on the attempt."""
    state = world.base / "state"
    monkeypatch.setattr(train, "WATCH_STATE", state / "seen-reviews.json")
    monkeypatch.setattr(train, "RECEIPTS", state / "receipts")
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)

    def interrupt(gh: FakeGitHub, number: int) -> None:
        raise KeyboardInterrupt

    world.gh.on_dispatch = lambda gh, run: setattr(gh, "on_read", interrupt)
    with pytest.raises(KeyboardInterrupt):
        train.run_batch([1, 2], dry_run=False, argv=["--batch", "1", "2"])
    (path,) = (state / "receipts").iterdir()
    attempt = json.loads(path.read_text())["attempts"][0]
    assert (attempt["run_id"], attempt["runner_seconds_complete"]) == (100, True)
    assert attempt["runner_seconds"] is not None


def test_a_second_train_started_during_a_batchs_ci_run_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The batch holds the train lock through its landing, CI wait included,
    not only through its preflight."""
    monkeypatch.setattr(train, "RECEIPTS", world.base / "state" / "receipts")
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    world.pr(3, "c", "c.txt", "C\n", draft=False)
    second: list[int] = []

    def start_a_second_train(gh: FakeGitHub, run: dict) -> None:
        if not second:
            second.append(train.main(["c"]))

    world.gh.on_dispatch = start_a_second_train
    base = world.main()
    assert train.main(["--batch", "1", "2"]) == 0
    assert second == [3]
    assert world.log(base) == ["feat: change b.txt (#2)", "feat: change a.txt (#1)"]
    assert world.gh.prs[3].state == "OPEN"


def test_a_batch_tests_the_combined_tree_then_merges_each_pr_pinned_to_its_head(world: World) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    base = world.main()
    receipt, _ = batch(world, [1, 2])
    assert world.log(base) == ["feat: change b.txt (#2)", "feat: change a.txt (#1)"]
    data = json.loads(receipt.path.read_text())
    combined = data["attempts"][0]
    assert data["outcome"] == "landed"
    assert combined["runner_seconds_complete"] is True
    assert git(world.origin, "rev-parse", "main^{tree}") == combined["combined_tree"]
    assert [step["head"] for step in combined["steps"]] == [world.gh.head(world.gh.prs[n]) for n in (1, 2)]
    assert data["gated"] == [
        {"commit": world.main(), "tree": combined["combined_tree"], "run_id": 100, "run_kind": "workflow_dispatch"}
    ]
    train_branch = world.gh.dispatched[100]["headBranch"]
    assert train_branch.startswith("train/")
    assert train_branch not in git(world.origin, "branch", "--format=%(refname:short)").split()
    assert not train.BATCH_WT.exists()


def test_a_head_pushed_during_the_combined_run_merges_nothing(world: World) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    base = world.main()
    world.gh.on_dispatch = lambda gh, run: gh.push_to("feat/b", "b.txt", "B2\n", "a late fix")
    with pytest.raises(Stop, match="a PR's head changed since the build .*nothing merged"):
        batch(world, [1, 2])
    assert world.main() == base


def test_main_moving_during_the_combined_run_rebuilds_on_the_new_main(world: World) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    moved: list[str] = []

    def move_main_once(gh: FakeGitHub, run: dict) -> None:
        if not moved:
            moved.append(gh.push_to("main", "m.txt", "M\n", "someone else's change"))

    world.gh.on_dispatch = move_main_once
    receipt, _ = batch(world, [1, 2])
    data = json.loads(receipt.path.read_text())
    assert [attempt["base"] for attempt in data["attempts"]][1] == moved[0]
    assert world.log(moved[0]) == ["feat: change b.txt (#2)", "feat: change a.txt (#1)"]
    assert world.files(world.main()) == ["a.txt", "b.txt", "f.txt", "m.txt"]
    assert len(world.gh.dispatched) == 2


def test_a_batch_merge_whose_tree_differs_stops_with_nothing_gated(world: World) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    world.gh.tamper.add(1)
    with pytest.raises(Stop, match="#1 merged as .*, but main's tree differs from the tested one"):
        batch(world, [1, 2])
    data = json.loads((world.base / "receipt.json").read_text())
    assert data["gated"] == []
    assert [entry["pr"] for entry in data["ungated"]] == [1]
    assert world.gh.prs[2].state == "OPEN"


# --- a merge that gives no answer --------------------------------------------


def direct(world: World, numbers: list[int]) -> Receipt:
    """Land each PR singly; each contains main's tip, so each merges directly."""
    receipt = Receipt(world.base / "receipt.json", {})
    land_batch([], [world.member(n) for n in numbers], GitHubBatch(dry_run=False), receipt)
    return receipt


def unanswered_world(world: World, settles: tuple[int, str | None]) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    world.gh.unanswered[1] = settles


@pytest.mark.parametrize("path", ["batch", "direct"])
def test_an_unanswered_merge_that_github_completes_later_is_recorded_and_tree_checked(world: World, path: str) -> None:
    unanswered_world(world, (3, "MERGED"))
    receipt = batch(world, [1, 2])[0] if path == "batch" else direct(world, [1, 2])
    data = json.loads(receipt.path.read_text())
    first = data["merges"][0]
    assert (first["pr"], first["merge_commit"], first["verdict"]) == (1, world.gh.prs[1].merge_commit, "ok")
    assert first["observed_tree"] == first["expected_tree"]
    assert world.gh.prs[2].state == "MERGED"


@pytest.mark.parametrize("path", ["batch", "direct"])
def test_an_unanswered_merge_never_seen_merged_stops_as_unknown_and_starts_nothing_else(
    world: World, path: str
) -> None:
    unanswered_world(world, (1_000_000, None))
    base = world.main()
    with pytest.raises(Stop, match="#1: the merge gave no answer .*isn't merged after 5 min; its outcome is unknown"):
        batch(world, [1, 2]) if path == "batch" else direct(world, [1, 2])
    assert world.gh.clock.monotonic() >= train.MERGE_ANSWER_S
    assert world.main() == base
    assert world.gh.prs[2].state == "OPEN"
    assert not any(call[3].endswith("/2/merge") for call in world.gh.calls if call[1:3] == ("api", "-X"))


@pytest.mark.parametrize("path", ["batch", "direct"])
def test_an_unanswered_merge_then_closed_is_refused(world: World, path: str) -> None:
    unanswered_world(world, (2, "CLOSED"))
    base = world.main()
    with pytest.raises(Stop, match="#1: the merge gave no answer and the PR was closed, not merged"):
        batch(world, [1, 2]) if path == "batch" else direct(world, [1, 2])
    assert world.main() == base
    assert world.gh.prs[2].state == "OPEN"


# --- the admitted status (#14) ---------------------------------------------------

ADMITTED = ("success", "admitted for merge")


def test_a_single_train_queues_each_pr_then_admits_its_tested_head_before_arming(world: World) -> None:
    first_a = git(world.pr(7, "a", "a.txt", "A\n"), "rev-parse", "HEAD")
    first_b = git(world.pr(8, "b", "b.txt", "B\n"), "rev-parse", "HEAD")
    assert train.main(["a", "b"]) == 0
    tested_b = world.gh.prs[8].head
    assert tested_b != first_b  # rebased onto #7's merge, so a new head
    assert world.gh.statuses[first_a] == [("pending", "queued, 1st"), ADMITTED]
    assert world.gh.statuses[first_b] == [("pending", "queued, 2nd")]
    assert world.gh.statuses[tested_b] == [ADMITTED]
    posts = [i for i, call in enumerate(world.gh.calls) if "/statuses/" in " ".join(call)]
    arms = [i for i, call in enumerate(world.gh.calls) if call[1:3] == ("pr", "merge")]
    assert posts[-1] < arms[-1] and posts[1] < arms[0]


def test_a_pr_held_before_admission_is_failed_on_its_tested_head_and_so_is_the_queue_behind_it(
    world: World,
) -> None:
    first_a = git(world.pr(7, "a", "a.txt", "A\n"), "rev-parse", "HEAD")
    first_b = git(world.pr(8, "b", "b.txt", "B\n"), "rev-parse", "HEAD")
    first_c = git(world.pr(9, "c", "c.txt", "C\n"), "rev-parse", "HEAD")
    world.gh.push_to("main", "m.txt", "M\n", "someone else's change")

    def findings_once_pushed(gh: FakeGitHub, number: int) -> None:
        pr = gh.prs[7]
        if number == 7 and gh.head(pr) != first_a and not pr.reviews:
            commit = {"oid": gh.head(pr)}
            pr.reviews.append(
                {"author": {"login": "reviewer"}, "state": "CHANGES_REQUESTED", "body": "", "commit": commit}
            )

    world.gh.on_read = findings_once_pushed
    assert train.main(["a", "b", "c"]) == 1
    tested = world.gh.head(world.gh.prs[7])
    assert tested != first_a
    stop = f"#7: CodeRabbit left findings on {tested[:9]}; auto-merge not turned on"
    assert world.gh.statuses[first_a] == [("pending", "queued, 1st")]
    assert world.gh.statuses[tested] == [("failure", f"held: {stop}")]
    for first, place in ((first_b, "2nd"), (first_c, "3rd")):
        assert world.gh.statuses[first] == [
            ("pending", f"queued, {place}"),
            ("failure", f"held: the train stopped before it: {stop}"),
        ]


def test_a_pr_held_before_its_push_is_failed_on_githubs_head(world: World) -> None:
    first = git(world.pr(7, "a", "f.txt", "mine\n"), "rev-parse", "HEAD")
    world.gh.push_to("main", "f.txt", "theirs\n", "a conflicting change")
    with pytest.raises(Stop, match="rebase conflict"):
        train.land_held("a", False, False)
    assert world.gh.statuses == {first: [("failure", "held: #7: rebase conflict")]}


def test_a_stop_after_the_merge_leaves_the_merged_head_admitted(world: World) -> None:
    tested = git(world.pr(7, "a", "a.txt", "A\n"), "rev-parse", "HEAD")
    world.gh.tamper.add(7)
    with pytest.raises(Stop, match="tree differs"):
        train.land_held("a", False, False)
    assert world.gh.statuses == {tested: [ADMITTED]}


def test_a_push_after_admission_leaves_the_new_head_without_the_status(world: World) -> None:
    tested = git(world.pr(7, "a", "a.txt", "A\n"), "rev-parse", "HEAD")
    pushed: list[str] = []

    def push(gh: FakeGitHub, pr: FakePR) -> None:
        if not pushed:
            pr.checks = pending_checks()
            pushed.append(gh.push_to("feat/a", "late.txt", "untested\n", "a late change"))

    after_arming(world, push)
    with pytest.raises(Stop) as stopped:
        train.land_held("a", False, False)
    assert world.gh.status(pushed[0]) is None
    assert world.gh.statuses[tested] == [ADMITTED, ("failure", f"held: {stopped.value}")]


def test_a_failed_post_never_stops_the_train(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.failing["status"] = 10**6
    land("a", ask_coderabbit=False)
    assert world.gh.prs[7].state == "MERGED"
    assert any(line.startswith("couldn't post merge-train/admitted success") for line in world.gh.said)


def test_a_batch_posts_pending_then_admitted_on_each_tested_head(world: World) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    heads = {n: world.member(n).head for n in (1, 2)}
    receipt = Receipt(world.base / "receipt.json", {})
    ops = GitHubBatch(dry_run=False)
    try:
        train.land_batch_held([world.member(n) for n in (1, 2)], [], ops, receipt)
    finally:
        ops.close(receipt)
    for n in (1, 2):
        assert world.gh.statuses[heads[n]] == [("pending", "in batch receipt"), ADMITTED]


def test_a_batchs_single_lands_through_the_single_train_waiting_for_mains_ci(world: World) -> None:
    """Its head doesn't contain main's tip, so the single-PR train rebases and
    lands it: a PR of a batch is never the fix for main's red."""
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    first = world.member(1).head
    world.gh.push_to("main", "m.txt", "M\n", "someone else's change")
    receipt = Receipt(world.base / "receipt.json", {})
    ops = GitHubBatch(dry_run=False)
    try:
        train.land_batch_held([], [world.member(1)], ops, receipt)
    finally:
        ops.close(receipt)
    tested = world.gh.prs[1].head
    assert world.gh.prs[1].state == "MERGED"
    assert tested != first
    assert not any("fixes main" in line for line in world.gh.said)
    assert world.gh.statuses == {first: [("pending", "queued, 1st")], tested: [ADMITTED]}


def test_an_interrupted_train_holds_its_admitted_head_and_the_queue(world: World) -> None:
    """Ctrl-C (or SIGTERM) after admission: the merge is turned off, so the
    admitted head and the PRs queued behind it are held."""
    first_a = git(world.pr(7, "a", "a.txt", "A\n"), "rev-parse", "HEAD")
    first_b = git(world.pr(8, "b", "b.txt", "B\n"), "rev-parse", "HEAD")
    world.gh.prs[7].checks = pending_checks()
    after_arming(world, interrupt)
    with pytest.raises(KeyboardInterrupt):
        train.main(["a", "b"])
    interrupted = ("failure", "held: the train was interrupted")
    assert world.gh.prs[7].auto_merge is False
    assert world.gh.statuses[first_a] == [("pending", "queued, 1st"), ADMITTED, interrupted]
    assert world.gh.statuses[first_b] == [("pending", "queued, 2nd"), interrupted]


def test_a_batchs_single_that_merged_then_stopped_is_left_admitted(world: World) -> None:
    """Its required checks were still running when the batch looked, so the
    single-PR train lands it; GitHub merges it with an untested change."""
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    pr = world.gh.prs[1]
    first = world.member(1).head
    pr.checks = pending_checks()
    reads: list[int] = []

    def green_after_the_batch_looked(gh: FakeGitHub, number: int) -> None:
        reads.append(number)
        if len(reads) > 2:
            pr.checks = None

    world.gh.on_read = green_after_the_batch_looked
    world.gh.tamper.add(1)
    receipt = Receipt(world.base / "receipt.json", {})
    ops = GitHubBatch(dry_run=False)
    with pytest.raises(Stop, match="tree differs"):
        try:
            train.land_batch_held([], [world.member(1)], ops, receipt)
        finally:
            ops.close(receipt)
    assert pr.state == "MERGED"
    assert world.gh.statuses == {first: [("pending", "queued, 1st"), ADMITTED]}


def test_a_batch_merge_with_no_answer_is_never_held(world: World) -> None:
    """GitHub settles it merged after the train gave up waiting: it was never held."""
    unanswered_world(world, (train.MERGE_ANSWER_S // train.MERGE_ANSWER_POLL_S + 5, "MERGED"))
    heads = {n: world.member(n).head for n in (1, 2)}
    receipt = Receipt(world.base / "receipt.json", {})
    ops = GitHubBatch(dry_run=False)
    with pytest.raises(Stop, match="outcome is unknown"):
        try:
            train.land_batch_held([world.member(1), world.member(2)], [], ops, receipt)
        finally:
            ops.close(receipt)
    assert world.gh.statuses[heads[1]] == [("pending", "in batch receipt"), ADMITTED]
    assert world.gh.statuses[heads[2]][-1][0] == "failure"
