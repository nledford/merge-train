"""The train's git paths against real git: a bare origin, the train's clone of
it with a worktree per PR, and GitHub faked in process (train_fakes), which
merges into the origin as GitHub's squash merge does. No network: `gh` on
PATH is a stub that fails, and every gh command the train runs is answered
by the fake."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from train_fakes import FakeGitHub, FakePR, World, git, green_run, job, passed_checks, stub_git

from merge_train import train
from merge_train.train import GitHubBatch, Member, NoAnswer, Receipt, Stop, land, land_batch

DISARM = ("gh", "pr", "merge", "7", "--disable-auto")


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


def test_a_batch_whose_read_of_mains_tip_fails_once_reads_it_again_and_lands(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    tip = train.main_tip
    failed: list[Path] = []

    def fail_once(wt: Path) -> str | None:
        if not failed:
            failed.append(wt)
            return None
        return tip(wt)

    monkeypatch.setattr(train, "main_tip", fail_once)
    receipt, _ = batch(world, [1, 2])
    assert json.loads(receipt.path.read_text())["outcome"] == "landed"
    assert "couldn't read main's tip; retrying" in world.gh.said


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


# --- main moving outside the train while a PR is armed (#63) ------------------------


def is_arm(call: tuple[str, ...]) -> bool:
    return call[1:5] == ("pr", "merge", "7", "--auto")


def is_confirm(call: tuple[str, ...]) -> bool:
    return call[1:4] == ("pr", "view", "7") and "state,autoMergeRequest" in call


def outside_receipts(world: World) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((world.base / "state" / "receipts").glob("*-outside-7.json"))]


def test_main_moving_while_armed_disarms_before_any_push(world: World) -> None:
    """GitHub merges an armed PR onto whatever main is when its checks
    finish: someone merging to main while #7 is armed would land #7 on a
    tree nothing tested. The train turns the merge off, confirms it is off,
    then lands #7 once more on the new main: rebased, pushed with a lease,
    checked again and armed on the new head, which then gets the admitted
    status the old head lost."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    first = git(wt, "rev-parse", "HEAD")
    moves = world.move_main_while_armed(1)
    at_disarm: list[str] = []
    world.gh.on_disarm = lambda gh, number: at_disarm.append(gh.origin_tip("feat/a"))
    assert train.main(["a"]) == 0, world.gh.said
    (moved,) = moves
    assert at_disarm == [first]
    calls = world.gh.calls
    arms = [i for i, call in enumerate(calls) if is_arm(call)]
    confirms = [i for i, call in enumerate(calls) if is_confirm(call)]
    assert len(arms) == 2 and len(confirms) == 1
    assert arms[0] < calls.index(DISARM) < confirms[0] < arms[1]
    merged = world.main()
    assert git(world.origin, "rev-parse", f"{merged}^") == moved
    assert world.files(merged) == ["a.txt", "f.txt", "m0.txt"]
    second = world.gh.prs[7].head
    assert second not in {first, moved}
    assert world.gh.status(first) == ("failure", f"held: main moved outside the train to {moved[:9]}; landing it again")
    assert [state for state, _ in world.gh.statuses[first]] == ["pending", "success", "failure"]
    assert world.gh.statuses[second] == [
        ("pending", "landing again after a merge outside the train"),
        ("success", "admitted for merge"),
    ]
    assert (
        f"#7: main moved outside the train to {moved[:9]} (#9, merged by alice); "
        "auto-merge turned off, landing it again on the new main"
    ) in world.gh.said
    assert "#7 merged; main holds the tested tree" in world.gh.said
    (receipt,) = outside_receipts(world)
    assert {k: receipt.get(k) for k in ("kind", "pr", "tested", "base", "commit", "outside_pr", "merged_by")} == {
        "kind": "outside-merge",
        "pr": 7,
        "tested": first,
        "base": git(world.origin, "rev-parse", f"{moved}^"),
        "commit": moved,
        "outside_pr": 9,
        "merged_by": "alice",
    }
    assert receipt["action"] == "landing again"


def test_a_pr_merged_onto_a_main_moved_outside_the_train_stops_naming_the_outside_merge(world: World) -> None:
    """GitHub merged #7 onto the moved main before the train saw the move:
    nothing can undo that, and the tree check stops the train, naming the
    merge that slipped in."""
    first = git(world.pr(7, "a", "a.txt", "A\n"), "rev-parse", "HEAD")
    moves = world.move_main_while_armed(1, merge_now=True)
    assert train.main(["a"]) == 1
    (moved,) = moves
    assert stopped_with(
        world,
        f"#7 merged, but main's tree differs from the tested one: main moved outside the train to {moved[:9]} "
        "(#9, merged by alice) before the merge; check before the next",
    ), world.gh.said
    assert DISARM not in world.gh.calls
    (receipt,) = outside_receipts(world)
    assert (receipt["commit"], receipt["outside_pr"], receipt["action"]) == (moved, 9, "merged onto it")
    assert (receipt["tested"], receipt["base"]) == (first, git(world.origin, "rev-parse", f"{moved}^"))


def test_a_main_that_doesnt_move_costs_no_call_beyond_the_watch(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]
    reads: list[int] = []

    def pass_on_the_third_read(gh: FakeGitHub, number: int) -> None:
        if gh.prs[7].auto_merge:
            reads.append(number)
            if len(reads) == 3:
                gh.prs[7].checks = None

    world.gh.on_read = pass_on_the_third_read
    assert train.main(["a"]) == 0, world.gh.said
    calls = world.gh.calls
    assert [call for call in calls if is_arm(call)] and sum(map(is_arm, calls)) == 1
    assert not any(is_confirm(call) or DISARM == call for call in calls)
    assert not any("associatedPullRequests" in " ".join(call) for call in calls)
    assert outside_receipts(world) == []


@pytest.mark.parametrize(
    ("knob", "why"),
    [
        ("disarm_fails", "turning its auto-merge off failed (`gh pr merge` failed: GraphQL: Something went wrong)"),
        ("disarm_ignored", "its auto-merge isn't confirmed off after the turn-off"),
        ("unreadable", "its auto-merge isn't confirmed off after the turn-off"),
    ],
    ids=["refused", "still-armed", "unread"],
)
def test_an_outside_merge_whose_disarm_isnt_confirmed_stops_before_any_push(world: World, knob: str, why: str) -> None:
    wt = world.pr(7, "a", "a.txt", "A\n")
    first = git(wt, "rev-parse", "HEAD")
    moves = world.move_main_while_armed(1)
    getattr(world.gh, knob).add(7)
    assert train.main(["a"]) == 1
    (moved,) = moves
    assert stopped_with(
        world,
        f"#7: main moved outside the train to {moved[:9]}, and {why}; nothing was pushed",
    ), world.gh.said
    assert world.gh.origin_tip("feat/a") == first
    assert world.gh.prs[7].state == "OPEN"
    assert sum(map(is_arm, world.gh.calls)) == 1
    state, description = world.gh.status(first) or ("", "")
    assert (state, description[:35]) == ("failure", "held: #7: main moved outside the tr")


def test_a_pr_github_merges_as_the_train_turns_its_merge_off_stops_naming_the_outside_merge(world: World) -> None:
    """The turn-off fails because GitHub merged #7 onto the moved main a
    moment before: the tree check stops the train, naming the outside merge."""
    world.pr(7, "a", "a.txt", "A\n")
    moves = world.move_main_while_armed(1)

    def merge_now(gh: FakeGitHub, number: int) -> None:
        gh.squash(gh.prs[number], gh.head(gh.prs[number]), gh.prs[number].title)

    world.gh.on_disarm = merge_now
    assert train.main(["a"]) == 1
    (moved,) = moves
    assert stopped_with(
        world,
        f"#7 merged, but main's tree differs from the tested one: main moved outside the train to {moved[:9]} "
        "(#9, merged by alice) before the merge; check before the next",
    ), world.gh.said
    assert world.gh.calls.count(DISARM) == 1


def test_a_second_outside_merge_stops_with_the_merge_turned_off(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    moves = world.move_main_while_armed(2)
    assert train.main(["a"]) == 1
    first, second = moves
    assert stopped_with(
        world,
        f"#7: main moved outside the train again, to {second[:9]} (#10, merged by alice); "
        "auto-merge turned off: the train lands a PR again only once",
    ), world.gh.said
    assert world.gh.calls.count(DISARM) == 2
    assert (world.gh.prs[7].state, world.gh.prs[7].auto_merge) == ("OPEN", False)
    assert {(r["commit"], r["action"]) for r in outside_receipts(world)} == {
        (first, "landing again"),
        (second, "stopped"),
    }


def test_an_outside_merge_that_conflicts_with_the_pr_stops_with_its_branch_as_it_was(world: World) -> None:
    wt = world.pr(7, "a", "a.txt", "A\n")
    first = git(wt, "rev-parse", "HEAD")
    world.move_main_while_armed(1, path="a.txt")
    assert train.main(["a"]) == 1
    assert stopped_with(world, "#7: rebase conflict"), world.gh.said
    assert world.gh.origin_tip("feat/a") == first
    assert (world.gh.prs[7].state, world.gh.prs[7].auto_merge) == ("OPEN", False)


def test_main_moving_between_reads_of_the_pr_is_seen_within_a_minute_with_no_read_of_the_pr(world: World) -> None:
    """The PR is read on each event, else every 90 s; main's tip is read
    every minute between, so a move is seen before the PR's next read."""
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]
    clock = world.gh.clock
    seen: list[tuple[str, float]] = []
    sleep = clock.sleep

    def sleep_then_move(seconds: float) -> None:
        sleep(seconds)
        if world.gh.prs[7].auto_merge and not any(what == "moved" for what, _ in seen):
            seen.append(("moved", clock.monotonic()))
            world.merge_by_hand("m.txt", 9, "alice")

    def read(gh: FakeGitHub, number: int) -> None:
        if gh.prs[7].auto_merge:
            seen.append(("read", clock.monotonic()))

    def disarm(gh: FakeGitHub, number: int) -> None:
        seen.append(("disarmed", clock.monotonic()))
        gh.prs[7].checks = None

    clock.sleep = sleep_then_move
    world.gh.on_read = read
    world.gh.on_disarm = disarm
    assert train.main(["a"]) == 0, world.gh.said
    moved = next(i for i, (what, _) in enumerate(seen) if what == "moved")
    assert seen[moved + 1][0] == "disarmed", seen
    assert seen[moved + 1][1] - seen[moved][1] < train.MAIN_WATCH_S


def test_a_merged_pr_github_shows_no_merge_commit_for_stops_at_the_tree_check_naming_nothing(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")

    def merged_without_commit(gh: FakeGitHub, pr: FakePR) -> None:
        pr.state, pr.auto_merge = "MERGED", False

    after_arming(world, merged_without_commit)
    assert train.main(["a"]) == 1
    assert stopped_with(world, "#7 merged, but main's tree differs from the tested one; check before the next")
    assert outside_receipts(world) == []


def test_the_armed_merge_wait_listens_to_its_own_pr(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """The listener that watches main is still the PR's own event stream."""
    world.pr(7, "a", "a.txt", "A\n")
    listened: list[str] = []
    real = subprocess.Popen

    def popen(args, **kwargs):
        if tuple(args[:3]) == ("gh", "event", "listen"):
            listened.append(args[args.index("--resource") + 1])
        return real(args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    assert train.main(["a"]) == 0, world.gh.said
    assert listened and set(listened) == {f"https://github.com/{train.CONFIG.repo}/pull/7"}


@pytest.mark.parametrize("flag", ["--coderabbit", "--fixes-main"])
def test_the_second_landing_after_an_outside_merge_keeps_the_trains_flags(
    world: World, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    """CodeRabbit reviews the new head too; a PR that fixes a red main
    doesn't wait for main's CI on the new main either."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    first = git(wt, "rev-parse", "HEAD")
    reviewed: list[str] = []
    monkeypatch.setattr(train, "await_coderabbit", lambda pr, tested: reviewed.append(tested))
    if flag == "--fixes-main":
        world.gh.attempts = [(green_run(job(CHECK, conclusion="failure")), "failure")]
    world.move_main_while_armed(1)
    assert train.main([flag, "a"]) == 0, world.gh.said
    assert world.gh.prs[7].state == "MERGED"
    assert reviewed == ([first, world.gh.prs[7].head] if flag == "--coderabbit" else [])


# --- review round (Review63) ------------------------------------------------------------


def armed_calls(gh: FakeGitHub) -> bool:
    return any(call[1:5] == ("pr", "merge", "7", "--auto") for call in gh.calls)


def test_a_stacked_pr_whose_main_moves_as_its_checks_pass_lands_again_rather_than_merging_untested(
    world: World,
) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "stack"
    world.gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]
    moved: list[str] = []

    def read(gh: FakeGitHub, number: int) -> None:
        if number == 7 and armed_calls(gh) and not moved:
            moved.append(world.merge_by_hand("m.txt", 9, "alice"))
            gh.prs[7].checks = None

    world.gh.on_read = read
    assert train.main(["a"]) == 0, world.gh.said
    assert git(world.origin, "rev-parse", f"{world.main()}^") == moved[0]
    assert "#7 merged; main holds the tested tree" in world.gh.said


def test_a_stacked_pr_whose_merge_was_asked_waits_for_it_and_its_tree_check(world: World) -> None:
    """Its own merge moves main: the train reads it as its own, with no turn-off and no outside receipt."""
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "stack"
    assert train.main(["a"]) == 0, world.gh.said
    assert DISARM not in world.gh.calls
    assert outside_receipts(world) == []


def test_the_main_watch_seeing_the_prs_own_merge_first_goes_to_the_tree_check(world: World) -> None:
    """GitHub squashed #7 and main's watch saw it before any read of #7; a
    failed read of the PR's merge changes nothing."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    world.gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]
    world.gh.failing["view"] = 1
    clock, sleep = world.gh.clock, world.gh.clock.sleep

    def sleep_then_merge(seconds: float) -> None:
        sleep(seconds)
        pr = world.gh.prs[7]
        if pr.auto_merge and pr.state == "OPEN":
            pr.checks = None
            world.gh.squash(pr, world.gh.head(pr), pr.title)

    clock.sleep = sleep_then_merge
    tested = git(wt, "rev-parse", "HEAD")
    assert train.main(["a"]) == 0, world.gh.said
    assert DISARM not in world.gh.calls
    assert outside_receipts(world) == []
    assert world.gh.status(tested) == ("success", "admitted for merge")
    assert "#7 merged; main holds the tested tree" in world.gh.said


def test_main_moving_between_the_rebase_and_the_arming_lands_the_pr_again(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    moved: list[str] = []

    def read(gh: FakeGitHub, number: int) -> None:
        if number == 7 and not armed_calls(gh) and not moved:
            moved.append(world.merge_by_hand("m.txt", 9, "alice"))

    world.gh.on_read = read
    assert train.main(["a"]) == 0, world.gh.said
    assert git(world.origin, "rev-parse", f"{world.main()}^") == moved[0]
    assert sum(map(is_arm, world.gh.calls)) == 1


def test_a_read_of_mains_tip_that_hangs_is_unknown_within_its_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_git(tmp_path / "bin", monkeypatch, "ls-remote*", "exec sleep 12")
    started = time.monotonic()
    assert train.main_tip(tmp_path) is None
    assert time.monotonic() - started < 8


# --- git calls to GitHub that hang, and git output past the cap (#72) -------------


@pytest.mark.parametrize(
    ("call", "named"),
    [
        (lambda wt: train.run("git", "fetch", "-q", "origin", cwd=wt), "git fetch -q"),
        (lambda wt: train.git("fetch", "-q", "origin", "main", cwd=wt), "git fetch -q"),
        (lambda wt: train.remote_head(wt, "main"), "git ls-remote origin"),
        (lambda wt: train.git("push", "-q", "origin", "HEAD:refs/heads/x", cwd=wt), "git push -q"),
    ],
    ids=["run fetch", "git fetch", "ls-remote", "push"],
)
def test_a_git_call_to_github_that_hangs_gives_no_answer_within_its_time_limit(
    world: World, monkeypatch: pytest.MonkeyPatch, call: Callable[[Path], object], named: str
) -> None:
    stub_git(world.base / "git-stub", monkeypatch, "fetch*|ls-remote*|push*", "exec sleep 12")
    started = time.monotonic()
    with pytest.raises(NoAnswer) as unanswered:
        call(world.root)
    assert str(unanswered.value) == f"`{named}` gave no answer in 0.5 s"
    assert time.monotonic() - started < 8


def test_a_local_git_call_has_no_time_limit(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a call to GitHub is cut short: a slow local one runs to its end."""
    stub_git(world.base / "git-stub", monkeypatch, "rev-parse*", 'sleep 1; exec "$REAL" "$@"')
    assert train.run("git", "rev-parse", "HEAD", cwd=world.root) == git(world.root, "rev-parse", "HEAD")


@pytest.mark.parametrize("stream", ["", ">&2"], ids=["stdout", "stderr"])
def test_a_git_call_that_writes_past_the_cap_is_stopped_at_the_cap(
    world: World, monkeypatch: pytest.MonkeyPatch, stream: str
) -> None:
    """A local call, with no time limit, is stopped as soon as it passes the
    cap, not when it ends."""
    stub_git(world.base / "git-stub", monkeypatch, "rev-parse*", f"head -c 5000 /dev/zero {stream}; exec sleep 12")
    monkeypatch.setattr(train, "OUTPUT_CAP", 1000)
    started = time.monotonic()
    with pytest.raises(Stop) as stopped:
        train.run("git", "rev-parse", "HEAD", cwd=world.root)
    assert str(stopped.value) == "`git rev-parse HEAD` wrote more than 1000 bytes; stopped it"
    assert time.monotonic() - started < 8


def test_git_output_up_to_the_cap_is_read_whole(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    stub_git(world.base / "git-stub", monkeypatch, "rev-parse*", "head -c 1000 /dev/zero | tr '\\0' a; exit")
    monkeypatch.setattr(train, "OUTPUT_CAP", 1000)
    assert train.run("git", "rev-parse", "HEAD", cwd=world.root) == "a" * 1000


def test_git_output_that_isnt_utf8_is_read_with_replacement_characters(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_git(world.base / "git-stub", monkeypatch, "rev-parse*", "printf 'a\\377b'; printf 'c\\377d' >&2; exit 1")
    done = train.git("rev-parse", "HEAD", cwd=world.root, check=False)
    assert (done.stdout, done.stderr) == ("a\ufffdb", "c\ufffdd")


def test_killing_a_git_call_whose_process_group_has_ended_is_harmless() -> None:
    """The time limit can fire just as the call ends: its group may be gone."""
    proc = subprocess.Popen(("true",), start_new_session=True)
    os.waitpid(proc.pid, 0)  # ended and reaped behind Popen's back: its group is gone
    train.kill_group(proc)


@pytest.mark.parametrize("refusal", [PermissionError, ProcessLookupError])
def test_killing_a_group_the_system_says_is_gone_is_harmless(
    monkeypatch: pytest.MonkeyPatch, refusal: type[OSError]
) -> None:
    """Linux says a gone group is gone (ProcessLookupError); macOS refuses
    one whose processes ended but weren't waited for (PermissionError)."""

    def killpg(pid: int, sig: int) -> None:
        raise refusal

    monkeypatch.setattr(train.os, "killpg", killpg)
    proc = subprocess.Popen(("true",), start_new_session=True)
    train.kill_group(proc)
    proc.wait()


HELPER = "perl -MPOSIX -e 'POSIX::setsid(); sleep 12' >&2 &"


def test_a_git_call_to_github_whose_helper_holds_its_output_gives_no_answer_within_its_limit(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A helper in a session of its own outlives the killed call and keeps
    stderr open: the call still ends within its time limit and the drain."""
    stub_git(world.base / "git-stub", monkeypatch, "fetch*", f"{HELPER} exec sleep 12")
    monkeypatch.setattr(train, "DRAIN_S", 1)
    started = time.monotonic()
    with pytest.raises(NoAnswer) as unanswered:
        train.run("git", "fetch", "-q", "origin", cwd=world.root)
    assert str(unanswered.value) == "`git fetch -q` gave no answer in 0.5 s"
    assert time.monotonic() - started < 6


def test_a_local_git_call_whose_helper_holds_its_output_stops_after_the_drain(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_git(world.base / "git-stub", monkeypatch, "rev-parse*", f"{HELPER} echo abc; exit")
    monkeypatch.setattr(train, "DRAIN_S", 1)
    started = time.monotonic()
    with pytest.raises(Stop) as stopped:
        train.run("git", "rev-parse", "HEAD", cwd=world.root)
    assert str(stopped.value) == "`git rev-parse HEAD` ended, but its output stayed open past 1 s"
    assert time.monotonic() - started < 6
    # The readers the helper still holds are daemon threads: they never keep the train's process alive.
    held = [t for t in threading.enumerate() if t.name == "git output"]
    assert held and all(t.daemon for t in held)


def test_a_git_call_closes_the_copies_of_its_pipes(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    # Each copy is closed after it was made: Popen's own closes may have freed the same numbers before.
    events: list[tuple[str, int]] = []
    dup, close = os.dup, os.close

    def copy(fd: int) -> int:
        events.append(("copy", dup(fd)))
        return events[-1][1]

    def shut(fd: int) -> None:
        events.append(("close", fd))
        close(fd)

    monkeypatch.setattr(train.os, "dup", copy)
    monkeypatch.setattr(train.os, "close", shut)
    train.run("git", "rev-parse", "HEAD", cwd=world.root)
    copies = [(i, fd) for i, (kind, fd) in enumerate(events) if kind == "copy"]
    assert len(copies) == 2
    assert all(("close", fd) in events[i + 1 :] for i, fd in copies), events


def test_a_git_call_interrupted_while_it_runs_is_killed(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl-C while git runs: its process group is killed, so leaving the
    call (which waits for the process) takes no longer than the kill."""
    stub_git(world.base / "git-stub", monkeypatch, "rev-parse*", "exec sleep 12")
    wait = subprocess.Popen.wait
    interrupted: list[bool] = []

    def interrupt(proc: subprocess.Popen, timeout: float | None = None) -> int:
        if not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt
        return wait(proc, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt)
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        train.run("git", "rev-parse", "HEAD", cwd=world.root)
    assert time.monotonic() - started < 6


def test_a_helper_holding_a_git_calls_output_never_holds_the_trains_exit(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The threads that read a call's output never keep the train's
    process alive after it is done."""
    stub_git(world.base / "git-stub", monkeypatch, "rev-parse*", f"{HELPER} echo abc; exit")
    script = (
        "from merge_train import train\n"
        "train.DRAIN_S = 0.5\n"
        "try:\n"
        f"    train.run('git', 'rev-parse', 'HEAD', cwd={str(world.root)!r})\n"
        "except train.Stop as stop:\n"
        "    print(stop)\n"
    )
    package = Path(train.__file__).resolve().parent.parent
    env = {**os.environ, "PYTHONPATH": str(package)}
    started = time.monotonic()
    command = (sys.executable, "-c", script)
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30, check=False)
    assert "stayed open" in done.stdout, done.stdout + done.stderr
    assert time.monotonic() - started < 8


def test_a_branch_delete_that_hangs_ends_the_cleanup_and_says_so(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    wt = world.pr(7, "a", "a.txt", "A\n")
    stub_git(world.base / "git-stub", monkeypatch, "push -q origin --delete*", "exec sleep 12")
    train.clean_up(wt, "feat/a", 7)
    assert world.gh.said[-1] == "#7 cleanup stopped: `git push -q` gave no answer in 0.5 s"


def test_a_train_branch_delete_that_hangs_is_said_and_the_batch_goes_on(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_git(world.base / "git-stub", monkeypatch, "push -q origin --delete*", "exec sleep 12")
    assert GitHubBatch(dry_run=False).drop("train/x") is None
    assert world.gh.said[-1] == "couldn't delete train/x: `git push -q` gave no answer in 0.5 s"


def test_a_refused_train_branch_delete_says_gits_message(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    stub_git(world.base / "git-stub", monkeypatch, "push -q origin --delete*", "echo 'error: refused' >&2; exit 1")
    assert GitHubBatch(dry_run=False).drop("train/x") is None
    assert world.gh.said[-1] == "couldn't delete train/x: error: refused"


def train_branches(world: World) -> list[str]:
    return [b for b in git(world.origin, "branch", "--format=%(refname:short)").split() if b.startswith("train/")]


def test_a_batch_push_that_hangs_before_it_reaches_github_stops_the_batch(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    stub_git(world.base / "git-stub", monkeypatch, "push -q origin *:refs/heads/train/*", "exec sleep 12")
    with pytest.raises(Stop) as stopped:
        batch(world, [1, 2])
    assert re.fullmatch(r"GitHub's head of train/\S+ isn't the built commit", str(stopped.value)), stopped.value
    assert any(
        re.fullmatch(r"`git push -q` gave no answer in 0\.5 s; reading train/\S+'s head", s) for s in world.gh.said
    )
    assert [world.gh.prs[n].state for n in (1, 2)] == ["OPEN", "OPEN"]
    assert not any("couldn't delete" in s for s in world.gh.said), world.gh.said


BYPASSED = "echo 'remote: Bypassed rule violations for refs/heads/train' >&2"


def test_a_batch_push_that_bypassed_a_rule_leaves_no_train_branch(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The branch is recorded before its push, so the stop deletes it."""
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    stub_git(world.base / "git-stub", monkeypatch, "push -q origin *:refs/heads/train/*", f'"$REAL" "$@"; {BYPASSED}')
    with pytest.raises(Stop) as stopped:
        batch(world, [1, 2])
    assert re.fullmatch(r"push of train/\S+ failed or bypassed a rule: remote: Bypassed .*", str(stopped.value))
    assert train_branches(world) == []


def test_a_batch_push_that_bypassed_a_rule_then_hung_stops_the_batch(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    hang = f'"$REAL" "$@"; {BYPASSED}; exec sleep 12'
    stub_git(world.base / "git-stub", monkeypatch, "push -q origin *:refs/heads/train/*", hang)
    with pytest.raises(Stop) as stopped:
        batch(world, [1, 2])
    assert re.fullmatch(r"the push of train/\S+ bypassed a rule, then gave no answer", str(stopped.value)), stopped
    assert train_branches(world) == []
    assert [world.gh.prs[n].state for n in (1, 2)] == ["OPEN", "OPEN"]


def test_a_refused_batch_push_stops_the_batch_with_the_end_of_gits_message(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    refuse = "head -c 100 /dev/zero | tr '\\0' x >&2; head -c 300 /dev/zero | tr '\\0' y >&2; exit 1"
    stub_git(world.base / "git-stub", monkeypatch, "push -q origin *:refs/heads/train/*", refuse)
    with pytest.raises(Stop) as stopped:
        batch(world, [1, 2])
    assert re.fullmatch(r"push of train/\S+ failed or bypassed a rule: y{300}", str(stopped.value)), stopped.value
    assert not any("couldn't delete" in s for s in world.gh.said), world.gh.said


def test_a_batch_push_that_reached_github_and_then_hung_lands_the_batch(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.pr(1, "a", "a.txt", "A\n", draft=False)
    world.pr(2, "b", "b.txt", "B\n", draft=False)
    stub_git(world.base / "git-stub", monkeypatch, "push -q origin *:refs/heads/train/*", '"$REAL" "$@"; exec sleep 12')
    receipt, _ = batch(world, [1, 2])
    assert json.loads(receipt.path.read_text())["outcome"] == "landed"
    assert any(
        re.fullmatch(r"`git push -q` gave no answer in 0\.5 s; reading train/\S+'s head", s) for s in world.gh.said
    )
    assert train_branches(world) == []


def test_main_unreadable_while_armed_is_said_once(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    monkeypatch.setattr(train, "say", said.append)
    monkeypatch.setattr(train, "main_tip", lambda wt: None)
    events = train.ArmedListener(7, world.root, "b" * 40)
    for _ in range(3):
        events.wait_watching(200)
    assert [line for line in said if "main" in line] == [
        "#7: can't read main's tip while it is armed; the train goes on reading it"
    ]


def test_a_failed_read_of_mains_tip_neither_ends_the_wait_early_nor_calls_main_moved(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: list[str] = []
    monkeypatch.setattr(train, "say", said.append)
    monkeypatch.setattr(train, "main_tip", lambda wt: None)
    events = train.ArmedListener(7, world.root, "b" * 40)
    for waits in range(1, 4):
        events.wait_watching(200)
        assert world.gh.clock.monotonic() == 200 * waits
    assert events.moved is None
    assert said.count("#7: can't read main's tip while it is armed; the train goes on reading it") == 1


# --- mutation round (#63) ---------------------------------------------------------


def move_before_arming(world: World, times: int) -> list[str]:
    """Someone merges a PR (#9, then #10, …) to main at the first read of each
    of #7's first `times` tested heads, before its merge is armed."""
    moved: list[str] = []
    heads: list[str] = []

    def read(gh: FakeGitHub, number: int) -> None:
        pr = gh.prs[7]
        if number != 7 or armed_calls(gh) or gh.head(pr) in heads:
            return
        heads.append(gh.head(pr))
        if len(moved) < times:
            moved.append(world.merge_by_hand(f"m{len(moved)}.txt", 9 + len(moved), "alice"))

    world.gh.on_read = read
    return moved


def test_main_moving_before_the_arming_holds_the_tested_head_and_lands_again_as_a_second_landing(
    world: World,
) -> None:
    first = git(world.pr(7, "a", "a.txt", "A\n"), "rev-parse", "HEAD")
    moves = move_before_arming(world, 1)
    assert train.main(["a"]) == 0, world.gh.said
    (moved,) = moves
    second = world.gh.prs[7].head
    assert second != first
    assert world.gh.status(first) == (
        "failure",
        f"held: main moved to {moved[:9]} before the merge was armed; landing it again",
    )
    assert world.gh.statuses[second][0] == ("pending", "landing again after a merge outside the train")
    assert (
        f"#7: main moved to {moved[:9]} before the merge was armed; landing it again on the new main" in world.gh.said
    )


def test_main_moving_twice_before_the_arming_stops_with_nothing_armed(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    moves = move_before_arming(world, 2)
    assert train.main(["a"]) == 1
    _, second = moves
    assert stopped_with(world, f"#7: main moved again, to {second[:9]}, before the merge was armed"), world.gh.said
    assert not armed_calls(world.gh)


@pytest.mark.parametrize("flag", ["--coderabbit", "--fixes-main"])
def test_the_second_landing_after_a_move_before_the_arming_keeps_the_trains_flags(
    world: World, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    wt = world.pr(7, "a", "a.txt", "A\n")
    first = git(wt, "rev-parse", "HEAD")
    reviewed: list[str] = []
    if flag == "--coderabbit":

        def review(pr: int, tested: str) -> None:
            reviewed.append(tested)
            if len(reviewed) == 1:
                world.merge_by_hand("m.txt", 9, "alice")

        monkeypatch.setattr(train, "await_coderabbit", review)
    else:
        monkeypatch.setattr(train, "await_coderabbit", lambda pr, tested: reviewed.append(tested))
        world.gh.attempts = [(green_run(job(CHECK, conclusion="failure")), "failure")]
        move_before_arming(world, 1)
    assert train.main([flag, "a"]) == 0, world.gh.said
    assert world.gh.prs[7].state == "MERGED"
    assert world.gh.prs[7].head != first
    assert reviewed == ([first, world.gh.prs[7].head] if flag == "--coderabbit" else [])


def test_main_moving_as_the_merge_is_armed_is_seen_before_any_read_of_the_pr(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]
    answer = world.gh.answer

    def move_on_arming(args: tuple[str, ...]) -> object:
        got = answer(args)
        if args[:4] == ("pr", "merge", "7", "--auto") and sum(map(is_arm, world.gh.calls)) == 1:
            world.merge_by_hand("m.txt", 9, "alice")
        return got

    def disarm(gh: FakeGitHub, number: int) -> None:
        gh.prs[7].checks = None

    monkeypatch.setattr(world.gh, "answer", move_on_arming)
    world.gh.on_disarm = disarm
    assert train.main(["a"]) == 0, world.gh.said
    calls = world.gh.calls
    armed = next(i for i, call in enumerate(calls) if is_arm(call))
    assert DISARM in calls[armed:]
    between = calls[armed + 1 : calls.index(DISARM)]
    assert not any(call[1:3] == ("api", "graphql") for call in between), between


def test_a_merge_asked_is_waited_for_when_main_moves_before_github_merges_it(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stacked PR's merge was asked; someone merges to main before GitHub
    merges #7, and main's watch sees the move before any read of #7 says it
    merged: the train waits for the merge and its tree check names the move."""
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.arm_fails[7] = "stack"
    gh = world.gh
    asked: list[tuple[str, str]] = []
    moved: list[str] = []
    reads_after: list[int] = []

    def accept(number: int, rest: list[str]) -> object:
        asked.append((gh.field(rest, "sha") or "", (gh.field(rest, "commit_title") or "").removesuffix(" (#7)")))
        moved.append(world.merge_by_hand("m.txt", 9, "alice"))
        return {}

    def read(fake: FakeGitHub, number: int) -> None:
        if number == 7 and asked and fake.prs[7].state == "OPEN":
            reads_after.append(number)
            if len(reads_after) == 2:
                fake.squash(fake.prs[7], *asked[0])

    monkeypatch.setattr(gh, "rest_merge", accept)
    # Main's watch sees nothing during a wait: the move shows at the next look.
    monkeypatch.setattr(train.ArmedListener, "wait_watching", lambda self, timeout: train.time.sleep(timeout))
    gh.on_read = read
    assert train.main(["a"]) == 1
    (outside,) = moved
    assert stopped_with(
        world,
        f"#7 merged, but main's tree differs from the tested one: main moved outside the train to {outside[:9]} "
        "(#9, merged by alice) before the merge; check before the next",
    ), gh.said


def test_main_unreadable_while_armed_still_lands_the_pr(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]
    reads: list[int] = []

    def pass_on_the_second_read(gh: FakeGitHub, number: int) -> None:
        if number == 7 and gh.prs[7].auto_merge:
            reads.append(number)
            if len(reads) == 2:
                gh.prs[7].checks = None

    monkeypatch.setattr(train, "main_tip", lambda wt: None)
    world.gh.on_read = pass_on_the_second_read
    assert train.main(["a"]) == 0, world.gh.said
    assert "#7 merged; main holds the tested tree" in world.gh.said
    assert world.gh.said.count("#7: can't read main's tip while it is armed; the train goes on reading it") == 1


def test_a_second_outside_merge_whose_turn_off_fails_says_main_moved_again(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    moves = world.move_main_while_armed(2)

    def refuse_the_second(gh: FakeGitHub, number: int) -> None:
        if gh.calls.count(DISARM) == 2:
            gh.disarm_fails.add(7)

    world.gh.on_disarm = refuse_the_second
    assert train.main(["a"]) == 1
    _, second = moves
    assert stopped_with(
        world,
        f"#7: main moved outside the train again, to {second[:9]}, and turning its auto-merge off failed "
        "(`gh pr merge` failed: GraphQL: Something went wrong); nothing was pushed",
    ), world.gh.said


def test_a_turn_off_whose_pr_cant_be_read_says_it_reads_it_again(world: World) -> None:
    world.pr(7, "a", "a.txt", "A\n")
    world.move_main_while_armed(1)
    world.gh.unreadable.add(7)
    assert train.main(["a"]) == 1
    assert "couldn't read #7's merge; retrying" in world.gh.said


# main's tip, read from origin with git


def an_origin(tmp_path: Path) -> tuple[Path, Path]:
    origin, clone = tmp_path / "origin.git", tmp_path / "clone"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    git(clone, "commit", "-q", "--allow-empty", "-m", "one")
    return origin, clone


@pytest.mark.parametrize("other", ["a/refs/heads/main", "topic/refs/heads/main"], ids=["before", "after"])
def test_mains_tip_is_mains_full_commit_id_beside_a_branch_whose_name_ends_in_main(tmp_path: Path, other: str) -> None:
    """`git ls-remote origin refs/heads/main` lists that branch too, sorted
    by name before or after main."""
    _, clone = an_origin(tmp_path)
    main = git(clone, "rev-parse", "HEAD")
    git(clone, "push", "-q", "origin", "HEAD:refs/heads/main")
    git(clone, "commit", "-q", "--allow-empty", "-m", "two")
    git(clone, "push", "-q", "origin", f"HEAD:refs/heads/{other}")
    assert train.main_tip(clone) == main


def test_mains_tip_is_unknown_on_an_origin_without_main(tmp_path: Path) -> None:
    _, clone = an_origin(tmp_path)
    git(clone, "push", "-q", "origin", "HEAD:refs/heads/other")
    assert train.main_tip(clone) is None


def test_mains_tip_is_unknown_when_origin_cant_be_reached(tmp_path: Path) -> None:
    _, clone = an_origin(tmp_path)
    git(clone, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    assert train.main_tip(clone) is None


def test_mains_tip_is_unknown_when_the_read_fails_after_printing_a_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim = tmp_path / "bin" / "git"
    shim.parent.mkdir()
    shim.write_text(f"#!/bin/sh\nprintf '{'c' * 40}\\trefs/heads/main\\n'\nexit 1\n")
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{shim.parent}:{os.environ['PATH']}")
    assert train.main_tip(tmp_path) is None


# whether main's new tip is the PR's own squash, read with git


def own_world(world: World) -> tuple[Path, str, str]:
    """#7's worktree, the main it was tested on, and its tested head."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    return wt, git(wt, "rev-parse", "origin/main"), git(wt, "rev-parse", "HEAD")


def test_the_prs_own_squash_is_its_own_merge_though_the_worktree_never_fetched_it(world: World) -> None:
    wt, base, tested = own_world(world)
    pr = world.gh.prs[7]
    squash = world.gh.squash(pr, tested, pr.title)
    assert train.own_merge(wt, squash, base, tested) is True


def test_a_commit_on_the_tested_main_with_another_tree_isnt_the_prs_own_merge(world: World) -> None:
    wt, base, tested = own_world(world)
    assert train.own_merge(wt, world.merge_by_hand("m.txt", 9, "alice"), base, tested) is False


def test_the_tested_tree_on_another_main_isnt_the_prs_own_merge(world: World) -> None:
    wt, base, tested = own_world(world)
    other = world.merge_by_hand("m.txt", 9, "alice")
    same_tree = git(world.origin, "commit-tree", f"{tested}^{{tree}}", "-p", other, "-m", "the tested tree")
    git(world.origin, "update-ref", "refs/heads/main", same_tree)
    assert train.own_merge(wt, same_tree, base, tested) is False


def test_a_commit_with_no_parent_isnt_the_prs_own_merge(world: World) -> None:
    wt, base, tested = own_world(world)
    root = git(world.origin, "commit-tree", f"{tested}^{{tree}}", "-m", "no parent")
    git(world.origin, "update-ref", "refs/heads/main", root)
    assert train.own_merge(wt, root, base, tested) is False


def test_the_prs_own_merge_is_read_from_origin_when_its_branch_tracks_another_remote(world: World) -> None:
    wt, base, tested = own_world(world)
    fork = world.base / "fork.git"
    git(world.base, "clone", "-q", "--bare", str(world.origin), str(fork))
    git(wt, "remote", "add", "fork", str(fork))
    git(wt, "fetch", "-q", "fork")
    git(wt, "branch", "-q", "--set-upstream-to=fork/feat/a")
    pr = world.gh.prs[7]
    squash = world.gh.squash(pr, tested, pr.title)
    assert train.own_merge(wt, squash, base, tested) is True


# --- second review round (Rereview63) ---------------------------------------------


def test_a_wait_after_main_has_moved_sleeps_its_time_rather_than_reading_main_again_at_once(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stacked PR whose merge was asked keeps waiting after main moved:
    each wait still takes its time, reading main's tip once a minute."""
    reads: list[float] = []

    def moved(wt: Path) -> str:
        reads.append(world.gh.clock.monotonic())
        return "c" * 40

    monkeypatch.setattr(train, "main_tip", moved)
    events = train.ArmedListener(7, world.root, "b" * 40)
    events.wait_watching(200)
    assert events.moved == "c" * 40
    start, before = world.gh.clock.monotonic(), len(reads)
    events.wait_watching(200)
    assert world.gh.clock.monotonic() - start == 200
    assert len(reads) - before <= 200 // train.MAIN_WATCH_S + 1


def test_the_prs_own_squash_seen_on_main_before_github_says_merged_is_waited_for(world: World) -> None:
    """main's watch sees #7's squash before GitHub's API says #7 merged: the
    train reads the PR until it says merged, with #7 still counted armed,
    then checks main's tree; no false "tree differs" stop."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    gh = world.gh
    gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]
    clock, sleep = gh.clock, gh.clock.sleep
    lag: list[str] = []
    armed_while_lagging: list[bool] = []

    def sleep_then_squash(seconds: float) -> None:
        sleep(seconds)
        pr = gh.prs[7]
        if pr.auto_merge and pr.state == "OPEN" and not lag:
            lag.append(gh.squash(pr, gh.head(pr), pr.title))
            pr.state, pr.merge_commit = "OPEN", None  # the API doesn't show the merge yet

    def read(fake: FakeGitHub, number: int) -> None:
        if number == 7 and lag and fake.prs[7].state == "OPEN":
            armed_while_lagging.append(7 in train._armed)
            if len(armed_while_lagging) == 2:
                fake.prs[7].state, fake.prs[7].merge_commit, fake.prs[7].auto_merge = "MERGED", lag[0], False

    clock.sleep = sleep_then_squash
    gh.on_read = read
    tested = git(wt, "rev-parse", "HEAD")
    assert train.main(["a"]) == 0, gh.said
    assert armed_while_lagging == [True, True]
    assert "#7 merged; main holds the tested tree" in gh.said
    assert DISARM not in gh.calls
    assert gh.status(tested) == ("success", "admitted for merge")


def test_a_pr_lands_beside_a_branch_whose_name_ends_in_its_own(world: World) -> None:
    """`git ls-remote origin refs/heads/feat/a` also lists a/refs/heads/feat/a,
    sorted first: the push's lease is still on the PR's own head."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    world.gh.push_to("main", "m.txt", "m\n", "main moves")
    git(wt, "commit", "-q", "--allow-empty", "-m", "another")
    git(wt, "push", "-q", "origin", "HEAD:refs/heads/a/refs/heads/feat/a")
    git(wt, "reset", "-q", "--hard", "HEAD~1")
    assert train.main(["a"]) == 0, world.gh.said
    assert "#7 merged; main holds the tested tree" in world.gh.said


def test_a_batchs_read_of_mains_tip_is_mains_own_beside_a_branch_named_a_refs_heads_main(world: World) -> None:
    """#73's re-read before a direct merge: a branch sorting before main
    whose name ends in /refs/heads/main never reads as main's tip."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    git(wt, "push", "-q", "origin", "HEAD:refs/heads/a/refs/heads/main")
    assert GitHubBatch(dry_run=False).main_head() == world.main()


def test_a_pr_github_merged_before_an_outside_merge_keeps_its_admitted_status(world: World) -> None:
    """GitHub squashed #7 onto the tested main, then someone merged to main,
    both before main's watch looked: the turn-off finds #7 merged, main's
    tree check passes, and #7's head is never marked held."""
    wt = world.pr(7, "a", "a.txt", "A\n")
    gh = world.gh
    gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]
    sleep = gh.clock.sleep

    def sleep_then_squash_and_move(seconds: float) -> None:
        sleep(seconds)
        pr = gh.prs[7]
        if pr.auto_merge and pr.state == "OPEN":
            pr.checks = None
            gh.squash(pr, gh.head(pr), pr.title)
            world.merge_by_hand("m.txt", 9, "alice")

    gh.clock.sleep = sleep_then_squash_and_move
    tested = git(wt, "rev-parse", "HEAD")
    assert train.main(["a"]) == 0, gh.said
    assert "#7 merged; main holds the tested tree" in gh.said
    assert [state for state, _ in gh.statuses[tested]] == ["pending", "success"]


def test_an_armed_wait_with_main_unmoved_takes_its_whole_time(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "main_tip", lambda wt: "b" * 40)
    events = train.ArmedListener(7, world.root, "b" * 40)
    events.wait_watching(train.MAIN_WATCH_S + 0.5)
    assert world.gh.clock.monotonic() == train.MAIN_WATCH_S + 0.5
    assert events.moved is None


@pytest.mark.parametrize(("alive", "poll"), [(True, train.FALLBACK_POLL_S), (False, train.POLL_S)], ids=["up", "down"])
def test_an_armed_pr_is_read_every_ten_minutes_with_events_else_every_90_s(
    world: World, monkeypatch: pytest.MonkeyPatch, alive: bool, poll: int
) -> None:
    """With the event listener up, a read of the PR is only a safety net for
    a missed event; with it down, reads are the train's only way to see the merge."""
    world.pr(7, "a", "a.txt", "A\n")
    world.gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]
    clock = world.gh.clock
    reads: list[float] = []

    def pass_on_the_second_read(gh: FakeGitHub, number: int) -> None:
        if number == 7 and gh.prs[7].auto_merge:
            reads.append(clock.monotonic())
            if len(reads) == 2:
                gh.prs[7].checks = None

    monkeypatch.setattr(train.Listener, "alive", property(lambda self: alive))
    # No event and main never moves: each wait takes its whole time.
    monkeypatch.setattr(train.ArmedListener, "wait_watching", lambda self, timeout: train.time.sleep(timeout))
    world.gh.on_read = pass_on_the_second_read
    assert train.main(["a"]) == 0, world.gh.said
    assert reads[1] - reads[0] == poll
