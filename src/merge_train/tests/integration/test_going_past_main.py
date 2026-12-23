"""The train going past main's unfinished CI on what the merged pull request's
own run proves (#93), against real git: a bare origin the fake GitHub squashes
into, so the commits, parents and trees are the ones a merge makes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from train_fakes import (
    CHECK_MAC,
    MAIN_GREEN,
    MAIN_RED,
    MAIN_WAITING,
    NOW,
    PROOF_STEPS,
    FakeGitHub,
    World,
    git,
    green_run,
    job,
    passed_checks,
    ran_jobs,
    step,
    turns,
)

from merge_train import train
from merge_train.train import GitHubBatch, Receipt, Stop, land, land_batch

RELEASE = "Release-build tests (no default features)"
UBUNTU = "Check (ubuntu-latest)"


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    """Three PRs, #7 to #9, in worktrees a to c; main's macOS check never
    gets a runner on the commit #7 merges as, nor on #8's."""
    made = World(tmp_path, monkeypatch)
    monkeypatch.setattr(train, "PROOF_STEPS", PROOF_STEPS)
    for number, name in ((7, "a"), (8, "b"), (9, "c")):
        made.pr(number, name, f"{name}.txt", f"{name.upper()}\n")
    made.gh.main_after = {7: lambda now: MAIN_WAITING, 8: lambda now: MAIN_WAITING}
    return made


def merge_of(world: World, number: int) -> str:
    commit = world.gh.prs[number].merge_commit
    assert commit is not None
    return commit


def receipts(world: World) -> list[dict]:
    found = sorted((world.base / "state" / "receipts").glob("*-proven-*.json"))
    return [json.loads(path.read_text()) for path in found]


def waits(world: World) -> list[str]:
    return [line for line in world.gh.said if "waits for main's CI" in line]


def armed(world: World, number: int) -> bool:
    return any(call[1:5] == ("pr", "merge", str(number), "--auto") for call in world.gh.calls)


def unpassed(world: World, number: int) -> str:
    return (
        f"main's CI didn't pass on {merge_of(world, number)[:9]}, which the train went past on its pull "
        "request's own checks; fix it or rerun it first"
    )


def evidence_reads(world: World) -> int:
    """How often the train read which PR merged as a commit, the first read of what may prove it."""
    return sum(any("timelineItems" in arg for arg in call) for call in world.gh.calls)


def hold_checks(world: World, number: int) -> None:
    """The PR's required checks still run, so GitHub doesn't merge it."""
    world.gh.prs[number].checks = [{**c, "conclusion": None} for c in passed_checks(number)]


def test_the_next_pr_goes_past_a_check_the_merged_one_passed_on_the_same_files(world: World) -> None:
    land("a")
    before = world.gh.clock.monotonic()
    land("b")
    first = merge_of(world, 7)
    assert world.gh.clock.monotonic() == before
    assert world.gh.prs[8].state == "MERGED"
    assert waits(world) == []
    assert (
        f"#8 doesn't wait for {CHECK_MAC} on main's {first[:9]}: run 907 of #7 passed it on the same files"
        in world.gh.said
    )
    [receipt] = receipts(world)
    at = receipt.pop("at")
    assert datetime.fromisoformat(at).tzinfo is not None
    assert receipt == {
        "format": 1,
        "kind": "proven-checks",
        "pr": 8,
        "base": first,
        "checks": [{"check": CHECK_MAC, "pr": 7, "run": 907}],
    }
    [path] = (world.base / "state" / "receipts").glob("*-proven-*.json")
    assert path.name.endswith(f"-{first[:9]}-proven-8.json")
    assert f"receipt {path}" in world.gh.said


def test_a_third_pr_waits_until_the_commit_before_its_base_is_green_on_main(world: World) -> None:
    """C2 is proven, but it stands on C1, still unfinished: going past both
    would let a second PR land before C1's failure shows."""
    world.gh.main_after[7] = turns(900, MAIN_GREEN)
    land("a")
    land("b")
    assert world.gh.clock.monotonic() == 0
    land("c")
    first, second = merge_of(world, 7)[:9], merge_of(world, 8)
    assert 900 <= world.gh.clock.monotonic() <= 900 + train.POLL_S
    assert waits(world) == [f"#9 waits for main's CI on {second[:9]}"]
    said = (
        f"main's CI on {first}, the commit before {second[:9]}, isn't known to have passed: "
        f"the train waits for {second[:9]}'s own"
    )
    assert world.gh.said.count(said) == 1
    assert (second, said) in train._said
    assert [r["base"] for r in receipts(world)] == [merge_of(world, 7), second]
    assert evidence_reads(world) == 2  # C1's and C2's, each kept once read


def test_two_unfinished_commits_hold_the_third_pr_to_the_deadline(world: World) -> None:
    land("a")
    land("b")
    with pytest.raises(Stop, match=r"hasn't finished after 90 min"):
        land("c")
    assert not armed(world, 9)


def unproven_steps(world: World) -> str:
    skipped = job(CHECK_MAC, steps=[step("just test"), step("Run the service contract", "skipped")])
    world.gh.prs[7].ci_jobs = ran_jobs(skipped)
    return f"{CHECK_MAC} didn't run the step 'Run the service contract' in run 907"


def retargeted(world: World) -> str:
    world.gh.prs[7].retargeted = ["2026-12-16T14:30:00Z"]
    return "whether #7 was based on main when run 907 began can't be told"


def other_files(world: World) -> str:
    """GitHub lands #7 with a change its head never had."""
    world.gh.tamper.add(7)
    return "main's files differ from #7's head"


def old_run(world: World) -> str:
    world.gh.prs[7].merged_at = "2026-12-18T10:01:01Z"
    return f"{CHECK_MAC} didn't finish in run 907 within the 24 h before the merge"


def branch_reused(world: World) -> str:
    world.gh.open_pr(3, "feat/a", state="CLOSED")
    return "another pull request had #7's branch"


@pytest.mark.parametrize("spoil", [unproven_steps, retargeted, other_files, old_run, branch_reused])
def test_a_check_that_isnt_proven_is_waited_for_and_the_log_says_why(world: World, spoil) -> None:
    why = spoil(world)
    world.gh.main_after[7] = turns(1800, MAIN_GREEN)
    if spoil is other_files:
        with pytest.raises(Stop, match="main's tree differs"):
            land("a")
    else:
        land("a")
    land("b")
    first = merge_of(world, 7)[:9]
    assert world.gh.clock.monotonic() >= 1800
    assert waits(world) == [f"#8 waits for main's CI on {first}"]
    said = f"{CHECK_MAC} on main's {first} isn't proven by its pull request, so the train waits for it: {why}"
    assert world.gh.said.count(said) == 1
    assert (merge_of(world, 7), said) in train._said
    assert receipts(world) == []
    assert evidence_reads(world) == 1


def test_a_merge_github_doesnt_list_yet_is_read_again_at_the_next_look(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    land("a")
    listed = train.merged_prs
    monkeypatch.setattr(train, "merged_prs", lambda commit: listed(commit) if world.gh.clock.monotonic() else [])
    land("b")
    assert world.gh.clock.monotonic() == train.POLL_S


def test_a_merged_pr_with_no_ci_run_is_read_without_its_jobs(world: World) -> None:
    world.gh.prs[7].ci = {"id": None}
    land("a")
    found = train.read_evidence(merge_of(world, 7))
    assert found is not None
    assert found.jobs == []
    assert train.prove(found, CHECK_MAC, ("just test",)) == "#7 has no CI run on its head"


def test_a_head_behind_the_main_it_merged_onto_proves_nothing(world: World) -> None:
    """An empty change to main first: #7's head lacks that commit though its files are main's."""
    git(world.root, "commit", "-q", "--allow-empty", "-m", "empty")
    git(world.root, "push", "-q", "origin", "HEAD:refs/heads/main")
    wt = world.root / ".worktrees" / "a"
    world.gh.squash(world.gh.prs[7], git(wt, "rev-parse", "HEAD"), "a")
    git(world.root, "fetch", "-q", "origin")
    found = train.read_evidence(merge_of(world, 7))
    assert found is not None
    assert (found.tree, found.contains) == (found.head_tree, False)
    assert train.prove(found, CHECK_MAC, ("just test",)) == "#7's head lacks the main it merged onto"


@pytest.mark.parametrize("read", ["merged", "last", "own_runs", "own_jobs"])
def test_a_failed_read_is_no_proof_and_is_read_again_at_the_next_look(world: World, read: str) -> None:
    land("a")
    world.gh.failing[read] = 1
    land("b")
    first = merge_of(world, 7)[:9]
    assert world.gh.clock.monotonic() == train.POLL_S
    assert waits(world) == [f"#8 waits for main's CI on {first}"]
    unread = f"couldn't read what may prove main's {first}; the train waits for its CI"
    assert world.gh.said.count(unread) == 1
    assert (merge_of(world, 7), unread) in train._said
    assert world.gh.prs[8].state == "MERGED"


def test_a_git_read_that_fails_is_no_proof(world: World) -> None:
    land("a")
    world.gh.prs[7].head = "d" * 40  # a head no git here or on GitHub has
    assert train.read_evidence(merge_of(world, 7)) is None


def test_a_check_with_no_steps_named_is_always_waited_for(world: World) -> None:
    waiting = ("in_progress", "", green_run(job(CHECK_MAC, "queued", None), job(RELEASE, "queued", None)))
    released = green_run(job(CHECK_MAC, "queued", None))
    world.gh.main_after[7] = turns(900, ("in_progress", "", released), waiting)
    land("a")
    land("b")
    assert 900 <= world.gh.clock.monotonic() <= 900 + train.POLL_S
    assert waits(world) == [f"#8 waits for main's CI on {merge_of(world, 7)[:9]}"]
    [receipt] = receipts(world)
    assert [c["check"] for c in receipt["checks"]] == [CHECK_MAC]


def test_with_no_steps_named_the_train_waits_as_before_and_reads_nothing_more(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "PROOF_STEPS", {})
    world.gh.main_after[7] = turns(1800, MAIN_GREEN)
    land("a")
    land("b")
    assert world.gh.clock.monotonic() >= 1800
    assert not any("/actions/workflows/" in arg or "timelineItems" in arg for call in world.gh.calls for arg in call)


def test_a_job_that_timed_out_on_main_is_never_gone_past(world: World) -> None:
    """GitHub ends a job past its limit as canceled: neither red nor unfinished."""
    late = job(CHECK_MAC, conclusion="cancelled", id=4, runner_name="mac-1", steps=[step("just test")])
    world.gh.main_after[7] = lambda now: ("completed", "failure", green_run(late))
    land("a")
    with pytest.raises(Stop, match=r"hasn't finished after 90 min"):
        land("b")
    assert not armed(world, 8)


def test_a_main_with_no_ci_run_yet_is_waited_for(world: World) -> None:
    land("a")
    waiting = world.gh.answer

    def no_run(args: tuple[str, ...]) -> object:
        return [] if args[:2] == ("run", "list") and world.gh.clock.monotonic() < 300 else waiting(args)

    world.gh.answer = no_run
    land("b")
    assert world.gh.clock.monotonic() >= 300


# --- main going red -------------------------------------------------------------------


def test_a_check_that_failed_on_main_stops_the_train_though_its_pull_request_passed_it(world: World) -> None:
    land("a")
    world.gh.main_after[7] = lambda now: MAIN_RED
    with pytest.raises(Stop, match=f"main's CI failed on {merge_of(world, 7)[:9]}, the base this PR was tested on"):
        land("b")
    assert not armed(world, 8)


@pytest.mark.parametrize("second", [MAIN_WAITING, MAIN_GREEN], ids=["unfinished", "green"])
def test_main_red_two_commits_back_stops_the_train_before_the_next_pr(world: World, second) -> None:
    """#7 merges as C1, #8 goes past it and merges as C2; #9's wait finds
    C1 red, whatever C2's own CI says."""
    world.gh.main_after = {7: turns(600, MAIN_RED), 8: lambda now: second}
    land("a")
    land("b")
    world.gh.clock.sleep(600)
    with pytest.raises(Stop) as stop:
        land("c")
    assert str(stop.value) == unpassed(world, 7)
    assert not armed(world, 9)
    assert world.gh.prs[9].state == "OPEN"


def test_main_going_red_while_a_pr_is_armed_stops_the_train_and_turns_its_merge_off(world: World) -> None:
    world.gh.main_after[7] = turns(600, MAIN_RED)
    hold_checks(world, 8)
    assert train.main(["a", "b"]) == 1
    assert 600 <= world.gh.clock.monotonic() <= 600 + train.POLL_S
    assert (world.gh.prs[8].state, world.gh.prs[8].auto_merge) == ("OPEN", False)
    assert "#8: auto-merge turned off" in world.gh.said
    assert any(line.startswith(f"STOP: {unpassed(world, 7)}") for line in world.gh.said)
    assert not any("hadn't finished when the train ended" in line for line in world.gh.said)


@pytest.mark.parametrize("failed_reads", [0, 1])
def test_main_going_red_after_the_wait_and_before_the_arming_never_arms_the_pr(world: World, failed_reads: int) -> None:
    """A failed read there is read again: unknown never arms."""
    world.gh.main_after[7] = turns(600, MAIN_RED)
    land("a")

    def slow_read(gh: FakeGitHub, number: int) -> None:
        if number == 8 and gh.clock.elapsed < 700:
            gh.clock.elapsed = 700.0
            gh.failing["runs"] = failed_reads

    world.gh.on_read = slow_read
    with pytest.raises(Stop, match="which the train went past"):
        land("b")
    assert world.gh.clock.monotonic() == 700 + failed_reads * train.READ_RETRY_S
    assert not armed(world, 8)


UNREAD = "couldn't read main's CI on a commit the train went past for 15 min"


def test_a_main_that_stays_unread_before_the_arming_stops_the_train(world: World) -> None:
    land("a")

    def main_unread(gh: FakeGitHub, number: int) -> None:
        if number == 8:
            gh.failing_until["runs"] = float("inf")

    world.gh.on_read = main_unread
    with pytest.raises(Stop) as stop:
        land("b")
    assert str(stop.value) == f"{UNREAD}; auto-merge not turned on"
    assert not armed(world, 8)


def test_a_pr_that_merged_as_main_went_red_has_its_tree_checked_and_the_next_one_stops(world: World) -> None:
    """GitHub merged #8 before the train read main's failure: #8 landed, so
    the train checks and cleans it up, and stops before #9."""
    land("a")

    def red_as_it_merges(gh: FakeGitHub, number: int) -> None:
        if number == 8 and gh.prs[8].auto_merge:
            gh.main_after[7] = lambda now: MAIN_RED

    world.gh.on_read = red_as_it_merges
    land("b")
    assert "#8 merged; main holds the tested tree" in world.gh.said
    with pytest.raises(Stop, match="which the train went past"):
        land("c")


def stacked(world: World, number: int) -> None:
    world.gh.arm_fails[number] = "stack"


def test_a_merge_asked_for_by_hand_is_waited_for_though_main_goes_red(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    land("a")
    stacked(world, 8)

    def ask(pr: int, head: str, title: str) -> None:
        """GitHub merges it two reads later; main goes red at once."""
        world.gh.main_after[7] = lambda now: MAIN_RED

        def merges(gh: FakeGitHub, number: int) -> None:
            if gh.clock.monotonic() >= 2 * train.POLL_S and gh.prs[8].state == "OPEN":
                gh.squash(gh.prs[8], head, title)

        world.gh.on_read = merges

    monkeypatch.setattr(train, "merge_async", ask)
    land("b")
    assert world.gh.prs[8].state == "MERGED"


@pytest.mark.parametrize("failed_reads", [0, 2])
def test_main_red_is_seen_before_a_stacked_prs_merge_is_asked(world: World, failed_reads: int) -> None:
    land("a")
    stacked(world, 8)

    def red_once_ready(gh: FakeGitHub, number: int) -> None:
        if any("counts it in a stack" in line for line in gh.said):
            gh.main_after[7] = lambda now: MAIN_RED
            gh.failing.setdefault("runs", failed_reads)

    world.gh.on_read = red_once_ready
    with pytest.raises(Stop, match="which the train went past"):
        land("b")
    assert world.gh.prs[8].state == "OPEN"


def test_a_stacked_prs_merge_is_never_asked_while_main_cant_be_read(world: World) -> None:
    land("a")
    stacked(world, 8)

    def unread_once_ready(gh: FakeGitHub, number: int) -> None:
        if any("counts it in a stack" in line for line in gh.said):
            gh.failing_until["runs"] = float("inf")

    world.gh.on_read = unread_once_ready
    with pytest.raises(Stop) as stop:
        land("b")
    assert str(stop.value) == f"{UNREAD}; the merge not asked for"
    assert world.gh.prs[8].state == "OPEN"


def test_an_armed_pr_is_read_every_90_s_only_while_a_commit_gone_past_is_unfinished(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No event tells the train that main's CI failed; once it passed, events are enough."""
    land("a")
    hold_checks(world, 8)
    slept: list[float] = []

    def wait(self: train.ArmedListener, timeout: float) -> None:
        slept.append(timeout)
        if len(slept) == 1:
            world.gh.main_after[7] = lambda now: MAIN_GREEN
        else:
            world.gh.prs[8].checks = None

    monkeypatch.setattr(train.Listener, "alive", property(lambda self: True))
    monkeypatch.setattr(train.ArmedListener, "wait_watching", wait)
    land("b")
    assert slept == [train.POLL_S, train.FALLBACK_POLL_S]


@pytest.mark.parametrize("before", [MAIN_RED, ("completed", "cancelled", [])], ids=["red", "canceled"])
def test_a_new_train_doesnt_build_past_a_commit_an_earlier_one_went_past(world: World, before) -> None:
    """C1 didn't pass and C2, on it, is unfinished but proven: a train
    started now never went past C1, so it waits for C2's own CI, which tells
    whether the failure is still there."""
    land("a")
    land("b")
    train._past.clear()
    world.gh.main_after = {7: lambda now: before, 8: turns(900, MAIN_GREEN)}
    land("c")
    assert world.gh.clock.monotonic() >= 900


def test_a_commit_gone_past_that_cant_be_read_holds_the_next_pr(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown isn't green: C2 passed, but C1, gone past, may be red."""
    world.gh.main_after[8] = lambda now: MAIN_GREEN
    land("a")
    land("b")
    looked: list[bool] = []
    look = train.look_behind

    def unread_twice() -> bool:
        looked.append(False)
        return look() if len(looked) > 2 else False

    monkeypatch.setattr(train, "look_behind", unread_twice)
    land("c")
    assert world.gh.clock.monotonic() == 2 * train.POLL_S


# --- a job GitHub never started ---------------------------------------------------------


def never_started() -> dict:
    made = datetime.fromtimestamp(NOW - 30 * 60, UTC).isoformat()
    return job(CHECK_MAC, "queued", None, id=3, runner_name=None, created_at=made)


def test_a_job_github_never_started_is_rerun_once_its_run_ends_though_the_train_went_on(world: World) -> None:
    dropped = green_run(never_started())
    ends = turns(600, ("completed", "failure", dropped), ("in_progress", "", dropped))
    world.gh.main_after[7] = lambda now: MAIN_WAITING if world.gh.reran else ends(now)
    land("a")
    hold_checks(world, 8)

    def pass_once_rerun(gh: FakeGitHub, number: int) -> None:
        if gh.reran and gh.clock.monotonic() > 1200:
            gh.prs[8].checks = None

    world.gh.on_read = pass_once_rerun
    land("b")
    first = merge_of(world, 7)[:9]
    assert world.gh.reran == [507]
    assert f"GitHub hasn't started {CHECK_MAC} on {first}; rerun once the run ends" in world.gh.said
    assert f"GitHub never started {CHECK_MAC} on {first}; reran run 507's failed jobs" in world.gh.said


@pytest.mark.parametrize("proven", [True, False])
def test_a_job_github_keeps_dropping_stops_the_train_after_its_rerun(world: World, proven: bool) -> None:
    if not proven:
        unproven_steps(world)
    world.gh.main_after[7] = lambda now: ("completed", "failure", green_run(never_started()))
    land("a")
    with pytest.raises(Stop, match="again never started"):
        land("b")
    assert world.gh.reran == [507]
    assert not armed(world, 8)


def test_the_train_ends_naming_the_main_run_it_left_unfinished(world: World) -> None:
    assert train.main(["a", "b"]) == 0
    first = merge_of(world, 7)
    assert (
        f"main's CI on {first[:9]} hadn't finished when the train ended: look at it (`gh run list --commit {first}`), "
        "and rerun it by hand if GitHub never starts a job (the train no longer does)"
    ) in world.gh.said


# --- batches -----------------------------------------------------------------------------


def test_a_batchs_combined_run_proves_nothing_for_the_commits_it_lands(world: World) -> None:
    """A combined run is a dispatched one, on a branch of its own: the commit
    a member merged as differs from that member's head, so it is waited for."""
    for number in (7, 8):
        world.gh.prs[number].draft = False
    ops, receipt = GitHubBatch(dry_run=False), Receipt(world.base / "r.json", {})
    land_batch([world.member(7), world.member(8)], [], ops, receipt)
    ops.close(receipt)
    second = merge_of(world, 8)
    found = train.read_evidence(second)
    assert found is not None
    assert train.prove(found, CHECK_MAC, ("just test",)) == "#8's head lacks the main it merged onto"
    world.gh.main_after[8] = turns(900, MAIN_GREEN)
    land("c")
    assert world.gh.clock.monotonic() >= 900
    assert waits(world) == [f"#9 waits for main's CI on {second[:9]}"]


def test_a_batch_waits_for_mains_own_ci_even_when_a_pull_request_proves_it(world: World) -> None:
    land("a")
    world.gh.main_after[7] = turns(900, MAIN_GREEN)
    GitHubBatch(dry_run=False).await_main(merge_of(world, 7), 8)
    assert world.gh.clock.monotonic() >= 900


def test_a_direct_merge_is_not_made_while_main_behind_it_cant_be_read(world: World) -> None:
    land("a")
    land("b")
    batch, member = GitHubBatch(dry_run=False), world.member(9)
    world.gh.failing_until["runs"] = float("inf")
    with pytest.raises(Stop) as stop:
        batch.merge(member)
    assert str(stop.value) == f"{UNREAD}; nothing was counted as red"
    del world.gh.failing_until["runs"]
    world.gh.failing["runs"] = 1
    world.gh.main_after[7] = lambda now: MAIN_RED
    with pytest.raises(Stop, match="which the train went past"):
        batch.merge(member)
    assert world.gh.prs[9].state == "OPEN"


def test_a_direct_merge_after_a_single_stops_on_a_main_gone_red_behind_it(world: World) -> None:
    land("a")
    land("b")
    wt = world.root / ".worktrees" / "c"
    git(wt, "fetch", "-q", "origin")
    git(wt, "rebase", "-q", "origin/main")
    git(wt, "push", "-q", "--force", "origin", "HEAD")
    world.gh.prs[9].draft = False
    world.gh.main_after[7] = lambda now: MAIN_RED
    with pytest.raises(Stop, match="which the train went past"):
        land_batch([], [world.member(9)], GitHubBatch(dry_run=False), Receipt(world.base / "r.json", {}))
    assert world.gh.prs[9].state == "OPEN"
