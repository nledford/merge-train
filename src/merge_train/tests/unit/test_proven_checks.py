"""What proves a required check of a main commit by its pull request's own CI
run (`train.prove`), and which checks of a main run a proof may stand in for.
The default is not proven: each fact alone, missing or wrong, waits."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import pytest
from train_fakes import (
    CHECK_MAC,
    MAIN_GREEN,
    MAIN_RED,
    MAIN_WAITING,
    NOW,
    PROOF_STEPS,
    UI_AGG,
    FakeGitHub,
    dropped,
    green_run,
    job,
    ran_jobs,
    step,
)

from merge_train import train
from merge_train.train import judge_jobs

C, B, H = "c" * 40, "b" * 40, "h" * 40
TREE = "7" * 40
UI_BUILD = "UI build (web UI with the gallery, debug binary)"


def pull(**changed: Any) -> dict:
    """The PR GitHub gives for the merge commit C."""
    return {
        "number": 7,
        "state": "MERGED",
        "baseRefName": "main",
        "headRefName": "feat/a",
        "headRefOid": H,
        "isCrossRepository": False,
        "mergeCommit": {"oid": C},
        "mergedAt": "2026-12-17T12:00:00Z",
        "timelineItems": {"pageInfo": {"hasPreviousPage": False}, "nodes": []},
        **changed,
    }


def ci_run(**changed: Any) -> dict:
    """The PR's own CI run on its head, as GitHub gives it once the PR merged."""
    return {
        "id": 907,
        "event": "pull_request",
        "head_branch": "feat/a",
        "head_sha": H,
        "head_repository": {"full_name": train.CONFIG.repo},
        "created_at": "2026-12-16T14:00:00Z",
        **changed,
    }


def evidence(**changed: Any) -> Any:
    """Everything read about C, all of it as a proof needs."""
    whole: dict[str, Any] = {
        "commit": C,
        "prs": [pull()],
        "parents": (B,),
        "tree": TREE,
        "head_tree": TREE,
        "contains": True,
        "branch_prs": [{"number": 7}],
        "runs": [ci_run()],
        "jobs": ran_jobs(),
    }
    return train.Evidence(**{**whole, **changed})


def proved(found: Any, check: str = CHECK_MAC) -> Any:
    return train.prove(found, check, PROOF_STEPS[check])


def changed_base(*at: object, more: object = False) -> list[dict]:
    items = {"pageInfo": {"hasPreviousPage": more}, "nodes": [{"createdAt": when} for when in at]}
    return [pull(timelineItems=items)]


def steps(*of: dict) -> list[dict]:
    """The PR's jobs with the macOS check's steps replaced."""
    return [{**j, "steps": list(of)} if j["name"] == CHECK_MAC else j for j in ran_jobs()]


def test_a_check_its_pull_request_passed_on_the_same_files_is_proven_by_that_run() -> None:
    assert proved(evidence()) == train.Proof(check=CHECK_MAC, pr=7, run=907, parent=B)
    assert proved(evidence(), UI_AGG) == train.Proof(check=UI_AGG, pr=7, run=907, parent=B)


NOT_ITS_RUN = "run 907 isn't #7's CI run on its head"
NOT_ONE_PR = "it isn't the merge of one pull request"
RETARGETED = "whether #7 was based on main when run 907 began can't be told"


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        pytest.param({"prs": []}, NOT_ONE_PR, id="no PR"),
        pytest.param({"prs": [pull(), pull(number=8)]}, NOT_ONE_PR, id="two PRs"),
        pytest.param({"prs": [pull(number=None)]}, NOT_ONE_PR, id="a PR with no number"),
        pytest.param({"prs": [pull(mergeCommit={"oid": B})]}, "it isn't #7's merge commit", id="another merge"),
        pytest.param({"prs": [pull(mergeCommit=None)]}, "it isn't #7's merge commit", id="no merge commit"),
        pytest.param({"prs": [pull(state="OPEN")]}, "it isn't #7's merge commit", id="not merged"),
        pytest.param({"prs": [pull(baseRefName="release")]}, "#7 didn't merge into main", id="another base"),
        pytest.param({"prs": [pull(isCrossRepository=True)]}, "#7 comes from a fork", id="fork"),
        pytest.param({"prs": [pull(isCrossRepository=None)]}, "#7 comes from a fork", id="fork unknown"),
        pytest.param({"parents": ()}, "it hasn't one parent", id="no parent"),
        pytest.param({"parents": (B, H)}, "it hasn't one parent", id="a merge commit"),
        pytest.param({"contains": False}, "#7's head lacks the main it merged onto", id="behind main"),
        pytest.param({"head_tree": "8" * 40}, "main's files differ from #7's head", id="other files"),
        pytest.param({"tree": "", "head_tree": ""}, "main's files differ from #7's head", id="files unknown"),
        pytest.param(
            {"branch_prs": [{"number": 7}, {"number": 3}]}, "another pull request had #7's branch", id="branch reused"
        ),
        pytest.param({"branch_prs": []}, "another pull request had #7's branch", id="branch unknown"),
        pytest.param({"runs": []}, "#7 has no CI run on its head", id="no run"),
        pytest.param({"runs": [ci_run(id=None)]}, "#7 has no CI run on its head", id="a run with no id"),
        pytest.param({"runs": [ci_run(event="workflow_dispatch")]}, NOT_ITS_RUN, id="a dispatched run"),
        pytest.param({"runs": [ci_run(head_sha=B)]}, NOT_ITS_RUN, id="another head"),
        pytest.param({"runs": [ci_run(head_branch="feat/b")]}, NOT_ITS_RUN, id="another branch"),
        pytest.param({"runs": [ci_run(head_repository={"full_name": "x/y"})]}, NOT_ITS_RUN, id="a fork's run"),
        pytest.param({"runs": [ci_run(head_repository=None)]}, NOT_ITS_RUN, id="a deleted fork's run"),
        pytest.param({"runs": [ci_run(head_repository="example/example")]}, NOT_ITS_RUN, id="a strange repository"),
        pytest.param({"prs": changed_base("2026-12-16T15:00:00Z")}, RETARGETED, id="retargeted after its run"),
        pytest.param({"prs": changed_base("2026-12-16T13:50:01Z")}, RETARGETED, id="retargeted as its run began"),
        pytest.param(
            {"prs": changed_base("2026-12-16T15:00:00Z", "2026-12-16T10:00:00Z")}, RETARGETED, id="one of two after"
        ),
        pytest.param({"prs": changed_base(None)}, RETARGETED, id="retargeted at an unknown time"),
        pytest.param({"prs": changed_base("2026-12-16T10:00:00")}, RETARGETED, id="a time with no zone"),
        pytest.param({"prs": changed_base("yesterday")}, RETARGETED, id="not a time"),
        pytest.param({"prs": changed_base(more=True)}, RETARGETED, id="more retargets than listed"),
        pytest.param({"prs": [pull(timelineItems=None)]}, RETARGETED, id="retargets unknown"),
        pytest.param({"runs": [ci_run(created_at=None)]}, RETARGETED, id="the run's start unknown"),
    ],
)
def test_a_merge_or_run_that_lacks_one_fact_proves_nothing(changed: dict, why: str) -> None:
    assert proved(evidence(**changed)) == why


@pytest.mark.parametrize(
    "changed",
    [
        {"prs": changed_base("2026-12-16T13:50:00Z")},
        {"runs": [ci_run(head_repository={"full_name": train.CONFIG.repo.upper()})]},
        {"runs": [ci_run(id=900, event="push"), ci_run(), ci_run(id=901, event="push")]},
    ],
    ids=["retargeted well before its run", "the repository in capitals", "its newest run"],
)
def test_what_a_proof_allows(changed: dict) -> None:
    assert proved(evidence(**changed)) == train.Proof(check=CHECK_MAC, pr=7, run=907, parent=B)


def test_only_the_newest_run_counts() -> None:
    assert proved(evidence(runs=[ci_run(), ci_run(id=950, head_branch="x")])) == "run 950 isn't #7's CI run on its head"


NOT_PASSED = f"{CHECK_MAC} didn't pass in run 907"


@pytest.mark.parametrize(
    ("jobs", "why"),
    [
        pytest.param([], NOT_PASSED, id="no jobs"),
        pytest.param([j for j in ran_jobs() if j["name"] != CHECK_MAC], NOT_PASSED, id="not listed"),
        pytest.param([*ran_jobs(), *steps(step("just test"))], NOT_PASSED, id="listed twice"),
        pytest.param(ran_jobs(job(CHECK_MAC, conclusion="failure")), NOT_PASSED, id="failed"),
        pytest.param(ran_jobs(job(CHECK_MAC, conclusion="skipped")), NOT_PASSED, id="skipped whole"),
        pytest.param(ran_jobs(job(CHECK_MAC, "in_progress", "success")), NOT_PASSED, id="still running"),
        pytest.param(
            steps(step("just test"), step("Run the service contract", "skipped")),
            f"{CHECK_MAC} didn't run the step 'Run the service contract' in run 907",
            id="a step skipped",
        ),
        pytest.param(
            steps(step("just test"), step("Run the service contract"), step("Run the service contract", "skipped")),
            f"{CHECK_MAC} didn't run the step 'Run the service contract' in run 907",
            id="one of two steps of that name skipped",
        ),
        pytest.param(
            steps(step("Run the service contract"), step("just test-build")),
            f"{CHECK_MAC} didn't run the step 'just test' in run 907",
            id="a step missing",
        ),
        pytest.param(
            [{k: v for k, v in j.items() if k != "steps"} for j in ran_jobs()],
            f"{CHECK_MAC} didn't run the step 'just test' in run 907",
            id="steps unknown",
        ),
        pytest.param(
            [{**j, "steps": ["just test", "Run the service contract"]} for j in ran_jobs()],
            f"{CHECK_MAC} didn't run the step 'just test' in run 907",
            id="steps of a strange shape",
        ),
        pytest.param(
            [*ran_jobs(), *(job(f"extra {n}") for n in range(100 - len(ran_jobs())))],
            "run 907 has more jobs than GitHub lists at once",
            id="a full page",
        ),
    ],
)
def test_a_job_that_didnt_pass_with_every_named_step_run_proves_nothing(jobs: list[dict], why: str) -> None:
    assert proved(evidence(jobs=jobs)) == why


@pytest.mark.parametrize(
    ("ended", "counts"),
    [
        ("2026-12-16T12:00:00Z", True),
        ("2026-12-16T11:59:59Z", False),
        ("2026-12-17T12:00:00Z", True),
        ("2026-12-17T12:00:01Z", False),
        (None, False),
    ],
    ids=["a day before", "longer before", "as it merged", "after it merged", "unknown"],
)
@pytest.mark.parametrize("name", [UI_AGG, UI_BUILD], ids=["the check", "a job it needs"])
def test_a_check_counts_only_when_it_finished_in_the_day_before_the_merge(
    name: str, ended: str | None, counts: bool
) -> None:
    """A rerun of the failed jobs keeps the others' old results, so the jobs
    a check reports for must be as recent as its own."""
    jobs = [{**j, "completed_at": ended} if j["name"] == name else j for j in ran_jobs()]
    late = f"{UI_AGG} didn't finish in run 907 within the 24 h before the merge"
    proof = train.Proof(check=UI_AGG, pr=7, run=907, parent=B)
    assert proved(evidence(jobs=jobs), UI_AGG) == (proof if counts else late)


def test_a_merge_at_an_unknown_time_proves_nothing() -> None:
    why = f"{CHECK_MAC} didn't finish in run 907 within the 24 h before the merge"
    assert proved(evidence(prs=[pull(mergedAt=None)])) == why


def test_a_page_of_jobs_one_short_of_full_is_read_whole() -> None:
    jobs = [*ran_jobs(), *(job(f"extra {n}") for n in range(99 - len(ran_jobs())))]
    assert proved(evidence(jobs=jobs)) == train.Proof(check=CHECK_MAC, pr=7, run=907, parent=B)


@pytest.mark.parametrize("conclusion", ["skipped", "failure"])
def test_an_aggregate_needs_every_job_it_reports_for_to_have_passed(conclusion: str) -> None:
    why = f"a job {UI_AGG} needs didn't pass in run 907"
    assert proved(evidence(jobs=ran_jobs(job(UI_BUILD, conclusion=conclusion))), UI_AGG) == why
    assert proved(evidence(jobs=[j for j in ran_jobs() if j["name"] != UI_BUILD]), UI_AGG) == why


def test_a_check_with_no_step_named_is_never_proven() -> None:
    assert train.prove(evidence(), CHECK_MAC, ()) == f"[ci.proof_steps] names no step of {CHECK_MAC}"


def test_nothing_read_proves_nothing() -> None:
    assert proved(train.Evidence(C)) == NOT_ONE_PR


# --- which checks of main's run a proof may stand in for ---------------------------


def unfinished(*replace: dict, without: tuple[str, ...] = (), **judged: Any) -> tuple[str, ...]:
    return judge_jobs(green_run(*replace, without=without), now=NOW, **judged).unfinished


def test_the_checks_main_hasnt_finished_are_named_with_those_whose_jobs_are_unfinished() -> None:
    assert unfinished(job(CHECK_MAC, "queued", None)) == (CHECK_MAC,)
    assert unfinished(job(CHECK_MAC, "in_progress", None), job(UI_BUILD, "queued", None)) == (CHECK_MAC, UI_AGG)
    assert unfinished(without=(UI_AGG,)) == (UI_AGG,)
    assert unfinished() == ()


def test_a_job_github_never_started_is_unfinished() -> None:
    stuck = dropped(CHECK_MAC, 7)
    assert unfinished(stuck, not_acquired={7}, run_done=True) == (CHECK_MAC,)
    shard = dropped("UI journeys (Chromium 2/3, axe-core, keyboard)", 8)
    failed = job(UI_AGG, conclusion="failure")
    assert unfinished(shard, failed, not_acquired={8}, run_done=True) == (UI_AGG,)


def test_a_check_missing_from_a_run_that_ended_is_not_unfinished() -> None:
    """It isn't coming any more, so there is nothing a proof may stand in for."""
    assert unfinished(without=(UI_AGG,), run_done=True) == ()
    assert judge_jobs([], now=NOW, run_done=True) == train.JobsVerdict(train.MainCI.PENDING)


def test_nothing_stands_in_for_a_job_that_ended_without_passing() -> None:
    """A job that ended canceled on a runner (a timeout) is neither red nor
    unfinished: the train waits for it, whatever else is unfinished."""
    timed_out = job(CHECK_MAC, conclusion="cancelled", id=7, runner_name="mac-1", steps=[step("just test")])
    assert unfinished(timed_out, job(UI_BUILD, "queued", None)) == ()
    assert unfinished(timed_out, dropped(UI_BUILD, 8), not_acquired={8}, run_done=True) == ()
    red = judge_jobs(green_run(job(CHECK_MAC, conclusion="failure"), job(UI_BUILD, "queued", None)))
    assert (red.ci, red.unfinished) == (train.MainCI.RED, ())


def test_an_unfinished_run_still_gives_its_attempt() -> None:
    jobs = [{**j, "run_attempt": 2} for j in green_run(job(CHECK_MAC, "queued", None))]
    assert judge_jobs(jobs, now=NOW).attempt == 2


def test_a_check_that_needs_no_other_job_is_judged_by_its_own_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "CI_FEEDERS", {})
    assert unfinished(job(CHECK_MAC, "queued", None)) == (CHECK_MAC,)
    assert proved(evidence()) == train.Proof(check=CHECK_MAC, pr=7, run=907, parent=B)


def test_nothing_stands_in_when_main_may_have_more_jobs_than_listed() -> None:
    waiting = [job(CHECK_MAC, "queued", None), *(job(f"extra {n}") for n in range(88))]
    assert len(green_run(*waiting)) == 100
    assert unfinished(*waiting) == ()
    assert unfinished(*waiting[:-1]) == (CHECK_MAC,)


@pytest.mark.parametrize("newest_first", [True, False])
def test_mains_newest_push_run_is_the_one_read(monkeypatch: pytest.MonkeyPatch, newest_first: bool) -> None:
    old = {"databaseId": 50, "status": "completed", "conclusion": "failure", "event": "push"}
    new = {"databaseId": 60, "status": "in_progress", "conclusion": "", "event": "push"}
    nightly = {"databaseId": 70, "status": "completed", "conclusion": "failure", "event": "schedule"}
    runs = [nightly, new, old] if newest_first else [old, new, nightly]
    jobs = {"60": green_run(job(CHECK_MAC, "queued", None))}
    FakeGitHub(monkeypatch)
    monkeypatch.setattr(
        train, "gh_json", lambda *args: runs if args[0] == "run" else {"jobs": jobs[args[-1].split("/")[-2]]}
    )
    monkeypatch.setattr(train, "_required", train.REQUIRED_FALLBACK)
    main = train.read_main(C, "")
    assert (main.ci, main.run) == (train.MainCI.PENDING, new)
    assert main.jobs is not None and main.jobs.unfinished == (CHECK_MAC,)


@pytest.mark.parametrize(
    ("status", "conclusion", "ci"),
    [
        ("completed", "success", train.MainCI.GREEN),
        ("completed", "cancelled", train.MainCI.SUPERSEDED),
        ("completed", "failure", train.MainCI.RED),
        ("in_progress", "", train.MainCI.PENDING),
    ],
)
def test_a_main_run_with_no_job_listed_is_judged_by_itself(
    monkeypatch: pytest.MonkeyPatch, status: str, conclusion: str, ci: train.MainCI
) -> None:
    """A run whose id GitHub leaves out is never taken for the newest."""
    run = {"databaseId": 1, "status": status, "conclusion": conclusion, "event": "push"}
    monkeypatch.setattr(train, "_required", train.REQUIRED_FALLBACK)
    monkeypatch.setattr(
        train, "gh_json", lambda *args: [{"status": "queued"}, run] if args[0] == "run" else {"jobs": []}
    )
    assert train.read_main(C, "") == train.MainRun(ci, run, None)


def test_a_main_commit_with_no_run_is_pending_with_nothing_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "gh_json", lambda *args: [])
    assert train.read_main(C, "") == train.MainRun(train.MainCI.PENDING, {}, None)


# --- main's commits the train went past ----------------------------------------------

SHA = "a" * 40


def gone_past(monkeypatch: pytest.MonkeyPatch, run: tuple[str, str, list[dict]]) -> FakeGitHub:
    """A train that went past main's commit SHA, whose CI run is now `run`."""
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(7, "feat/a", state="MERGED", merge_commit=SHA)
    gh.main_after[7] = lambda now: run
    train._past.append(SHA)
    return gh


def test_a_commit_gone_past_is_read_until_it_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = gone_past(monkeypatch, MAIN_WAITING)
    assert train.look_behind() is True
    assert (train._past, gh.said) == ([SHA], [])
    gh.main_after[7] = lambda now: MAIN_GREEN
    assert train.look_behind() is True
    assert train._past == []
    assert gh.said == [f"main's CI on {SHA[:9]}, which the train went past, passed"]
    calls = len(gh.calls)
    assert train.look_behind() is True
    assert len(gh.calls) == calls


TIMED_OUT = job(CHECK_MAC, conclusion="cancelled", id=7, runner_name="mac-1", steps=[step("just test")])


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(MAIN_RED, id="failed"),
        pytest.param(("in_progress", "", MAIN_RED[2]), id="failed in a run still going"),
        pytest.param(("completed", "cancelled", []), id="canceled"),
        pytest.param(("completed", "failure", green_run(TIMED_OUT)), id="timed out"),
        pytest.param(("completed", "failure", green_run(TIMED_OUT, dropped(UI_BUILD, 8))), id="timed out and dropped"),
        pytest.param(("completed", "failure", [job("lint")]), id="ended with no required check"),
        pytest.param(("completed", "startup_failure", []), id="never ran"),
    ],
)
def test_a_commit_gone_past_whose_run_didnt_pass_stops_the_train(
    monkeypatch: pytest.MonkeyPatch, run: tuple[str, str, list[dict]]
) -> None:
    gone_past(monkeypatch, run).annotations[8] = [{"message": f"The job was {train.NOT_ACQUIRED}"}]
    with pytest.raises(train.Stop) as stop:
        train.look_behind()
    assert str(stop.value) == (
        f"main's CI didn't pass on {SHA[:9]}, which the train went past on its pull request's own checks; "
        "fix it or rerun it first"
    )
    assert train._past == []


def test_a_timed_out_job_stops_the_train_once_its_run_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = gone_past(monkeypatch, ("in_progress", "", green_run(TIMED_OUT)))
    assert train.look_behind() is True
    assert (train._past, gh.said) == ([SHA], [])


def test_a_rerun_begun_between_two_reads_is_no_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runs list still gives the ended attempt, the jobs list the new one."""
    gh = gone_past(monkeypatch, ("completed", "failure", MAIN_WAITING[2]))
    assert train.look_behind() is True
    assert (train._past, gh.said) == ([SHA], [])


def test_a_canceled_run_of_a_commit_gone_past_gives_way_only_to_a_newer_push_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = gone_past(monkeypatch, MAIN_WAITING)
    read = train.gh_json
    old = {"databaseId": 506, "status": "completed", "conclusion": "cancelled", "event": "push"}
    monkeypatch.setattr(
        train, "gh_json", lambda *args: [old, *cast(list, read(*args))] if args[0] == "run" else read(*args)
    )
    assert train.look_behind() is True
    assert train._past == [SHA]
    gh.main_after[7] = lambda now: MAIN_GREEN
    assert train.look_behind() is True
    assert train._past == []


@pytest.mark.parametrize("read", ["jobs", "runs"])
def test_a_commit_gone_past_that_cant_be_read_is_unknown_and_kept(monkeypatch: pytest.MonkeyPatch, read: str) -> None:
    """Even one whose run failed, since an optional job may be why: a read
    tried once, with no wait, and no verdict."""
    gh = gone_past(monkeypatch, MAIN_RED)
    fail = train.gh_json

    def failing(*args: str) -> object:
        if ("run", "list") == args[:2] if read == "runs" else args[-1].endswith("/jobs?per_page=100"):
            return None
        return fail(*args)

    monkeypatch.setattr(train, "gh_json", failing)
    assert train.glance_main(SHA) == train.MainRun(train.MainCI.PENDING)
    assert train.look_behind() is False
    assert train._past == [SHA]
    assert (gh.said, gh.clock.monotonic()) == ([], 0.0)


def test_every_commit_gone_past_is_read_though_one_cant_be(monkeypatch: pytest.MonkeyPatch) -> None:
    gone_past(monkeypatch, MAIN_RED)
    train._past.insert(0, B)  # on no main the fake knows: no run
    with pytest.raises(train.Stop, match="main's CI didn't pass on aaaaaaaaa"):
        train.look_behind()


def test_the_train_says_which_main_runs_it_left_unfinished(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(monkeypatch)
    train.say_unfinished()
    assert gh.said == []
    train._past.extend([SHA, B])
    train.say_unfinished()
    assert gh.said == [
        f"main's CI on {commit[:9]} hadn't finished when the train ended: look at it "
        f"(`gh run list --commit {commit}`), "
        "and rerun it by hand if GitHub never starts a job (the train no longer does)"
        for commit in (SHA, B)
    ]


# --- reading what proves it ---------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [None, [], {"data": None}, {"data": {"repository": {"object": None}}}, {"message": "Server Error"}],
    ids=["failed", "a list", "no data", "no commit", "an error"],
)
def test_an_unexpected_answer_about_a_commits_pull_requests_is_a_failed_read(
    monkeypatch: pytest.MonkeyPatch, answer: object
) -> None:
    monkeypatch.setattr(train, "gh_json", lambda *args: answer)
    assert train.merged_prs(C) is None


@pytest.mark.parametrize(
    "answer",
    [None, [], {}, {"workflow_runs": None}, {"workflow_runs": ["x"]}],
    ids=["failed", "list", "{}", "null", "x"],
)
def test_an_unexpected_answer_about_a_heads_runs_is_a_failed_read(
    monkeypatch: pytest.MonkeyPatch, answer: object
) -> None:
    monkeypatch.setattr(train, "gh_json", lambda *args: answer)
    assert train.head_runs(H) is None


def test_a_commits_pull_requests_are_asked_of_the_configured_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, ...]] = []
    answer = {"data": {"repository": {"object": {"associatedPullRequests": {"nodes": [pull()]}}}}}
    monkeypatch.setattr(train, "REPO", ("acme", "widgets"))
    monkeypatch.setattr(train, "gh_json", lambda *args: asked.append(args) or answer)
    assert train.merged_prs(C) == [pull()]
    [args] = asked
    assert {"owner=acme", "name=widgets", f"oid={C}"} <= set(args)


@pytest.mark.parametrize(
    "prs",
    [[], [pull(mergeCommit=None)], [pull(headRefOid=None)], [pull(headRefName=None)]],
    ids=["no PR", "not merged", "no head", "no branch"],
)
def test_a_pull_request_not_yet_listed_whole_is_read_no_further(
    monkeypatch: pytest.MonkeyPatch, prs: list[dict]
) -> None:
    monkeypatch.setattr(train, "merged_prs", lambda commit: prs)
    monkeypatch.setattr(train, "gh_json", lambda *args: pytest.fail(f"read {args}"))
    assert train.read_evidence(C) == train.Evidence(C, prs)


def test_the_receipts_folder_is_made_whole(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    gh = FakeGitHub(monkeypatch)
    monkeypatch.setattr(train, "RECEIPTS", tmp_path / "state" / "receipts")
    train.go_past(SHA, (), 8)
    [path] = (tmp_path / "state" / "receipts").iterdir()
    assert gh.said == [f"receipt {path}"]


def test_evidence_is_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        evidence().tree = "x"
