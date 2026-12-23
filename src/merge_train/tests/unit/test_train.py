"""Decision tests for train.py: `uvx --with pytest pytest tests`."""

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import pytest
from train_fakes import (
    CHECK_MAC,
    MUT_AGG,
    NOW,
    UI_AGG,
    FakeGitHub,
    FakeOps,
    FakeTime,
    H,
)
from train_fakes import capacity_notes as _capacity_notes
from train_fakes import dropped as _dropped
from train_fakes import green_run as _green_run
from train_fakes import job as _job
from train_fakes import members as _members
from train_fakes import no_runner as _no_runner
from train_fakes import pr_view as _pr

from merge_train import train
from merge_train.config import Config
from merge_train.train import (
    REQUIRED_FALLBACK,
    BisectVerdict,
    Built,
    CIResult,
    CIVerdict,
    Conflict,
    Gate,
    JobsVerdict,
    Landed,
    MainCI,
    Member,
    Receipt,
    Rerun,
    Review,
    Stop,
    Wait,
    attempt_record,
    batch_refusals,
    bisect_candidate,
    bisect_verdict,
    build_combined,
    cancelled_required,
    clean_up,
    coderabbit_verdict,
    conflicts,
    dispatch_required,
    failed_checks,
    heavy_lock,
    judge_jobs,
    judge_main,
    judge_wait,
    land_batch,
    land_one,
    landed_verdict,
    lanes,
    merge_gate,
    merge_refusal,
    newest_contexts,
    parse_batch,
    parse_required,
    plan_batch,
    preflight_problems,
    rate_limited_for,
    read_retrying,
    record_optional_failures,
    rerun_step,
    safe_name,
    split_on_conflict,
    summary,
)


class JudgeWait(unittest.TestCase):
    head = "a" * 40
    RUN: ClassVar = {
        "pass": ("CheckRun", "SUCCESS"),
        "fail": ("CheckRun", "FAILURE"),
        "pending": ("CheckRun", None),
        "skipping": ("CheckRun", "SKIPPED"),
        "cancelled": ("CheckRun", "CANCELLED"),
        "timed_out": ("CheckRun", "TIMED_OUT"),
        "status_error": ("StatusContext", "ERROR"),
        "status_ok": ("StatusContext", "SUCCESS"),
    }

    def pr(self, state="OPEN", head=None, checks=()):
        nodes = []
        for i, kind in enumerate(checks):
            typ, value = self.RUN[kind]
            nodes.append(
                {"name": f"c{i}", "conclusion": value} if typ == "CheckRun" else {"context": f"s{i}", "state": value}
            )
        return {
            "state": state,
            "headRefOid": head or self.head,
            "commits": {"nodes": [{"commit": {"statusCheckRollup": {"contexts": {"nodes": nodes}}}}]},
        }

    def judge(self, *args, **kwargs):
        return judge_wait(self.pr(*args, **kwargs), self.head)

    def test_merged_wins_over_everything(self):
        self.assertIs(self.judge("MERGED", head="b" * 40, checks=["fail"]), Wait.MERGED)

    def test_closed_stops(self):
        self.assertIs(self.judge("CLOSED"), Wait.CLOSED)

    def test_a_moved_head_stops_even_with_green_checks(self):
        self.assertIs(self.judge(head="b" * 40, checks=["pass"]), Wait.HEAD_MOVED)

    def test_a_failed_check_stops_and_is_named(self):
        pr = self.pr(checks=["pass", "fail", "pending", "timed_out"])
        self.assertIs(judge_wait(pr, self.head), Wait.CHECK_FAILED)
        self.assertEqual(failed_checks(pr), ["c1", "c3"])

    def test_a_failed_commit_status_stops(self):
        self.assertIs(self.judge(checks=["status_ok", "status_error"]), Wait.CHECK_FAILED)

    def test_pending_skipped_and_cancelled_keep_waiting(self):
        self.assertIs(self.judge(checks=["pending", "skipping", "cancelled", "pass"]), Wait.KEEP_WAITING)

    def test_no_rollup_yet_keeps_waiting(self):
        self.assertIs(
            judge_wait(
                {
                    "state": "OPEN",
                    "headRefOid": self.head,
                    "commits": {"nodes": [{"commit": {"statusCheckRollup": None}}]},
                },
                self.head,
            ),
            Wait.KEEP_WAITING,
        )

    def review(self, body="", state="COMMENTED", head=None, who="coderabbitai"):
        pr = self.pr()
        pr["reviews"] = {
            "nodes": [{"author": {"login": who}, "state": state, "body": body, "commit": {"oid": head or self.head}}]
        }
        return judge_wait(pr, self.head)

    def test_actionable_review_on_the_tested_head_stops(self):
        self.assertIs(self.review("<!-- x -->\n\n## Actionable comments\n<details>"), Wait.REVIEW_FINDINGS)

    def test_changes_requested_stops(self):
        self.assertIs(self.review(state="CHANGES_REQUESTED", who="nledford"), Wait.REVIEW_FINDINGS)

    def test_a_clean_review_keeps_waiting(self):
        self.assertIs(self.review("No actionable comments were generated."), Wait.KEEP_WAITING)

    def test_findings_on_an_older_head_were_handled_before_the_rebase(self):
        self.assertIs(self.review("## Actionable comments", head="c" * 40), Wait.KEEP_WAITING)

    def test_findings_on_the_tested_head_count_after_an_older_heads_review(self):
        pr = self.pr()
        pr["reviews"] = {
            "nodes": [
                {"author": {"login": "coderabbitai"}, "state": "COMMENTED", "body": "", "commit": {"oid": "c" * 40}},
                {
                    "author": {"login": "coderabbitai"},
                    "state": "COMMENTED",
                    "body": "## Actionable comments",
                    "commit": {"oid": self.head},
                },
            ]
        }
        self.assertIs(judge_wait(pr, self.head), Wait.REVIEW_FINDINGS)


class CodeRabbitVerdict(unittest.TestCase):
    head = "a" * 40
    SUMMARY = (
        "<!-- recent_review_status_start -->\nNo actionable comments were generated in the recent "
        'review.\n<!-- recent_review_status_end -->\n<!-- change_assessment_commit:"{sha}" -->'
    )

    def pr(self, comments=(), reviews=()):
        return {
            "comments": {"nodes": [{"author": {"login": who}, "body": body} for who, body in comments]},
            "reviews": {"nodes": list(reviews)},
        }

    def test_a_clean_summary_of_the_tested_head_is_clean(self):
        pr = self.pr([("coderabbitai", self.SUMMARY.format(sha=self.head))])
        self.assertIs(coderabbit_verdict(pr, self.head), Review.CLEAN)

    def test_a_clean_summary_of_an_older_head_is_still_pending(self):
        pr = self.pr([("coderabbitai", self.SUMMARY.format(sha="b" * 40))])
        self.assertIs(coderabbit_verdict(pr, self.head), Review.PENDING)

    def test_a_summary_without_the_no_findings_line_is_not_clean(self):
        body = f'<!-- change_assessment_commit:"{self.head}" -->\nActionable comments posted: 4'
        self.assertIs(coderabbit_verdict(self.pr([("coderabbitai", body)]), self.head), Review.PENDING)

    def test_someone_else_quoting_the_summary_is_not_a_verdict(self):
        pr = self.pr([("nledford", self.SUMMARY.format(sha=self.head))])
        self.assertIs(coderabbit_verdict(pr, self.head), Review.PENDING)

    def test_findings_on_the_tested_head_win_over_a_clean_summary(self):
        pr = self.pr(
            [("coderabbitai", self.SUMMARY.format(sha=self.head))],
            [
                {
                    "author": {"login": "coderabbitai"},
                    "state": "COMMENTED",
                    "body": "## Actionable comments",
                    "commit": {"oid": self.head},
                }
            ],
        )
        self.assertIs(coderabbit_verdict(pr, self.head), Review.FINDINGS)

    def test_the_skip_notice_alone_is_pending(self):
        pr = self.pr([("coderabbitai", "> ## Review skipped\n> Auto reviews are disabled")])
        self.assertIs(coderabbit_verdict(pr, self.head), Review.PENDING)


class RateLimited(unittest.TestCase):
    asked = "2026-12-06T23:02:09Z"
    LIMITED = "Review rate limited. More included reviews will be available in 23 minutes."

    def pr(self, *comments):
        return {
            "comments": {
                "nodes": [{"author": {"login": who}, "body": body, "createdAt": at} for who, at, body in comments]
            }
        }

    def test_a_rate_limit_reply_after_the_ask_gives_its_wait(self):
        pr = self.pr(("coderabbitai", "2026-12-06T23:02:13Z", self.LIMITED))
        self.assertEqual(rate_limited_for(pr, self.asked), 23)

    def test_a_rate_limit_reply_to_an_earlier_ask_is_not_this_one(self):
        pr = self.pr(("coderabbitai", "2026-12-06T22:10:00Z", self.LIMITED))
        self.assertIsNone(rate_limited_for(pr, self.asked))

    def test_someone_else_quoting_the_reply_is_not_a_limit(self):
        pr = self.pr(("nledford", "2026-12-06T23:05:00Z", self.LIMITED))
        self.assertIsNone(rate_limited_for(pr, self.asked))

    def test_a_limit_without_a_wait_waits_an_hour(self):
        pr = self.pr(("coderabbitai", "2026-12-06T23:02:13Z", "Review rate limited. Try again later."))
        self.assertEqual(rate_limited_for(pr, self.asked), 60)

    def test_no_reply_is_no_limit(self):
        self.assertIsNone(rate_limited_for(self.pr(), self.asked))


@pytest.fixture
def lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "heavy.lock"
    monkeypatch.setattr(train, "HEAVY_LOCK", path)
    return path


def free(lock: Path) -> bool:
    """Whether another holder could take the lock now."""
    with lock.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(f, fcntl.LOCK_UN)
        return True


def test_the_lock_is_held_inside_and_names_its_holder(lock: Path) -> None:
    with heavy_lock("verify.py q-x", tell=lambda _: None):
        assert not free(lock)
        assert "verify.py q-x" in lock.read_text()
    assert free(lock)
    assert lock.read_text() == ""


def test_the_lock_is_released_when_the_body_raises(lock: Path) -> None:
    with pytest.raises(Stop), heavy_lock("train.py", tell=lambda _: None):
        raise Stop("x")
    assert free(lock)


# The trains `main` runs: a single train's worktrees, and a batch.
TRAINS = [["q-a"], ["--batch", "1", "2"]]


@pytest.fixture
def train_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The train lock and log in this test's own folder, its state dir not
    yet made (as on a first run): under mutmut the configured state dir can
    be shared by tests run in parallel."""
    path = tmp_path / "scratch" / "state" / "train.lock"
    monkeypatch.setattr(train, "TRAIN_LOCK", path)
    monkeypatch.setattr(train, "TRAIN_LOG", path.with_name("train.log"))
    return path


def train_work(monkeypatch: pytest.MonkeyPatch, work) -> FakeGitHub:
    """`work` as both kinds of train's work: a PR's landing, and a batch's
    preflight (after which the batch ends); GitHub faked, the train's lines
    in its `said`."""
    gh = FakeGitHub(monkeypatch)
    monkeypatch.setattr(train, "land", lambda name, ask, fixes_main=False: work())
    monkeypatch.setattr(train, "preflight_problems", lambda rules: work() or ["the test ends the batch here"])
    return gh


@pytest.mark.parametrize("argv", TRAINS)
def test_a_train_that_stops_releases_the_train_lock(
    argv: list[str], train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held: list[bool] = []

    def stop() -> None:
        held.append(not free(train_lock))
        raise Stop("x")

    train_work(monkeypatch, stop)
    assert train.main(argv) == 1
    assert held == [True]
    assert free(train_lock)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("argv", TRAINS)
def test_a_train_that_raises_releases_the_train_lock(
    argv: list[str], error: type[BaseException], train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unexpected error, or Ctrl-C (SIGINT's KeyboardInterrupt), on its
    way out of the train."""
    held: list[bool] = []

    def fail() -> None:
        held.append(not free(train_lock))
        raise error

    train_work(monkeypatch, fail)
    with pytest.raises(error):
        train.main(argv)
    assert held == [True]
    assert free(train_lock)


def test_a_train_refuses_a_holder_that_hasnt_named_itself_yet(
    train_lock: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The lock is the holder's flock, not its line: a holder that has taken
    it and not yet written who it is still holds it. The refusal goes to
    stderr alone: the train log is the running train's."""
    did: list[bool] = []
    monkeypatch.setattr(train, "land", lambda name, ask, fixes_main=False: did.append(True))
    train_lock.parent.mkdir(parents=True)
    with train_lock.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert train.main(["q-a"]) == 3
    assert did == []
    assert capsys.readouterr() == (
        "",
        (
            "train: STOP: another train holds state/train.lock (it hasn't said who it is yet); "
            "this one touched no PR, branch or checkout\n"
        ),
    )
    assert not train.TRAIN_LOG.exists()


@pytest.mark.parametrize(
    ("argv", "landed"),
    [
        (["q-a", "q-b"], [("q-a", False, False), ("q-b", False, False)]),
        (["--fixes-main", "q-a", "q-b"], [("q-a", False, True), ("q-b", False, False)]),
        (["q-a", "--coderabbit"], [("q-a", True, False)]),
    ],
)
def test_a_single_train_lands_each_worktree_in_turn(
    argv: list[str], landed: list[tuple[str, bool, bool]], train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the first PR is the fix for main's red; CodeRabbit is asked for each."""
    calls: list[tuple[str, bool, bool]] = []
    FakeGitHub(monkeypatch)
    monkeypatch.setattr(train, "land", lambda name, ask, fixes_main=False: calls.append((name, ask, fixes_main)))
    assert train.main(argv) == 0
    assert calls == landed


@pytest.mark.parametrize(
    ("argv", "numbers", "dry_run"),
    [(["--batch", "3", "1"], [3, 1], False), (["--batch", "3", "--dry-run", "1"], [3, 1], True)],
)
def test_a_batch_train_runs_its_prs_in_the_order_given(
    argv: list[str], numbers: list[int], dry_run: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[int], bool, list[str]]] = []
    monkeypatch.setattr(train, "say", lambda _: None)
    monkeypatch.setattr(train, "run_batch", lambda *args: calls.append(args))
    assert train.main(argv) == 0
    assert calls == [(numbers, dry_run, argv)]


def test_a_train_names_every_open_pr_into_its_base_whose_merge_is_armed() -> None:
    """A PR armed into another base (a release branch) merges there by
    design and never lands beside the train's merges."""
    armed = {"mergeMethod": "SQUASH"}
    prs = [
        {"number": 5, "title": "feat: five", "baseRefName": train.MAIN, "autoMergeRequest": armed},
        {"number": 6, "title": "fix: six", "baseRefName": train.MAIN, "autoMergeRequest": None},
        {"number": 8, "title": "fix: backport", "baseRefName": "release/0.9", "autoMergeRequest": armed},
        {"number": 7, "title": "docs: seven", "baseRefName": train.MAIN, "autoMergeRequest": armed},
    ]
    refusal = train.armed_refusal(prs)
    assert refusal is not None
    assert refusal == (
        "auto-merge is on for #5 (feat: five), #7 (docs: seven): GitHub would merge it beside this train's "
        "merges, on a base neither tested; let it merge or turn it off (`gh pr merge <number> --disable-auto`), "
        "then start the train; this one touched no PR, branch or checkout"
    )
    assert train.armed_refusal(prs[1:3]) is None


def test_a_cleanup_interrupted_names_every_merge_it_didnt_turn_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl-C (or a second SIGTERM) during the turn-offs ends them; the
    merges left armed are named, the interrupted one too."""
    gh = FakeGitHub(monkeypatch)
    for number in (7, 8):
        gh.open_pr(number, f"feat/{number}", auto_merge=True)
    monkeypatch.setattr(train, "_armed", {8, 7})

    def interrupt(gh: FakeGitHub, number: int) -> None:
        raise KeyboardInterrupt

    gh.on_disarm = interrupt
    with pytest.raises(KeyboardInterrupt):
        train.disarm_left()
    assert gh.said == [
        (
            "WARNING: auto-merge may still be on for #7, #8: the train ended before turning it off; turn each off "
            "with `gh pr merge <number> --disable-auto`, or the next train refuses to start"
        )
    ]


def test_a_cleanup_turns_off_each_armed_merge_and_forgets_it(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(monkeypatch)
    for number in (7, 8):
        gh.open_pr(number, f"feat/{number}", auto_merge=True)
    monkeypatch.setattr(train, "_armed", {8, 7})
    train.disarm_left()
    assert gh.said == ["#7: auto-merge turned off", "#8: auto-merge turned off"]
    assert train._armed == set()


# A train in a process of its own: it holds the train lock while landing, and
# its landing starts a long-lived child process (as a gate or gh's event
# listener would), prints the child's pid, and sleeps.
HOLDER = """
import subprocess, sys, time
from pathlib import Path
from merge_train import train
train.TRAIN_LOCK, train.TRAIN_LOG = Path(sys.argv[1]), Path(sys.argv[2])
def land(name, ask, fixes_main=False):
    print(subprocess.Popen(("sleep", "60")).pid, flush=True)
    time.sleep(60)
train.land = land
train.open_prs = lambda: []
sys.exit(train.main(["q-a"]))
"""


@pytest.mark.parametrize("signal_", [signal.SIGKILL, signal.SIGTERM])
def test_a_train_killed_without_cleanup_leaves_the_lock_to_the_next(
    signal_: signal.Signals,
    train_lock: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The lock goes with the holder's process, so a train killed with no
    chance to clean up (SIGKILL) never blocks the next one, nor does one
    ended by SIGTERM, even while a child it started lives on; the next
    train's holder line replaces the dead one's."""
    env = {**os.environ, "PYTHONPATH": str(Path(train.__file__).resolve().parent.parent)}
    holder = subprocess.Popen(
        (sys.executable, "-c", HOLDER, str(train_lock), str(tmp_path / "train.log")),
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    child = None
    try:
        assert holder.stdout is not None
        child = int(holder.stdout.readline())
        holder.send_signal(signal_)
        holder.wait(10)
        landed: list[str] = []
        third: list[int] = []
        FakeGitHub(monkeypatch)

        def land(name: str, ask: bool, fixes_main: bool = False) -> None:
            landed.append(name)
            if name == "q-b":
                third.append(train.main(["q-c"]))

        monkeypatch.setattr(train, "land", land)
        assert train.main(["q-b"]) == 0
        assert (landed, third) == (["q-b"], [3])
        (refusal,) = capsys.readouterr().err.splitlines()
        assert refusal.startswith("train: STOP: another train holds state/train.lock: "), refusal
        assert f"merge-train run q-b (pid {os.getpid()}, since " in refusal
        assert f"pid {holder.pid}" not in refusal
    finally:
        holder.kill()
        holder.wait(10)
        if child is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(child, signal.SIGKILL)


class Lanes(unittest.TestCase):
    def test_reads_the_docs_only_lane(self):
        out = "docs-only=true\nguide=false\nmutants-crates=crates/app crates/domain\n"
        self.assertEqual(lanes(out)["docs-only"], "true")
        self.assertEqual(lanes(out)["mutants-crates"], "crates/app crates/domain")

    def test_no_lane_line_is_not_docs_only(self):
        self.assertNotEqual(lanes("warning: no merge base\n").get("docs-only"), "true")


@pytest.mark.parametrize(
    ("runs", "verdict"),
    [
        pytest.param([], MainCI.PENDING, id="no run yet"),
        pytest.param([{"status": "in_progress", "conclusion": "", "databaseId": 1}], MainCI.PENDING, id="running"),
        pytest.param([{"status": "completed", "conclusion": "success", "databaseId": 1}], MainCI.GREEN, id="success"),
        pytest.param([{"status": "completed", "conclusion": "failure", "databaseId": 1}], MainCI.RED, id="failure"),
        pytest.param([{"status": "completed", "conclusion": "timed_out", "databaseId": 1}], MainCI.RED, id="timeout"),
        pytest.param(
            [{"status": "completed", "conclusion": "startup_failure", "databaseId": 1}], MainCI.RED, id="startup"
        ),
        pytest.param(
            [{"status": "completed", "conclusion": "cancelled", "databaseId": 1}],
            MainCI.SUPERSEDED,
            id="canceled by a later run is not red",
        ),
        pytest.param(
            [
                {"status": "completed", "conclusion": "failure", "databaseId": 1},
                {"status": "completed", "conclusion": "success", "databaseId": 2},
            ],
            MainCI.GREEN,
            id="a green rerun counts over the failed attempt",
        ),
        pytest.param(
            [
                {"status": "completed", "conclusion": "success", "databaseId": 2},
                {"status": "queued", "conclusion": "", "databaseId": 3},
            ],
            MainCI.PENDING,
            id="a newer attempt still running counts",
        ),
    ],
)
def test_judge_main(runs: list[dict], verdict: MainCI) -> None:
    assert judge_main(runs) is verdict


def test_a_scheduled_run_on_the_commit_does_not_hold_the_train() -> None:
    pushed = {"databaseId": 1, "status": "completed", "conclusion": "success", "event": "push"}
    weekly = {"databaseId": 2, "status": "queued", "conclusion": "", "event": "schedule"}
    assert judge_main([pushed, weekly]) is MainCI.GREEN
    assert judge_main([weekly]) is MainCI.PENDING


DAILY = "Mutation testing (daily, shard 2 of 8)"


@pytest.mark.parametrize(
    ("jobs", "verdict"),
    [
        pytest.param(_green_run(_job(DAILY, "in_progress", "")), MainCI.GREEN, id="only daily mutants running"),
        pytest.param(_green_run(_job(DAILY, conclusion="failure")), MainCI.GREEN, id="a daily shard failing"),
        pytest.param(
            _green_run(
                _job("UI journeys (Firefox 2/3, axe-core, keyboard)", "in_progress", ""),
                _job("Service managers (launchd)", "queued", ""),
            ),
            MainCI.GREEN,
            id="optional jobs still running don't hold it",
        ),
        pytest.param(
            _green_run(_job("Dependencies (cargo-deny)", conclusion="failure")), MainCI.GREEN, id="an optional failure"
        ),
        pytest.param(_green_run(_job(CHECK_MAC, "in_progress", "")), MainCI.PENDING, id="a required job running"),
        pytest.param(
            _green_run(_job("Check (ubuntu-latest)", conclusion="failure")), MainCI.RED, id="a required failure"
        ),
        pytest.param(
            _green_run(_job("Release-build tests (no default features)", conclusion="timed_out")),
            MainCI.RED,
            id="a required timeout",
        ),
        pytest.param(
            _green_run(
                _job("UI build (web UI with the gallery, debug binary)", conclusion="failure"), without=(UI_AGG,)
            ),
            MainCI.RED,
            id="a failed job a required aggregate needs",
        ),
        pytest.param(
            _green_run(_job("Mutation testing (shard 2 of 2)", "in_progress", ""), without=(MUT_AGG,)),
            MainCI.PENDING,
            id="a shard of a required aggregate running",
        ),
        pytest.param(_green_run(without=(UI_AGG,)), MainCI.PENDING, id="a required aggregate not listed yet waits"),
        pytest.param([_job("Changed paths")], MainCI.PENDING, id="only Changed paths listed: the rest is coming"),
        pytest.param(_green_run(_job(MUT_AGG, conclusion="skipped")), MainCI.GREEN, id="skipped counts"),
        pytest.param(
            _green_run(_job(CHECK_MAC, conclusion="cancelled")), MainCI.PENDING, id="a canceled job waits for its rerun"
        ),
        pytest.param([_job(DAILY)], MainCI.PENDING, id="no gating job yet"),
    ],
)
def test_judge_jobs(jobs: list[dict], verdict: MainCI) -> None:
    assert judge_jobs(jobs).ci is verdict


def test_a_finished_run_without_a_required_job_does_not_wait_for_it() -> None:
    jobs = _green_run(without=(UI_AGG,))
    assert judge_jobs(jobs, run_done=False).ci is MainCI.PENDING
    assert judge_jobs(jobs, run_done=True).ci is MainCI.GREEN


def test_optional_failures_are_named_and_never_the_daily_mutants() -> None:
    jobs = _green_run(
        _job("Dependencies (cargo-deny)", conclusion="failure"),
        _job("UI journeys (WebKit 1/3, axe-core, keyboard)", conclusion="timed_out"),
        _job("Service managers (launchd)", conclusion="cancelled"),
        _job(DAILY, conclusion="failure"),
    )
    verdict = judge_jobs(jobs)
    assert verdict.ci is MainCI.GREEN
    assert verdict.optional_failures == ("Dependencies (cargo-deny)", "UI journeys (WebKit 1/3, axe-core, keyboard)")


def test_only_the_required_names_given_gate() -> None:
    """The rules API's set decides, not the fallback: a check the ruleset
    stopped requiring is optional."""
    required = REQUIRED_FALLBACK - {CHECK_MAC}
    jobs = _green_run(_job(CHECK_MAC, conclusion="failure"))
    verdict = judge_jobs(jobs, required)
    assert verdict.ci is MainCI.GREEN
    assert verdict.optional_failures == (CHECK_MAC,)
    assert judge_jobs(jobs) == JobsVerdict(MainCI.RED)


def test_a_required_job_github_never_started_needs_a_rerun() -> None:
    verdict = judge_jobs(_green_run(_dropped(CHECK_MAC, 7)), not_acquired={7}, now=NOW, run_done=True)
    assert verdict.ci is MainCI.PENDING
    assert verdict.dropped == (CHECK_MAC,)


def test_a_canceled_job_without_the_not_acquired_annotation_is_not_dropped() -> None:
    assert judge_jobs(_green_run(_dropped(CHECK_MAC, 7)), not_acquired={8}).dropped == ()
    started = _job(CHECK_MAC, conclusion="cancelled", id=7, runner_name="GitHub Actions 12", steps=[{"name": "x"}])
    assert judge_jobs(_green_run(started), not_acquired={7}).dropped == ()


def test_an_optional_job_github_never_started_is_ignored() -> None:
    verdict = judge_jobs(_green_run(_dropped("Service managers (launchd)", 9)), not_acquired={9}, now=NOW)
    assert verdict == JobsVerdict(MainCI.GREEN)


def test_a_dropped_shard_excuses_its_own_aggregate_only() -> None:
    shard = "UI journeys (Chromium 2/3, axe-core, keyboard)"
    own = judge_jobs(_green_run(_dropped(shard, 5), _job(UI_AGG, conclusion="failure")), not_acquired={5})
    assert own.ci is MainCI.PENDING
    assert own.dropped == (shard, UI_AGG)
    other = judge_jobs(
        _green_run(_dropped("Mutation testing (shard 1 of 2)", 5), _job(UI_AGG, conclusion="failure")),
        not_acquired={5},
    )
    assert other.ci is MainCI.RED


def _queued(minutes_ago: int) -> dict:
    made = datetime.fromtimestamp(NOW - minutes_ago * 60, UTC).isoformat()
    return _job(CHECK_MAC, "queued", None, id=3, runner_name=None, created_at=made)


def test_a_required_job_queued_past_the_limit_counts_as_never_started() -> None:
    assert judge_jobs(_green_run(_queued(30)), now=NOW).dropped == (CHECK_MAC,)
    assert judge_jobs(_green_run(_queued(10)), now=NOW) == JobsVerdict(MainCI.PENDING, unfinished=(CHECK_MAC,))


def test_the_run_attempt_is_carried() -> None:
    assert judge_jobs([{**job, "run_attempt": 2} for job in _green_run()]).attempt == 2


@pytest.mark.parametrize(
    ("run_done", "attempt", "reran", "left", "step"),
    [
        pytest.param(False, 1, None, 1, Rerun.WAIT, id="a running run can't be rerun yet"),
        pytest.param(True, 1, None, 1, Rerun.RERUN, id="a finished run is rerun"),
        pytest.param(True, 2, None, 1, Rerun.RERUN, id="after the workflow's own rerun, the train's one"),
        pytest.param(True, 1, 1, 0, Rerun.SEEN, id="the rerun not visible yet"),
        pytest.param(False, 2, 1, 0, Rerun.SEEN, id="the rerun running"),
        pytest.param(True, 2, 1, 0, Rerun.STOP, id="dropped again after the train's last rerun"),
        pytest.param(True, 2, 1, 3, Rerun.RERUN, id="dropped again with reruns left"),
    ],
)
def test_rerun_step(run_done: bool, attempt: int, reran: int | None, left: int, step: Rerun) -> None:
    assert rerun_step(run_done, attempt, reran, left) is step


def test_required_names_come_from_the_rules_api_answer() -> None:
    rules = [
        {"type": "deletion"},
        {
            "type": "required_status_checks",
            "parameters": {"required_status_checks": [{"context": "Check (ubuntu-latest)"}, {"context": UI_AGG}]},
        },
    ]
    assert parse_required(rules) == {"Check (ubuntu-latest)", UI_AGG}
    assert parse_required(None) == frozenset()
    assert parse_required({"message": "Not Found"}) == frozenset()


def test_the_fallback_list_matches_development_md(configured: Config) -> None:
    """Ladderback's development.md §13.8 lists the ruleset's required checks;
    the configured fallback is that list. Runs only against a configuration
    whose root is a Ladderback checkout (MERGE_TRAIN_TEST_CONFIG), and only
    reads it."""
    path = configured.root / "docs" / "design" / "development.md"
    if not path.is_file():
        pytest.skip(
            f"no Ladderback checkout at {configured.root}: a check of Ladderback's own docs, which only a run with "
            "MERGE_TRAIN_TEST_CONFIG naming Ladderback's merge-train.toml can make; the suite's own "
            "configuration has no checkout, by design"
        )
    doc = path.read_text()
    section = doc.split("**Required check names.**", 1)[1].split("Renaming one", 1)[0]
    listed = {line.strip()[3:-1] for line in section.splitlines() if line.strip().startswith("- `")}
    assert listed == REQUIRED_FALLBACK


def test_records_an_optional_failure_once_per_job_per_day(tmp_path: Path) -> None:
    log = tmp_path / "state" / "main-optional-failures.log"
    assert record_optional_failures(log, "2026-12-16", "a1", ("deny", "webkit")) == ["deny", "webkit"]
    assert record_optional_failures(log, "2026-12-16", "b2", ("deny", "launchd")) == ["launchd"]
    assert record_optional_failures(log, "2026-12-17", "c3", ("deny",)) == ["deny"]
    assert log.read_text().splitlines() == [
        "2026-12-16\tdeny\ta1",
        "2026-12-16\twebkit\ta1",
        "2026-12-16\tlaunchd\tb2",
        "2026-12-17\tdeny\tc3",
    ]


def test_the_merge_wait_stops_only_on_a_required_failure() -> None:
    def pr(*checks: tuple[str, str]) -> dict:
        nodes = [{"name": name, "conclusion": conclusion} for name, conclusion in checks]
        return {
            "state": "OPEN",
            "headRefOid": "a" * 40,
            "commits": {"nodes": [{"commit": {"statusCheckRollup": {"contexts": {"nodes": nodes}}}}]},
        }

    optional = pr(("Dependencies (cargo-deny)", "FAILURE"), (CHECK_MAC, "SUCCESS"))
    assert judge_wait(optional, "a" * 40, REQUIRED_FALLBACK) is Wait.KEEP_WAITING
    assert judge_wait(optional, "a" * 40) is Wait.CHECK_FAILED
    required = pr(("Red-first check", "FAILURE"))
    assert judge_wait(required, "a" * 40, REQUIRED_FALLBACK) is Wait.CHECK_FAILED
    assert failed_checks(required, REQUIRED_FALLBACK) == ["Red-first check"]
    dropped = pr((CHECK_MAC, "CANCELLED"), ("UI journeys (WebKit 1/3, axe-core, keyboard)", "CANCELLED"))
    assert cancelled_required(dropped, REQUIRED_FALLBACK)
    assert not cancelled_required(pr(("Service managers (launchd)", "CANCELLED")), REQUIRED_FALLBACK)


EARLY, LATE = "2026-12-19T13:39:12Z", "2026-12-19T13:55:40Z"
# Ladderback #2467's two runs of one check: the later-created (higher id) one
# started 5 s before the other.
OLD, NEW = 155291025755, 155291032098


def rollup(*nodes: dict) -> dict:
    return {
        "state": "OPEN",
        "headRefOid": "a" * 40,
        "commits": {"nodes": [{"commit": {"statusCheckRollup": {"contexts": {"nodes": list(nodes)}}}}]},
    }


def run(name: str, conclusion: str | None, run_id: object = None, started: str | None = None) -> dict:
    """A check run as the rollup gives it; no `run_id`: none given."""
    node = {"name": name, "conclusion": conclusion, "startedAt": started, "isRequired": True}
    return node if run_id is None else {**node, "databaseId": run_id}


def test_an_older_failed_run_doesnt_count_once_a_newer_run_of_the_same_check_passed() -> None:
    """Ladderback #2532: the title check failed, the title was edited, and the
    rerun passed on the same head; GitHub judged it passing, the train stopped."""
    title = "Pull request title"
    pr = rollup(run(title, "FAILURE", OLD), run(title, "SUCCESS", NEW))
    assert failed_checks(pr) == []
    assert judge_wait(pr, "a" * 40) is Wait.KEEP_WAITING
    assert judge_wait(pr, "a" * 40, frozenset({title})) is Wait.KEEP_WAITING
    # The rollup's order doesn't decide: the newer run does.
    assert failed_checks(rollup(run(title, "SUCCESS", NEW), run(title, "FAILURE", OLD))) == []


def test_a_newer_failed_run_still_counts_after_an_older_pass() -> None:
    title = "Pull request title"
    pr = rollup(run(title, "FAILURE", NEW), run(title, "SUCCESS", OLD))
    assert failed_checks(pr) == [title]
    assert judge_wait(pr, "a" * 40, frozenset({title})) is Wait.CHECK_FAILED


def test_a_newer_pending_run_counts_as_pending() -> None:
    lint = "Lint"
    passed, running = run(lint, "SUCCESS", OLD), run(lint, None, NEW)
    assert newest_contexts(rollup(passed, running)) == [running]
    failed = run(lint, "FAILURE", OLD)
    assert judge_wait(rollup(failed, running), "a" * 40) is Wait.KEEP_WAITING


def test_a_run_is_newer_by_its_id_not_its_start() -> None:
    """Ladderback #2467: the later-created run started first; #2419: two runs
    started in the same second. A run's id is the order GitHub made them in."""
    title = "Pull request title"
    newer_first = rollup(run(title, "FAILURE", OLD, "2026-12-19T13:55:45Z"), run(title, "SUCCESS", NEW, LATE))
    assert failed_checks(newer_first) == []
    same_second = rollup(run(title, "SUCCESS", NEW, LATE), run(title, "FAILURE", OLD, LATE))
    assert failed_checks(same_second) == []
    assert failed_checks(rollup(run(title, "FAILURE", NEW, LATE), run(title, "SUCCESS", OLD, LATE))) == [title]


def test_each_check_is_judged_by_its_own_newest_run() -> None:
    a, b = run("A", "FAILURE", NEW), run("B", "SUCCESS", NEW + 1)
    older_a, older_b = run("A", "SUCCESS", OLD), run("B", "FAILURE", OLD + 1)
    assert newest_contexts(rollup(older_a, b, a, older_b)) == [a, b]
    assert failed_checks(rollup(older_a, b, a, older_b)) == ["A"]


def test_a_run_without_an_id_counts_as_the_newest() -> None:
    """A cautious default only: every check run GitHub gives has an id. One
    without counts as the newest, so a pass with an id can't hide it."""
    lint = "Lint"
    unknown = run(lint, None)
    assert newest_contexts(rollup(run(lint, "SUCCESS", NEW), unknown)) == [unknown]
    assert newest_contexts(rollup(unknown, run(lint, "SUCCESS", NEW))) == [unknown]
    # An id that isn't a number is no id: it never meets a number in a comparison.
    odd = run(lint, None, "155291032099")
    assert newest_contexts(rollup(run(lint, "SUCCESS", NEW), odd)) == [odd]


def test_a_commit_status_is_judged_by_its_newest_entry() -> None:
    old = {"context": "ci/x", "state": "FAILURE", "createdAt": EARLY}
    new = {"context": "ci/x", "state": "SUCCESS", "createdAt": LATE}
    assert failed_checks(rollup(old, new)) == []
    assert failed_checks(rollup({**old, "createdAt": LATE}, {**new, "createdAt": EARLY})) == ["ci/x"]
    undated = {"context": "ci/x", "state": "PENDING"}
    assert newest_contexts(rollup(new, undated)) == [undated]
    # A time that isn't text is no time: it never meets text in a comparison.
    odd = {"context": "ci/x", "state": "PENDING", "createdAt": 1766152540}
    assert newest_contexts(rollup(new, odd)) == [odd]


def test_a_check_run_and_a_commit_status_of_one_name_are_each_judged() -> None:
    passed = run("X", "SUCCESS", NEW)
    status = {"context": "X", "state": "FAILURE", "createdAt": LATE}
    assert newest_contexts(rollup(passed, status)) == [passed, status]
    assert failed_checks(rollup(passed, status)) == ["X"]


def test_a_tie_counts_the_failure() -> None:
    """Two entries of one check that nothing orders: the failure counts rather
    than hide behind a pass."""
    for nodes in (
        (run("A", "SUCCESS"), run("A", "FAILURE")),
        (run("A", "FAILURE"), run("A", "SUCCESS")),
        (
            {"context": "A", "state": "SUCCESS", "createdAt": LATE},
            {"context": "A", "state": "ERROR", "createdAt": LATE},
        ),
        (
            {"context": "A", "state": "ERROR", "createdAt": LATE},
            {"context": "A", "state": "SUCCESS", "createdAt": LATE},
        ),
    ):
        assert failed_checks(rollup(*nodes)) == ["A"]


def test_a_cancellation_counts_only_on_the_newest_run() -> None:
    required = frozenset({CHECK_MAC})
    rerun = rollup(run(CHECK_MAC, "CANCELLED", OLD), run(CHECK_MAC, "SUCCESS", NEW))
    assert not cancelled_required(rerun, required)
    dropped = rollup(run(CHECK_MAC, "SUCCESS", OLD), run(CHECK_MAC, "CANCELLED", NEW))
    assert cancelled_required(dropped, required)


class SafeName(unittest.TestCase):
    def test_slashes_become_underscores(self):
        self.assertEqual(safe_name("feat/1468-5c-hub-recover-empty"), "feat_1468-5c-hub-recover-empty")


class Repo:
    """A throwaway repository with a bare origin and one pushed branch, `feat/x`,
    checked out in the worktree `.worktrees/q-x`."""

    def __init__(self, base: Path) -> None:
        self.base, self.root = base, base / "repo"
        self.wt = self.root / ".worktrees" / "q-x"
        subprocess.run(("git", "init", "-q", "--bare", str(base / "origin.git")), check=True)
        subprocess.run(("git", "init", "-q", "-b", "main", str(self.root)), check=True)
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "init")
        self.git("remote", "add", "origin", str(base / "origin.git"))
        self.git("worktree", "add", "-q", "-b", "feat/x", str(self.wt))
        self.git("push", "-q", "origin", "main", "feat/x")

    def git(self, *args: str, cwd: Path | None = None) -> None:
        subprocess.run(("git", *args), cwd=cwd or self.root, check=True, capture_output=True)

    def tip(self, branch: str) -> str:
        return subprocess.run(
            ("git", "rev-parse", branch), cwd=self.root, capture_output=True, text=True, check=True
        ).stdout.strip()

    def branches(self, where: Path) -> list[str]:
        return subprocess.run(
            ("git", "for-each-ref", "--format=%(refname:short)", "refs/heads"),
            cwd=where,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repo:
    made = Repo(tmp_path)
    monkeypatch.setattr(train, "ROOT", made.root)
    monkeypatch.setattr(train, "BUNDLES", tmp_path / "bundles")
    monkeypatch.setattr(train, "say", lambda _: None)
    return made


def test_cleanup_bundles_then_removes_the_worktree_and_both_branches(repo: Repo) -> None:
    clean_up(repo.wt, "feat/x", 1, repo.tip("feat/x"))
    assert (train.BUNDLES / "feat_x.bundle").is_file()
    assert not repo.wt.exists()
    assert "feat/x" not in repo.branches(repo.root)
    assert "feat/x" not in repo.branches(repo.base / "origin.git")


def test_cleanup_leaves_a_worktree_with_changes_alone(repo: Repo) -> None:
    (repo.wt / "f").write_text("x")
    repo.git("add", "f", cwd=repo.wt)
    clean_up(repo.wt, "feat/x", 1, repo.tip("feat/x"))
    assert repo.wt.exists()
    assert "feat/x" in repo.branches(repo.root)
    assert not (train.BUNDLES / "feat_x.bundle").exists()


class Summary(unittest.TestCase):
    def test_takes_the_last_tests_and_scenarios_lines(self):
        log = "Summary [ 46s] 7424 tests run: 7424 passed\nnoise\n1465 scenarios (1465 passed)\n"
        self.assertEqual(summary(log), "Summary [ 46s] 7424 tests run: 7424 passed | 1465 scenarios (1465 passed)")


class Arguments(unittest.TestCase):
    def test_coderabbit_is_asked_only_when_requested(self):
        self.assertEqual(train.parse_args(["q-1", "q-2"]), (["q-1", "q-2"], False, False))

    def test_the_flag_asks_coderabbit_for_every_pr(self):
        self.assertEqual(train.parse_args(["--coderabbit", "q-1"]), (["q-1"], True, False))

    def test_a_pr_that_fixes_main_skips_the_main_gate(self):
        self.assertEqual(train.parse_args(["--fixes-main", "q-1", "q-2"]), (["q-1", "q-2"], False, True))

    def test_no_worktree_is_refused(self):
        self.assertIsNone(train.parse_args(["--coderabbit"]))
        self.assertIsNone(train.parse_args(["--fixes-main"]))
        self.assertIsNone(train.parse_args(["-h"]))


@pytest.fixture
def hung_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A `gh` on PATH that never answers, with the gh time limit cut to 0.3 s."""
    fake = tmp_path / "gh"
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{train.os.environ['PATH']}")
    monkeypatch.setattr(train, "GH_TIMEOUT_S", 0.3)


def test_a_gh_call_that_never_answers_stops_the_train(hung_gh: None) -> None:
    with pytest.raises(train.NoAnswer) as unanswered:
        train.run("gh", "pr", "ready", "1")
    assert str(unanswered.value) == "`gh pr ready` gave no answer in 0.3 s"


def test_a_gh_json_call_that_never_answers_counts_as_a_network_error(hung_gh: None) -> None:
    assert train.gh_json("api", "graphql") is None


REQUIRED = frozenset({"Check", "Pull request title"})


@pytest.mark.parametrize(
    ("newer", "older", "ready"),
    [
        # Ladderback #2467's shape: the newer run (the higher id) started first.
        ("SUCCESS", "FAILURE", True),
        ("FAILURE", "SUCCESS", False),
    ],
)
def test_a_required_check_passes_by_its_newest_run(newer: str, older: str, ready: bool) -> None:
    title = (run("Pull request title", newer, 2, "16:39:08"), run("Pull request title", older, 1, "16:39:13"))
    assert train.required_passed(rollup(run("Check", "SUCCESS", 3), *title), REQUIRED) is ready


@pytest.mark.parametrize(
    ("check", "ready"),
    [("SKIPPED", True), ("NEUTRAL", True), (None, False), ("CANCELLED", False), ("FAILURE", False)],
)
def test_a_required_check_skipped_or_neutral_passes_and_nothing_else_does(check: str | None, ready: bool) -> None:
    nodes = (run("Check", check, 3), run("Pull request title", "SUCCESS", 2))
    assert train.required_passed(rollup(*nodes), REQUIRED) is ready


def test_an_answer_with_no_head_commit_isnt_whole() -> None:
    assert train.whole({"headRefOid": "a" * 40, "commits": {"nodes": []}}) is False


def status(name: str, state: str, required: bool) -> dict:
    return {"context": name, "state": state, "createdAt": "2026-12-19T16:39:08Z", "isRequired": required}


@pytest.mark.parametrize(("state", "ready"), [("SUCCESS", True), ("PENDING", False), ("ERROR", False)])
def test_a_commit_status_github_requires_is_judged_by_its_state(state: str, ready: bool) -> None:
    nodes = (run("Check", "SUCCESS", 3), status("Pull request title", state, True))
    assert train.required_passed(rollup(*nodes), REQUIRED) is ready


def test_a_passing_commit_status_github_doesnt_require_leaves_the_check_missing() -> None:
    nodes = (run("Check", "SUCCESS", 3), status("Pull request title", "SUCCESS", False))
    assert train.required_passed(rollup(*nodes), REQUIRED) is False
    pr = _pr(headRefOid="a" * 40)
    named = [n for n in REQUIRED_FALLBACK if n != "Pull request title"]
    checks = train.buckets(rollup(*(run(n, "SUCCESS", 1) for n in named), nodes[1]))
    assert "required check 'Pull request title' is missing on aaaaaaaaa" in _refusals(pr, checks=checks)


@pytest.mark.parametrize("status_last", [True, False])
def test_a_passing_commit_status_doesnt_stand_in_for_a_failed_run_of_its_name(status_last: bool) -> None:
    failed_run, passing = run("Pull request title", "FAILURE", 2), status("Pull request title", "SUCCESS", False)
    pair = (failed_run, passing) if status_last else (passing, failed_run)
    assert train.required_passed(rollup(run("Check", "SUCCESS", 3), *pair), REQUIRED) is False


def test_a_required_commit_status_not_reported_yet_is_named_so() -> None:
    pr = _pr(headRefOid="a" * 40)
    named = [n for n in REQUIRED_FALLBACK if n != "Pull request title"]
    nodes = (*(run(n, "SUCCESS", 1) for n in named), status("Pull request title", "EXPECTED", True))
    checks = train.buckets(rollup(*nodes))
    assert "required check 'Pull request title' hasn't reported on aaaaaaaaa" in _refusals(pr, checks=checks)


@pytest.mark.parametrize(("check", "said"), [(None, "pending"), ("CANCELLED", "cancelled"), ("FAILURE", "fail")])
def test_a_required_check_not_passed_is_named_by_its_state(check: str | None, said: str) -> None:
    pr = _pr(headRefOid="a" * 40)
    checks = train.buckets(
        rollup(
            *(run(name, "SUCCESS", 1) for name in REQUIRED_FALLBACK if name != "Check (macos-latest)"),
            run("Check (macos-latest)", check, 2),
        )
    )
    assert f"required check 'Check (macos-latest)' is {said} on aaaaaaaaa" in _refusals(pr, checks=checks)


def test_a_required_check_with_no_run_yet_hasnt_passed() -> None:
    assert train.required_passed(rollup(run("Pull request title", "SUCCESS", 2)), REQUIRED) is False


def test_progress_also_goes_to_the_train_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "train.log"
    monkeypatch.setattr(train, "TRAIN_LOG", log)
    train.say("#1 ready")
    assert "train: #1 ready" in log.read_text()


# --- batches -------------------------------------------------------------------


GREEN_CHECKS = [{"name": name, "bucket": "pass"} for name in REQUIRED_FALLBACK if name != "Red-first check"] + [
    {"name": "Red-first check", "bucket": "skipping"}
]


def _refusals(pr=None, open_list=(), seen=(), checks=None) -> list[str]:
    return batch_refusals(pr or _pr(), list(open_list), set(seen), GREEN_CHECKS if checks is None else checks)


def test_a_green_open_pr_with_nothing_unread_may_join() -> None:
    assert _refusals() == []


@pytest.mark.parametrize(
    ("pr", "reason"),
    [
        (_pr(isDraft=True), "draft"),
        (_pr(labels=[{"name": "parked"}]), "parked"),
        (_pr(state="CLOSED"), "closed"),
        (_pr(baseRefName="feat/b"), "stacked"),
        (_pr(body="Stacked on #12\n\nmore"), "stacked"),
    ],
)
def test_a_pr_that_must_not_join_is_refused(pr: dict, reason: str) -> None:
    assert any(reason in line for line in _refusals(pr))


def test_a_pr_with_another_stacked_on_it_is_refused() -> None:
    above = {"number": 7, "baseRefName": "feat/a"}
    assert any("#7 stacked on it" in line for line in _refusals(open_list=[above]))


def test_an_unread_review_refuses_until_the_train_has_said_it() -> None:
    review = {"id": "R1", "author": {"login": "nledford"}, "state": "COMMENTED", "body": "", "commit": {"oid": H}}
    pr = _pr(reviews={"nodes": [review]})
    assert any("unread review by nledford" in line for line in _refusals(pr))
    assert _refusals(pr, seen={"R1"}) == []


def test_review_findings_on_the_head_refuse_even_when_read() -> None:
    review = {
        "id": "R1",
        "author": {"login": "coderabbitai"},
        "state": "COMMENTED",
        "body": "## Actionable comments posted: 1",
        "commit": {"oid": H},
    }
    assert any("findings" in line for line in _refusals(_pr(reviews={"nodes": [review]}), seen={"R1"}))


def test_a_required_check_not_passed_or_missing_refuses() -> None:
    failing = [
        *(c for c in GREEN_CHECKS if c["name"] != "Check (macos-latest)"),
        {"name": "Check (macos-latest)", "bucket": "fail"},
    ]
    assert any("'Check (macos-latest)' is fail" in line for line in _refusals(checks=failing))
    missing = [c for c in GREEN_CHECKS if c["name"] != "Pull request title"]
    assert any("'Pull request title' is missing" in line for line in _refusals(checks=missing))


def test_a_behaviour_pr_needs_red_first_passed_not_skipped() -> None:
    pr = _pr(labels=[{"name": "behaviour"}])
    assert any("red-first" in line for line in _refusals(pr))
    passed = [
        c if c["name"] != "Red-first check" else {"name": "Red-first check", "bucket": "pass"} for c in GREEN_CHECKS
    ]
    assert _refusals(pr, checks=passed) == []


RULES = [
    {"type": "deletion", "parameters": None},
    {"type": "pull_request", "parameters": {"allowed_merge_methods": ["squash"]}},
    {
        "type": "required_status_checks",
        "parameters": {
            "strict_required_status_checks_policy": False,
            "required_status_checks": [{"context": name} for name in sorted(REQUIRED_FALLBACK)],
        },
    },
]


def _rules(strict=False, methods=("squash",), names=REQUIRED_FALLBACK) -> list[dict]:
    return [
        RULES[0],
        {"type": "pull_request", "parameters": {"allowed_merge_methods": list(methods)}},
        {
            "type": "required_status_checks",
            "parameters": {
                "strict_required_status_checks_policy": strict,
                "required_status_checks": [{"context": name} for name in sorted(names)],
            },
        },
    ]


def test_preflight_passes_on_todays_ruleset() -> None:
    assert preflight_problems(_rules()) == []


@pytest.mark.parametrize(
    ("rules", "problem"),
    [
        (_rules(strict=True), "strict"),
        (_rules(methods=("squash", "merge")), "merge methods"),
        (_rules(names=REQUIRED_FALLBACK | {"Wasm tests (Node)"}), "required checks changed"),
        (_rules(names=REQUIRED_FALLBACK - {"Red-first check"}), "required checks changed"),
        ([RULES[0]], "no required status checks"),
        (None, "no required status checks"),
    ],
)
def test_preflight_refuses_when_a_setting_batching_needs_changed(rules, problem: str) -> None:
    assert any(problem in line for line in preflight_problems(rules))


def test_runner_seconds_counts_completed_time_and_skips_bad_timestamps() -> None:
    jobs = [
        {"started_at": "2026-12-17T10:00:00Z", "completed_at": "2026-12-17T10:01:30Z"},
        {"started_at": "2026-12-17T10:02:00+00:00", "completed_at": "2026-12-17T10:03:00+00:00"},
        {"started_at": "2026-12-17T10:04:00Z"},
        {"started_at": "2026-12-17T10:05:00", "completed_at": "2026-12-17T10:06:00Z"},
        {"started_at": "not-a-time", "completed_at": "2026-12-17T10:07:00Z"},
        {"started_at": "2026-12-17T10:08:00Z", "completed_at": "2026-12-17T10:08:10Z"},
        {"started_at": "2026-12-17T10:09:00Z", "completed_at": "2026-12-17T10:10:00"},
        {"started_at": "2026-12-17T10:00:00+02:00", "completed_at": "2026-12-17T10:01:00Z"},
        {"started_at": "2026-12-17T10:11:00Z", "completed_at": "2026-12-17T10:11:00.500000Z"},
        {"started_at": "2026-12-17T10:12:00Z", "completed_at": "2026-12-17T10:12:00Z"},
    ]
    assert train.runner_seconds(jobs) == 7540.5


def test_batch_attempt_records_dispatch_split_and_an_unknown_cost_until_the_run_ends() -> None:
    members = [Member(n, "title", H, f"feature-{n}") for n in (1, 2)]
    built = Built("base", (("commit-1", "tree-1"), ("commit-2", "tree-2")))
    result = CIResult(CIVerdict.GREEN, run_id=7, branch="train/branch")

    record = attempt_record("batch", members, built, result, {"Pull request title"}, {"ui": "true"})

    assert record["kind"] == "batch"
    assert record["prs"] == [1, 2]
    assert record["ci_event"] == "workflow_dispatch"
    assert record["gated_on_dispatch"] == sorted(REQUIRED_FALLBACK - {"Pull request title"})
    dry = attempt_record("batch", members, built, None, {"Pull request title"}, {"ui": "true"})
    assert dry["ci_event"] == "dry-run"
    assert dry["runner_seconds"] is None

    assert record["not_gated_on_dispatch"] == ["Pull request title"]
    assert record["lanes"] == {"ui": "true"}
    assert (record["runner_seconds"], record["runner_seconds_per_pr"], record["runner_seconds_complete"]) == (
        None,
        None,
        False,
    )


def test_a_cost_goes_on_the_attempt_of_its_run(tmp_path: Path) -> None:
    receipt = Receipt(tmp_path / "receipt.json", {})
    receipt.append("attempts", {"run_id": 7, "prs": [1, 2]})
    receipt.append("attempts", {"run_id": 8, "prs": [1]})
    receipt.record_cost(7, train.RunCost(40.0, True))
    receipt.record_cost(9, train.RunCost(1.0, True))
    first, second = train.json.loads(receipt.path.read_text())["attempts"]
    assert first == {
        "run_id": 7,
        "prs": [1, 2],
        "runner_seconds": 40.0,
        "runner_seconds_per_pr": 20.0,
        "runner_seconds_complete": True,
    }
    assert second == {"run_id": 8, "prs": [1]}


def test_optional_jobs_summarize_failures_and_unfinished_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = [
        {
            "name": "Optional failure",
            "status": "completed",
            "conclusion": "failure",
            "started_at": "2026-12-17T10:00:00Z",
            "completed_at": "2026-12-17T10:02:00Z",
        },
        {"name": "Optional queued", "status": "queued", "conclusion": ""},
    ]
    monkeypatch.setattr(train, "read_jobs", lambda run, required, **_: (jobs, train.JobsVerdict(MainCI.GREEN)))
    monkeypatch.setattr(train, "OPTIONAL_WAIT_S", 0)
    monkeypatch.setattr(train.time, "monotonic", iter((0.0, 0.0, 1.0)).__next__)
    result = CIResult(CIVerdict.GREEN, run_id=7, branch="train/branch")

    summary = train.GitHubBatch(dry_run=False).optional_results(result)

    assert summary == {"run_id": 7, "failed": ["Optional failure"], "unfinished": ["Optional queued"]}


def test_optional_jobs_that_cant_be_read_are_unreadable_by_the_end_of_their_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read after the batch merged, they decide nothing: a read that keeps
    failing ends in the summary, no stop, once the optional jobs' wait is up."""
    gh = FakeGitHub(monkeypatch)
    gh.dispatch("train/branch")
    gh.failing["jobs"] = 10**6
    gh.clock.sleep(600)  # the train ran a while before
    result = CIResult(CIVerdict.GREEN, run_id=100, branch="train/branch")

    summary = train.GitHubBatch(dry_run=False).optional_results(result)

    assert summary == {"run_id": 100, "failed": [], "unfinished": ["(jobs unreadable)"]}
    waited = gh.clock.monotonic() - 600
    assert train.OPTIONAL_WAIT_S < waited <= train.OPTIONAL_WAIT_S + train.READ_RETRY_S


def test_a_dispatched_run_read_as_no_object_gives_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    """An answer of the wrong shape for the run is read as no verdict yet, never as jobs."""
    ops = train.GitHubBatch(dry_run=False)
    monkeypatch.setattr(ops, "new_branch", lambda: "train/x")
    monkeypatch.setattr(ops, "find_run", lambda branch, commit: {"databaseId": 7})
    monkeypatch.setattr(train, "run", lambda *args, **kwargs: "")
    monkeypatch.setattr(train, "git", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""))
    monkeypatch.setattr(train, "read_retrying", lambda what, read: ["not a run"])
    monkeypatch.setattr(train, "CI_REPORT_S", 0)
    result = ops.ci(Built("base", (("commit", "tree"),)), [Member(1, "title", H, "feature")])
    assert (result.verdict, result.why) == (CIVerdict.ABANDONED, "no verdict in 0 h")


@pytest.mark.parametrize(
    ("jobs_verdict", "view_status", "expected_verdict", "expected_failed", "expected_why"),
    [
        pytest.param(
            JobsVerdict(MainCI.PENDING, dropped=("Check (ubuntu-latest)",)),
            "in_progress",
            CIVerdict.ABANDONED,
            (),
            "GitHub never started Check (ubuntu-latest)",
            id="dropped-required-job",
        ),
        pytest.param(
            JobsVerdict(MainCI.GREEN),
            "completed",
            CIVerdict.GREEN,
            (),
            "",
            id="green",
        ),
        pytest.param(
            JobsVerdict(MainCI.RED),
            "completed",
            CIVerdict.RED,
            ("Check (ubuntu-latest)",),
            "",
            id="red",
        ),
        pytest.param(
            JobsVerdict(MainCI.PENDING),
            "completed",
            CIVerdict.ABANDONED,
            (),
            "the run ended with no verdict on the required jobs",
            id="completed-without-verdict",
        ),
    ],
)
def test_batch_ci_results_preserve_each_verdict_and_accounting(
    monkeypatch: pytest.MonkeyPatch,
    jobs_verdict: JobsVerdict,
    view_status: str,
    expected_verdict: CIVerdict,
    expected_failed: tuple[str, ...],
    expected_why: str,
) -> None:
    ops = train.GitHubBatch(dry_run=False)
    monkeypatch.setattr(ops, "new_branch", lambda: "train/x")
    monkeypatch.setattr(ops, "find_run", lambda branch, commit: {"databaseId": 7})
    monkeypatch.setattr(train, "run", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        train,
        "git",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""),
    )
    jobs = [
        {
            "name": "Check (ubuntu-latest)",
            "status": "completed",
            "conclusion": "failure" if expected_verdict is CIVerdict.RED else "success",
            "started_at": "2026-12-17T10:00:00Z",
            "completed_at": "2026-12-17T10:01:00Z",
        }
    ]
    monkeypatch.setattr(train, "read_retrying", lambda what, read: {"status": view_status})
    monkeypatch.setattr(train, "read_jobs", lambda run, required, **_: (jobs, jobs_verdict))
    monkeypatch.setattr(train, "CI_REPORT_S", 60)
    monkeypatch.setattr(train, "watch", lambda: None)
    monkeypatch.setattr(train.time, "sleep", lambda _: None)

    result = ops.ci(Built("base", (("commit", "tree"),)), [Member(1, "title", H, "feature")])

    assert result.verdict is expected_verdict
    assert result.run_id == 7
    assert result.branch == "train/x"
    assert result.failed == expected_failed
    assert result.why == expected_why


def test_batch_ci_is_abandoned_when_no_verdict_arrives_in_time(monkeypatch: pytest.MonkeyPatch) -> None:
    ops = train.GitHubBatch(dry_run=False)
    monkeypatch.setattr(ops, "new_branch", lambda: "train/x")
    monkeypatch.setattr(ops, "find_run", lambda branch, commit: {"databaseId": 7})
    monkeypatch.setattr(train, "run", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        train,
        "git",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""),
    )
    jobs = [
        {
            "name": "Tests",
            "status": "completed",
            "conclusion": "success",
            "started_at": "2026-12-17T10:00:00Z",
            "completed_at": "2026-12-17T10:01:00Z",
        }
    ]
    monkeypatch.setattr(train, "read_retrying", lambda what, read: {"status": "in_progress"})
    monkeypatch.setattr(
        train,
        "read_jobs",
        lambda run, required, **_: (jobs, train.JobsVerdict(MainCI.PENDING)),
    )
    monkeypatch.setattr(train, "CI_REPORT_S", 7200)
    monkeypatch.setattr(train.time, "monotonic", iter((0.0, 7201.0)).__next__)

    result = ops.ci(Built("base", (("commit", "tree"),)), [Member(1, "title", H, "feature")])

    assert result.verdict is CIVerdict.ABANDONED
    assert result.run_id == 7
    assert result.branch == "train/x"
    assert result.why == "no verdict in 2 h"


def _dropping(monkeypatch: pytest.MonkeyPatch, statuses: list[str], jobs_answer: object) -> list[tuple]:
    """GitHubBatch.drop's GitHub: `run view` answers `statuses` in turn, the
    jobs endpoint `jobs_answer`; the calls made."""
    calls: list[tuple] = []
    views = iter(statuses)

    def gh_json(*args: str) -> object:
        calls.append(args)
        if args[:2] == ("run", "view"):
            return {"status": next(views)}
        return jobs_answer

    monkeypatch.setattr(train, "gh_json", gh_json)
    monkeypatch.setattr(train, "run", lambda *args, **kwargs: calls.append(args) or "")
    monkeypatch.setattr(train, "git", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""))
    monkeypatch.setattr(train.time, "sleep", lambda _: None)
    return calls


def _timed(name: str, start: str, end: str | None) -> dict:
    return {"name": name, "started_at": f"2026-12-17T10:{start}Z", "completed_at": end and f"2026-12-17T10:{end}Z"}


def test_dropping_a_run_counts_its_jobs_once_it_has_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cost is read after the cancel took effect, so a job canceled
    mid-run counts up to its end, not just to when the verdict came."""
    jobs = [_timed("Tests", "00:00", "02:00"), _timed("Optional", "00:00", "05:30")]
    calls = _dropping(monkeypatch, ["in_progress", "completed"], {"total_count": 2, "jobs": jobs})
    ops = train.GitHubBatch(dry_run=False)
    ops.live["train/x"] = 7
    assert ops.drop("train/x") == train.RunCost(450.0, True)
    assert ("gh", "run", "cancel", "7") in calls
    assert calls[-1] == ("api", f"repos/{'/'.join(train.REPO)}/actions/runs/7/jobs?per_page=100&filter=all")


def test_closing_records_the_cost_of_a_run_still_live(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A run left live by an unexpected exit is dropped on close, and its
    cost still lands on its attempt."""
    jobs = [_timed("Tests", "00:00", "02:00")]
    _dropping(monkeypatch, ["completed"], {"total_count": 1, "jobs": jobs})
    monkeypatch.setattr(train, "BATCH_WT", tmp_path / "no-worktree")
    receipt = Receipt(tmp_path / "receipt.json", {"attempts": [{"run_id": 7, "prs": [1, 2]}]})
    ops = train.GitHubBatch(dry_run=False)
    ops.live["train/x"] = 7
    ops.close(receipt)
    attempt = receipt.data["attempts"][0]
    assert (attempt["runner_seconds"], attempt["runner_seconds_complete"], ops.live) == (120.0, True, {})


def test_a_job_whose_times_dont_parse_makes_the_cost_a_lower_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = [
        _timed("Tests", "00:00", "01:00"),
        {"name": "Lint", "started_at": None, "completed_at": "2026-12-17T10:02Z"},
    ]
    _dropping(monkeypatch, ["completed"], {"total_count": 2, "jobs": jobs})
    ops = train.GitHubBatch(dry_run=False)
    ops.live["train/x"] = 7
    assert ops.drop("train/x") == train.RunCost(60.0, False)


def test_a_failed_git_call_stops_unless_told_not_to(tmp_path: Path) -> None:
    with pytest.raises(Stop, match="`git rev-parse no-such-ref` failed"):
        train.git("rev-parse", "no-such-ref", cwd=tmp_path)
    assert train.git("rev-parse", "no-such-ref", cwd=tmp_path, check=False).returncode != 0


def test_finishing_a_run_without_its_optional_jobs_drops_it_and_returns_its_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = [_timed("Tests", "00:00", "02:00")]
    calls = _dropping(monkeypatch, ["completed"], {"total_count": 1, "jobs": jobs})
    ops = train.GitHubBatch(dry_run=False)
    ops.live["train/x"] = 7
    done = ops.finish(CIResult(CIVerdict.RED, 7, "train/x", ("Tests",), ""), wait_optional=False)
    assert done == train.Finished(None, train.RunCost(120.0, True))
    assert ("gh", "run", "cancel", "7") in calls
    assert calls[-1] == ("api", f"repos/{'/'.join(train.REPO)}/actions/runs/7/jobs?per_page=100&filter=all")


@pytest.mark.parametrize(
    ("statuses", "answer", "expected"),
    [
        pytest.param(["completed"], None, train.RunCost(None, False), id="jobs-unreadable"),
        pytest.param(["completed"], {"jobs": "nonsense"}, train.RunCost(None, False), id="jobs-malformed"),
        pytest.param(
            ["in_progress"] * 20,
            {"total_count": 1, "jobs": [_timed("Tests", "00:00", "01:00")]},
            train.RunCost(60.0, False),
            id="run-never-ended",
        ),
        pytest.param(
            ["completed"],
            {"total_count": 1, "jobs": [_timed("Tests", "00:00", None)]},
            train.RunCost(0.0, False),
            id="a-job-unfinished",
        ),
        pytest.param(
            ["completed"],
            {"total_count": 101, "jobs": [_timed("Tests", "00:00", "01:00")]},
            train.RunCost(60.0, False),
            id="more-jobs-than-one-page",
        ),
    ],
)
def test_a_dropped_runs_cost_is_unknown_or_partial_when_github_cant_say(
    monkeypatch: pytest.MonkeyPatch, statuses: list[str], answer: object, expected: train.RunCost
) -> None:
    _dropping(monkeypatch, statuses, answer)
    clock = iter(range(0, 10_000, 10))
    monkeypatch.setattr(train.time, "monotonic", lambda: float(next(clock)))
    ops = train.GitHubBatch(dry_run=False)
    ops.live["train/x"] = 7
    assert ops.drop("train/x") == expected


def _pr_runs(monkeypatch: pytest.MonkeyPatch, runs: object, jobs: dict[int, object]) -> list[tuple]:
    calls: list[tuple] = []

    def gh_json(*args: str) -> object:
        calls.append(args)
        if args[:2] == ("run", "list"):
            return runs
        return jobs[int(args[1].split("/runs/")[1].split("/")[0])]

    monkeypatch.setattr(train, "gh_json", gh_json)
    return calls


def test_a_prs_own_ci_cost_sums_its_pull_request_runs_on_its_head(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = [{"databaseId": 5, "status": "completed"}, {"databaseId": 6, "status": "completed"}]
    tests, lint = [_timed("Tests", "00:00", "01:00")], [_timed("Lint", "00:00", "00:30")]
    calls = _pr_runs(monkeypatch, runs, {5: {"total_count": 1, "jobs": tests}, 6: {"total_count": 1, "jobs": lint}})
    member = Member(4, "t", "h" * 40, "feat/x")
    assert train.GitHubBatch(dry_run=False).pr_cost(member) == train.RunCost(90.0, True)
    assert calls[0] == (
        "run", "list", "--workflow", train.CONFIG.workflow, "--commit", "h" * 40, "--event", "pull_request",
        "--limit", "20", "--json", "databaseId,status",
    )  # fmt: skip


@pytest.mark.parametrize(
    ("runs", "jobs", "expected"),
    [
        pytest.param(None, {}, train.RunCost(None, False), id="runs-unreadable"),
        pytest.param([], {}, train.RunCost(None, False), id="no-runs"),
        pytest.param(["junk"], {}, train.RunCost(None, False), id="run-not-an-object"),
        pytest.param(
            [{"databaseId": None, "status": "completed"}], {}, train.RunCost(None, False), id="run-id-missing"
        ),
        pytest.param(
            [{"databaseId": 5, "status": "completed"}], {5: None}, train.RunCost(None, False), id="jobs-unreadable"
        ),
        pytest.param(
            [{"databaseId": 5, "status": "completed"}, {"databaseId": 6, "status": "completed"}],
            {5: {"total_count": 1, "jobs": [_timed("Tests", "00:00", "01:00")]}, 6: None},
            train.RunCost(60.0, False),
            id="one-run-unreadable-keeps-the-rest",
        ),
        pytest.param(
            [{"databaseId": 6, "status": "completed"}, {"databaseId": 5, "status": "completed"}],
            {5: {"total_count": 1, "jobs": [_timed("Tests", "00:00", "01:00")]}, 6: None},
            train.RunCost(60.0, False),
            id="an-unreadable-first-run-keeps-the-rest",
        ),
        pytest.param(
            [{"databaseId": 5, "status": "in_progress"}],
            {5: {"total_count": 1, "jobs": [_timed("Tests", "00:00", "01:00")]}},
            train.RunCost(60.0, False),
            id="run-still-going",
        ),
        pytest.param(
            [{"databaseId": n, "status": "completed"} for n in range(20)],
            {n: {"total_count": 1, "jobs": [_timed("Tests", "00:00", "00:01")]} for n in range(20)},
            train.RunCost(20.0, False),
            id="more-runs-than-listed",
        ),
    ],
)
def test_a_prs_own_ci_cost_is_unknown_or_partial_when_github_cant_say(
    monkeypatch: pytest.MonkeyPatch, runs: object, jobs: dict[int, object], expected: train.RunCost
) -> None:
    _pr_runs(monkeypatch, runs, jobs)
    assert train.GitHubBatch(dry_run=False).pr_cost(Member(4, "t", "h" * 40, "feat/x")) == expected


def test_a_branch_with_no_run_has_no_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _dropping(monkeypatch, [], None)
    ops = train.GitHubBatch(dry_run=False)
    ops.live["train/x"] = None
    assert ops.drop("train/x") is None
    assert calls == []


def test_finishing_a_run_returns_its_optional_summary_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    ops = train.GitHubBatch(dry_run=False)
    monkeypatch.setattr(ops, "optional_results", lambda result: {"run_id": result.run_id})
    monkeypatch.setattr(ops, "drop", lambda branch: train.RunCost(12.0, True))
    result = CIResult(CIVerdict.GREEN, run_id=7, branch="train/x")
    assert ops.finish(result, wait_optional=True) == train.Finished({"run_id": 7}, train.RunCost(12.0, True))
    assert ops.finish(result, wait_optional=False) == train.Finished(None, train.RunCost(12.0, True))


def test_batch_arguments() -> None:
    assert parse_batch(["2401", "#2402"]) == [2401, 2402]
    assert parse_batch(["1"]) == [1]
    assert parse_batch(["1", "2", "3", "4"]) is None
    assert parse_batch(["1", "1"]) is None
    assert parse_batch(["q-1"]) is None
    assert parse_batch([]) is None


def test_a_dispatch_run_gates_only_the_required_checks_it_reports() -> None:
    gated, elsewhere = dispatch_required(REQUIRED_FALLBACK)
    assert gated == {
        "Check (ubuntu-latest)",
        "Check (macos-latest)",
        "UI journeys (Chromium, axe-core, keyboard)",
        "Release-build tests (no default features)",
    }
    assert elsewhere == {"Mutation testing (changed code)", "Red-first check", "Pull request title"}


def test_plan_keeps_the_order_and_sends_conflicting_prs_to_land_singly() -> None:
    assert plan_batch([1, 2, 3], set(), set()) == ([1, 2, 3], [])
    assert plan_batch([1, 2, 3], set(), {frozenset((1, 2))}) == ([1, 3], [2])
    assert plan_batch([1, 2, 3], {1}, set()) == ([2, 3], [1])
    assert plan_batch([1, 2], set(), {frozenset((1, 2))}) == ([], [1, 2])


def test_the_plan_says_why_each_pr_outside_the_batch_lands_singly() -> None:
    assert train.plan_reasons([1, 2, 3], [2, 3], {1}, set()) == {1: "conflicts with main"}
    assert train.plan_reasons([1, 2, 3], [1, 3], set(), {frozenset((1, 2))}) == {2: "conflicts with #1"}
    pairs = {frozenset((1, 3)), frozenset((2, 3)), frozenset((3, 4))}
    assert plan_batch([1, 2, 3, 4], set(), pairs) == ([1, 2, 4], [3])
    assert train.plan_reasons([1, 2, 3, 4], [1, 2, 4], set(), pairs) == {3: "conflicts with #1, #2, #4"}
    assert train.plan_reasons([1, 2], [], set(), {frozenset((1, 2))}) == {
        1: "conflicts with #2",
        2: "conflicts with #1",
    }
    assert train.plan_reasons([1, 2], [], {2}, set()) == {1: "no batch of two or more", 2: "conflicts with main"}


def test_a_build_conflict_keeps_a_batch_only_of_two_or_more() -> None:
    a, b, c = (Member(n, f"t{n}", H, f"b{n}") for n in (1, 2, 3))
    assert split_on_conflict([a, b, c], 2) == ([a, b], [c])
    assert split_on_conflict([a, b, c], 1) == ([], [a, b, c])


def test_merge_gate_head_change_aborts_before_a_moved_main_rebuilds() -> None:
    assert merge_gate({1: "a"}, {1: "a"}, "m", "m") is Gate.MERGE
    assert merge_gate({1: "a"}, {1: "a"}, "m", "m2") is Gate.MAIN_MOVED
    assert merge_gate({1: "a"}, {1: "b"}, "m", "m2") is Gate.HEAD_CHANGED
    assert merge_gate({1: "a"}, {1: None}, "m", "m") is Gate.HEAD_CHANGED


def test_landed_verdict() -> None:
    assert landed_verdict("p", "t", "p", "t") is Landed.OK
    assert landed_verdict("q", "t", "p", "t") is Landed.MAIN_MOVED
    assert landed_verdict("p", "u", "p", "t") is Landed.TREE_DIFFERS


def test_merge_refusal_rereads_open_draft_parked_and_head() -> None:
    assert merge_refusal(_pr(), H) is None
    assert "draft" in (merge_refusal(_pr(isDraft=True), H) or "")
    assert "parked" in (merge_refusal(_pr(labels=[{"name": "parked"}]), H) or "")
    assert "merged" in (merge_refusal(_pr(state="MERGED"), H) or "")
    assert "head moved" in (merge_refusal(_pr(headRefOid="x" * 40), H) or "")


@pytest.mark.parametrize(
    ("lanes_", "failed", "candidate"),
    [
        (
            {1: {"docs-only": "false", "ui": "false"}, 2: {"docs-only": "false", "ui": "true"}},
            ("UI journeys (Chromium 2/3, axe-core, keyboard)",),
            2,
        ),
        ({1: {"docs-only": "false"}, 2: {"docs-only": "true"}}, ("Check (ubuntu-latest)",), 1),
        ({1: {"docs-only": "true"}, 2: {"docs-only": "false"}}, ("Release-build tests (no default features)",), 2),
        ({1: {"docs-only": "false"}, 2: {"docs-only": "false"}}, ("Check (ubuntu-latest)",), 1),
        ({1: {"docs-only": "true"}, 2: {"docs-only": "false"}}, (), 1),
        (
            {
                1: {"docs-only": "false", "service": "false"},
                2: {"docs-only": "false", "service": "true"},
                3: {"docs-only": "false", "service": "true"},
            },
            ("Service managers (launchd)",),
            1,
        ),
    ],
)
def test_bisect_retests_the_one_member_that_changed_the_failing_lane_else_the_first(lanes_, failed, candidate) -> None:
    assert bisect_candidate(sorted(lanes_), lanes_, failed) == candidate


def test_bisect_verdict() -> None:
    assert bisect_verdict([1, 2], 1, alone_green=False) == BisectVerdict(1, (), None)
    assert bisect_verdict([1, 2], 1, alone_green=True) == BisectVerdict(2, (), 1)
    assert bisect_verdict([1, 2, 3], 2, alone_green=True) == BisectVerdict(None, (1, 3), 2)


def test_a_failed_read_is_retried_never_a_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "READ_RETRY_S", 0)
    answers = iter([None, None, {"state": "OPEN"}])
    assert read_retrying("#1", lambda: next(answers)) == {"state": "OPEN"}
    with pytest.raises(Stop) as batch:
        read_retrying("#1", lambda: None, deadline_s=0)
    assert str(batch.value) == "couldn't read #1 for 0 min; nothing was counted as red"
    with pytest.raises(Stop) as single:
        read_retrying("#1", lambda: None, deadline_s=0, then="; auto-merge not turned on")
    assert str(single.value) == "couldn't read #1 for 0 min; auto-merge not turned on"


@pytest.fixture
def receipt(tmp_path: Path) -> Receipt:
    return Receipt(tmp_path / "receipts" / "r.json", {})


G, R, A = CIVerdict.GREEN, CIVerdict.RED, CIVerdict.ABANDONED


def test_finishing_a_landed_batch_records_its_cost_and_optional_jobs(receipt: Receipt) -> None:
    ops = FakeOps([G])
    ops.costs = {1: train.RunCost(120.0, True)}
    ops.optional_summary = {"run_id": 1, "failed": ["Optional failure"], "unfinished": []}
    land_batch(_members(1, 2), [], ops, receipt)
    assert receipt.data["attempts"][0]["runner_seconds"] == 120.0
    assert receipt.data["attempts"][0]["runner_seconds_per_pr"] == 60.0
    assert receipt.data["optional"] == {"run_id": 1, "failed": ["Optional failure"], "unfinished": []}


def test_a_green_batch_merges_in_order_and_gates_only_its_last_commit(receipt: Receipt) -> None:
    ops = FakeOps([G])
    ops.tree_lanes_by_base = {"m1": {"docs-only": "false", "ui": "true"}}
    land_batch(_members(1, 2), [], ops, receipt)
    assert ops.merged == [1, 2]
    data = train.json.loads(receipt.path.read_text())
    assert data["outcome"] == "landed"
    assert data["gated"] == [{"commit": "sq2", "tree": "t1+2@m1", "run_id": 1, "run_kind": "workflow_dispatch"}]
    assert data["ungated"] == [{"pr": 1, "commit": "sq1", "why": train.UNGATED}]
    assert [m["verdict"] for m in data["merges"]] == ["ok", "ok"]
    assert data["attempts"][0]["combined_tree"] == "t1+2@m1"
    assert data["attempts"][0]["kind"] == "batch"
    assert data["attempts"][0]["lanes"] == {"docs-only": "false", "ui": "true"}
    assert data["attempts"][0]["not_gated_on_dispatch"] == sorted(train.dispatch_required(REQUIRED_FALLBACK)[1])
    assert ops.finished == [(1, True)]


def test_main_moved_during_the_run_rebuilds_and_retests_before_any_merge(receipt: Receipt) -> None:
    def move(ops, run):
        if run == 1:
            ops.main = "m2"

    ops = FakeOps([G, G], on_ci=move)
    land_batch(_members(1, 2), [], ops, receipt)
    assert [base for base, _ in ops.builds] == ["m1", "m2"]
    assert ops.gated_locally == ["t1+2@m1", "t1+2@m2"]
    assert ops.runs == 2
    assert ops.finished[0] == (1, False)
    assert ops.merged == [1, 2]
    assert receipt.data["gated"][0]["tree"] == "t1+2@m2"


def test_main_that_keeps_moving_stops_without_merging(receipt: Receipt) -> None:
    def move(ops, run):
        ops.main = f"m{run + 1}"

    ops = FakeOps([G] * (train.MAX_REBUILDS + 1), on_ci=move)
    with pytest.raises(Stop, match="no mergeable green run"):
        land_batch(_members(1, 2), [], ops, receipt)
    assert ops.merged == []


def test_a_head_changed_during_the_run_aborts_with_nothing_merged(receipt: Receipt) -> None:
    def push(ops, run):
        ops.heads_now[2] = "x" * 40

    ops = FakeOps([G], on_ci=push)
    with pytest.raises(Stop, match="head changed"):
        land_batch(_members(1, 2), [], ops, receipt)
    assert ops.merged == []
    assert ops.finished == [(1, False)]
    assert receipt.data["gated"] == []


def test_an_abandoned_run_rebuilds_and_never_merges_on_it(receipt: Receipt) -> None:
    ops = FakeOps([A, G])
    land_batch(_members(1, 2), [], ops, receipt)
    assert ops.runs == 2
    assert ops.finished == [(1, False), (2, True)]
    assert [a["result"] for a in receipt.data["attempts"]] == ["abandoned", "green"]
    assert receipt.data["gated"][0]["run_id"] == 2


@pytest.mark.parametrize("wrong", [1, 2])
def test_a_tree_mismatch_after_a_merge_stops_and_nothing_is_gated(receipt: Receipt, wrong: int) -> None:
    ops = FakeOps([G], wrong={wrong})
    with pytest.raises(Stop, match="differs from the tested one"):
        land_batch(_members(1, 2, 3), [], ops, receipt)
    assert ops.merged == list(range(1, wrong + 1))
    assert receipt.data["outcome"] == "prefix-landed"
    assert receipt.data["gated"] == []
    assert [u["pr"] for u in receipt.data["ungated"]] == list(range(1, wrong + 1))
    assert ops.finished == [(1, False)]


def test_main_moved_mid_batch_stops_before_the_next_merge(receipt: Receipt) -> None:
    ops = FakeOps([G])
    original = ops.merge

    def merge_then_someone_pushes(member):
        commit = original(member)
        if member.number == 1:
            ops.main = "other"
        return commit

    ops.merge = merge_then_someone_pushes
    with pytest.raises(Stop, match="main moved to other"):
        land_batch(_members(1, 2), [], ops, receipt)
    assert ops.merged == [1]
    assert receipt.data["ungated"][0]["why"] == train.UNGATED


def test_a_pr_parked_before_its_merge_stops_and_leaves_it_for_the_next_batch(receipt: Receipt) -> None:
    ops = FakeOps([G])
    ops.rereads[2] = _pr(number=2, headRefOid="2" * 40, labels=[{"name": "parked"}])
    with pytest.raises(Stop, match="#2 was parked"):
        land_batch(_members(1, 2), [], ops, receipt)
    assert ops.merged == [1]
    assert receipt.data["outcome"] == "prefix-landed"


def test_a_build_conflict_falls_back_to_single_prs_in_order(receipt: Receipt) -> None:
    ops = FakeOps([], conflict_at=1)
    single = _members(3)
    land_batch(_members(1, 2), single, ops, receipt, why={3: "conflicts with main"})
    assert ops.runs == 0
    assert ops.single == [1, 2, 3]
    fell_back = "the batch didn't build: member 1 conflicts: f.txt"
    assert [(row["pr"], row["batch"], row["why"]) for row in receipt.data["comparison"]["prs"]] == [
        (1, "land-singly", fell_back),
        (2, "land-singly", fell_back),
        (3, "land-singly", "conflicts with main"),
    ]
    assert receipt.data["outcome"] == "single"


def test_a_dry_run_records_a_single_prs_direct_merge_plan(receipt: Receipt) -> None:
    ops = FakeOps([], dry_run=True)
    ops.contains_tip = True
    ops.heads_now[3] = "3" * 40
    land_batch([], _members(3), ops, receipt)
    assert [(row["pr"], row["batch"]) for row in receipt.data["comparison"]["prs"]] == [(3, "merge-directly")]
    assert ops.merged == []


def test_a_pr_the_failed_build_left_for_later_stays_pending_with_why(receipt: Receipt) -> None:
    ops = FakeOps([], conflict_at=1)

    def stop(member: Member) -> None:
        raise Stop(f"#{member.number} didn't land")

    ops.land_single = stop
    with pytest.raises(Stop, match="#1 didn't land"):
        land_batch(_members(1, 2), [], ops, receipt)
    row = receipt.data["comparison"]["prs"][1]
    assert (row["pr"], row["batch"], row["why"]) == (2, "pending", "the batch didn't build: member 1 conflicts: f.txt")


def test_a_single_pr_the_train_never_reached_stays_pending(receipt: Receipt) -> None:
    ops = FakeOps([R, R])
    with pytest.raises(Stop):
        land_batch(_members(1, 2), _members(3), ops, receipt, order=[3, 1, 2])
    rows = receipt.data["comparison"]["prs"]
    assert [(row["pr"], row["batch"]) for row in rows] == [(3, "pending"), (1, "batch"), (2, "batch")]


def test_a_bisect_run_whose_merge_stops_still_records_its_cost(receipt: Receipt) -> None:
    lanes_ = {1: {"docs-only": "true"}, 2: {"docs-only": "false"}}
    ops = FakeOps([R, G], lanes_=lanes_, wrong={2})
    ops.costs = {1: train.RunCost(100.0, True), 2: train.RunCost(40.0, True)}
    with pytest.raises(Stop, match="differs from the tested one"):
        land_batch(_members(1, 2), [], ops, receipt)
    assert ops.finished == [(1, False), (2, False)]
    assert [(a["kind"], a["runner_seconds"]) for a in receipt.data["attempts"]] == [("batch", 100.0), ("bisect", 40.0)]


def test_a_green_run_whose_heads_cant_be_read_still_records_its_cost(receipt: Receipt) -> None:
    ops = FakeOps([G])
    ops.costs = {1: train.RunCost(100.0, True)}

    def unreadable(members: list[Member]) -> dict:
        raise Stop("couldn't read the PRs' heads")

    ops.heads = unreadable
    with pytest.raises(Stop, match="couldn't read"):
        land_batch(_members(1, 2), [], ops, receipt)
    assert ops.finished == [(1, False)]
    assert receipt.data["attempts"][0]["runner_seconds"] == 100.0


def test_a_failed_changed_paths_read_records_the_attempt_with_unknown_lanes(receipt: Receipt) -> None:
    ops = FakeOps([])

    def failing(built: object) -> dict:
        raise Stop("changed-paths command failed")

    ops.tree_lanes = failing
    with pytest.raises(Stop, match="changed-paths"):
        land_batch(_members(1, 2), [], ops, receipt)
    attempt = receipt.data["attempts"][0]
    assert (attempt["result"], attempt["lanes"]) == ("local-gate-failed", None)


def test_after_a_build_conflict_singles_land_in_the_order_asked_for(receipt: Receipt) -> None:
    ops = FakeOps([], conflict_at=1)
    land_batch(_members(1, 2), _members(3), ops, receipt, order=[3, 1, 2])
    assert ops.single == [3, 1, 2]


def test_a_red_batch_retests_the_suspect_alone_and_lands_it_when_green(receipt: Receipt) -> None:
    lanes_ = {1: {"docs-only": "true"}, 2: {"docs-only": "false"}}
    ops = FakeOps([R, G], lanes_=lanes_)
    with pytest.raises(Stop, match="#1 fails, alone or with #2"):
        land_batch(_members(1, 2), [], ops, receipt)
    assert ops.builds == [("m1", (1, 2)), ("m1", (2,))]
    assert ops.merged == [2]
    assert receipt.data["bisect"]["retested"] == 2
    assert receipt.data["outcome"] == "red"
    assert ops.finished == [(1, False), (2, True)]
    assert receipt.data["optional"] == {"run_id": 2, "failed": [], "unfinished": []}
    assert receipt.data["gated"][0]["commit"] == "sq2"


def test_every_ended_run_records_its_cost_on_its_attempt(receipt: Receipt) -> None:
    """Abandoned and red runs too, not only a landed one: the cost is what
    finish read once the run ended."""
    ops = FakeOps([A, R])
    ops.costs = {1: train.RunCost(30.0, True), 2: train.RunCost(90.0, False)}
    train.settle(_members(1, 2), ops, receipt, "batch")
    cost = [
        (a["runner_seconds"], a["runner_seconds_per_pr"], a["runner_seconds_complete"])
        for a in receipt.data["attempts"]
    ]
    assert cost == [(30.0, 15.0, True), (90.0, 45.0, False)]


def test_a_run_whose_jobs_couldnt_be_read_has_an_unknown_cost(receipt: Receipt) -> None:
    ops = FakeOps([G])
    ops.costs = {1: train.RunCost(None, False)}
    ops.optional_summary = {"run_id": 1, "failed": [], "unfinished": ["(jobs unreadable)"]}
    land_batch(_members(1, 2), [], ops, receipt)
    attempt = receipt.data["attempts"][0]
    assert (attempt["runner_seconds"], attempt["runner_seconds_per_pr"], attempt["runner_seconds_complete"]) == (
        None,
        None,
        False,
    )
    assert receipt.data["optional"] == {"run_id": 1, "failed": [], "unfinished": ["(jobs unreadable)"]}


def test_a_bisect_run_records_its_cost_on_its_own_attempt(receipt: Receipt) -> None:
    lanes_ = {1: {"docs-only": "true"}, 2: {"docs-only": "false"}}
    ops = FakeOps([R, G], lanes_=lanes_)
    ops.costs = {1: train.RunCost(100.0, True), 2: train.RunCost(40.0, True)}
    with pytest.raises(Stop):
        land_batch(_members(1, 2), [], ops, receipt)
    assert [(a["kind"], a["runner_seconds"]) for a in receipt.data["attempts"]] == [("batch", 100.0), ("bisect", 40.0)]


def test_a_red_batch_whose_first_pr_fails_alone_merges_nothing(receipt: Receipt) -> None:
    ops = FakeOps([R, R])
    with pytest.raises(Stop, match="#1 fails alone"):
        land_batch(_members(1, 2, 3), [], ops, receipt)
    assert ops.merged == []
    assert receipt.data["bisect"]["culprit"] == 1


def test_a_local_gate_failure_records_the_lanes_of_the_build_that_failed(receipt: Receipt) -> None:
    """An abandoned run rebuilds on the moved main; the rebuilt tree's gate
    fails. Each attempt carries its own tree's lanes, never an earlier one's."""

    def move_main(ops: FakeOps, run: int) -> None:
        ops.main = "m2"
        ops.fail_local = True

    ops = FakeOps([A], on_ci=move_main)
    ops.tree_lanes_by_base = {"m1": {"ui": "true"}, "m2": {"docs-only": "true"}}
    with pytest.raises(Stop, match="local batch gate failed"):
        train.settle(_members(1, 2), ops, receipt, "batch")
    first, failed = receipt.data["attempts"]
    assert first["lanes"] == {"ui": "true"}
    assert failed["base"] == "m2"
    assert failed["lanes"] == {"docs-only": "true"}
    assert (failed["kind"], failed["result"], failed["ci_event"]) == ("batch", "local-gate-failed", "not-run")
    assert ops.runs == 1


def test_batch_ci_with_unreadable_jobs_is_abandoned_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    ops = train.GitHubBatch(dry_run=False)
    monkeypatch.setattr(ops, "new_branch", lambda: "train/x")
    monkeypatch.setattr(ops, "find_run", lambda branch, commit: {"databaseId": 7})
    monkeypatch.setattr(train, "run", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        train,
        "git",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""),
    )
    monkeypatch.setattr(train, "read_retrying", lambda what, read: {"status": "in_progress"})
    monkeypatch.setattr(train, "read_jobs", lambda run, required, **_: None)
    monkeypatch.setattr(train, "CI_REPORT_S", 0)
    result = ops.ci(Built("base", (("commit", "tree"),)), [Member(1, "title", H, "feature")])
    assert result.verdict is CIVerdict.ABANDONED
    assert result.run_id == 7
    assert result.branch == "train/x"
    assert result.why == "no verdict in 0 h"


def test_a_dry_run_dispatches_and_merges_nothing(receipt: Receipt, capsys) -> None:
    ops = FakeOps([], dry_run=True)
    land_batch(_members(1, 2), _members(3), ops, receipt)
    assert ops.runs == 0
    assert ops.merged == []
    assert ops.single == []
    assert receipt.data["outcome"] == "dry-run"
    assert receipt.data["attempts"][0]["result"] == "dry-run"
    assert receipt.data["attempts"][0]["kind"] == "batch"
    assert "dry run: would push " in capsys.readouterr().out


def test_a_single_pr_containing_mains_tip_merges_directly(receipt: Receipt) -> None:
    ops = FakeOps([])
    ops.contains_tip = True
    ops.heads_now[4] = "4" * 40
    land_one(_members(4)[0], ops, receipt)
    assert ops.merged == [4] and ops.single == []
    assert receipt.data["gated"][0]["run_kind"] == "pull_request"


def test_a_single_pr_behind_main_takes_the_single_pr_train(receipt: Receipt) -> None:
    ops = FakeOps([])
    land_one(_members(4)[0], ops, receipt)
    assert ops.merged == [] and ops.single == [4]


def test_a_member_merged_by_hand_is_recorded_as_skipped_not_landed(receipt: Receipt) -> None:
    """#90: the single-PR train finds the member merged outside the train
    and skips it; the receipt says so, never that the train landed it."""
    ops = FakeOps([])
    ops.landed_as[4] = train.Landing.OUTSIDE
    land_one(_members(4)[0], ops, receipt)
    assert ops.single == [4]
    assert receipt.data["merges"] == [{"pr": 4, "verdict": "merged outside the train; skipped"}]


def test_a_direct_merge_isnt_made_once_main_moves_after_its_check(
    receipt: Receipt, capsys: pytest.CaptureFixture[str]
) -> None:
    """#73: main's tip, read again just before the merge, has moved since
    the PR was found to contain it: the direct merge's decision is stale,
    and the single-PR train lands the PR instead, saying why."""
    ops = FakeOps([])
    ops.contains_tip = True
    ops.heads_now[4] = "4" * 40
    tips = ["1" * 40, "2" * 40]
    ops.main_head = lambda: tips.pop(0) if len(tips) > 1 else tips[0]
    land_batch([], _members(4), ops, receipt)
    assert ops.merged == [] and ops.single == [4]
    assert receipt.data["merges"] == [{"pr": 4, "verdict": "landed by the single-PR train (its own tree check)"}]
    (row,) = receipt.data["comparison"]["prs"]
    assert (row["batch"], row["why"]) == ("land-singly", "main moved to 222222222 before its direct merge")
    assert "main moved to 222222222 since #4 was checked; it lands singly" in capsys.readouterr().out


def test_an_outside_merge_leaves_a_receipt_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "RECEIPTS", tmp_path / "state" / "receipts")
    outside = {"commit": "c" * 40, "pr": 9, "by": "alice"}
    train.record_outside(7, "t" * 40, "b" * 40, outside, "landing again")
    (path,) = (tmp_path / "state" / "receipts").iterdir()
    assert path.name.endswith(f"-{'c' * 9}-outside-7.json")
    receipt = json.loads(path.read_text())
    assert datetime.fromisoformat(receipt.pop("at")).tzinfo is not None
    assert receipt == {
        "format": 1,
        "kind": "outside-merge",
        "pr": 7,
        "tested": "t" * 40,
        "base": "b" * 40,
        "commit": "c" * 40,
        "outside_pr": 9,
        "merged_by": "alice",
        "action": "landing again",
    }


def test_the_listener_says_whether_an_event_woke_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """An event read wakes the merge wait to read the PR at once; a wait
    that only timed out, or one with no listener running, doesn't."""
    FakeGitHub(monkeypatch)
    real = subprocess.Popen
    script = {"event": "echo event; sleep 5", "quiet": "sleep 5"}
    for kind, woke in (("event", True), ("quiet", False)):
        monkeypatch.setattr(subprocess, "Popen", lambda args, kind=kind, **kw: real(("sh", "-c", script[kind]), **kw))
        with train.Listener(7) as events:
            assert events.alive
            assert events.wait(2 if woke else 0.1) is woke
    assert train.Listener(7).wait(1) is False


@pytest.mark.parametrize(
    ("known", "found"),
    [
        ({"c" * 40: (9, "alice")}, {"pr": 9, "by": "alice"}),
        ({"c" * 40: (9, None)}, {"pr": 9, "by": None}),
        ({"c" * 40: (None, "bob")}, {"pr": None, "by": "bob"}),
        ({}, {"pr": None, "by": None}),
    ],
    ids=["merged", "merger-unknown", "pushed", "unread"],
)
def test_an_outside_merge_is_read_as_its_pr_and_who_made_it(
    monkeypatch: pytest.MonkeyPatch, known: dict, found: dict
) -> None:
    """The PR's merger, else the commit's committer when no PR has it; a
    failed read leaves both unknown, never stops the train."""
    monkeypatch.setattr(train, "REPO", ("owner", "name"))
    gh = FakeGitHub(monkeypatch)
    gh.outside = known
    assert train.outside_merge("c" * 40) == {"commit": "c" * 40, **found}


@pytest.mark.parametrize(
    ("pr", "by", "said"),
    [
        (9, "alice", "#9, merged by alice"),
        (9, None, "#9, merged by someone unknown"),
        (None, "bob", "no PR, pushed by bob"),
        (None, None, "its PR and author unknown"),
    ],
)
def test_an_outside_merge_names_its_pr_and_who_made_it_as_far_as_known(
    pr: int | None, by: str | None, said: str
) -> None:
    assert train.outside_description({"pr": pr, "by": by}) == said


class GitRepo:
    """A repository whose main has two files, with PR commits made on branches."""

    def __init__(self, root: Path) -> None:
        self.root = root
        subprocess.run(("git", "init", "-q", "-b", "main", str(root)), check=True)
        (root / "f.txt").write_text("one\ntwo\n")
        (root / "g.txt").write_text("g\n")
        self.base = self.commit("base")

    def git(self, *args: str) -> str:
        return subprocess.run(
            ("git", "-c", "user.name=t", "-c", "user.email=t@t", *args),
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(self, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def pr(self, name: str, path: str, text: str) -> str:
        self.git("checkout", "-q", "-b", name, self.base)
        (self.root / path).write_text(text)
        head = self.commit(name)
        self.git("checkout", "-q", "main")
        return head


def test_pairwise_conflicts_come_from_merge_tree_with_no_checkout(tmp_path: Path) -> None:
    repo = GitRepo(tmp_path / "r")
    heads = {
        1: repo.pr("a", "f.txt", "uno\ntwo\n"),
        2: repo.pr("b", "f.txt", "eins\ntwo\n"),
        3: repo.pr("c", "g.txt", "G\n"),
    }
    with_main, pairs = conflicts(repo.base, heads, repo.root)
    assert with_main == set()
    assert pairs == {frozenset((1, 2))}
    assert plan_batch([1, 2, 3], with_main, pairs) == ([1, 3], [2])


def test_the_combined_build_squashes_each_pr_and_stops_at_a_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = GitRepo(tmp_path / "r")
    monkeypatch.setattr(train, "ROOT", repo.root)
    for key, value in (
        ("GIT_AUTHOR_NAME", "t"),
        ("GIT_AUTHOR_EMAIL", "t@t"),
        ("GIT_COMMITTER_NAME", "t"),
        ("GIT_COMMITTER_EMAIL", "t@t"),
    ):
        monkeypatch.setenv(key, value)
    a, b, c = repo.pr("a", "f.txt", "uno\ntwo\n"), repo.pr("b", "f.txt", "eins\ntwo\n"), repo.pr("c", "g.txt", "G\n")
    wt = repo.root / ".worktrees" / "train-batch"
    train.git("worktree", "add", "-q", "--detach", str(wt), repo.base, cwd=repo.root)
    built = build_combined(wt, repo.base, [Member(1, "Fix f", a, "a"), Member(3, "Fix g", c, "c")])
    assert repo.git("log", "--format=%s", f"{repo.base}..{built.commit}").splitlines() == ["Fix g (#3)", "Fix f (#1)"]
    assert (wt / "f.txt").read_text() == "uno\ntwo\n" and (wt / "g.txt").read_text() == "G\n"
    assert built.steps[0][1] == train.squash_tree(repo.base, a, repo.root)
    with pytest.raises(Conflict) as conflict:
        build_combined(wt, repo.base, [Member(1, "Fix f", a, "a"), Member(2, "Other f", b, "b")])
    assert conflict.value.index == 1
    assert train.git("status", "--porcelain", cwd=wt).stdout == ""


SHA = "a" * 40


def test_a_batch_waiting_on_mains_ci_says_nothing_was_counted_as_red_when_its_jobs_cant_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = FakeGitHub(monkeypatch, [(_green_run(_job("Service managers (launchd)", conclusion="failure")), "failure")])
    gh.failing["jobs"] = 10**6
    with pytest.raises(Stop) as stop:
        train.GitHubBatch(dry_run=False).await_main(SHA, 12)
    assert str(stop.value) == "couldn't read the jobs of run 50 for 15 min; nothing was counted as red"


def test_a_batch_waiting_on_mains_ci_names_the_pr_it_waits_for(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.main_ready_at = 60.0
    train.GitHubBatch(dry_run=False).await_main(SHA, 12)
    assert f"#12 waits for main's CI on {SHA[:9]}" in gh.said


def test_an_annotations_answer_that_isnt_a_list_is_read_again_not_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    """GitHub's error object where a job's annotations belong is no "no
    notice": read again, the notice makes the drop a capacity one."""
    gh = FakeGitHub(monkeypatch)
    notes = iter([{"message": "Server Error"}, _capacity_notes()])

    def answer(*args: str) -> object:
        if args[-1].endswith("/annotations"):
            return next(notes)
        return {"jobs": _green_run(_no_runner(7))}

    monkeypatch.setattr(train, "gh_json", answer)
    got = train.read_jobs({"databaseId": 50}, REQUIRED_FALLBACK, then="")
    assert got is not None
    assert got[1].capacity == ((CHECK_MAC, "macos-latest"),)
    assert gh.said == ["couldn't read the annotations of job 7; retrying"]


def test_a_pr_runs_answer_that_isnt_a_list_is_read_again_not_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(monkeypatch)
    answers = iter([{"message": "Server Error"}, []])
    monkeypatch.setattr(train, "gh_json", lambda *args: next(answers))
    assert train.pr_dropped("feat/7", SHA) is None
    assert gh.said == ["couldn't read the CI runs of feat/7; retrying"]
    with pytest.raises(StopIteration):
        next(answers)


def test_no_runner_capacity_reruns_after_a_backoff_and_goes_on_once_it_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = FakeGitHub(monkeypatch, [(_green_run(_no_runner(7)), "failure"), (_green_run(), "success")])
    gh.annotations[7] = _capacity_notes()
    train.await_main_green(SHA, 12)
    first_backoff = train.CAPACITY_BACKOFF_MIN[0]
    assert len(gh.reruns) == 1
    assert gh.reruns[0] >= first_backoff * 60
    assert (
        f"GitHub had no macos-latest runner for {CHECK_MAC} on {SHA[:9]} (capacity); "
        f"rerun 1 of {train.CAPACITY_RERUNS} in {first_backoff} min"
    ) in gh.said
    assert set(gh.annotations_read) == {7}


def test_no_runner_capacity_past_the_cap_stops_naming_the_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    cap = train.CAPACITY_RERUNS
    gh = FakeGitHub(monkeypatch, [(_green_run(_no_runner(100 + n)), "failure") for n in range(cap + 1)])
    for n in range(cap + 1):
        gh.annotations[100 + n] = _capacity_notes()
    with pytest.raises(Stop, match="capacity") as stop:
        train.await_main_green(SHA, 12)
    assert f"{cap} capacity reruns" in str(stop.value)
    assert len(gh.reruns) == cap
    waited = [later - earlier for earlier, later in zip([0.0, *gh.reruns], gh.reruns, strict=False)]
    assert all(gap >= minutes * 60 for gap, minutes in zip(waited, train.CAPACITY_BACKOFF_MIN, strict=True))
    assert [line for line in gh.said if "(capacity)" in line] == [
        f"GitHub had no macos-latest runner for {CHECK_MAC} on {SHA[:9]} (capacity); "
        f"rerun {k} of {cap} in {minutes} min"
        for k, minutes in enumerate(train.CAPACITY_BACKOFF_MIN, 1)
    ]


def test_a_never_started_job_with_no_capacity_annotation_is_rerun_once_then_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stuck = _queued(30)
    gh = FakeGitHub(monkeypatch, [(_green_run(stuck), "failure"), (_green_run(stuck), "failure")])
    with pytest.raises(Stop, match=r"again never started .* rerun it by hand"):
        train.await_main_green(SHA, 12)
    assert gh.reruns == [0.0]
    assert gh.annotations_read == []


def test_a_required_ci_check_with_no_feeders_entry_waits_until_it_is_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A check the CI workflow reports, missing from [ci.feeders], isn't
    passed by its absence; one another workflow reports isn't waited for."""
    monkeypatch.setattr(train, "CI_FEEDERS", {})
    monkeypatch.setattr(train, "CI_SHARDS", {})
    monkeypatch.setattr(train, "OTHER_WORKFLOW_CHECKS", frozenset({"Pull request title"}))
    required = frozenset({"Lint", "Tests", "Pull request title"})
    assert judge_jobs([_job("Lint")], required).ci is MainCI.PENDING
    assert judge_jobs([_job("Lint"), _job("Tests")], required).ci is MainCI.GREEN


def test_a_failed_required_job_with_no_shards_isnt_excused_by_another_jobs_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a check's own shards excuse its failure: a failing check with no
    feeders entry is red even while another required job was dropped."""
    monkeypatch.setattr(train, "CI_FEEDERS", {})
    monkeypatch.setattr(train, "CI_SHARDS", {})
    monkeypatch.setattr(train, "OTHER_WORKFLOW_CHECKS", frozenset())
    jobs = [_job("Lint", conclusion="failure"), _dropped("Tests", 9)]
    assert judge_jobs(jobs, frozenset({"Lint", "Tests"}), {9}, NOW, True).ci is MainCI.RED


def test_a_nameless_failed_job_is_an_optional_failure_even_beside_an_ignored_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train, "IGNORED_JOBS", ("X",))
    jobs = [*_green_run(), {"status": "completed", "conclusion": "failure"}]
    assert judge_jobs(jobs, REQUIRED_FALLBACK).optional_failures == ("?",)


def test_required_names_reads_the_rules_once_and_falls_back_to_the_configured_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said: list[str] = []
    asked: list[tuple[str, ...]] = []
    monkeypatch.setattr(train, "say", said.append)
    monkeypatch.setattr(train, "_required", None)
    monkeypatch.setattr(train, "gh_json", lambda *args: asked.append(args) or [])
    assert train.required_names() == REQUIRED_FALLBACK
    assert train.required_names() == REQUIRED_FALLBACK
    assert asked == [("api", f"repos/{train.CONFIG.repo}/rules/branches/{train.MAIN}")]
    assert said == [f"the rules API gave no required checks; using {train.CONFIG.source}'s list"]


def test_required_names_takes_the_rules_when_they_name_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    rules = [{"type": "required_status_checks", "parameters": {"required_status_checks": [{"context": "Lint"}]}}]
    monkeypatch.setattr(train, "say", said.append)
    monkeypatch.setattr(train, "_required", None)
    monkeypatch.setattr(train, "REQUIRED_FALLBACK", frozenset())
    monkeypatch.setattr(train, "gh_json", lambda *args: rules)
    assert (train.required_names(), said) == (frozenset({"Lint"}), [])


def test_required_names_reads_again_until_github_answers_with_a_list_of_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed read (None) and an answer that isn't a list of rules are no
    answer: neither puts the configured list in force, and neither is kept."""
    rules = [{"type": "required_status_checks", "parameters": {"required_status_checks": [{"context": "Lint"}]}}]
    answers = iter([None, {"message": "Server Error"}, rules])
    asked: list[tuple[str, ...]] = []
    monkeypatch.setattr(train, "say", lambda text: None)
    monkeypatch.setattr(train, "READ_RETRY_S", 0)
    monkeypatch.setattr(train, "_required", None)
    monkeypatch.setattr(train, "gh_json", lambda *args: asked.append(args) or next(answers))
    assert train.required_names() == frozenset({"Lint"})
    assert train.required_names() == frozenset({"Lint"})
    assert len(asked) == 3


def own(number: object = 7, cross: object = False, owner: object = None) -> dict:
    """A `gh pr list` entry: by default the repository's own PR #7."""
    return {
        "number": number,
        "isCrossRepository": cross,
        "headRepositoryOwner": {"login": train.REPO[0]} if owner is None else owner,
    }


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {"number": 7},
        [7],
        [own(number="7")],
        [own(), {"isCrossRepository": False, "headRepositoryOwner": {"login": train.REPO[0]}}],
        [{"number": 7, "headRepositoryOwner": {"login": train.REPO[0]}}],
        [own(cross="false")],
        [own(cross=None)],
        [{"number": 7, "isCrossRepository": False}],
        [own(owner=train.REPO[0])],
        [own(owner={"id": "U_1"})],
        [own(owner={"login": 7})],
    ],
    ids=[
        "failed",
        "not a list",
        "not a PR",
        "number not a number",
        "one without a number",
        "no fork flag",
        "fork flag not a bool",
        "fork flag null",
        "no head owner",
        "head owner not an object",
        "head owner without a login",
        "login not a string",
    ],
)
def test_a_branchs_prs_are_unread_unless_github_lists_prs_it_can_tell_from_forks(
    monkeypatch: pytest.MonkeyPatch, answer: object
) -> None:
    """Without the fork flag and the head's owner, a fork's PR from a branch
    of the same name can't be told from the branch's own: no answer."""
    monkeypatch.setattr(train, "gh_json", lambda *args: answer)
    assert train.branch_prs("feat/a") is None


def test_a_branchs_prs_are_only_the_repositorys_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """`gh pr list --head` matches a fork's branch of the same name too: a
    PR from a fork, or from a head GitHub calls the repository's own but
    owned by another, isn't the branch's. An owner's login matches in any case."""
    monkeypatch.setattr(train, "REPO", ("Ledger-Keeper", "ledger"))
    answer = [
        own(7, owner={"login": "Ledger-Keeper"}),
        own(8, cross=True, owner={"login": "outsider"}),
        own(9, owner={"login": "outsider"}),
        own(10, owner={"login": "ledger-keeper"}),
        own(11, cross=True, owner={"login": "Ledger-Keeper"}),
        own(12, owner={"login": "ledger"}),
    ]
    monkeypatch.setattr(train, "gh_json", lambda *args: answer)
    assert [p["number"] for p in train.branch_prs("feat/a") or []] == [7, 10]


def test_a_branchs_prs_ask_github_for_what_tells_them_from_forks(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, ...]] = []
    monkeypatch.setattr(train, "gh_json", lambda *args: asked.append(args) or [])
    assert train.branch_prs("feat/a") == []
    (args,) = asked
    fields = set(args[args.index("--json") + 1].split(","))
    assert {"number", "labels", "isCrossRepository", "headRepositoryOwner"} <= fields
    assert args[args.index("--head") + 1] == "feat/a"


def test_a_batch_stops_naming_mains_rules_when_their_read_keeps_failing(
    train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.failing["rules"] = 10**6
    with pytest.raises(Stop) as stopped:
        train.run_batch([1, 2], False, ["--batch", "1", "2"])
    assert str(stopped.value) == "couldn't read main's rules for 15 min; nothing was counted as red"
    assert gh.said == ["couldn't read main's rules; retrying"]


def test_required_names_stops_with_no_rules_and_no_configured_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "_required", None)
    monkeypatch.setattr(train, "REQUIRED_FALLBACK", frozenset())
    monkeypatch.setattr(train, "gh_json", lambda *args: [])
    with pytest.raises(Stop) as stopped:
        train.required_names()
    assert str(stopped.value) == (
        f"the rules API gave no required checks and {train.CONFIG.source} lists none in [ci] required"
    )


@pytest.mark.parametrize("status", ["in_progress", "completed"])
def test_dropping_a_combined_run_cancels_it_and_waits_only_until_it_ends(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    """A run still going is canceled and seen to end at once; a finished one
    refuses the cancel, which isn't a failure. The branch's delete fails, as
    the test's own root holds no repository, and says so."""
    from train_fakes import FakeGitHub

    gh = FakeGitHub(monkeypatch)
    gh.dispatch("train/x")
    gh.dispatched[100]["status"] = status
    ops = train.GitHubBatch(dry_run=False)
    ops.live["train/x"] = 100
    ops.drop("train/x")
    assert ("gh", "run", "cancel", "100") in gh.calls
    assert ("gh", "run", "view", "100", "--json", "status") in gh.calls
    assert (gh.dispatched[100]["status"], gh.clock.monotonic(), ops.live) == ("completed", 0, {})
    assert gh.said[-1].startswith("couldn't delete train/x: ")


class LandingUnreadable(FakeOps):
    """GitHub confirms each merge, but the landing check after `fail_on` can't read main."""

    def __init__(self, verdicts, fail_on: int) -> None:
        super().__init__(verdicts)
        self.fail_on = fail_on

    def landed(self, commit):
        if commit == f"sq{self.fail_on}":
            raise Stop("git fetch failed")
        return super().landed(commit)


def test_a_failed_landing_check_after_a_batch_merge_records_it_unchecked(receipt: Receipt) -> None:
    ops = LandingUnreadable([G], fail_on=2)
    with pytest.raises(Stop) as stopped:
        land_batch(_members(1, 2, 3), [], ops, receipt)
    assert ops.merged == [1, 2]
    assert "#2" in str(stopped.value) and "sq2" in str(stopped.value) and "git fetch failed" in str(stopped.value)
    merges = receipt.data["merges"]
    assert [m["pr"] for m in merges] == [1, 2]
    assert merges[1] == {
        "pr": 2,
        "head": "2" * 40,
        "merge_commit": "sq2",
        "parent": None,
        "observed_tree": None,
        "expected_tree": "t1+2@m1",
        "verdict": train.UNCHECKED,
    }
    assert receipt.data["ungated"] == [
        {"pr": 1, "commit": "sq1", "why": train.UNGATED},
        {"pr": 2, "commit": "sq2", "why": train.UNGATED},
    ]
    assert receipt.data["gated"] == []
    assert receipt.data["outcome"] == "prefix-landed"
    assert ops.finished == [(1, False)]


def test_a_failed_landing_check_after_a_direct_merge_records_it_unchecked(receipt: Receipt) -> None:
    ops = LandingUnreadable([], fail_on=4)
    ops.contains_tip = True
    ops.heads_now[4] = "4" * 40
    with pytest.raises(Stop) as stopped:
        land_batch([], _members(4), ops, receipt)
    assert ops.merged == [4]
    assert "#4" in str(stopped.value) and "sq4" in str(stopped.value) and "git fetch failed" in str(stopped.value)
    assert receipt.data["merges"] == [
        {
            "pr": 4,
            "head": "4" * 40,
            "merge_commit": "sq4",
            "parent": None,
            "observed_tree": None,
            "expected_tree": "tree-" + "4" * 40,
            "verdict": train.UNCHECKED,
        }
    ]
    assert receipt.data["ungated"] == [{"pr": 4, "commit": "sq4", "why": train.UNCHECKED}]
    assert receipt.data["gated"] == []
    assert receipt.data["outcome"] == "prefix-landed"
    assert ops.finished == []


def test_an_unanswered_merge_waits_for_githubs_merge_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """GitHub may show the PR merged before it shows its merge commit: read again."""
    views = iter(({"state": "MERGED", "mergeCommit": None}, {"state": "MERGED", "mergeCommit": {"oid": "c" * 40}}))
    monkeypatch.setattr(train, "pr_state", lambda pr: next(views))
    monkeypatch.setattr(train, "time", FakeTime())
    assert train.unanswered_merge(1) == "c" * 40


def test_an_unanswered_merge_reads_the_pr_once_more_at_the_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeTime()
    views = iter([{"state": "OPEN"}] * (train.MERGE_ANSWER_S // train.MERGE_ANSWER_POLL_S + 1))
    monkeypatch.setattr(train, "pr_state", lambda pr: next(views, {"state": "MERGED", "mergeCommit": {"oid": "c"}}))
    monkeypatch.setattr(train, "time", clock)
    with pytest.raises(train.MergeUnknown):
        train.unanswered_merge(1)
    assert clock.monotonic() == train.MERGE_ANSWER_S


def test_a_runs_answer_that_isnt_a_list_is_read_again_not_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    """GitHub's error object, printed where a list of runs belongs, is no answer."""
    gh = FakeGitHub(monkeypatch)
    run = {"databaseId": 100, "headSha": H}
    answers = iter([{"message": "Server Error"}, [run]])
    monkeypatch.setattr(train, "gh_json", lambda *args: next(answers))
    assert train.GitHubBatch(dry_run=False).find_run("train/x", H) == run
    assert gh.said == ["couldn't read the CI runs of train/x; retrying"]


def test_a_pr_answer_that_isnt_an_object_is_read_again_after_a_merge_call_gave_no_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = FakeGitHub(monkeypatch)
    answers = iter([["not a PR"], {"state": "MERGED", "autoMergeRequest": None}])
    monkeypatch.setattr(train, "gh_json", lambda *args: next(answers))
    assert train.unanswered_arm(7).returncode == 0
    assert gh.said == [
        "couldn't read #7's merge; retrying",
        f"#7: `gh pr merge --auto` gave no answer in {train.GH_TIMEOUT_S:g} s; GitHub had already merged it",
    ]
