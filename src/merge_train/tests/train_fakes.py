"""The fakes the train's tests share: GitHub, faked in process, a clock the
train's sleeps advance, and the batch's side effects scripted.

`FakeGitHub` answers every `gh` command the train runs (through
`subprocess.run`, which `train.run` and `train.gh_json` call), from its own
state; any other command, git above all, runs for real. Given a bare
`origin`, it merges as GitHub would: a squash commit on the base branch,
pinned to the head the train names. Nothing reaches the network: a `gh` it
doesn't know fails the test, and the listener's `gh event listen` (a Popen)
finds `gh` on PATH only as the integration tests' failing stub, or not at
all, and the train then polls.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest

from merge_train import train
from merge_train.train import REQUIRED_FALLBACK, Built, CIResult, CIVerdict, Conflict, Member

NOW = datetime.fromisoformat("2026-12-16T14:00:00Z").timestamp()
H = "h" * 40
CHECK_MAC = "Check (macos-latest)"
UI_AGG = "UI journeys (Chromium, axe-core, keyboard)"
MUT_AGG = "Mutation testing (changed code)"
# The steps each required check must have run to prove it (`[ci.proof_steps]`),
# where a test turns the proofs on; the other checks are always waited for.
PROOF_STEPS = {CHECK_MAC: ("just test", "Run the service contract"), UI_AGG: ("Run every shard passed",)}
REAL_RUN = subprocess.run
REAL_GIT = shutil.which("git") or "git"
BAD_GATEWAY = subprocess.CompletedProcess(("gh",), 1, "", "HTTP 502: Bad Gateway")
# A rollup query's `... on CheckRun { … }` and `... on StatusContext { … }`
# fragments: GitHub answers only the fields a query names.
FRAGMENT = re.compile(r"\.\.\. on (CheckRun|StatusContext) \{([^}]*)\}")


def asked(query: str) -> dict[str, set[str]]:
    """The fields `query` names for each kind of check context."""
    return {kind: set(re.sub(r"\([^)]*\)", "", fields).split()) for kind, fields in FRAGMENT.findall(query)}


def newest_runs(contexts: list[dict]) -> list[dict]:
    """GitHub's view of a head's checks: each name's entry created last, by
    its databaseId (a check run) or createdAt (a commit status); with
    neither, the later in the list."""
    kept: dict[str, dict] = {}
    for c in contexts:
        held = kept.get(check_of(c))
        if held is None or c.get("databaseId", c.get("createdAt", 0)) >= held.get(
            "databaseId", held.get("createdAt", 0)
        ):
            kept[check_of(c)] = c
    return list(kept.values())


def check_of(context: dict) -> str:
    """A check run's name or a commit status's context."""
    return context.get("name") or context["context"]


def required(context: dict) -> bool:
    """GitHub's `isRequired`: the ruleset pins its checks to GitHub Actions,
    so a commit status is never required."""
    return "context" not in context and check_of(context) in REQUIRED_FALLBACK


def passed(context: dict) -> bool:
    return (context.get("conclusion") or context.get("state")) == "SUCCESS"


def job(name: str, status: str = "completed", conclusion: str | None = "success", **extra) -> dict:
    """A job as GitHub's jobs API gives it: a finished one has its start and end."""
    times = (
        {"started_at": "2026-12-17T10:00:00Z", "completed_at": "2026-12-17T10:01:00Z"} if status == "completed" else {}
    )
    return {"name": name, "status": status, "conclusion": conclusion, **times, **extra}


def green_run(*replace: dict, without: tuple[str, ...] = ()) -> list[dict]:
    """A CI run whose required checks and their feeders all passed, with
    `replace`'s jobs in place of the same names and `without`'s left out."""
    names = [
        "Changed paths",
        "Check (ubuntu-latest)",
        CHECK_MAC,
        "Release-build tests (no default features)",
        "UI build (web UI with the gallery, debug binary)",
        "UI journeys (Chromium 1/3, axe-core, keyboard)",
        "UI journeys (Chromium 2/3, axe-core, keyboard)",
        "UI journeys (Chromium 3/3, axe-core, keyboard)",
        UI_AGG,
        "Mutation testing (shard 1 of 2)",
        "Mutation testing (shard 2 of 2)",
        MUT_AGG,
    ]
    by_name = {j["name"]: j for j in replace}
    jobs = [by_name.pop(name, job(name)) for name in names if name not in without]
    return jobs + list(by_name.values())


def step(name: str, conclusion: str | None = "success") -> dict:
    """A job's step as GitHub's jobs API gives it."""
    return {"name": name, "status": "completed", "conclusion": conclusion, "number": 1}


def ran_jobs(*replace: dict) -> list[dict]:
    """A pull request's CI run whose jobs all passed and ran every step of
    `PROOF_STEPS`, among others skipped, with `replace`'s jobs in place."""
    return [
        {"steps": [step("Set up job"), *map(step, PROOF_STEPS.get(j["name"], ())), step("Push only", "skipped")], **j}
        for j in green_run(*replace)
    ]


# The CI run on a main commit, as (status, conclusion, jobs): the macOS check
# still queued, passed, or failed.
type MainRun = tuple[str, str, list[dict]]
MAIN_WAITING: MainRun = ("in_progress", "", green_run(job(CHECK_MAC, "queued", None)))
MAIN_GREEN: MainRun = ("completed", "success", green_run())
MAIN_RED: MainRun = ("completed", "failure", green_run(job(CHECK_MAC, conclusion="failure")))


def turns(seconds: float, then: MainRun, first: MainRun = MAIN_WAITING) -> Callable[[float], MainRun]:
    """A main run that is `first` until the clock's `seconds`, `then` after."""
    return lambda now: first if now < seconds else then


def dropped(name: str, job_id: int = 7) -> dict:
    """A job GitHub canceled before any runner took it."""
    return job(name, conclusion="cancelled", id=job_id, runner_name="", steps=[])


def no_runner(job_id: int) -> dict:
    """The macOS check GitHub canceled for want of an arm64 runner."""
    return {**dropped(CHECK_MAC, job_id), "labels": ["macos-latest"]}


CAPACITY_FAILURE = "The job was not acquired by Runner of type hosted even after multiple attempts"
CAPACITY_NOTICE = "Due to capacity constraints, jobs targeting macOS arm64 runners may experience longer queue times."


def capacity_notes() -> list[dict]:
    return [
        {"annotation_level": "failure", "message": CAPACITY_FAILURE},
        {"annotation_level": "notice", "message": CAPACITY_NOTICE},
    ]


def pr_view(**extra) -> dict:
    """A batch member as the preconditions read it (BATCH_PR's answer, labels flattened)."""
    return {
        "number": 1,
        "state": "OPEN",
        "isDraft": False,
        "body": "Fixes #9",
        "headRefOid": H,
        "headRefName": "feat/a",
        "baseRefName": "main",
        "labels": [],
        "reviews": {"nodes": []},
        **extra,
    }


class FakeTime:
    """`train.time` on a clock the train's sleeps advance."""

    def __init__(self) -> None:
        self.elapsed = 0.0

    def time(self) -> float:
        return NOW + self.elapsed

    def monotonic(self) -> float:
        return self.elapsed

    def sleep(self, seconds: float) -> None:
        self.elapsed += seconds

    def strftime(self, fmt: str, *_: object) -> str:
        return datetime.fromtimestamp(self.time(), UTC).strftime(fmt)

    def gmtime(self, seconds: float | None = None):
        import time

        return time.gmtime(self.time() if seconds is None else seconds)


@dataclass
class FakePR:
    """An open PR on the fake GitHub. With an origin, its head is read from
    the branch there; otherwise it is `head`."""

    number: int
    branch: str
    title: str = ""
    body: str = ""
    base: str = "main"
    head: str = H
    labels: list[str] = field(default_factory=list)
    draft: bool = False
    state: str = "OPEN"
    reviews: list[dict] = field(default_factory=list)
    comments: list[dict] = field(default_factory=list)
    checks: list[dict] | None = None  # the head's check contexts; None: every required check passed
    cut_short: bool = False  # the rollup has more contexts than one page holds
    rollup_oid: str | None = None  # the commit the rollup is of; None: the head
    auto_merge: bool = False
    merge_commit: str | None = None
    fork: str | None = None  # the owner of the fork the PR's branch is on; None: the repository's own branch
    ci: dict = field(default_factory=dict)  # what differs in its own CI run, as the runs API gives it
    ci_jobs: list[dict] | None = None  # that run's jobs; None: each passed and ran its steps
    retargeted: list[str] = field(default_factory=list)  # when its base branch changed
    merged_at: str = "2026-12-17T12:00:00Z"  # two hours after `job`'s end


def passed_checks(number: int) -> list[dict]:
    return [{"id": f"c{number}-{name}", "name": name, "conclusion": "SUCCESS"} for name in sorted(REQUIRED_FALLBACK)]


class FakeGitHub:
    """GitHub for the train's tests. Main's CI run 50 is `attempts[n]` (each
    attempt's jobs and the run's conclusion; a `gh run rerun --failed` makes
    the next); `prs` are the open PRs; `dispatched` the runs `gh workflow run`
    made, each green unless `on_dispatch` changes it. `calls` holds every gh
    command, `said` every progress line."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        attempts: list[tuple[list[dict], str]] | None = None,
        origin: Path | None = None,
        work: Path | None = None,
        state: Path | None = None,
    ) -> None:
        self.attempts = attempts or [(green_run(), "success")]
        self.attempt = 0
        self.main_sha = "a" * 40  # without an origin, the one main commit CI ran on
        self.main_ready_at = 0.0  # until then (the clock's seconds), main's run is still in progress
        self.annotations: dict[int, list[dict]] = {}
        self.annotations_read: list[int] = []
        self.reruns: list[float] = []  # the clock at each rerun
        self.prs: dict[int, FakePR] = {}
        self.dispatched: dict[int, dict] = {}
        self.on_dispatch: Callable[[FakeGitHub, dict], None] = lambda gh, run: None
        self.on_read: Callable[[FakeGitHub, int], None] = lambda gh, number: None
        self.tamper: set[int] = set()  # PRs whose merge GitHub lands with an extra change
        self.disarm_fails: set[int] = set()  # PRs whose `gh pr merge --disable-auto` GitHub refuses
        self.on_disarm: Callable[[FakeGitHub, int], None] = lambda gh, number: None  # at each turn-off
        # PRs whose turn-off GitHub answers as done while the merge stays armed
        self.disarm_ignored: set[int] = set()
        # main's commits merged outside the train: commit → (its PR, who merged it), each None if unknown
        self.outside: dict[str, tuple[int | None, str | None]] = {}
        # PRs whose `gh pr merge --auto` arms the merge, then fails: "timeout"
        # (no answer in time) or "error" (a non-zero exit); "refused" arms
        # nothing; "timeout-merged" merges at once, "timeout-unarmed" does
        # nothing, each then giving no answer in time; "stack" refuses, as
        # GitHub does for a PR it counts in a stack
        self.arm_fails: dict[int, str] = {}
        self.unreadable: set[int] = set()  # PRs whose `gh pr view <number>` fails
        # Reads GitHub fails, by kind, each with the failures left: "branch"
        # (a branch's open PRs), "rules" (main's rules), "state" (PR_STATE),
        # "view" (`gh pr view <number>`), "last" (a branch's PRs in any
        # state), "open" (every open PR), "runs" (`gh run list`), "jobs" (a
        # run's jobs), "annotations" (a job's), "batch" (BATCH_PR), "status"
        # (a commit status's post), "statuses" (a commit's statuses).
        self.failing: dict[str, int] = {}
        # Reads GitHub fails, by kind, until the clock's seconds given.
        self.failing_until: dict[str, float] = {}
        # A PR branch's `gh run list` answer (main's and dispatched runs aside)
        self.branch_runs: dict[str, list[dict]] = {}
        # PRs whose REST merge gives no answer: (reads of the PR until it
        # settles, then "MERGED" or "CLOSED"; None: it never settles)
        self.unanswered: dict[int, tuple[int, str | None]] = {}
        self.pending: dict[int, tuple[str, str]] = {}  # an unanswered merge's sha and title
        self.rules: list[dict] = [
            {"type": "pull_request", "parameters": {"allowed_merge_methods": ["squash"]}},
            {
                "type": "required_status_checks",
                "parameters": {
                    "strict_required_status_checks_policy": False,
                    "required_status_checks": [{"context": name} for name in sorted(REQUIRED_FALLBACK)],
                },
            },
        ]
        self.calls: list[tuple[str, ...]] = []
        self.said: list[str] = []
        # The `merge-train/admitted` statuses posted on each commit, oldest
        # first: (state, description). A failing "status" read fails a post.
        self.statuses: dict[str, list[tuple[str, str]]] = {}
        # The CI run (id 500 + the PR) on the main commit a PR merged as, by
        # the clock's seconds; a PR not listed has run 50, as any commit.
        # Its own CI run has the id 900 + the PR.
        self.main_after: dict[int, Callable[[float], MainRun]] = {}
        self.reran: list[int] = []  # the runs of `main_after` rerun, in order
        self.origin = origin
        self.work = work
        if origin is not None and work is not None:
            REAL_RUN(("git", "clone", "-q", str(origin), str(work)), check=True, capture_output=True)
        self.clock = FakeTime()
        monkeypatch.setattr(train, "time", self.clock)
        monkeypatch.setattr(train.subprocess, "run", self.run)
        monkeypatch.setattr(train, "say", self.said.append)
        monkeypatch.setattr(train, "_required", None)
        monkeypatch.setattr(train, "_reruns", {})
        monkeypatch.setattr(train, "_armed", set())
        monkeypatch.setattr(train, "_said", set())
        monkeypatch.setattr(train, "_past", [], raising=False)
        monkeypatch.setattr(train, "_proofs", {}, raising=False)
        monkeypatch.setattr(train, "watched_at", float("-inf"))
        if state is None:
            monkeypatch.setattr(train, "watch", lambda: None)
        else:
            monkeypatch.setattr(train, "WATCH_STATE", state / "seen-reviews.json")

    # --- the PRs ---------------------------------------------------------------

    def open_pr(self, number: int, branch: str, **fields: Any) -> FakePR:
        self.prs[number] = FakePR(number, branch, **fields)
        return self.prs[number]

    def head(self, pr: FakePR) -> str:
        if self.origin is None or pr.state != "OPEN":
            return pr.head
        out = REAL_RUN(("git", "rev-parse", f"refs/heads/{pr.branch}"), cwd=self.origin, capture_output=True, text=True)
        return out.stdout.strip() or pr.head

    def contexts(self, pr: FakePR) -> list[dict]:
        return passed_checks(pr.number) if pr.checks is None else pr.checks

    def green(self, pr: FakePR) -> bool:
        return all(passed(c) for c in newest_runs(self.contexts(pr)) if check_of(c) in REQUIRED_FALLBACK)

    def rollup(self, pr: FakePR, fields: dict[str, set[str]]) -> dict:
        """The head's check contexts, each cut to the fields the query asked for."""
        nodes = [
            {
                k: v
                for k, v in {"isRequired": required(c), **c}.items()
                if k in fields.get("StatusContext" if "context" in c else "CheckRun", set())
            }
            for c in self.contexts(pr)
        ]
        contexts = {"pageInfo": {"hasNextPage": pr.cut_short}, "nodes": nodes}
        commit = {"oid": pr.rollup_oid or self.head(pr), "statusCheckRollup": {"contexts": contexts}}
        return {"nodes": [{"commit": commit}]}

    def labels(self, pr: FakePR) -> list[dict]:
        return [{"name": label} for label in pr.labels]

    def listed(self, pr: FakePR) -> dict:
        return {
            "number": pr.number,
            "title": pr.title,
            "body": pr.body,
            "isDraft": pr.draft,
            "baseRefName": pr.base,
            "headRefName": pr.branch,
            "headRefOid": self.head(pr),
            "labels": self.labels(pr),
            "autoMergeRequest": {"enabledAt": "2026-12-18T09:00:00Z", "mergeMethod": "SQUASH"}
            if pr.auto_merge
            else None,
            "state": pr.state,
            "mergeCommit": {"oid": pr.merge_commit} if pr.merge_commit else None,
            "isCrossRepository": pr.fork is not None,
            "headRepositoryOwner": {"id": "U_1", "login": pr.fork or train.REPO[0]},
        }

    def pr_state(self, pr: FakePR, fields: dict[str, set[str]]) -> dict:
        """PR_STATE's answer; GitHub merges a PR with auto-merge on once its
        required checks pass, and settles an unanswered merge after its reads."""
        if pr.number in self.pending:
            reads, outcome = self.unanswered[pr.number]
            self.unanswered[pr.number] = (reads - 1, outcome)
            if reads <= 1 and outcome == "MERGED":
                self.squash(pr, *self.pending.pop(pr.number))
            elif reads <= 1 and outcome == "CLOSED":
                pr.state = "CLOSED"
                del self.pending[pr.number]
        if pr.state == "OPEN" and pr.auto_merge and self.green(pr):
            self.squash(pr, self.head(pr), pr.title)
        return {
            "state": pr.state,
            "title": pr.title,
            "headRefOid": self.head(pr),
            "mergeCommit": {"oid": pr.merge_commit} if pr.merge_commit else None,
            "reviews": {"nodes": pr.reviews},
            "comments": {"nodes": pr.comments},
            "commits": self.rollup(pr, fields),
        }

    def batch_view(self, pr: FakePR) -> dict:
        return {
            "number": pr.number,
            "title": pr.title,
            "state": pr.state,
            "isDraft": pr.draft,
            "body": pr.body,
            "headRefOid": self.head(pr),
            "headRefName": pr.branch,
            "baseRefName": pr.base,
            "labels": {"nodes": self.labels(pr)},
            "reviews": {"nodes": pr.reviews},
        }

    def watch_view(self, fields: dict[str, set[str]]) -> dict:
        ruleset = {
            "enforcement": "ACTIVE",
            "rules": {
                "nodes": [
                    {
                        "type": "REQUIRED_STATUS_CHECKS",
                        "parameters": {"requiredStatusChecks": [{"context": c} for c in sorted(REQUIRED_FALLBACK)]},
                    }
                ]
            },
        }
        prs = [
            {"number": pr.number, "reviews": {"nodes": pr.reviews}, "commits": self.rollup(pr, fields)}
            for pr in self.prs.values()
            if pr.state == "OPEN"
        ]
        return {"rulesets": {"nodes": [ruleset]}, "pullRequests": {"nodes": prs}}

    def fails(self, kind: str) -> bool:
        """Whether this read of `kind` fails, counting it off `failing`."""
        left = self.failing.get(kind, 0)
        if left:
            self.failing[kind] = left - 1
        return left > 0 or self.clock.monotonic() < self.failing_until.get(kind, float("-inf"))

    # --- git, as GitHub does it -------------------------------------------------

    @property
    def checkout(self) -> Path:
        """GitHub's own clone of origin, where it makes merge commits."""
        assert self.work is not None, "this fake GitHub has no origin to merge into"
        return self.work

    def git(self, *args: str) -> str:
        return REAL_RUN(("git", *args), cwd=self.checkout, check=True, capture_output=True, text=True).stdout.strip()

    def squash(self, pr: FakePR, sha: str, title: str) -> str:
        """Squash `sha` onto the base branch's tip, as GitHub's squash merge does."""
        self.git("fetch", "-q", "origin")
        self.git("checkout", "-q", "-B", pr.base, f"origin/{pr.base}")
        self.git("merge", "--squash", "-q", sha)
        self.git("commit", "-q", "--allow-empty", "-m", f"{title} (#{pr.number})")
        if pr.number in self.tamper:
            (self.checkout / f"sneaked-{pr.number}.txt").write_text("not tested\n")
            self.git("add", "-A")
            self.git("commit", "-q", "--amend", "--no-edit")
        self.git("push", "-q", "origin", f"HEAD:refs/heads/{pr.base}")
        pr.head, pr.state, pr.merge_commit = sha, "MERGED", self.git("rev-parse", "HEAD")
        return pr.merge_commit

    def push_to(self, branch: str, path: str, text: str, message: str) -> str:
        """Someone else pushes a commit to `branch` on origin."""
        self.git("fetch", "-q", "origin")
        self.git("checkout", "-q", "-B", branch, f"origin/{branch}")
        (self.checkout / path).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        self.git("push", "-q", "origin", f"HEAD:refs/heads/{branch}")
        return self.git("rev-parse", "HEAD")

    def origin_tip(self, branch: str) -> str:
        assert self.origin is not None
        return REAL_RUN(
            ("git", "rev-parse", f"refs/heads/{branch}"), cwd=self.origin, check=True, capture_output=True, text=True
        ).stdout.strip()

    # --- the gh command line --------------------------------------------------

    def run(self, args, **kwargs) -> subprocess.CompletedProcess:
        if not args or args[0] != "gh":
            return REAL_RUN(args, **kwargs)
        self.check_call(tuple(args), kwargs)
        self.calls.append(tuple(args))
        answer = self.answer(tuple(args[1:]))
        if isinstance(answer, subprocess.CompletedProcess):
            done = answer
        elif answer is None:
            done = subprocess.CompletedProcess(args, 1, "", "fake gh: not found")
        else:
            answer = self.only_asked(tuple(args), answer)
            done = subprocess.CompletedProcess(args, 0, answer if isinstance(answer, str) else json.dumps(answer), "")
        return self.as_subprocess_would(done, kwargs)

    def check_call(self, args: tuple[str, ...], kwargs: dict) -> None:
        """What every gh call the train makes must carry, as the unattended
        train needs it: the configured repository, no pager, no terminal to
        prompt on, and a time limit."""
        self.check_argv(args)
        self.check_repo(args, kwargs.get("env"))
        assert (kwargs.get("env") or {}).get("GH_PAGER") == "cat", f"gh {args[1:3]} may page its output"
        assert kwargs.get("stdin") is subprocess.DEVNULL, f"gh {args[1:3]} may prompt on the terminal"
        assert kwargs.get("timeout"), f"gh {args[1:3]} has no time limit"

    def only_asked(self, args: tuple[str, ...], answer: object) -> object:
        """gh prints only the --json fields asked for, and refuses --json with none."""
        if "--json" not in args:
            return answer
        fields = self.flag(args, "--json")
        assert fields and not fields.startswith("-"), f"--json with no fields: {args}"
        wanted = set(fields.split(","))

        def only(item: object) -> object:
            return {k: v for k, v in item.items() if k in wanted} if isinstance(item, dict) else item

        return [only(item) for item in answer] if isinstance(answer, list) else only(answer)

    @staticmethod
    def as_subprocess_would(done: subprocess.CompletedProcess, kwargs: dict) -> subprocess.CompletedProcess:
        """What subprocess.run hands back for these keyword arguments: output
        only when captured, and bytes unless `text`."""
        if not (kwargs.get("capture_output") or kwargs.get("stdout") is subprocess.PIPE):
            return subprocess.CompletedProcess(done.args, done.returncode, None, None)
        if kwargs.get("text"):
            return done
        return subprocess.CompletedProcess(done.args, done.returncode, done.stdout.encode(), done.stderr.encode())

    # gh's command line, as far as the train uses it: per command, the
    # positional arguments it takes, the flags with a value, the flags
    # without one, and the flags (with the value, when one is required) it
    # must carry. An unknown flag, a stray positional or a flag missing its
    # value fails the test, as gh itself refuses them.
    GH_COMMANDS: ClassVar[dict[tuple[str, str], tuple[int, set[str], set[str], dict[str, str | None]]]] = {
        ("pr", "list"): (
            0,
            {"--state", "--limit", "--json", "--head"},
            set(),
            {"--state": None, "--limit": "200", "--json": None},
        ),
        ("pr", "view"): (1, {"--json", "--jq"}, set(), {"--json": None}),
        ("pr", "ready"): (1, set(), set(), {}),
        ("pr", "merge"): (1, {"--match-head-commit"}, {"--auto", "--squash", "--disable-auto"}, {}),
        ("pr", "edit"): (1, {"--remove-label"}, set(), {"--remove-label": None}),
        ("pr", "comment"): (1, {"--body"}, set(), {"--body": None}),
        ("run", "list"): (
            0,
            {"--workflow", "--branch", "--event", "--commit", "--json", "--limit"},
            set(),
            {"--workflow": None, "--json": None},
        ),
        ("run", "view"): (1, {"--json"}, set(), {"--json": None}),
        ("run", "rerun"): (1, set(), {"--failed"}, {"--failed": None}),
        ("run", "cancel"): (1, set(), set(), {}),
        ("workflow", "run"): (1, {"--ref"}, set(), {"--ref": None}),
    }

    def check_argv(self, args: tuple[str, ...]) -> None:
        """Refuse a gh command line gh would refuse, or one missing what the train needs."""
        assert all(isinstance(a, str) for a in args), f"a gh argument isn't a string: {args}"
        if args[1] == "api":
            return
        spec = self.GH_COMMANDS.get(args[1:3])
        assert spec is not None, f"unknown gh command: {args}"
        positionals, valued, bare, required = spec
        found: dict[str, str | None] = {}
        rest, extra = list(args[3:]), []
        while rest:
            arg = rest.pop(0)
            if arg in valued:
                assert rest and not rest[0].startswith("-"), f"gh {arg} without a value: {args}"
                found[arg] = rest.pop(0)
            elif arg in bare:
                found[arg] = None
            else:
                assert not arg.startswith("-"), f"gh {' '.join(args[1:3])} has no flag {arg}: {args}"
                extra.append(arg)
        assert len(extra) == positionals, f"gh {' '.join(args[1:3])} takes {positionals} positional(s): {args}"
        for flag, value in required.items():
            assert flag in found, f"gh {' '.join(args[1:3])} without {flag}: {args}"
            assert value is None or found[flag] == value, f"gh {flag} {found[flag]!r}, not {value!r}: {args}"

    def check_repo(self, args: tuple[str, ...], env: dict[str, str] | None) -> None:
        """A gh command names its repository by `--repo`, else GH_REPO, else
        the working directory's remote, which may be any repository: refuse a
        repo-scoped call that doesn't name the configured one either way.
        `gh api` names it in its path or its GraphQL variables instead."""
        if args[1] == "api":
            for before, arg in itertools.pairwise(args):
                if "=" in arg and not arg.startswith("repos/"):
                    assert before in {"-f", "-F"}, f"gh api argument {arg!r} without -f or -F: {args}"
                if before in {"-f", "-F"}:
                    assert "=" in arg, f"gh api {before} without key=value: {args}"
            if args[2] == "graphql":
                assert self.field(args, "query"), f"gh api graphql without a query: {args}"
            path = next((a for a in args[2:] if a.startswith("repos/")), "")
            assert not path or path.startswith(f"repos/{train.CONFIG.repo}/"), f"gh api on another repo: {args}"
            owner, name = self.field(args, "owner"), self.field(args, "name")
            assert owner is None or (owner, name) == train.REPO, f"GraphQL on another repo: {args}"
            return
        repo = self.flag(args, "--repo") or (env or {}).get("GH_REPO")
        assert repo == train.CONFIG.repo, f"gh {' '.join(args[1:3])} names repo {repo!r}, not {train.CONFIG.repo}"

    def on_main(self, commit: str | None) -> bool:
        """Whether `commit` is on the base branch, so a push run of CI exists
        for it: with an origin, any commit in the branch's history; without
        one, `main_sha` alone."""
        if self.origin is None:
            return commit == self.main_sha
        if not commit:
            return False
        done = REAL_RUN(
            ("git", "merge-base", "--is-ancestor", commit, f"refs/heads/{train.MAIN}"),
            cwd=self.origin,
            capture_output=True,
        )
        return done.returncode == 0

    def flag(self, args: Sequence[str], name: str) -> str | None:
        return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None

    def field(self, args: Sequence[str], key: str) -> str | None:
        """A `-f key=value` or `-F key=value` argument's value."""
        return next((a.split("=", 1)[1] for a in args if a.startswith(f"{key}=")), None)

    def answer(self, args: tuple[str, ...]) -> object:
        match args:
            case ("api", "graphql", *rest):
                query = self.field(rest, "query") or ""
                if "associatedPullRequests" in query:
                    return self.commit_view(rest)
                if "pullRequests(states: OPEN" in query:
                    return {"data": {"repository": self.watch_view(asked(query))}}
                number = int(self.field(rest, "number") or 0)
                self.on_read(self, number)
                if "labels(first:" not in query and self.fails("state"):
                    return BAD_GATEWAY
                if "labels(first:" in query and self.fails("batch"):
                    return BAD_GATEWAY
                pr = self.prs.get(number)
                view = (
                    None
                    if pr is None
                    else self.batch_view(pr)
                    if "labels(first:" in query
                    else self.pr_state(pr, asked(query))
                )
                return {"data": {"repository": {"pullRequest": view}}}
            case ("api", "-X", "PUT", path, *rest) if path.endswith(("/merge", "/merge-async")):
                return self.rest_merge(int(path.split("/")[-2]), rest)
            case ("api", "-X", "POST", path, *rest) if "/statuses/" in path:
                return self.post_status(path.rsplit("/", 1)[-1], rest)
            case ("api", path) if re.fullmatch(rf"repos/{train.CONFIG.repo}/commits/\w+/statuses\?per_page=100", path):
                if self.fails("statuses"):
                    return BAD_GATEWAY
                sha = path.split("/")[-2]
                # Newest first, as GitHub lists them, with another context's newer status ahead.
                return [{"context": "ci/other", "state": "success", "description": "not the train's"}] + [
                    {"context": train.ADMITTED, "state": state, "description": description}
                    for state, description in reversed(self.statuses.get(sha, []))
                ]
            case ("api", path) if path.endswith("/rules/branches/" + train.MAIN):
                return BAD_GATEWAY if self.fails("rules") else self.rules
            case ("api", path) if "/actions/runs/" in path and path.split("&")[0].endswith("/jobs?per_page=100"):
                if self.fails("jobs"):
                    return BAD_GATEWAY
                run_id = int(path.split("/")[-2])
                if run_id - 900 in self.prs:
                    own = self.prs[run_id - 900].ci_jobs
                    return BAD_GATEWAY if self.fails("own_jobs") else {"jobs": ran_jobs() if own is None else own}
                if run_id - 500 in self.main_after:
                    attempt = 1 + self.reran.count(run_id)
                    _, _, jobs = self.main_after[run_id - 500](self.clock.monotonic())
                    return {"jobs": [{**j, "run_attempt": attempt} for j in jobs]}
                if run_id in self.dispatched:
                    jobs = self.dispatched[run_id]["jobs"]
                    return {"total_count": len(jobs), "jobs": jobs}
                jobs, _ = self.attempts[min(self.attempt, len(self.attempts) - 1)]
                if self.clock.monotonic() < self.main_ready_at:
                    jobs = [{**j, "status": "in_progress", "conclusion": None} for j in jobs]
                return {"jobs": [{**j, "run_attempt": self.attempt + 1} for j in jobs]}
            case ("api", path) if "/actions/workflows/" in path:
                if self.fails("own_runs"):
                    return BAD_GATEWAY
                asked_of = re.fullmatch(
                    rf"repos/{train.CONFIG.repo}/actions/workflows/{train.CONFIG.workflow_file}/runs"
                    r"\?head_sha=(\w+)&event=pull_request&per_page=100",
                    path,
                )
                assert asked_of, f"an unknown read of a workflow's runs: {path}"
                runs = [self.own_run(pr) for pr in self.prs.values() if self.head(pr) == asked_of[1]]
                return {"total_count": len(runs), "workflow_runs": runs}
            case ("api", path) if path.endswith("/annotations"):
                job_id = int(path.split("/")[-2])
                self.annotations_read.append(job_id)
                if self.fails("annotations"):
                    return BAD_GATEWAY
                return self.annotations.get(job_id, [])
            case ("run", "list", *rest):
                if self.fails("runs"):
                    return BAD_GATEWAY
                if self.flag(rest, "--workflow") != train.CONFIG.workflow:
                    return []
                if self.flag(rest, "--event") == "workflow_dispatch":
                    branch = self.flag(rest, "--branch")
                    now = self.clock.monotonic()
                    return [
                        r
                        for r in self.dispatched.values()
                        if branch in {None, r["headBranch"]} and r.get("shows_at", 0.0) <= now
                    ]
                if self.flag(rest, "--branch") in self.branch_runs:
                    return self.branch_runs[self.flag(rest, "--branch") or ""]
                limit = self.flag(rest, "--limit")
                assert limit is None or limit.isdigit(), f"gh run list --limit {limit!r}: {rest}"
                if self.flag(rest, "--event") not in {None, "push"}:
                    return []
                commit = self.flag(rest, "--commit")
                # Without --commit: main's newest run, the one on its tip.
                if self.flag(rest, "--branch") != train.MAIN or (commit is not None and not self.on_main(commit)):
                    return []
                tip = commit or (self.main_sha if self.origin is None else self.origin_tip(train.MAIN))
                for pr in self.prs.values():
                    if pr.merge_commit == tip and pr.number in self.main_after:
                        status, conclusion, _ = self.main_after[pr.number](self.clock.monotonic())
                        run = {"status": status, "conclusion": conclusion, "databaseId": 500 + pr.number}
                        return [{**run, "event": "push", "headSha": tip}]
                _, conclusion = self.attempts[min(self.attempt, len(self.attempts) - 1)]
                status = "in_progress" if self.clock.monotonic() < self.main_ready_at else "completed"
                conclusion = "" if status == "in_progress" else conclusion
                return [{"status": status, "conclusion": conclusion, "databaseId": 50, "event": "push", "headSha": tip}]
            case ("run", "view", run_id, *_):
                return self.dispatched.get(int(run_id))
            case ("run", "rerun", run_id, "--failed") if int(run_id) - 500 in self.main_after:
                self.reran.append(int(run_id))
                return ""
            case ("run", "rerun", "50", "--failed", *_):
                self.reruns.append(self.clock.monotonic())
                self.attempt += 1
                return ""
            case ("run", "cancel", run_id, *_):
                if self.dispatched[int(run_id)]["status"] == "completed":
                    return subprocess.CompletedProcess(("gh",), 1, "", "Cannot cancel a workflow run that is completed")
                self.dispatched[int(run_id)]["status"] = "completed"
                return ""
            case ("workflow", "run", workflow_file, *rest):
                if workflow_file != train.CONFIG.workflow_file:
                    return subprocess.CompletedProcess(
                        ("gh",), 1, "", f"could not find any workflows named {workflow_file}"
                    )
                return self.dispatch(self.flag(rest, "--ref") or "")
            case ("pr", "view", number, *_) if number.isdigit():
                pr = self.prs.get(int(number))
                if pr is None or pr.number in self.unreadable or self.fails("view"):
                    return None
                return {"number": pr.number, "state": pr.state, "autoMergeRequest": self.listed(pr)["autoMergeRequest"]}
            case ("pr", "list", *rest):
                head = self.flag(rest, "--head")
                state = self.flag(rest, "--state")
                assert state in {"open", "all"}, f"gh pr list --state {state!r}: the train reads only open or all"
                every = state == "all"
                if self.fails("last" if every else "branch" if head is not None else "open"):
                    return BAD_GATEWAY
                return [
                    self.listed(pr)
                    for pr in self.prs.values()
                    if (every or pr.state == "OPEN") and head in {None, pr.branch}
                ]
            case ("pr", "ready", number, *_):
                self.prs[int(number)].draft = False
                return ""
            case ("pr", "merge", number, "--auto", "--squash", *rest):
                pr = self.prs[int(number)]
                expected = self.flag(rest, "--match-head-commit")
                assert expected, f"auto-merge armed on whatever head the PR has, not the tested one: {args}"
                if pr.draft:
                    return subprocess.CompletedProcess(("gh",), 1, "", "Pull request is in draft state")
                if expected != self.head(pr):
                    return subprocess.CompletedProcess(
                        ("gh",), 1, "", "GraphQL: Head branch was modified. Review and try the merge again."
                    )
                fails = self.arm_fails.get(pr.number)
                if fails == "stack":
                    return subprocess.CompletedProcess(
                        ("gh",), 1, "", "GraphQL: Pull request is part of a stack and can't be merged automatically"
                    )
                pr.auto_merge = fails not in {"refused", "timeout-unarmed", "timeout-merged"}
                if fails == "timeout-merged":
                    self.squash(pr, expected, pr.title)
                if fails in {"timeout", "timeout-merged", "timeout-unarmed"}:
                    raise subprocess.TimeoutExpired(("gh", "pr", "merge"), train.GH_TIMEOUT_S)
                if fails is not None:
                    return subprocess.CompletedProcess(("gh",), 1, "", "HTTP 502: Bad Gateway")
                return ""
            case ("pr", "merge", number, "--disable-auto"):
                pr = self.prs[int(number)]
                self.on_disarm(self, pr.number)
                if pr.number in self.disarm_fails or not pr.auto_merge or pr.state != "OPEN":
                    return subprocess.CompletedProcess(("gh",), 1, "", "GraphQL: Something went wrong")
                pr.auto_merge = pr.number in self.disarm_ignored
                return ""
            case ("pr", "edit", number, *rest) if "--remove-label" in rest:
                self.prs[int(number)].labels.remove(self.flag(rest, "--remove-label") or "")
                return ""
            case ("pr", "comment", *_):
                return ""
        raise AssertionError(f"unexpected gh call: {args}")

    def commit_view(self, rest: list[str]) -> object:
        """A commit's PR and who merged it: the PR's merger, else the commit's
        committer when no PR has it. A commit `outside` doesn't list fails the
        read. The query and the commit id go as strings (`-f`): `-F` would
        read an all-digit id as a number."""
        for key, flag in (("query", "-f"), ("owner", "-F"), ("name", "-F"), ("oid", "-f")):
            at = next(i for i, arg in enumerate(rest) if arg.startswith(f"{key}="))
            assert rest[at - 1] == flag, f"gh api {key} not passed with {flag}: {rest}"
        assert (self.field(rest, "owner"), self.field(rest, "name")) == train.REPO, f"another repo: {rest}"
        oid = self.field(rest, "oid") or ""
        if "timelineItems" in (self.field(rest, "query") or ""):
            if self.fails("merged"):
                return BAD_GATEWAY
            merged = [self.merged_as(pr) for pr in self.prs.values() if pr.merge_commit == oid]
            return {"data": {"repository": {"object": {"associatedPullRequests": {"nodes": merged}}}}}
        if oid not in self.outside:
            return BAD_GATEWAY
        number, who = self.outside[oid]
        user = {"login": who} if who else None
        prs = [{"number": number, "mergedBy": user}] if number is not None else []
        commit = {"associatedPullRequests": {"nodes": prs}, "committer": {"user": user}}
        return {"data": {"repository": {"object": commit}}}

    def merged_as(self, pr: FakePR) -> dict:
        """A merged PR as its merge commit's query reads it."""
        changes = {"pageInfo": {"hasPreviousPage": False}, "nodes": [{"createdAt": at} for at in pr.retargeted]}
        listed = self.listed(pr)
        fields = ("number", "state", "baseRefName", "headRefName", "headRefOid", "isCrossRepository", "mergeCommit")
        return {**{key: listed[key] for key in fields}, "mergedAt": pr.merged_at, "timelineItems": changes}

    def own_run(self, pr: FakePR) -> dict:
        """A PR's own CI run as the runs API gives it."""
        return {
            "id": 900 + pr.number,
            "event": "pull_request",
            "head_branch": pr.branch,
            "head_sha": self.head(pr),
            "head_repository": {"full_name": train.CONFIG.repo},
            "created_at": "2026-12-16T14:00:00Z",
            **pr.ci,
        }

    def rest_merge(self, number: int, rest: list[str]) -> object:
        """`PUT /pulls/{n}/merge`, pinned: GitHub refuses when the head moved off `sha`."""
        pr = self.prs[number]
        sha, title = self.field(rest, "sha"), self.field(rest, "commit_title") or ""
        if self.field(rest, "merge_method") != "squash":
            return subprocess.CompletedProcess(("gh",), 1, "", "Merge commits are not allowed on this repository.")
        if pr.state != "OPEN" or sha != self.head(pr):
            return subprocess.CompletedProcess(
                ("gh",), 1, "", "Head branch was modified. Review and try the merge again."
            )
        if number in self.unanswered:
            self.pending[number] = (sha, title.removesuffix(f" (#{number})"))
            raise subprocess.TimeoutExpired(("gh", "api"), train.GH_TIMEOUT_S)
        return {"sha": self.squash(pr, sha, title.removesuffix(f" (#{number})"))}

    def post_status(self, sha: str, rest: list[str]) -> object:
        """`POST /statuses/{sha}`: GitHub keeps every status posted on a commit."""
        if self.fails("status"):
            return BAD_GATEWAY
        for key in ("state", "context", "description"):
            at = next(i for i, arg in enumerate(rest) if arg.startswith(f"{key}="))
            # -F reads a value starting with @ from a file and turns true or 12 into JSON types.
            assert rest[at - 1] == "-f", f"gh api {key} not passed as a string with -f: {rest}"
        assert self.field(rest, "context") == train.ADMITTED, f"a status of another context: {rest}"
        state, description = self.field(rest, "state") or "", self.field(rest, "description") or ""
        assert state in {"pending", "success", "failure", "error"}, f"GitHub has no status state {state!r}"
        assert len(description) <= 140, f"GitHub refuses a description over 140 characters: {description!r}"
        self.statuses.setdefault(sha, []).append((state, description))
        return {"state": state}

    def status(self, sha: str) -> tuple[str, str] | None:
        """The newest `merge-train/admitted` status on `sha`, as a ruleset reads it."""
        return (self.statuses.get(sha) or [None])[-1]

    def dispatch(self, branch: str) -> str:
        run_id = 100 + len(self.dispatched)
        made = {
            "databaseId": run_id,
            "headBranch": branch,
            "headSha": self.origin_tip(branch) if self.origin else H,
            "status": "completed",
            "conclusion": "success",
            "jobs": green_run(without=("Mutation testing (shard 1 of 2)", "Mutation testing (shard 2 of 2)", MUT_AGG)),
        }
        self.dispatched[run_id] = made
        self.on_dispatch(self, made)
        return ""


class FakeOps:
    """The batch's side effects, scripted: main is `self.main`; each `ci`
    call takes the next verdict and runs `on_ci` (to move main or a head);
    `merge` squashes onto the current main with the tree the last build
    planned (or `bad_tree` for a PR in `wrong`)."""

    def __init__(self, verdicts, on_ci=None, wrong=(), lanes_=None, conflict_at=None, dry_run=False):
        self.main = "m1"
        self.verdicts = list(verdicts)
        self.on_ci = on_ci or (lambda ops, n: None)
        self.wrong = set(wrong)
        self.lanes = lanes_ or {}
        self.conflict_at = conflict_at
        self.dry_run = dry_run
        self.heads_now: dict[int, str] = {}
        self.rereads: dict[int, dict] = {}
        self.builds: list[tuple[str, tuple[int, ...]]] = []
        self.runs = 0
        self.finished: list[tuple[int, bool]] = []
        self.merged: list[int] = []
        self.landed_by: dict[str, tuple[str, str]] = {}
        self.single: list[int] = []
        self.landed_as: dict[int, object] = {}  # PRs land_single finds merged already, and the Landing it reports
        self.planned: dict[int, str] = {}
        self.contains_tip = False
        self.tree_lanes_by_base: dict[str, dict[str, str]] = {}
        self.costs: dict[int, train.RunCost] = {}  # run id → what finish reads of its jobs
        self.optional_summary: dict | None = None  # finish's optional summary, when waited for
        self.pr_costs: dict[int, train.RunCost] = {}  # PR → what its own CI runs used
        self.fail_local = False
        self.gated_locally: list[str] = []  # the tree each local gate ran on
        self.statuses: list[tuple[int, str, str, str]] = []  # (PR, head, state, description), in order

    def main_head(self):
        return self.main

    def await_main(self, base, pr):
        pass

    def build(self, base, members):
        self.builds.append((base, tuple(m.number for m in members)))
        if self.conflict_at is not None and len(members) > self.conflict_at:
            raise Conflict(self.conflict_at, "f.txt")
        steps, done = [], []
        for m in members:
            self.heads_now.setdefault(m.number, m.head)
            done.append(str(m.number))
            tree = f"t{'+'.join(done)}@{base}"
            self.planned[m.number] = tree
            steps.append((f"c{'+'.join(done)}@{base}", tree))
        return Built(base, tuple(steps))

    def tree_lanes(self, built):
        return self.tree_lanes_by_base.get(built.base, {})

    def local_checks(self, built, members, lanes_):
        self.gated_locally.append(built.tree)
        if self.fail_local:
            raise train.Stop("local batch gate failed")

    def ci(self, built, members):
        self.runs += 1
        self.on_ci(self, self.runs)
        verdict = self.verdicts.pop(0)
        failed = ("Check (ubuntu-latest)",) if verdict is CIVerdict.RED else ()
        return CIResult(
            verdict, self.runs, f"train/{self.runs}", failed, "dropped" if verdict is CIVerdict.ABANDONED else ""
        )

    def finish(self, result, wait_optional):
        self.finished.append((result.run_id, wait_optional))
        optional = (
            (self.optional_summary or {"run_id": result.run_id, "failed": [], "unfinished": []})
            if wait_optional
            else None
        )
        return train.Finished(optional, self.costs.get(result.run_id))

    def heads(self, members):
        return {m.number: self.heads_now.get(m.number) for m in members}

    def reread(self, pr):
        return self.rereads.get(pr) or pr_view(number=pr, headRefOid=self.heads_now.get(pr, H))

    def merge(self, member):
        commit = f"sq{member.number}"
        tree = "bad" if member.number in self.wrong else self.planned.get(member.number, f"tree-{member.head}")
        self.landed_by[commit] = (self.main, tree)
        self.main = commit
        self.merged.append(member.number)
        return commit

    def landed(self, commit):
        return self.landed_by[commit]

    def tree_of(self, head):
        return f"tree-{head}"

    def contains(self, head, tip):
        return self.contains_tip

    def required_green(self, member):
        return True

    def member_lanes(self, member):
        return self.lanes.get(member.number, {})

    def land_single(self, member):
        self.single.append(member.number)
        return self.landed_as.get(member.number) or train.Landing.LANDED

    def status(self, member, state, description):
        self.statuses.append((member.number, member.head, state, description))

    def pr_cost(self, member):
        return self.pr_costs.get(member.number, train.RunCost(None, False))


def members(*numbers: int) -> list[Member]:
    return [Member(n, f"title {n}", f"{n}" * 40, f"feat/{n}") for n in numbers]


def git(cwd: Path, *args: str) -> str:
    return REAL_RUN(("git", *args), cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def stub_git(folder: Path, monkeypatch: pytest.MonkeyPatch, when: str, does: str) -> None:
    """A `git` first on PATH, in `folder`: it runs `does` (shell, `$REAL`
    naming the real git) when its arguments match the `case` pattern
    `when` (its spaces literal), and is the real git once `does` ends
    without exiting. The train's time limit for git calls to GitHub is cut
    to 0.5 s."""
    stub = folder / "git"
    folder.mkdir(parents=True, exist_ok=True)
    when = when.replace(" ", "\\ ")
    stub.write_text(
        f'#!/bin/sh\nREAL={shlex.quote(REAL_GIT)}\ncase "$*" in\n  {when}) {does} ;;\nesac\nexec "$REAL" "$@"\n'
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}:{train.os.environ['PATH']}")
    monkeypatch.setattr(train, "GIT_TIMEOUT_S", 0.5)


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
            "RECEIPTS": state / "receipts",
            "BUNDLES": base / "bundles",
            "BATCH_WT": self.root / ".worktrees" / "train-batch",
            "OPTIONAL_FAILURES": state / "main-optional-failures.log",
            "BUSY": "",
        }.items():
            monkeypatch.setattr(train, name, value)
        self.gate(monkeypatch, ("true",))
        self.gh = FakeGitHub(monkeypatch, origin=self.origin, work=base / "github", state=state)
        # Outside any repository, beside no `origin`: a git call that names
        # no folder fails, never reads this checkout or the test's origin.
        elsewhere = base / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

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

    def merge_by_hand(self, path: str, pr: int, who: str) -> str:
        """Someone merges PR `pr` to main outside the train (a commit
        touching `path`); GitHub then knows the commit as `pr`'s, merged by `who`."""
        commit = self.gh.push_to("main", path, f"{path} by hand\n", f"merged by hand (#{pr})")
        self.gh.outside[commit] = (pr, who)
        return commit

    def move_main_while_armed(self, times: int, path: str = "m{n}.txt", merge_now: bool = False) -> list[str]:
        """While #7's checks still run, someone merges a PR (#9, then #10, …,
        by alice) to main at the first read of each of #7's first `times`
        armed heads; at the first read of a later armed head, #7's checks
        pass. With `merge_now`, they pass at that same read, so GitHub merges
        #7 onto the moved main before the train can turn its merge off."""
        moved: list[str] = []
        heads: list[str] = []
        self.gh.prs[7].checks = [{**c, "conclusion": None} for c in passed_checks(7)]

        def read(gh: FakeGitHub, number: int) -> None:
            pr = gh.prs[7]
            if number != 7 or not pr.auto_merge or pr.state != "OPEN" or gh.head(pr) in heads:
                return
            heads.append(gh.head(pr))
            if len(moved) < times:
                moved.append(self.merge_by_hand(path.format(n=len(moved)), 9 + len(moved), "alice"))
                if not merge_now:
                    return
            pr.checks = None

        self.gh.on_read = read
        return moved
